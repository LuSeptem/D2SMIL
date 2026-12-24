"""Dual-role semantic learning for whole-slide image classification."""

from copy import deepcopy
from collections import OrderedDict
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F


_MODEL_TYPE = "D2S-MIL"
_CHECKPOINT_TYPES = (_MODEL_TYPE, "Model D", "D2S_MIL_PromptRoleGateLinearNoLN_TextNonPosDiv")
DIM = 512
EPS = 1e-8


def support(features, prompts):
    """Return one UOT support per patch from normalized [N,D] and [M,D] inputs."""
    # Repeat normalization to reproduce the training-time cosine scores.
    cosine = F.normalize(features, dim=-1) @ F.normalize(prompts, dim=-1).t()
    kernel = cosine / 0.05
    a = features.new_full((len(features),), 1.0 / len(features))
    b = features.new_full((len(prompts),), 1.0 / len(prompts))
    log_a, log_b = a.clamp_min(EPS).log(), b.clamp_min(EPS).log()
    rho = 0.5 / (0.5 + 0.05)
    v = torch.zeros_like(b)
    for _ in range(30):
        u = rho * (log_a - torch.logsumexp(kernel + v[None, :], dim=1))
        v = rho * (log_b - torch.logsumexp(kernel + u[:, None], dim=0))
    plan = torch.exp(u[:, None] + kernel + v[None, :])
    ratio = (plan.sum(1) / a.clamp_min(EPS)).clamp_min(0.0)
    return ratio / (1.0 + ratio)


def semantic_score(r, i):
    """Compute the conditional pure diagnostic score for each patch."""
    positive = r * (1 - i)
    negative = (1 - r) * i
    total = positive + negative
    return torch.where(total > EPS, positive / total.clamp_min(EPS),
                       torch.full_like(total, 0.5))


class InstanceHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.pos_classifier = nn.Linear(DIM, 2)
        self.neg_classifier = nn.Linear(DIM, 2)

    def forward(self, features, r, i):
        """Mine disjoint extrema and return the sum of two weighted hard CEs."""
        k = min(8, len(features) // 2)
        if k == 0:
            return features.new_zeros(())
        pos = (r - i).topk(k).indices
        neg = (i - r).index_fill(0, pos, -torch.inf).topk(k).indices
        a, b = features.index_select(0, pos), features.index_select(0, neg)
        targets = torch.arange(2 * k, device=features.device).lt(k).long()
        lp = F.cross_entropy(self.pos_classifier(torch.cat((a, b))), targets)
        ln = F.cross_entropy(self.neg_classifier(torch.cat((b, a))), targets)
        return 0.1 * lp + 0.1 * ln


class QueryPool(nn.Module):
    def __init__(self):
        super().__init__()
        self.cross_attention = nn.MultiheadAttention(DIM, 8, batch_first=True)
        # Checkpoints store the classifier weights under evidence_head.3.weight.
        self.evidence_head = nn.Sequential(OrderedDict([("3", nn.Linear(DIM, 1, bias=False))]))

    def forward(self, queries, features, score):
        """Aggregate [N,512] patches for [P,512] queries and return [P,N] attention."""
        keys = features
        values = features * score[:, None]
        mask = (score + EPS).log()[None, :].expand(len(queries), -1)
        result, attention = self.cross_attention(
            queries[None], keys[None], values[None], attn_mask=mask,
            need_weights=True, average_attn_weights=True)
        return result[0] + queries, attention[0]

    def classify(self, fused, counts):
        """Average the shared scalar scores within each class in prompt order."""
        scores = self.evidence_head(fused).squeeze(-1)
        return torch.stack([s.mean() for s in scores.split(counts)])[None]


class D2S_MIL(nn.Module):
    """Combine tissue and cellular evidence with a learned role gate."""

    def __init__(self, *, counts=(3, 3), classes=None, banks):
        super().__init__()
        self.prompt_counts_by_class = tuple(counts)
        self.classes = tuple(classes if classes is not None else map(str, range(len(counts))))
        if (len(counts) < 2 or len(self.classes) != len(counts)
                or len(set(self.classes)) != len(counts)
                or any(type(n) is not int or n < 1 for n in counts)):
            raise ValueError("Expected a positive prompt count per distinct class")
        self.image_compression = nn.Linear(DIM, 256)
        self.tissue_projection = nn.Linear(256, DIM)
        self.tissue_text_adapter = nn.Sequential(nn.Linear(DIM, 256), nn.ReLU(), nn.Linear(256, DIM))
        self.tissue_instances = InstanceHeads()
        self.cellular_image_compression = deepcopy(self.image_compression)
        self.cellular_projection = nn.Linear(256, DIM)
        self.cellular_text_adapter = deepcopy(self.tissue_text_adapter)
        self.cellular_instances = InstanceHeads()
        self.branch_fusion = nn.Linear(4, 1)
        nn.init.zeros_(self.branch_fusion.weight)
        nn.init.constant_(self.branch_fusion.bias, 0.5)
        self.classifier_cross_attn = QueryPool()

        for branch in ("tissue", "cellular"):
            for role in ("diagnostic", "nondiagnostic"):
                key = f"{branch}_{role}"
                if key not in banks:
                    raise ValueError(f"Missing frozen text bank {key}")
                value = banks[key].detach().float().clone()
                if (value.ndim != 2 or value.shape[1] != DIM or not len(value)
                        or (role == "diagnostic" and len(value) != sum(counts))):
                    raise ValueError(f"Invalid text shape for {key}: {value.shape}")
                self.register_buffer(key, value)

    def get_extra_state(self):
        """Return the model type, prompt counts and class order for checkpoint loading."""
        return dict(model_type=_MODEL_TYPE, prompt_counts_by_class=list(self.prompt_counts_by_class),
                    prompts=dict(class_names=list(self.classes)))

    def set_extra_state(self, state):
        """Reject shape-compatible weights with a different class order or model."""
        if (state["model_type"] not in _CHECKPOINT_TYPES
                or tuple(state["prompt_counts_by_class"]) != self.prompt_counts_by_class
                or tuple(state["prompts"]["class_names"]) != self.classes):
            raise ValueError("Checkpoint model or class metadata mismatch")

    @classmethod
    def from_checkpoint(cls, path):
        """Restore the model and frozen text vectors from a checkpoint."""
        state = torch.load(Path(path), map_location="cpu", weights_only=True)
        state = state.get("state_dict", state)
        meta = state["_extra_state"]
        if meta["model_type"] not in _CHECKPOINT_TYPES:
            raise ValueError(f"Unsupported model {meta['model_type']}")
        model = cls(counts=meta["prompt_counts_by_class"],
                    classes=meta["prompts"]["class_names"], banks=state)
        model.load_state_dict(state, strict=True)
        return model

    def _branch(self, x, branch):
        """Estimate dual-role support and pool patches for one view."""
        stem = self.image_compression if branch == "tissue" else self.cellular_image_compression
        hidden = F.relu(stem(x))
        features = F.layer_norm(x + getattr(self, branch + "_projection")(hidden), (DIM,))
        adapter = getattr(self, branch + "_text_adapter")
        text = getattr(self, branch + "_diagnostic")
        queries = F.normalize(adapter(text) + text, dim=-1)
        text = getattr(self, branch + "_nondiagnostic")
        negative = F.normalize(adapter(text) + text, dim=-1)
        unit = F.normalize(features, dim=-1)
        r, i = support(unit, queries), support(unit, negative)
        score = semantic_score(r, i)
        attended, attention = self.classifier_cross_attn(queries, features, score)
        return dict(features=features, diagnostic=queries, nondiagnostic=negative,
                    diagnostic_evidence=r, nondiagnostic_evidence=i, branch_score=score,
                    attended=attended, attention=attention)

    def forward(self, wsi_features, coord_s=None, label=None, lang_descs=None, *, smoothing=0.0):
        """One WSI [N,512] or [1,N,512] -> [1,C] logits, attention and optional losses."""
        x = wsi_features.squeeze(0) if wsi_features.ndim == 3 else wsi_features
        if x.ndim != 2 or not len(x) or x.shape[1] != DIM:
            raise ValueError("Expected a nonempty single bag [N,512] or [1,N,512]")
        branches = ("tissue", "cellular")
        result = {name: self._branch(x, name) for name in branches}
        aux = x.new_zeros(())
        for name in branches:
            b = result[name]
            result["attn_" + name] = b["attention"]
            if label is not None:
                b["instance_loss"] = getattr(self, name + "_instances")(
                    b["features"], b["diagnostic_evidence"], b["nondiagnostic_evidence"])
                aux = aux + b["instance_loss"]

        t = result["tissue"]
        c = result["cellular"]
        roles = [b["attention"] @ torch.stack((b["diagnostic_evidence"],
                                               b["nondiagnostic_evidence"]), dim=-1)
                 for b in (t, c)]
        gate = self.branch_fusion(torch.cat(roles, dim=-1)).relu().clamp(max=1)
        fused = gate * t["attended"] + (1 - gate) * c["attended"]
        result["gate"] = gate
        result["fused_attention"] = gate * t["attention"] + (1 - gate) * c["attention"]
        logits = self.classifier_cross_attn.classify(fused, self.prompt_counts_by_class)
        prob = logits.softmax(1)
        main = x.new_zeros(())
        if label is not None:
            target = torch.as_tensor(label, device=x.device).long().reshape(-1)
            main = F.cross_entropy(logits, target, label_smoothing=smoothing if self.training else 0.0)
        result.update(logits=logits, Y_prob=prob, Y_hat=prob.argmax(1, keepdim=True),
                      attn=t["attention"], selected_indices=torch.arange(len(x), device=x.device),
                      loss=main + aux, loss_main=main, loss_aux=aux, loss_instance=aux,
                      instance_loss=aux)
        return result
