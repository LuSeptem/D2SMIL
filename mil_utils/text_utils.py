"""Encode, validate and load frozen text references."""
import hashlib
import json

import numpy as np
import torch

from models.model_d2smil import D2S_MIL


ENCODER = "conch_ViT-B-16"


def prompt_spec(spec):
    """Validate and order the prompt groups for embedding and checksum verification."""
    names = spec["class_names"]
    groups, counts = [], []
    for branch in ("tissue", "cellular"):
        positive = spec[branch]["diagnostic_prompts_by_class"]
        negative = spec[branch]["nondiagnostic_prompts"]
        if (not isinstance(positive, list) or len(positive) != len(names)
                or any(not isinstance(row, list) or not row for row in positive)
                or not isinstance(negative, list) or not negative):
            raise ValueError(f"Invalid {branch} prompt groups")
        counts.append(list(map(len, positive)))
        groups.extend(([s for row in positive for s in row], negative))
    if any(not isinstance(s, str) or not s.strip() for group in groups for s in group):
        raise ValueError("Expected nonempty prompts")
    return dict(class_names=names, groups=groups, diagnostic_counts_by_class=counts)


def signature(spec):
    data = json.dumps(spec, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def verified_vectors(path, document):
    manifest = path.with_suffix(".bank.json")
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing {manifest}. Generate the bank with generate_text_bank.py.")
    info = json.loads(manifest.read_text(encoding="utf-8"))
    spec = prompt_spec(document)
    if info["encoder"] != ENCODER or info["prompt_sha256"] != signature(spec):
        raise ValueError(f"Prompt content or order changed in {path}. Regenerate the text bank.")
    vectors = np.load(path.with_suffix(".npy"), allow_pickle=False, mmap_mode="r")
    if (vectors.dtype != np.float32 or vectors.shape != (sum(map(len, spec["groups"])), 512)
            or hashlib.sha256(vectors.tobytes()).hexdigest() != info["vectors_sha256"]):
        raise ValueError(f"Vector checksum or shape mismatch for {path}")
    return vectors


def encode(spec, checkpoint, threads):
    # CONCH is optional. Only the generation command needs it.
    from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer, tokenize

    torch.manual_seed(1)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    model, _ = create_model_from_pretrained(ENCODER, str(checkpoint))
    model.float().eval()
    tokens = tokenize(get_tokenizer(), [s for group in spec["groups"] for s in group])
    with torch.no_grad():
        vectors = model.encode_text(tokens, normalize=True).float().cpu().contiguous()
    if vectors.shape != (len(tokens), 512) or not torch.isfinite(vectors).all():
        raise ValueError("Invalid CONCH text features")
    return vectors.numpy()


def from_prompts(path):
    """Read the ordered prompt descriptions and corresponding frozen CONCH rows."""
    spec = json.loads(path.read_text(encoding="utf-8"))
    classes = spec["class_names"]
    counts = [len(group) for group in spec["tissue"]["diagnostic_prompts_by_class"]]
    vectors = verified_vectors(path, spec)
    banks = {}
    start = 0
    for branch in ("tissue", "cellular"):
        groups = spec[branch]["diagnostic_prompts_by_class"]
        if [len(group) for group in groups] != counts:
            raise ValueError("Tissue and cellular diagnostic prompt counts must match")
        negative = spec[branch]["nondiagnostic_prompts"]
        for role, n in (("diagnostic", sum(map(len, groups))), ("nondiagnostic", len(negative))):
            banks[branch + "_" + role] = torch.from_numpy(vectors[start:start + n].copy())
            start += n
    return D2S_MIL(counts=counts, classes=classes, banks=banks)


def from_bank(path):
    """Use frozen prompts only, never trained network parameters."""
    if path.suffix == ".json":
        return from_prompts(path)
    source = torch.load(path, map_location="cpu", weights_only=True)
    source = source.get("state_dict", source)
    if "prompt_spec" in source:
        spec = source["prompt_spec"]
        classes = spec["class_names"]
        counts, cellular = spec["diagnostic_counts_by_class"]
        if counts != cellular:
            raise ValueError("Tissue and cellular diagnostic prompt counts must match")
        sizes = [len(group) for group in spec["groups"]]
        names = ("tissue_diagnostic", "tissue_nondiagnostic",
                 "cellular_diagnostic", "cellular_nondiagnostic")
        banks = dict(zip(names, source["embeddings"].split(sizes), strict=True))
    else:
        meta = source["_extra_state"]
        classes = meta["prompts"]["class_names"]
        counts = meta["prompt_counts_by_class"]
        banks = source
    return D2S_MIL(counts=counts, classes=classes, banks=banks)
