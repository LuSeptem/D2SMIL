"""Slide prediction and split evaluation."""
import numpy as np
import torch

from dataset_modules.dataset_generic import load_bag


def metrics(labels, prob):
    """Macro F1 and one-vs-rest AUC with half credit for ties."""
    labels = np.asarray(labels)
    prob = np.asarray(prob)
    pred = prob.argmax(axis=1)
    f1, auc = [], []
    for k in range(prob.shape[1]):
        positive, called = labels == k, pred == k
        denom = positive.sum() + called.sum()
        if denom:
            f1.append(2 * (positive & called).sum() / denom)
        if not positive.all() and positive.any():
            neg = np.sort(prob[~positive, k])
            pos = prob[positive, k]
            lo = np.searchsorted(neg, pos, side="left")
            hi = np.searchsorted(neg, pos, side="right")
            auc.append(float((lo + hi).mean() / (2 * len(neg))))
    # Binary AUC uses the probability of class 1.
    value = auc[1] if len(auc) == prob.shape[1] == 2 else (
        float(np.mean(auc)) if len(auc) == prob.shape[1] else None)
    return dict(auc=value, acc=float((pred == labels).mean()), macro_f1=float(np.mean(f1)))


@torch.inference_mode()
def evaluate(model, slides, features, device):
    if not slides:
        raise ValueError("Empty evaluation split")
    model.eval()
    losses, probs = [], []
    for slide, target in slides.items():
        x = load_bag(features / (slide + ".pt"), device)
        out = model(x, label=target)
        losses.append(out["loss_main"].item())
        probs.append(out["Y_prob"][0].cpu().numpy())
    return dict(loss_main=sum(losses) / len(losses), **metrics(list(slides.values()), probs))


@torch.inference_mode()
def predict_slide(model, bag, device):
    model.eval()
    out = model(load_bag(bag, device))
    return dict(prediction=model.classes[out["Y_hat"].item()],
                probabilities=dict(zip(model.classes, out["Y_prob"][0].tolist())))
