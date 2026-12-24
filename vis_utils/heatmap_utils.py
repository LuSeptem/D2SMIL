"""Compute and render slide-level attention and semantic maps."""
import matplotlib as mpl
import numpy as np
from PIL import Image
from scipy.stats import rankdata


def patch_scores(out, counts):
    label = out["Y_hat"].item()
    attention = out["fused_attention"].split(counts)[label].mean(0)
    positive, negative = [], []
    for name in ("tissue", "cellular"):
        r = out[name]["diagnostic_evidence"]
        i = out[name]["nondiagnostic_evidence"]
        positive.append(r * (1 - i))
        negative.append((1 - r) * i)
    scores = dict(fused_attention=attention, pure_diagnostic=sum(positive) / 2,
                  pure_nondiagnostic=sum(negative) / 2)
    return {key: value.detach().cpu().numpy() for key, value in scores.items()}


def rasterize(coords, footprint, dimensions, canvas, scores):
    """Average overlapping patch percentiles using rectangle difference arrays."""
    if scores.shape != (len(coords),) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per coordinate")
    values = rankdata(scores, method="average") / len(coords)
    w, h = canvas
    scale = np.array(canvas) / np.array(dimensions)
    left, top = np.floor(coords * scale).astype(int).T
    right, bottom = np.ceil((coords + footprint) * scale).astype(int).T
    left, right = np.clip(left, 0, w), np.clip(right, 0, w)
    top, bottom = np.clip(top, 0, h), np.clip(bottom, 0, h)
    total = np.zeros((h + 1, w + 1), dtype=np.float64)
    count = np.zeros_like(total, dtype=np.int32)
    for x, y, sign in ((left, top, 1), (left, bottom, -1), (right, top, -1), (right, bottom, 1)):
        np.add.at(total, (y, x), values * sign)
        np.add.at(count, (y, x), sign)
    count = count.cumsum(0).cumsum(1)[:h, :w]
    total = total.cumsum(0).cumsum(1)[:h, :w]
    covered = count > 0
    return np.divide(total, count, out=np.zeros_like(total), where=covered), covered


def render(thumb, coords, footprint, dimensions, scores):
    values, covered = rasterize(coords, footprint, dimensions, thumb.size, scores)
    rgba = mpl.colormaps["jet"](np.clip(values, 0, 1), bytes=True)
    rgba[~covered] = 0
    layer = Image.fromarray(rgba)
    mask = Image.fromarray(np.where(covered, round(255 * 0.56), 0).astype(np.uint8))
    overlay = thumb.copy()
    overlay.paste(layer, mask=mask)
    return layer, overlay
