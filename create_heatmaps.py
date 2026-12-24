"""Render predicted-class attention and branch-averaged D2S-MIL pure states."""
import argparse
from pathlib import Path

import numpy as np
import torch

from dataset_modules.dataset_generic import load_bag
from dataset_modules.wsi import add_read_options, geometry, heatmap_window
from models.model_d2smil import D2S_MIL
from vis_utils.heatmap_utils import patch_scores, render


@torch.inference_mode()
def main():
    import openslide

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("slide", "features", "coords", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    add_read_options(parser)
    args = parser.parse_args()
    if len({args.slide.stem, args.features.stem, args.coords.stem}) != 1:
        parser.error("Slide, features and coordinates must share a basename")
    model = D2S_MIL.from_checkpoint(args.checkpoint).to(args.device).eval()
    bag = load_bag(args.features, args.device)
    with openslide.OpenSlide(str(args.slide)) as slide:
        coords, level, size = geometry(args.coords, slide)
        if bag.shape[-2] != len(coords):
            parser.error("Patch count differs from the feature count")
        dims = slide.dimensions
        try:
            footprint = heatmap_window(args, slide, coords, level, size)
        except ValueError as exc:
            parser.error(str(exc))
        print("Encoder footprint (level-zero px)", footprint)
        ratio = 1400 / max(dims)
        thumb = slide.get_thumbnail(tuple(max(1, int(x * ratio)) for x in dims)).convert("RGB")
    out = model(bag)
    scores = patch_scores(out, model.prompt_counts_by_class)
    args.output.mkdir(parents=True, exist_ok=False)
    thumb.save(args.output / "wsi_overview.png")
    np.savez_compressed(args.output / "scores.npz", coords=coords,
                        footprint_level0_px=footprint, **scores)
    for name, values in scores.items():
        layer, overlay = render(thumb, coords, footprint, dims, values)
        layer.save(args.output / f"{name}_heatmap.png")
        overlay.save(args.output / f"{name}_overlay.png")
    print("Predicted class", model.classes[out["Y_hat"].item()])


if __name__ == "__main__":
    main()
