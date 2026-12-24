"""Evaluate a trained D2S-MIL checkpoint on a slide or a split."""

import argparse
import json
from pathlib import Path

import torch

from dataset_modules.dataset_generic import read_splits
from models.model_d2smil import D2S_MIL
from mil_utils.eval_utils import evaluate, predict_slide
from mil_utils.text_utils import from_bank
from mil_utils.runtime import configure_torch


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True, help="Slide .pt or feature directory")
    parser.add_argument("--slides", type=Path, help="Split CSV for a directory of slides")
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bank", type=Path, help="Optional bank to check against the checkpoint")
    args = parser.parse_args()
    configure_torch()
    model = D2S_MIL.from_checkpoint(args.checkpoint)
    if args.bank:
        bank = from_bank(args.bank)
        if (bank.classes != model.classes
                or bank.prompt_counts_by_class != model.prompt_counts_by_class
                or any(not torch.equal(v, getattr(bank, k)) for k, v in model.named_buffers())):
            parser.error("The supplied bank does not match the checkpoint.")

    model.to(args.device).eval()
    if args.features.is_file():
        if args.slides or args.features.suffix.lower() != ".pt":
            parser.error("For one slide, pass a .pt file without --slides.")
        return predict_slide(model, args.features, args.device)
    if not args.features.is_dir() or not args.slides:
        parser.error("For split evaluation, supply a feature directory and --slides.")
    slides = read_splits(args.slides, model.classes)[args.split]
    return dict(split=args.split, slides=len(slides),
                **evaluate(model, slides, args.features, args.device))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))
