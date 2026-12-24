"""Run a smoke test, predict a slide, evaluate a split or train one fold."""

import argparse
import json
from pathlib import Path

import torch

from dataset_modules.dataset_generic import load_bag, read_splits
from models.model_d2smil import D2S_MIL, DIM
from mil_utils.core_utils import fit
from mil_utils.eval_utils import evaluate, predict_slide
from mil_utils.text_utils import from_bank
from mil_utils.runtime import configure_torch


def demo(device):
    """Offline smoke test. All prompts, features and labels here are synthetic."""
    banks = {f"{branch}_{role}": torch.randn(n, DIM)
             for branch in ("tissue", "cellular")
             for role, n in (("diagnostic", 6), ("nondiagnostic", 3))}
    model = D2S_MIL(banks=banks).to(device)
    result = model(torch.randn(64, DIM, device=device), label=1, smoothing=0.08)
    result["loss"].backward()
    return dict(synthetic=True, parameters=sum(p.numel() for p in model.parameters()),
                loss=result["loss"].item(), probabilities=result["Y_prob"][0].tolist())


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu or cuda:0")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("demo")
    predict = commands.add_parser("predict")
    predict.add_argument("checkpoint", type=Path)
    predict.add_argument("bag", type=Path)
    test = commands.add_parser("evaluate")
    test.add_argument("checkpoint", type=Path)
    test.add_argument("--split", choices=["val", "test"], default="test")
    train = commands.add_parser("train")
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--fold", type=int, default=0,
                       help="Seed offset for slide order. Supply the split via --slides.")
    train.add_argument("--bank", type=Path, required=True,
                       help="Prompt JSON with paired NPY, frozen bank or D2S-MIL checkpoint")
    for p in (test, train):
        p.add_argument("--slides", type=Path, required=True)
        p.add_argument("--features", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    configure_torch()
    device = torch.device(args.device)
    if args.command in (None, "demo"):
        return demo(device)
    if args.command in ("predict", "evaluate"):
        model = D2S_MIL.from_checkpoint(args.checkpoint).to(device).eval()
        if args.command == "predict":
            return predict_slide(model, args.bag, device)
        slides = read_splits(args.slides, model.classes)
        return evaluate(model, slides[args.split], args.features, device)

    seed = 1000 + args.fold
    model = from_bank(args.bank)
    splits = read_splits(args.slides, model.classes)
    return fit(model.to(device), splits, args.features, device, args.output, seed=seed)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
