"""Run a grid sequentially through the same CLI as a single training run."""
import argparse
import re
from itertools import product
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, help="Cohort name for split and output paths")
    p.add_argument("--bank", type=Path, help="Prompt JSON (default: text/<dataset>.json)")
    p.add_argument("--features", required=True, type=Path)
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    p.add_argument("--output", type=Path, default=Path("outputs/grid"))
    p.add_argument("--shots", type=int, nargs="+", default=[8, 4, 2])
    p.add_argument("--folds", type=int, nargs="+", choices=range(5), default=list(range(5)))
    p.add_argument("--device", default="cpu")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not re.fullmatch(r"[\w-][\w.-]*", args.dataset) or args.dataset.endswith("."):
        p.error("Use a cohort name without directory components")
    if min(args.shots) < 1 or any(len(set(x)) != len(x) for x in
                                 (args.shots, args.folds)):
        p.error("Use positive shot counts and distinct grid values")
    if not args.dry_run and not args.features.is_dir():
        p.error(f"Missing features directory {args.features}")
    bank = args.bank or ROOT / "text" / f"{args.dataset}.json"
    if not args.dry_run and not bank.is_file():
        p.error(f"Missing prompt JSON {bank}. Use --bank to specify its path")
    commands = []
    for k, fold in product(args.shots, args.folds):
        base = Path(args.dataset) / f"{k}shots"
        slides = args.splits / base / f"fold_{fold}" / "slides.csv"
        out = args.output / base / f"fold_{fold}"
        if not args.dry_run and (not slides.is_file() or out.exists()):
            p.error(f"Expected existing {slides} and new {out}")
        commands.append([sys.executable, str(ROOT / "main.py"), "--device", args.device,
                         "train", "--bank", str(bank),
                         "--slides", str(slides), "--features", str(args.features),
                         "--fold", str(fold), "--output", str(out)])
    for command in commands:
        print(subprocess.list2cmdline(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
