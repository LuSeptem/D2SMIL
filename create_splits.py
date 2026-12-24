"""Generate fresh stratified patient splits for a single cohort."""
import argparse
import re
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_cohort(path, classes):
    labels, seen = {}, set()
    patients = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = ("patient_id", "slide_id", "label")
        if not set(fields).issubset(reader.fieldnames or []):
            raise ValueError(f"Expected columns {fields}")
        for row in reader:
            patient, slide, label = ((row[k] or "").strip() for k in fields)
            if not patient or label not in classes or labels.setdefault(patient, label) != label:
                raise ValueError(f"Missing patient or inconsistent label on line {reader.line_num}")
            if not slide or any(c in slide for c in "/\\:") or slide.casefold() in seen:
                raise ValueError(f"Invalid or duplicate slide on line {reader.line_num}")
            seen.add(slide.casefold())
            patients[patient].append(slide)
    return {c: {p: sorted(patients[p]) for p in sorted(patients) if labels[p] == c}
            for c in classes}


def generate(cohort, output, shots=(8, 4, 2), seed=1):
    """One permutation per class and split. Holdouts stay fixed at every shot count."""
    if not shots or min(shots) < 1 or len(set(shots)) != len(shots) or seed < 0:
        raise ValueError("Use distinct positive shot counts and a nonnegative seed")
    sizes = {}
    for label, patients in cohort.items():
        n = len(patients)
        val, test = max(1, round(n * 0.1)), max(1, round(n * 0.2))
        if n - val - test < max(shots):
            raise ValueError(f"Too few {label} patients for {max(shots)} shots after holdout")
        sizes[label] = val, test
    output.mkdir(parents=True, exist_ok=False)
    for fold in range(5):
        rng = np.random.default_rng([seed, fold])
        rows = {"train": [], "val": [], "test": []}
        for label, patients in cohort.items():
            v, t = sizes[label]
            ids = rng.permutation(sorted(patients))
            for split, group in (("val", ids[:v]), ("test", ids[v:v+t]),
                                 ("train", ids[v+t:v+t+max(shots)])):
                for rank, patient in enumerate(group):
                    rows[split].extend((s, label, split, rank) for s in patients[patient])
        for k in shots:
            folder = output / f"{k}shots" / f"fold_{fold}"
            folder.mkdir(parents=True)
            with (folder / "slides.csv").open("x", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["slide_id", "label", "split"])
                for split, group in rows.items():
                    writer.writerows(row[:3] for row in group if split != "train" or row[3] < k)
    settings = dict(seed=seed, shots=list(shots), splits=5, patients={k: len(v) for k, v in cohort.items()})
    (output / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Cohort name for split and output paths")
    parser.add_argument("--bank", type=Path, help="Prompt JSON (default: text/<dataset>.json)")
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/splits"))
    parser.add_argument("--shots", type=int, nargs="+", default=[8, 4, 2])
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if not re.fullmatch(r"[\w-][\w.-]*", args.dataset) or args.dataset.endswith("."):
        parser.error("Use a cohort name without directory components")
    bank = args.bank or Path(__file__).resolve().parent / "text" / f"{args.dataset}.json"
    if not bank.is_file():
        parser.error(f"Missing prompt JSON {bank}. Use --bank to specify its path")
    classes = json.loads(bank.read_text(encoding="utf-8"))["class_names"]
    if len(classes) < 2 or len(set(classes)) != len(classes):
        parser.error("Provide at least two distinct class names")
    destination = args.output / args.dataset
    generate(read_cohort(args.cohort, classes), destination, args.shots, args.seed)
    print(f"Wrote {5 * len(args.shots)} splits under {destination}")
