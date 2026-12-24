"""Compute five-split means and sample SDs from a grid directory or folds.csv."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

KEY = ("dataset", "shots")
METRICS = ("auc", "acc", "macro_f1")


def records(source):
    if source.is_file():
        with source.open(encoding="utf-8-sig", newline="") as f:
            yield from csv.DictReader(f)
        return
    for folder in sorted(source.glob("*/*shots/fold_*")):
        dataset, shots, fold = folder.relative_to(source).parts
        report = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        if "test" not in report:
            raise ValueError(f"Missing test split in {folder}")
        yield dict(dataset=dataset, shots=shots.removesuffix("shots"), fold=fold.removeprefix("fold_"),
                   selected_epoch=report["selected_epoch"],
                   **{m: report["test"][m] for m in METRICS})


def aggregate(rows):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in KEY)
        group = groups.setdefault(key, {})
        fold = int(row["fold"])
        if fold in group:
            raise ValueError(f"Duplicate fold {fold} in {key}")
        if any(row[m] in (None, "") or not 0 <= float(row[m]) <= 1 for m in METRICS):
            raise ValueError(f"Missing or invalid test metrics in {key}, fold {fold}")
        group[fold] = row
    if not groups:
        raise ValueError("No results found")
    for key, group in groups.items():
        if set(group) != set(range(5)):
            raise ValueError(f"Expected folds 0 through 4 in {key}, found {sorted(group)}")
        summary = dict(zip(KEY, key))
        for metric in METRICS:
            values = [float(r[metric]) for r in group.values()]
            summary[metric + "_mean"] = mean(values)
            summary[metric + "_std"] = stdev(values)
        yield summary


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--output", type=Path, required=True, help="New output directory")
    args = p.parse_args()
    rows = list(records(args.source))
    summaries = list(aggregate(rows))
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "folds.csv", rows)
    write_csv(args.output / "summary.csv", summaries)
    print(f"Summarized {len(rows)} folds in {args.output}")


if __name__ == "__main__":
    main()
