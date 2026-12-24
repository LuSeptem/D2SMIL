"""Load slide features and partition assignments."""
import csv

import torch


def load_bag(path, device):
    x = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(x, dict):
        x = x.get("features")
    if not torch.is_tensor(x):
        raise TypeError(f"Expected a patch feature tensor in {path}")
    return x.to(device=device, dtype=torch.float32)


def read_splits(path, classes):
    splits = {"train": {}, "val": {}, "test": {}}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            key = row["slide_id"]
            if not key or "/" in key or "\\" in key or ":" in key or key in seen:
                raise ValueError(f"Invalid or duplicate slide ID {key}")
            seen.add(key)
            splits[row["split"]][key] = classes.index(row["label"])
    return splits
