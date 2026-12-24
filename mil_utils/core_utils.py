"""Training loop, learning rate schedule and slide order."""
import json
import math

import torch

from dataset_modules.dataset_generic import load_bag
from .eval_utils import evaluate


def lr_at(step, steps_per_epoch):
    warmup = 5 * steps_per_epoch
    if step < warmup:
        return 1e-5 + (2e-4 - 1e-5) * (step / warmup)
    progress = min(1.0, (step - warmup) / (45 * steps_per_epoch))
    return 5e-6 + (2e-4 - 5e-6) * (0.5 * (1 + math.cos(math.pi * progress)))


def epoch_orders(train, order, seed):
    """Reject incomplete or altered replay orders before the first update."""
    if order is None:
        generator = torch.Generator().manual_seed(seed)
        slides = list(train)
        return [[slides[i] for i in torch.randperm(len(slides), generator=generator)] for _ in range(50)]
    records = [json.loads(line) for line in order.read_text(encoding="utf-8").splitlines()]
    if len(records) != 50:
        raise ValueError("Replay needs all 50 epochs")
    for epoch, record in enumerate(records):
        if record["epoch"] != epoch or sorted(record["slide_ids"]) != sorted(train):
            raise ValueError(f"Invalid training order at epoch {epoch}")
    return [r["slide_ids"] for r in records]


def fit(model, splits, features, device, output, *, order=None, seed=1000):
    """Train once and choose the lowest hard validation CE starting at epoch 5."""
    train = splits["train"]
    if not train or not splits["val"]:
        raise ValueError("Training requires nonempty train and val splits")
    orders = epoch_orders(train, order, seed)
    output.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4, weight_decay=1e-5)
    best = math.inf
    for epoch, slides in enumerate(orders):
        model.train()
        train_loss = 0.0
        for j, slide in enumerate(slides):
            optimizer.param_groups[0]["lr"] = lr_at(epoch * len(train) + j, len(train))
            optimizer.zero_grad(set_to_none=True)
            x = load_bag(features / (slide + ".pt"), device)
            loss = model(x, label=train[slide], smoothing=0.08)["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, step {j}")
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        val = evaluate(model, splits["val"], features, device)
        if not math.isfinite(val["loss_main"]):
            raise FloatingPointError("Non-finite validation loss")
        record = dict(epoch=epoch, train_loss=train_loss / len(train), validation=val)
        print(json.dumps(record), flush=True)
        with (output / "history.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")
        if epoch >= 5 and val["loss_main"] < best:
            best, selected = val["loss_main"], epoch
            torch.save(model.state_dict(), output / "best.pt")
    model.load_state_dict(torch.load(output / "best.pt", map_location="cpu", weights_only=True))
    report = dict(selected_epoch=selected, val_loss_main=best)
    if splits["test"]:
        report["test"] = evaluate(model, splits["test"], features, device)
    (output / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
