"""Train a causal transformer that looks back 12 hours, not the whole stay.

The earlier attention model could attend to every past hour and missed almost
all septic hours in the first nine. This window matches the tree features.
The best epoch is chosen on dev utility. Test is scored once.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import N_FEATURES, N_PHYSIO, StayDataset, collate, load_label_sequences, prepare
from model import LocalCausalTransformer
from search_gat import LengthBatchSampler
from train_cnn_baseline import operating_metrics, set_seed
from train_lstm import by_hospital, hospital_names, print_scores
from utility import choose_threshold

SEED = 230
EPOCHS = 10
PATIENCE = 3
WINDOW = 12
CONFIG = {
    "hidden": 64,
    "heads": 4,
    "n_layers": 2,
    "dropout": 0.4,
    "lr": 3e-4,
    "weight_decay": 1e-3,
    "batch_size": 64,
    "noise_std": 0.1,
    "window": WINDOW,
}
RUN = Path(__file__).resolve().parent / "runs" / "transformer"


def augment(features: torch.Tensor) -> torch.Tensor:
    observed = features[:, N_PHYSIO : 2 * N_PHYSIO]
    noise = torch.randn_like(features[:, :N_PHYSIO]) * CONFIG["noise_std"]
    out = features.clone()
    out[:, :N_PHYSIO] = features[:, :N_PHYSIO] + noise * observed
    return out


def train_epoch(model, loader, optimizer, pos_weight, device) -> float:
    model.train()
    total = 0.0
    hours = 0
    for features, labels, mask in loader:
        features = augment(features.to(device, non_blocking=True))
        labels = labels.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(features, mask)
        loss = F.binary_cross_entropy_with_logits(logits[mask], labels[mask], pos_weight=pos_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        count = int(mask.sum().item())
        total += float(loss.detach().item()) * count
        hours += count
    return total / max(hours, 1)


@torch.no_grad()
def split_loss(model, loader, pos_weight, device) -> float:
    model.eval()
    total = 0.0
    hours = 0
    for features, labels, mask in loader:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        logits = model(features, mask)
        loss = F.binary_cross_entropy_with_logits(logits[mask], labels[mask], pos_weight=pos_weight)
        count = int(mask.sum().item())
        total += float(loss.item()) * count
        hours += count
    return total / max(hours, 1)


@torch.no_grad()
def predict_masked(model, dataset, batch_size: int, device) -> list[np.ndarray]:
    model.eval()
    lengths = np.diff(dataset.offsets)
    order = np.argsort(lengths, kind="mergesort")
    sequences: list[np.ndarray | None] = [None] * len(dataset)
    for start in range(0, len(order), batch_size):
        chosen = order[start : start + batch_size]
        features, _labels, mask = collate([dataset[int(index)] for index in chosen])
        features = features.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        probabilities = torch.sigmoid(model(features, mask)).cpu().numpy()
        valid = mask.cpu().numpy()
        for row, index in enumerate(chosen):
            length = int(valid[row].sum())
            sequences[int(index)] = probabilities[row, :length].astype(np.float64)
    if any(sequence is None for sequence in sequences):
        raise RuntimeError("a stay was not scored")
    return sequences


def check_window() -> None:
    torch.manual_seed(0)
    model = LocalCausalTransformer(N_FEATURES, window=WINDOW)
    model.eval()
    length = model.receptive_field + 8
    base = torch.randn(1, N_FEATURES, length)
    original = model(base)
    changed = base.clone()
    changed[:, :, 10:] += 3
    if not torch.allclose(original[:, :10], model(changed)[:, :10], atol=1e-5):
        raise RuntimeError("a future hour changed an earlier logit")
    distant = base.clone()
    distant[:, :, 0] += 3
    reached = model.receptive_field
    if not torch.allclose(original[:, reached:], model(distant)[:, reached:], atol=1e-5):
        raise RuntimeError("an hour outside the receptive field changed a logit")
    print(f"window check passed, receptive field {model.receptive_field}h", flush=True)


def score_split(model, split: str, threshold: float, device) -> tuple[dict, dict]:
    dataset = StayDataset(split)
    labels = load_label_sequences(split)
    probabilities = predict_masked(model, dataset, CONFIG["batch_size"], device)
    overall = operating_metrics(labels, probabilities, threshold)
    overall["patients"] = len(labels)
    hospitals = by_hospital(labels, probabilities, hospital_names(split), threshold)
    return overall, hospitals


def main() -> None:
    check_window()
    torch.set_float32_matmul_precision("high")
    meta = prepare()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}", flush=True)
    train_set = StayDataset("train")
    dev_set = StayDataset("dev")
    dev_labels = load_label_sequences("dev")
    generator = torch.Generator()
    generator.manual_seed(SEED)
    sampler = LengthBatchSampler(np.diff(train_set.offsets), CONFIG["batch_size"], generator)
    train_loader = DataLoader(
        train_set, batch_sampler=sampler, collate_fn=collate, pin_memory=device.type == "cuda"
    )
    dev_loader = DataLoader(
        dev_set, batch_size=CONFIG["batch_size"], shuffle=False, collate_fn=collate, pin_memory=device.type == "cuda"
    )
    model = LocalCausalTransformer(
        N_FEATURES,
        hidden=CONFIG["hidden"],
        heads=CONFIG["heads"],
        n_layers=CONFIG["n_layers"],
        dropout=CONFIG["dropout"],
        window=WINDOW,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    pos_weight = torch.tensor([meta["pos_weight"]], device=device)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f"parameters {parameters}, window {WINDOW}h, receptive field {model.receptive_field}h", flush=True)
    best_utility = -np.inf
    best_epoch = 0
    best_state = None
    stale = 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        loss = train_epoch(model, train_loader, optimizer, pos_weight, device)
        dev_loss = split_loss(model, dev_loader, pos_weight, device)
        dev_probabilities = predict_masked(model, dev_set, CONFIG["batch_size"], device)
        threshold, utility = choose_threshold(dev_labels, dev_probabilities)
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss,
                "dev_loss": dev_loss,
                "dev_utility": float(utility),
                "threshold": float(threshold),
            }
        )
        print(
            f"epoch {epoch:02d}  train loss {loss:.4f}  dev loss {dev_loss:.4f}  dev utility {utility:.4f}",
            flush=True,
        )
        if utility > best_utility:
            best_utility = float(utility)
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= PATIENCE:
                print(f"stopping after epoch {epoch}; best dev utility was epoch {best_epoch}", flush=True)
                break
    model.load_state_dict(best_state)
    dev_probabilities = predict_masked(model, dev_set, CONFIG["batch_size"], device)
    threshold, _utility = choose_threshold(dev_labels, dev_probabilities)
    scored = {}
    hospitals = {}
    for split in ("train", "dev", "test"):
        overall, sites = score_split(model, split, threshold, device)
        scored[split] = overall
        hospitals[split] = sites
        print_scores(f"transformer {split}", overall, sites)
    payload = {
        "model": "2-layer causal transformer, 12-hour attention window",
        "config": CONFIG,
        "seed": SEED,
        "parameters": parameters,
        "best_epoch": best_epoch,
        "history": history,
        "train": scored["train"],
        "dev": scored["dev"],
        "test": scored["test"],
        "hospitals": hospitals,
        "full_history_attention_test_utility": 0.371,
    }
    RUN.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "config": CONFIG, "threshold": threshold}, RUN / "model.pt")
    (RUN / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"best epoch {best_epoch}  dev {scored['dev']['utility']:.4f}  test {scored['test']['utility']:.4f}", flush=True)
    print(f"wrote {RUN / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
