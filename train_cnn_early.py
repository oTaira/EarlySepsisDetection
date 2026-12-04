"""Retrain the regularized CNN with extra loss on early positive hours.

The network, the noise, the learning rate, and the ten epochs match
runs/cnn_regularized. A positive hour with ICULOS <= 9 is multiplied by 3 or
by 5. Later hours and early negative hours keep weight 1, and pos_weight is
unchanged. Development utility picks the multiplier and the epoch. Test is
scored once.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import N_FEATURES, StayDataset, collate, load_label_sequences, prepare
from model import SWInSiLU, SimpleCausalCNN
from train_cnn_baseline import operating_metrics, predict, set_seed
from train_cnn_regularized import CONFIG, SEED, augment
from train_lstm import by_hospital, hospital_names, print_scores
from utility import choose_threshold

EPOCHS = 10
MULTIPLIERS = (3.0, 5.0)
EARLY_HOUR = 9.0
RUN = Path(__file__).resolve().parent / "runs" / "cnn_early"
REFERENCE = Path(__file__).resolve().parent / "runs" / "cnn_regularized" / "metrics.json"


def hour_weight(features: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor, multiplier: float) -> torch.Tensor:
    iculos = features[:, -1, :] * 24.0
    early_positive = mask & (labels > 0.5) & (iculos <= EARLY_HOUR + 1e-3)
    weight = torch.ones_like(labels)
    weight = torch.where(early_positive, weight * multiplier, weight)
    return weight


def train_epoch(model, loader, optimizer, pos_weight, multiplier, device) -> float:
    model.train()
    total = 0.0
    hours = 0
    for features, labels, mask in loader:
        features = augment(features.to(device))
        labels = labels.to(device)
        mask = mask.to(device)
        weights = hour_weight(features, labels, mask, multiplier)
        optimizer.zero_grad(set_to_none=True)
        logits = model(features)
        loss = F.binary_cross_entropy_with_logits(
            logits[mask], labels[mask], weight=weights[mask], pos_weight=pos_weight
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        n = int(mask.sum().item())
        total += float(loss.detach().item()) * n
        hours += n
    return total / hours


@torch.no_grad()
def split_loss(model, loader, pos_weight, multiplier, device) -> float:
    model.eval()
    total = 0.0
    hours = 0
    for features, labels, mask in loader:
        features = features.to(device)
        labels = labels.to(device)
        mask = mask.to(device)
        weights = hour_weight(features, labels, mask, multiplier)
        logits = model(features)
        loss = F.binary_cross_entropy_with_logits(
            logits[mask], labels[mask], weight=weights[mask], pos_weight=pos_weight
        )
        n = int(mask.sum().item())
        total += float(loss.item()) * n
        hours += n
    return total / hours


def count_early(loader) -> tuple[int, int]:
    early = 0
    positive = 0
    for features, labels, mask in loader:
        iculos = features[:, -1, :] * 24.0
        valid = mask & (labels > 0.5)
        early += int((valid & (iculos <= EARLY_HOUR + 1e-3)).sum().item())
        positive += int(valid.sum().item())
    return early, positive


def new_model(device):
    return SimpleCausalCNN(
        N_FEATURES,
        hidden=CONFIG["hidden"],
        kernel_size=CONFIG["kernel_size"],
        n_layers=CONFIG["n_layers"],
        dropout=CONFIG["dropout"],
        activation=SWInSiLU(CONFIG["swin_a"], CONFIG["swin_omega"]),
    ).to(device)


def train_one(multiplier, dev_loader, dev_labels, pos_weight, device) -> dict:
    set_seed(SEED)
    generator = torch.Generator()
    generator.manual_seed(SEED)
    train_loader = DataLoader(
        StayDataset("train"),
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        collate_fn=collate,
        generator=generator,
    )
    model = new_model(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    best_utility = float("-inf")
    best_epoch = 0
    best_state = None
    best_threshold = None
    history = []
    print(f"\nmultiplier {multiplier:g}", flush=True)
    for epoch in range(1, EPOCHS + 1):
        loss = train_epoch(model, train_loader, optimizer, pos_weight, multiplier, device)
        dev_loss = split_loss(model, dev_loader, pos_weight, multiplier, device)
        dev_probs = predict(model, dev_loader, device)
        threshold, utility = choose_threshold(dev_labels, dev_probs)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(loss),
                "dev_loss": float(dev_loss),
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
            best_threshold = float(threshold)
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "multiplier": multiplier,
        "best_epoch": best_epoch,
        "threshold": best_threshold,
        "dev_utility": best_utility,
        "state": best_state,
        "history": history,
    }


def score_split(model, split, threshold, device):
    loader = DataLoader(StayDataset(split), batch_size=CONFIG["batch_size"], shuffle=False, collate_fn=collate)
    labels = load_label_sequences(split)
    probs = predict(model, loader, device)
    overall = operating_metrics(labels, probs, threshold)
    overall["patients"] = len(labels)
    hospitals = by_hospital(labels, probs, hospital_names(split), threshold)
    return overall, hospitals


def main() -> None:
    meta = prepare()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}", flush=True)
    batch = CONFIG["batch_size"]
    ordered = DataLoader(StayDataset("train"), batch_size=batch, shuffle=False, collate_fn=collate)
    dev_loader = DataLoader(StayDataset("dev"), batch_size=batch, shuffle=False, collate_fn=collate)
    early, positive = count_early(ordered)
    print(f"train positive hours {positive}, early {early} ({early / positive:.3f})", flush=True)
    pos_weight = torch.tensor([meta["pos_weight"]], device=device)
    dev_labels = load_label_sequences("dev")
    candidates = [
        train_one(multiplier, dev_loader, dev_labels, pos_weight, device) for multiplier in MULTIPLIERS
    ]
    winner = max(candidates, key=lambda row: (row["dev_utility"], -row["multiplier"]))
    print(
        f"\nselected multiplier {winner['multiplier']:g}  epoch {winner['best_epoch']}  "
        f"dev utility {winner['dev_utility']:.4f}",
        flush=True,
    )
    model = new_model(device)
    model.load_state_dict(winner["state"])
    scored = {}
    hospitals = {}
    for split in ("dev", "test", "train"):
        overall, sites = score_split(model, split, winner["threshold"], device)
        scored[split] = overall
        hospitals[split] = sites
        print_scores(f"early x{winner['multiplier']:g} {split}", overall, sites)
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    payload = {
        "model": "regularized causal CNN, extra loss weight on positive hours with ICULOS <= 9",
        "config": CONFIG,
        "seed": SEED,
        "epochs": EPOCHS,
        "early_hour": EARLY_HOUR,
        "train_positive_hours": positive,
        "train_early_positive_hours": early,
        "candidates": [
            {
                "multiplier": row["multiplier"],
                "best_epoch": row["best_epoch"],
                "threshold": row["threshold"],
                "dev_utility": row["dev_utility"],
                "history": row["history"],
            }
            for row in candidates
        ],
        "selected_multiplier": winner["multiplier"],
        "best_epoch": winner["best_epoch"],
        "threshold": winner["threshold"],
        "train": scored["train"],
        "dev": scored["dev"],
        "test": scored["test"],
        "hospitals": hospitals,
        "regularized_cnn_dev_utility": reference["dev"]["utility"],
        "regularized_cnn_test_utility": reference["test"]["utility"],
    }
    RUN.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": winner["state"],
            "config": CONFIG,
            "threshold": winner["threshold"],
            "multiplier": winner["multiplier"],
            "epoch": winner["best_epoch"],
        },
        RUN / "model.pt",
    )
    (RUN / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"test {scored['test']['utility']:.4f}", flush=True)
    print(f"wrote {RUN / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
