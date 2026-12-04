"""Train the clinical graph with and without a reconstruction loss.

Both models use the clinical graph and the architecture from the graph
comparison. One predicts sepsis only. The other also reconstructs measured
values that were hidden from that hour's input. The observation mask stays
an input: a hidden measurement is marked unobserved, and the predicted value
is a training target, not a filled-in feature. Epoch and alarm threshold are
chosen on dev utility. Test is scored once.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from compare_graphs import CONFIG, clinical_edges
from dataset import N_PHYSIO, StayDataset, collate, load_label_sequences, prepare
from model import PhysioGAT
from search_gat import LengthBatchSampler, activation_module, predict_ordered
from train_cnn_baseline import operating_metrics, set_seed
from train_lstm import by_hospital, hospital_names, print_scores
from utility import choose_threshold

SEED = 230
EPOCHS = 10
PATIENCE = 3
HIDE_PROBABILITY = 0.3
RECON_WEIGHT = 1.0
RUN = Path(__file__).resolve().parent / "runs" / "gat_reconstruct"


def build(predict_values: bool) -> PhysioGAT:
    return PhysioGAT(
        hidden=CONFIG["hidden"],
        heads=CONFIG["heads"],
        dropout=CONFIG["dropout"],
        n_layers=CONFIG["n_layers"],
        activation=activation_module(CONFIG),
        negative_slope=CONFIG["negative_slope"],
        pool=CONFIG["pool"],
        predict_values=predict_values,
    )


def hide_observed(features: torch.Tensor, probability: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Replace a random share of real measurements with the training mean.

    The mask and the time-since channel both say the value was not measured.
    The returned target is the original standardized value.
    """
    values = features[:, :N_PHYSIO]
    observed = features[:, N_PHYSIO : 2 * N_PHYSIO]
    hide = (observed > 0.5) & (torch.rand_like(values) < probability)
    hidden = features.clone()
    hidden[:, :N_PHYSIO] = values.masked_fill(hide, 0.0)
    hidden[:, N_PHYSIO : 2 * N_PHYSIO] = observed.masked_fill(hide, 0.0)
    hidden[:, 2 * N_PHYSIO : 3 * N_PHYSIO] = features[:, 2 * N_PHYSIO : 3 * N_PHYSIO].masked_fill(hide, 1.0)
    return hidden, values.detach(), hide


def sepsis_logits(model, features, edge_index):
    output = model(features, edge_index)
    if isinstance(output, tuple):
        return output[0]
    return output


def train_epoch(model, loader, optimizer, pos_weight, edge_index, reconstruct: bool, device) -> dict:
    model.train()
    total = 0.0
    total_bce = 0.0
    total_mse = 0.0
    hours = 0
    hidden_count = 0
    for features, labels, mask in loader:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        if reconstruct:
            hidden, target, hide = hide_observed(features, HIDE_PROBABILITY)
            logits, predicted = model(hidden, edge_index)
            valid = hide & mask.unsqueeze(1)
            bce = F.binary_cross_entropy_with_logits(logits[mask], labels[mask], pos_weight=pos_weight)
            if int(valid.sum()) == 0:
                loss = bce
                mse_value = 0.0
            else:
                mse = F.mse_loss(predicted[valid], target[valid])
                mse_value = float(mse.detach().item())
                loss = bce + RECON_WEIGHT * mse
                hidden_count += int(valid.sum().item())
                total_mse += mse_value * int(valid.sum().item())
        else:
            logits = model(features, edge_index)
            bce = F.binary_cross_entropy_with_logits(logits[mask], labels[mask], pos_weight=pos_weight)
            loss = bce
            mse_value = 0.0
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        count = int(mask.sum().item())
        total += float(loss.detach().item()) * count
        total_bce += float(bce.detach().item()) * count
        hours += count
    return {
        "loss": total / max(hours, 1),
        "bce": total_bce / max(hours, 1),
        "mse": total_mse / max(hidden_count, 1),
    }


@torch.no_grad()
def reconstruction_mse(model, dataset, edge_index, device) -> float:
    """MSE of hidden measurements on dev, with the same hide rate as training."""
    model.eval()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(SEED)
    sampler = LengthBatchSampler(np.diff(dataset.offsets), CONFIG["batch_size"], generator)
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate, pin_memory=device.type == "cuda")
    total = 0.0
    count = 0
    for features, _labels, mask in loader:
        features = features.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        hidden, target, hide = hide_observed(features, HIDE_PROBABILITY)
        _logits, predicted = model(hidden, edge_index)
        valid = hide & mask.unsqueeze(1)
        if int(valid.sum()) == 0:
            continue
        mse = F.mse_loss(predicted[valid], target[valid], reduction="sum")
        total += float(mse.item())
        count += int(valid.sum().item())
    return total / max(count, 1)


def fit_one(name: str, reconstruct: bool, train_set, dev_set, dev_labels, edge_index, pos_weight, device) -> dict:
    set_seed(SEED)
    generator = torch.Generator()
    generator.manual_seed(SEED)
    sampler = LengthBatchSampler(np.diff(train_set.offsets), CONFIG["batch_size"], generator)
    loader = DataLoader(
        train_set,
        batch_sampler=sampler,
        collate_fn=collate,
        pin_memory=device.type == "cuda",
    )
    model = build(reconstruct).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    best_utility = -np.inf
    best_epoch = 0
    best_state = None
    best_dev = None
    stale = 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        losses = train_epoch(model, loader, optimizer, pos_weight, edge_index, reconstruct, device)
        if not np.isfinite(losses["loss"]):
            print(f"  {name} epoch {epoch:02d} non-finite loss", flush=True)
            break
        dev_probabilities = predict_ordered(model, dev_set, 128, edge_index, device)
        threshold, utility = choose_threshold(dev_labels, dev_probabilities)
        history.append(
            {
                "epoch": epoch,
                "train_loss": losses["loss"],
                "train_bce": losses["bce"],
                "train_mse": losses["mse"],
                "dev_utility": float(utility),
                "threshold": float(threshold),
            }
        )
        print(
            f"  {name} epoch {epoch:02d}  loss {losses['loss']:.4f}  bce {losses['bce']:.4f}  "
            f"mse {losses['mse']:.4f}  dev utility {utility:.4f}",
            flush=True,
        )
        if utility > best_utility:
            best_utility = float(utility)
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_dev = operating_metrics(dev_labels, dev_probabilities, threshold)
            best_dev["patients"] = len(dev_labels)
            stale = 0
        else:
            stale += 1
            if stale >= PATIENCE:
                print(f"  {name} stopping after epoch {epoch}; best dev utility was epoch {best_epoch}", flush=True)
                break
    return {
        "name": name,
        "reconstruct": reconstruct,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "best_epoch": best_epoch,
        "history": history,
        "state": best_state,
        "dev": best_dev,
    }


def score_model(state, reconstruct: bool, threshold: float, edge_index, device) -> dict:
    model = build(reconstruct).to(device)
    model.load_state_dict(state)
    model.eval()
    scored = {}
    hospitals = {}
    sets = {"train": StayDataset("train"), "dev": StayDataset("dev"), "test": StayDataset("test")}
    for split, dataset in sets.items():
        labels = load_label_sequences(split)
        probabilities = predict_ordered(model, dataset, 128, edge_index, device)
        overall = operating_metrics(labels, probabilities, threshold)
        overall["patients"] = len(labels)
        sites = by_hospital(labels, probabilities, hospital_names(split), threshold)
        scored[split] = overall
        hospitals[split] = sites
        print_scores(f"{'reconstruct' if reconstruct else 'sepsis-only'} {split}", overall, sites)
    mse = None
    if reconstruct:
        mse = reconstruction_mse(model, sets["dev"], edge_index, device)
        print(f"dev reconstruction mse {mse:.4f}", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"splits": scored, "hospitals": hospitals, "dev_reconstruction_mse": mse}


def main() -> None:
    torch.set_float32_matmul_precision("high")
    meta = prepare()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}", flush=True)
    features = torch.zeros(2, 109, 5)
    features[:, :N_PHYSIO] = torch.randn(2, N_PHYSIO, 5)
    features[:, N_PHYSIO : 2 * N_PHYSIO] = 1.0
    hidden, target, hide = hide_observed(features, 1.0)
    if hide.sum() != 2 * N_PHYSIO * 5 or hidden[:, N_PHYSIO : 2 * N_PHYSIO].abs().sum() != 0:
        raise RuntimeError("hiding a fully observed panel left a measurement visible")
    if not torch.equal(target, features[:, :N_PHYSIO]):
        raise RuntimeError("reconstruction target changed the original values")
    edge_index = clinical_edges().to(device)
    probe = build(True)
    logits, predicted = probe(features, edge_index.cpu())
    if logits.shape != (2, 5) or predicted.shape != (2, N_PHYSIO, 5):
        raise RuntimeError(f"unexpected shapes {tuple(logits.shape)} {tuple(predicted.shape)}")
    print(f"clinical undirected edges {int(edge_index.shape[1] // 2)}", flush=True)
    print("shape check passed", flush=True)

    train_set = StayDataset("train")
    dev_set = StayDataset("dev")
    dev_labels = load_label_sequences("dev")
    pos_weight = torch.tensor([float(meta["pos_weight"]) * CONFIG["pos_weight_scale"]], device=device)
    RUN.mkdir(parents=True, exist_ok=True)
    outcome = {
        "graph": "clinical, with self-loops",
        "config": CONFIG,
        "hide_probability": HIDE_PROBABILITY,
        "recon_weight": RECON_WEIGHT,
        "imputation_when_hidden": "training mean (z-score 0), mask 0, time-since 1",
        "selection": "highest dev utility, then that epoch's threshold",
        "models": {},
    }
    for name, reconstruct in (("sepsis_only", False), ("reconstruct", True)):
        checkpoint = RUN / f"{name}.pt"
        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            print(f"\nloaded {checkpoint.name}, dev utility {saved['dev']['utility']:.4f}", flush=True)
            state = saved["state_dict"]
            trained = {
                "name": name,
                "reconstruct": reconstruct,
                "parameters": int(sum(value.numel() for value in state.values())),
                "best_epoch": saved.get("best_epoch"),
                "history": saved.get("history", []),
                "dev": saved["dev"],
            }
        else:
            print(f"\ntraining {name}", flush=True)
            trained = fit_one(name, reconstruct, train_set, dev_set, dev_labels, edge_index, pos_weight, device)
            state = trained.pop("state")
            torch.save(
                {
                    "state_dict": state,
                    "config": CONFIG,
                    "reconstruct": reconstruct,
                    "dev": trained["dev"],
                    "best_epoch": trained["best_epoch"],
                    "history": trained["history"],
                },
                checkpoint,
            )
        scored = score_model(state, reconstruct, trained["dev"]["threshold"], edge_index, device)
        trained.update(scored)
        outcome["models"][name] = trained
        (RUN / "metrics.json").write_text(json.dumps(outcome, indent=2), encoding="utf-8")
        print(
            f"{name} dev {trained['splits']['dev']['utility']:.4f}  "
            f"test {trained['splits']['test']['utility']:.4f}",
            flush=True,
        )
    print(f"wrote {RUN / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
