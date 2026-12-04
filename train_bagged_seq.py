"""5-fold patient-CV bagged CNN, bagged LSTM, and multi-task BCE+hazard CNN.

Uses the exact same 5-fold patient stratification as train_bagged_utility.py so
out-of-fold predictions on all 28,235 training stays align 1-to-1 across tree
and neural families.

Steps (resumable, cached under runs/bagged_seq/):
  1. bagged_cnn:     5-fold patient-CV SWIn-SiLU causal CNN (109 raw channels)
  2. bagged_lstm:    5-fold patient-CV causal LSTM (109 raw channels)
  3. multitask_cnn:  shared SWIn-SiLU backbone with weighted-BCE + 18-state
                     calibrated ordinal survival head
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold

from blend_signature import best_cutoff, standardize
from dataset import N_FEATURES, StayDataset, collate, load_label_sequences, prepare
from ensemble_causal import utility_tables
from improve import rows_from_flat, score_rows
from model import CausalConv1d, CausalLSTM, SWInSiLU, SimpleCausalCNN
from train_bagged_utility import N_FOLDS, patient_strata
from train_cnn_baseline import operating_metrics, predict, set_seed
from train_cnn_hazard import HazardStayDataset, N_STATES, collate_states, gain_table, survival_loss
from train_cnn_regularized import CONFIG as CNN_CONFIG
from train_cnn_regularized import SEED as CNN_SEED
from train_cnn_regularized import augment
from train_lstm import CONFIG as LSTM_CONFIG
from train_lstm import SEED as LSTM_SEED
from train_lstm import by_hospital, hospital_names, print_scores
from train_winners import SEED
from utility import choose_threshold, normalized_utility

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "bagged_seq"
EPOCHS = 10
MULTITASK_EPOCHS = 12
HAZARD_WEIGHT = 2.0


def load_metrics() -> dict:
    path = RUN / "metrics.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"folds": N_FOLDS, "models": {}}


def save_metrics(payload: dict) -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_flat(path: Path, scores: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: v.astype(np.float32) for k, v in scores.items()})


def build_seq_model(kind: str, device):
    if kind == "bagged_cnn":
        return SimpleCausalCNN(
            N_FEATURES,
            hidden=CNN_CONFIG["hidden"],
            kernel_size=CNN_CONFIG["kernel_size"],
            n_layers=CNN_CONFIG["n_layers"],
            dropout=CNN_CONFIG["dropout"],
            activation=SWInSiLU(CNN_CONFIG["swin_a"], CNN_CONFIG["swin_omega"]),
        ).to(device)
    return CausalLSTM(
        N_FEATURES,
        hidden=LSTM_CONFIG["hidden"],
        n_layers=LSTM_CONFIG["n_layers"],
        dropout=LSTM_CONFIG["dropout"],
    ).to(device)


def train_bce_epoch(model, loader, optimizer, pos_weight, device) -> float:
    model.train()
    total = 0.0
    hours = 0
    for features, labels, mask in loader:
        features = augment(features.to(device))
        labels = labels.to(device)
        mask = mask.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(features)
        loss = F.binary_cross_entropy_with_logits(logits[mask], labels[mask], pos_weight=pos_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        n = int(mask.sum().item())
        total += float(loss.detach().item()) * n
        hours += n
    return total / hours


def run_bagged_seq(
    name: str,
    config: dict,
    base_seed: int,
    train_set: StayDataset,
    dev_loader: DataLoader,
    test_loader: DataLoader,
    labels: dict,
    offsets: np.ndarray,
    strata: np.ndarray,
    pos_weight: torch.Tensor,
    device,
) -> dict:
    print(f"\n=== {name} ({N_FOLDS}-fold patient CV) ===", flush=True)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    patients = np.arange(strata.size)
    oof_seqs = [None] * strata.size
    dev_sum = None
    test_sum = None
    fold_records = []

    for fold, (tr_p, va_p) in enumerate(skf.split(patients, strata)):
        seed = base_seed + fold
        set_seed(seed)
        gen = torch.Generator()
        gen.manual_seed(seed)
        tr_loader = DataLoader(
            Subset(train_set, tr_p.tolist()),
            batch_size=config["batch_size"],
            shuffle=True,
            collate_fn=collate,
            generator=gen,
        )
        va_loader = DataLoader(
            Subset(train_set, va_p.tolist()),
            batch_size=config["batch_size"],
            shuffle=False,
            collate_fn=collate,
        )
        va_labels = [labels["train"][int(i)] for i in va_p]
        model = build_seq_model(name, device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
        best_util = float("-inf")
        best_epoch = 0
        best_state = None
        best_va_probs = None

        for epoch in range(1, EPOCHS + 1):
            loss = train_bce_epoch(model, tr_loader, optimizer, pos_weight, device)
            va_probs = predict(model, va_loader, device)
            _thr, va_util = choose_threshold(va_labels, va_probs)
            if va_util > best_util:
                best_util = float(va_util)
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_va_probs = va_probs

        model.load_state_dict(best_state)
        for idx, seq in zip(va_p, best_va_probs):
            oof_seqs[int(idx)] = seq
        dev_probs = np.concatenate(predict(model, dev_loader, device))
        test_probs = np.concatenate(predict(model, test_loader, device))
        dev_sum = dev_probs if dev_sum is None else dev_sum + dev_probs
        test_sum = test_probs if test_sum is None else test_sum + test_probs

        fold_dir = RUN / name
        fold_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": best_state, "config": config, "epoch": best_epoch, "fold": fold}, fold_dir / f"fold_{fold}.pt")
        fold_records.append({"fold": fold, "best_epoch": best_epoch, "val_utility": best_util})
        print(f"  fold {fold + 1}/{N_FOLDS}  best_epoch {best_epoch:02d}  val_utility {best_util:.4f}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    oof_flat = np.concatenate(oof_seqs).astype(np.float64)
    dev_flat = (dev_sum / N_FOLDS).astype(np.float64)
    test_flat = (test_sum / N_FOLDS).astype(np.float64)
    save_flat(RUN / f"{name}.npz", {"oof": oof_flat, "dev": dev_flat, "test": test_flat})

    positive, negative, inaction, denom = utility_tables(labels["dev"])
    cutoff, _ = best_cutoff(dev_flat, positive, negative, inaction, denom)
    oof_m, oof_s = score_rows(labels["train"], rows_from_flat(oof_flat, labels["train"]), hospital_names("train"), cutoff)
    dev_m, dev_s = score_rows(labels["dev"], rows_from_flat(dev_flat, labels["dev"]), hospital_names("dev"), cutoff)
    test_m, test_s = score_rows(labels["test"], rows_from_flat(test_flat, labels["test"]), hospital_names("test"), cutoff)
    print_scores(f"{name} oof-train", oof_m, oof_s)
    print_scores(f"{name} dev", dev_m, dev_s)
    print_scores(f"{name} test", test_m, test_s)
    return {
        "config": config,
        "folds": fold_records,
        "threshold": float(cutoff),
        "oof_train": oof_m,
        "dev": dev_m,
        "test": test_m,
        "hospitals": {"oof_train": oof_s, "dev": dev_s, "test": test_s},
    }


class MultiTaskHazardCNN(nn.Module):
    def __init__(self, in_channels: int, hidden: int, kernel_size: int, n_layers: int, dropout: float, activation):
        super().__init__()
        layers = []
        channels = in_channels
        for _ in range(n_layers):
            layers.append(CausalConv1d(channels, hidden, kernel_size))
            layers.append(activation)
            layers.append(nn.Dropout(dropout))
            channels = hidden
        self.stack = nn.Sequential(*layers)
        self.bce_head = nn.Conv1d(hidden, 1, kernel_size=1)
        self.hazard_head = nn.Conv1d(hidden, N_STATES, kernel_size=1)
        self.receptive_field = 1 + n_layers * (kernel_size - 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.stack(x)
        bce_logits = self.bce_head(h).squeeze(1)
        hazard_logits = self.hazard_head(h).transpose(1, 2)
        return bce_logits, hazard_logits


@torch.no_grad()
def predict_multitask(model, loader, gain_tensor: torch.Tensor, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    bce_parts = []
    haz_parts = []
    for features, _states, mask in loader:
        features = features.to(device)
        bce_logits, hazard_logits = model(features)
        bce_probs = torch.sigmoid(bce_logits).cpu().numpy()
        haz_probs = F.softmax(hazard_logits, dim=-1)
        exp_gain = (haz_probs * gain_tensor[None, None, :]).sum(dim=-1).cpu().numpy()
        valid = mask.numpy()
        for i in range(bce_probs.shape[0]):
            n = int(valid[i].sum())
            bce_parts.append(bce_probs[i, :n].astype(np.float64))
            haz_parts.append(exp_gain[i, :n].astype(np.float64))
    return np.concatenate(bce_parts), np.concatenate(haz_parts)


def run_multitask_cnn(labels: dict, pos_weight: torch.Tensor, device) -> dict:
    print(f"\n=== multitask_cnn (weighted BCE + {HAZARD_WEIGHT}x calibrated 18-state survival) ===", flush=True)
    set_seed(CNN_SEED)
    table = gain_table()
    gain_tensor = torch.tensor(table, dtype=torch.float32, device=device)

    train_set = HazardStayDataset("train")
    dev_set = HazardStayDataset("dev")
    test_set = HazardStayDataset("test")
    gen = torch.Generator()
    gen.manual_seed(CNN_SEED)
    batch = CNN_CONFIG["batch_size"]
    train_loader = DataLoader(train_set, batch_size=batch, shuffle=True, collate_fn=collate_states, generator=gen)
    ordered_train = DataLoader(train_set, batch_size=batch, shuffle=False, collate_fn=collate_states)
    dev_loader = DataLoader(dev_set, batch_size=batch, shuffle=False, collate_fn=collate_states)
    test_loader = DataLoader(test_set, batch_size=batch, shuffle=False, collate_fn=collate_states)

    model = MultiTaskHazardCNN(
        N_FEATURES,
        hidden=CNN_CONFIG["hidden"],
        kernel_size=CNN_CONFIG["kernel_size"],
        n_layers=CNN_CONFIG["n_layers"],
        dropout=CNN_CONFIG["dropout"],
        activation=SWInSiLU(CNN_CONFIG["swin_a"], CNN_CONFIG["swin_omega"]),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=CNN_CONFIG["lr"], weight_decay=CNN_CONFIG["weight_decay"])
    parameters = sum(p.numel() for p in model.parameters())
    print(f"parameters {parameters}, receptive field {model.receptive_field}h", flush=True)

    positive, negative, inaction, denom = utility_tables(labels["dev"])
    best_util = float("-inf")
    best_epoch = 0
    best_head = "bce"
    best_cutoff_val = 0.5
    best_state = None
    history = []

    for epoch in range(1, MULTITASK_EPOCHS + 1):
        model.train()
        total_bce = 0.0
        total_haz = 0.0
        hours = 0
        for features, states, mask in train_loader:
            features = augment(features.to(device))
            states = states.to(device)
            mask = mask.to(device)
            # SepsisLabel == 1 iff state >= 7 (Delta >= -6)
            binary = (states >= 7).float()
            optimizer.zero_grad(set_to_none=True)
            bce_logits, hazard_logits = model(features)
            loss_bce = F.binary_cross_entropy_with_logits(bce_logits[mask], binary[mask], pos_weight=pos_weight)
            loss_haz = survival_loss(hazard_logits, states, mask)
            loss = loss_bce + HAZARD_WEIGHT * loss_haz
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            n = int(mask.sum().item())
            total_bce += float(loss_bce.detach().item()) * n
            total_haz += float(loss_haz.detach().item()) * n
            hours += n

        dev_bce, dev_haz = predict_multitask(model, dev_loader, gain_tensor, device)
        bce_cut, bce_u = best_cutoff(dev_bce, positive, negative, inaction, denom)
        haz_cut, haz_u = best_cutoff(dev_haz, positive, negative, inaction, denom)
        z_bce, _, _ = standardize(dev_bce, dev_bce)
        z_haz, _, _ = standardize(dev_haz, dev_haz)
        combo = 0.5 * z_bce + 0.5 * z_haz
        combo_cut, combo_u = best_cutoff(combo, positive, negative, inaction, denom)
        zero_u = float(normalized_utility(labels["dev"], rows_from_flat(dev_haz >= 0.0, labels["dev"])))

        epoch_choices = [("bce", bce_u, bce_cut), ("hazard", haz_u, haz_cut), ("combo", combo_u, combo_cut)]
        top_head, top_u, top_cut = max(epoch_choices, key=lambda x: x[1])
        history.append(
            {
                "epoch": epoch,
                "train_bce": total_bce / hours,
                "train_hazard": total_haz / hours,
                "dev_bce_utility": float(bce_u),
                "dev_hazard_utility": float(haz_u),
                "dev_hazard_at_zero": zero_u,
                "dev_combo_utility": float(combo_u),
            }
        )
        print(
            f"  epoch {epoch:02d}  bce_loss {total_bce/hours:.4f}  haz_loss {total_haz/hours:.4f}  "
            f"dev bce {bce_u:.4f}  haz {haz_u:.4f} (0.0: {zero_u:.4f})  combo {combo_u:.4f}",
            flush=True,
        )
        if top_u > best_util:
            best_util = float(top_u)
            best_epoch = epoch
            best_head = top_head
            best_cutoff_val = float(top_cut)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    print(f"selected epoch {best_epoch}  head {best_head}  dev {best_util:.4f}  cutoff {best_cutoff_val:.4f}", flush=True)

    raw_preds = {}
    for split, loader in (("dev", dev_loader), ("test", test_loader), ("train", ordered_train)):
        raw_preds[split] = predict_multitask(model, loader, gain_tensor, device)

    dev_bce_ref, dev_haz_ref = raw_preds["dev"]
    chosen_scores = {}
    for split, (bce_s, haz_s) in raw_preds.items():
        if best_head == "bce":
            chosen_scores[split] = bce_s
        elif best_head == "hazard":
            chosen_scores[split] = haz_s
        else:
            zb, _, _ = standardize(dev_bce_ref, bce_s)
            zh, _, _ = standardize(dev_haz_ref, haz_s)
            chosen_scores[split] = 0.5 * zb + 0.5 * zh

    save_flat(
        RUN / "multitask_cnn.npz",
        {
            "dev": chosen_scores["dev"],
            "test": chosen_scores["test"],
            "dev_bce": raw_preds["dev"][0],
            "test_bce": raw_preds["test"][0],
            "dev_haz": raw_preds["dev"][1],
            "test_haz": raw_preds["test"][1],
        },
    )
    torch.save(
        {
            "state_dict": best_state,
            "config": CNN_CONFIG,
            "epoch": best_epoch,
            "head": best_head,
            "threshold": best_cutoff_val,
            "gain_table": table,
        },
        RUN / "multitask_cnn.pt",
    )

    scored = {}
    hospitals = {}
    for split in ("dev", "test", "train"):
        m, s = score_rows(labels[split], rows_from_flat(chosen_scores[split], labels[split]), hospital_names(split), best_cutoff_val)
        scored[split] = m
        hospitals[split] = s
        print_scores(f"multitask_cnn({best_head}) {split}", m, s)

    return {
        "parameters": parameters,
        "hazard_weight": HAZARD_WEIGHT,
        "best_epoch": best_epoch,
        "selected_head": best_head,
        "threshold": best_cutoff_val,
        "history": history,
        "train": scored["train"],
        "dev": scored["dev"],
        "test": scored["test"],
        "hospitals": hospitals,
    }


def main() -> None:
    meta = prepare()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}", flush=True)
    payload = load_metrics()
    offsets, strata = patient_strata()
    labels = {split: load_label_sequences(split) for split in ("train", "dev", "test")}
    pos_weight = torch.tensor([meta["pos_weight"]], device=device)

    train_set = StayDataset("train")
    dev_loader = DataLoader(StayDataset("dev"), batch_size=128, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(StayDataset("test"), batch_size=128, shuffle=False, collate_fn=collate)

    for name, cfg, seed in (("bagged_cnn", CNN_CONFIG, CNN_SEED), ("bagged_lstm", LSTM_CONFIG, LSTM_SEED)):
        if name in payload["models"] and (RUN / f"{name}.npz").exists():
            print(f"skipping cached {name}", flush=True)
            continue
        payload["models"][name] = run_bagged_seq(
            name, cfg, seed, train_set, dev_loader, test_loader, labels, offsets, strata, pos_weight, device
        )
        save_metrics(payload)

    if "multitask_cnn" not in payload["models"] or not (RUN / "multitask_cnn.npz").exists():
        payload["models"]["multitask_cnn"] = run_multitask_cnn(labels, pos_weight, device)
        save_metrics(payload)
    else:
        print("skipping cached multitask_cnn", flush=True)

    print(f"\nwrote {RUN / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
