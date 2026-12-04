"""Train the regularized CNN on the raw hours plus Signature's summaries.

The extra channels are the 47 clinical summaries and the 584-term joint path
signature. The 40 raw columns inside the signature file are left out, because
the CNN already has those measurements, and so are the per-variable signatures.
Statistics and the clip bounds use the training hours only. The epoch is chosen
on development utility. Test is scored once, and only if that utility beats the
raw CNN. The same channels are then tried on the regularized LSTM, and the
better of the two on development is the one that is scored.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from dataset import N_FEATURES, PROCESSED, StayDataset, collate, load_label_sequences, prepare
from model import SWInSiLU, CausalLSTM, SimpleCausalCNN
from train_cnn_baseline import operating_metrics, predict, set_seed
from train_cnn_regularized import CONFIG as CNN_CONFIG
from train_cnn_regularized import SEED as CNN_SEED
from train_cnn_regularized import augment
from train_lstm import CONFIG as LSTM_CONFIG
from train_lstm import SEED as LSTM_SEED
from train_lstm import by_hospital, hospital_names, print_scores
from utility import choose_threshold
from winner_data import signature_width

EPOCHS = 10
CLIP = 8.0
CLINICAL = 47
RAW_INSIDE_SIGNATURE = 40
JOINT = signature_width(4)
RAW_CNN_DEV = 0.37674329651457805
RUN = Path(__file__).resolve().parent / "runs" / "cnn_signature"


def kept_columns() -> np.ndarray:
    clinical = np.arange(CLINICAL)
    joint = np.arange(CLINICAL + RAW_INSIDE_SIGNATURE, CLINICAL + RAW_INSIDE_SIGNATURE + JOINT)
    return np.concatenate([clinical, joint]).astype(np.int64)


def standardization(columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sig = np.load(PROCESSED / "sig_train.npy", mmap_mode="r")
    if sig.shape[1] != CLINICAL + RAW_INSIDE_SIGNATURE + JOINT + 34 * signature_width(1):
        raise RuntimeError(f"unexpected signature width {sig.shape[1]}")
    total = np.zeros(columns.size, dtype=np.float64)
    total_sq = np.zeros(columns.size, dtype=np.float64)
    count = 0
    for start in range(0, sig.shape[0], 100_000):
        end = min(sig.shape[0], start + 100_000)
        block = np.asarray(sig[start:end][:, columns], dtype=np.float64)
        if not np.isfinite(block).all():
            raise RuntimeError("a kept signature column contains a non-finite value")
        total += block.sum(axis=0)
        total_sq += np.square(block).sum(axis=0)
        count += block.shape[0]
    mu = (total / count).astype(np.float32)
    variance = total_sq / count - np.square(total / count)
    sd = np.sqrt(np.maximum(variance, 1e-12)).astype(np.float32)
    sd[sd < 1e-6] = 1.0
    return mu, sd


class SignatureStayDataset(Dataset):
    def __init__(self, split: str, columns: np.ndarray, mu: np.ndarray, sd: np.ndarray):
        self.base = StayDataset(split)
        self.sig = np.load(PROCESSED / f"sig_{split}.npy", mmap_mode="r")
        self.columns = columns
        self.mu = mu
        self.sd = sd
        raw_offsets = np.load(PROCESSED / f"raw_{split}_offsets.npy")
        if self.sig.shape[0] != int(self.base.offsets[-1]) or not np.array_equal(self.base.offsets, raw_offsets):
            raise RuntimeError(f"{split} signature rows are not aligned with the raw hours")

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        features, labels = self.base[index]
        start = int(self.base.offsets[index])
        end = int(self.base.offsets[index + 1])
        extra = np.asarray(self.sig[start:end][:, self.columns], dtype=np.float32)
        extra -= self.mu
        extra /= self.sd
        np.clip(extra, -CLIP, CLIP, out=extra)
        joined = torch.cat([features, torch.from_numpy(np.ascontiguousarray(extra.T))], dim=0)
        return joined, labels


def train_epoch(model, loader, optimizer, pos_weight, device) -> float:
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


@torch.no_grad()
def split_loss(model, loader, pos_weight, device) -> float:
    model.eval()
    total = 0.0
    hours = 0
    for features, labels, mask in loader:
        features = features.to(device)
        labels = labels.to(device)
        mask = mask.to(device)
        logits = model(features)
        loss = F.binary_cross_entropy_with_logits(logits[mask], labels[mask], pos_weight=pos_weight)
        n = int(mask.sum().item())
        total += float(loss.item()) * n
        hours += n
    return total / hours


def fit(name, model, config, seed, train_set, dev_set, dev_labels, pos_weight, device) -> dict:
    set_seed(seed)
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        train_set,
        batch_size=config["batch_size"],
        shuffle=True,
        collate_fn=collate,
        generator=generator,
    )
    dev_loader = DataLoader(dev_set, batch_size=config["batch_size"], shuffle=False, collate_fn=collate)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    parameters = sum(parameter.numel() for parameter in model.parameters())
    best_utility = float("-inf")
    best_epoch = 0
    best_state = None
    best_threshold = None
    history = []
    print(f"\n{name}  parameters {parameters}", flush=True)
    for epoch in range(1, EPOCHS + 1):
        loss = train_epoch(model, train_loader, optimizer, pos_weight, device)
        dev_loss = split_loss(model, dev_loader, pos_weight, device)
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
        "parameters": parameters,
        "best_epoch": best_epoch,
        "threshold": best_threshold,
        "dev_utility": best_utility,
        "state": best_state,
        "history": history,
        "seed": seed,
        "config": config,
    }


def score_split(model, split, dataset, threshold, device):
    loader = DataLoader(dataset, batch_size=128, shuffle=False, collate_fn=collate)
    labels = load_label_sequences(split)
    probs = predict(model, loader, device)
    overall = operating_metrics(labels, probs, threshold)
    overall["patients"] = len(labels)
    hospitals = by_hospital(labels, probs, hospital_names(split), threshold)
    return overall, hospitals


def build(name: str, width: int, device):
    if name == "cnn":
        return SimpleCausalCNN(
            width,
            hidden=CNN_CONFIG["hidden"],
            kernel_size=CNN_CONFIG["kernel_size"],
            n_layers=CNN_CONFIG["n_layers"],
            dropout=CNN_CONFIG["dropout"],
            activation=SWInSiLU(CNN_CONFIG["swin_a"], CNN_CONFIG["swin_omega"]),
        ).to(device)
    return CausalLSTM(width, LSTM_CONFIG["hidden"], LSTM_CONFIG["n_layers"], LSTM_CONFIG["dropout"]).to(device)


def main() -> None:
    meta = prepare()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}", flush=True)
    columns = kept_columns()
    print(f"extra channels {columns.size}  clinical {CLINICAL}  joint signature {JOINT}", flush=True)
    mu, sd = standardization(columns)
    width = N_FEATURES + int(columns.size)
    splits = {split: SignatureStayDataset(split, columns, mu, sd) for split in ("train", "dev", "test")}
    sample, _ = splits["train"][0]
    if sample.shape[0] != width:
        raise RuntimeError(f"expected {width} channels, got {sample.shape[0]}")
    pos_weight = torch.tensor([meta["pos_weight"]], device=device)
    dev_labels = load_label_sequences("dev")
    cnn = fit(
        "cnn",
        build("cnn", width, device),
        CNN_CONFIG,
        CNN_SEED,
        splits["train"],
        splits["dev"],
        dev_labels,
        pos_weight,
        device,
    )
    trained = {"cnn": cnn}
    if cnn["dev_utility"] > RAW_CNN_DEV:
        print(
            f"cnn dev {cnn['dev_utility']:.4f} beats the raw CNN dev {RAW_CNN_DEV:.4f}; training the LSTM",
            flush=True,
        )
        trained["lstm"] = fit(
            "lstm",
            build("lstm", width, device),
            LSTM_CONFIG,
            LSTM_SEED,
            splits["train"],
            splits["dev"],
            dev_labels,
            pos_weight,
            device,
        )
    else:
        print(
            f"cnn dev {cnn['dev_utility']:.4f} is below the raw CNN dev {RAW_CNN_DEV:.4f}; test was not scored",
            flush=True,
        )
    RUN.mkdir(parents=True, exist_ok=True)
    np.savez(RUN / "norm.npz", mu=mu, sd=sd, columns=columns)
    winner_name = max(trained, key=lambda name: trained[name]["dev_utility"])
    winner = trained[winner_name]
    scored = {}
    hospitals = {}
    if winner["dev_utility"] > RAW_CNN_DEV:
        model = build(winner_name, width, device)
        model.load_state_dict(winner["state"])
        for split in ("dev", "test", "train"):
            overall, sites = score_split(model, split, splits[split], winner["threshold"], device)
            scored[split] = overall
            hospitals[split] = sites
            print_scores(f"{winner_name} {split}", overall, sites)
        torch.save(
            {
                "state_dict": winner["state"],
                "config": winner["config"],
                "threshold": winner["threshold"],
                "epoch": winner["best_epoch"],
                "name": winner_name,
            },
            RUN / "model.pt",
        )
    payload = {
        "features": "109 raw channels plus 47 signature clinical summaries and the 584-term joint path signature",
        "dropped": "40 raw columns stored inside the signature file, and the 476 per-variable signatures",
        "clip": CLIP,
        "extra_channels": int(columns.size),
        "input_channels": width,
        "raw_cnn_best_dev_utility": RAW_CNN_DEV,
        "models": {
            name: {
                "parameters": row["parameters"],
                "seed": row["seed"],
                "best_epoch": row["best_epoch"],
                "threshold": row["threshold"],
                "dev_utility": row["dev_utility"],
                "history": row["history"],
            }
            for name, row in trained.items()
        },
        "selected": winner_name if scored else None,
        "test_scored": bool(scored),
    }
    if scored:
        payload["train"] = scored["train"]
        payload["dev"] = scored["dev"]
        payload["test"] = scored["test"]
        payload["hospitals"] = hospitals
        print(f"test {scored['test']['utility']:.4f}", flush=True)
    (RUN / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {RUN / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
