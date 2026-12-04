"""Train a discrete-time onset-offset causal CNN with Bayes-optimal decoding.

The convolutional stack matches runs/cnn_regularized (109 inputs, 3 causal
layers, hidden=64, kernel=9, dropout=0.4, SWInSiLU, measured-value noise).
Instead of one binary logit per hour, the head predicts the 18 mutually
exclusive onset-offset states:
  0:      quiet (Delta < -12 or never septic), utility gain = -0.05
  1..16:  Delta in {-12, -11, ..., +3}, exact utility gain from utility.py
  17:     post-window (Delta >= +4), utility gain = 0.0

Training optimizes unweighted state cross-entropy plus cumulative ordinal
survival BCE over the 17 monotone thresholds Delta >= -12 .. +4. Because the
loss is unweighted, the softmax probabilities are calibrated and yield an
exact expected utility gain E[u(alarm) - u(quiet) | x_{1:t}] at every hour.
The epoch and cutoff are selected on development utility. Test is scored once.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from blend_signature import best_cutoff, blend_columns, load_scores, standardize, weight_grid
from dataset import N_FEATURES, PROCESSED, StayDataset, load_label_sequences, prepare
from ensemble_causal import load_one, utility_tables
from model import CausalConv1d, SWInSiLU
from train_cnn_baseline import operating_metrics, set_seed
from train_cnn_regularized import CONFIG, SEED, augment
from train_lstm import by_hospital, hospital_names, print_scores
from utility import DT_EARLY, DT_LATE, DT_OPTIMAL, hour_utility, normalized_utility

EPOCHS = 12
N_STATES = 18  # 0=quiet, 1..16=Delta in [-12..+3], 17=Delta>=+4
RUN = Path(__file__).resolve().parent / "runs" / "cnn_hazard"
SIGNATURE = Path(__file__).resolve().parent / "runs" / "signature" / "probabilities.npz"
CHAMPION_DEV = 0.4154022091253276
CHAMPION_TEST = 0.42963009810819663
REGULARIZED_CNN_DEV = 0.37674329651457805
REGULARIZED_CNN_TEST = 0.3850805973453087


def gain_table() -> np.ndarray:
    """Exact per-state utility gain u(alarm) - u(quiet) matching utility.py."""
    table = np.zeros(N_STATES, dtype=np.float64)
    table[0] = -0.05
    # Build a synthetic septic stay with onset at index 20 so every Delta in [-12, +3] is present.
    synth = np.zeros(30, dtype=np.int32)
    synth[20 + DT_OPTIMAL :] = 1
    u_pos, u_neg = hour_utility(synth)
    gain = u_pos - u_neg
    for offset in range(DT_EARLY, int(DT_LATE) + 1):
        state = offset - DT_EARLY + 1
        table[state] = gain[20 + offset]
    table[N_STATES - 1] = 0.0
    return table


def stay_states(labels: np.ndarray) -> np.ndarray:
    n = labels.shape[0]
    states = np.zeros(n, dtype=np.int64)
    if not np.any(labels):
        return states
    t_sepsis = int(np.argmax(labels) - DT_OPTIMAL)
    t = np.arange(n, dtype=np.int64)
    dt = t - t_sepsis
    in_window = (dt >= DT_EARLY) & (dt <= int(DT_LATE))
    states[in_window] = dt[in_window] - DT_EARLY + 1
    states[dt > int(DT_LATE)] = N_STATES - 1
    return states


def verify_gain_identity() -> np.ndarray:
    table = gain_table()
    dev_labels = load_label_sequences("dev")
    max_err = 0.0
    for y in dev_labels:
        u_pos, u_neg = hour_utility(y)
        exact = u_pos - u_neg
        reconstructed = table[stay_states(y)]
        err = float(np.max(np.abs(exact - reconstructed)))
        if err > max_err:
            max_err = err
    if max_err > 1e-12:
        raise RuntimeError(f"state gain identity error {max_err}")
    print(f"verified exact state-gain identity across {len(dev_labels)} dev stays (max error {max_err:.1e})", flush=True)
    return table


class HazardStayDataset(Dataset):
    def __init__(self, split: str):
        self.base = StayDataset(split)
        labels = np.load(PROCESSED / f"{split}_labels.npy", mmap_mode="r")
        offsets = self.base.offsets
        self.states = np.zeros(int(offsets[-1]), dtype=np.int64)
        for a, b in zip(offsets[:-1], offsets[1:]):
            self.states[int(a) : int(b)] = stay_states(np.asarray(labels[int(a) : int(b)], dtype=np.int32))

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        features, _labels = self.base[index]
        a = int(self.base.offsets[index])
        b = int(self.base.offsets[index + 1])
        return features, torch.from_numpy(self.states[a:b].copy())


def collate_states(batch):
    xs, ss = zip(*batch)
    max_len = max(int(s.shape[0]) for s in ss)
    x = torch.zeros(len(batch), xs[0].shape[0], max_len)
    s = torch.zeros(len(batch), max_len, dtype=torch.long)
    mask = torch.zeros(len(batch), max_len, dtype=torch.bool)
    for i, (features, states) in enumerate(zip(xs, ss)):
        n = states.shape[0]
        x[i, :, :n] = features
        s[i, :n] = states
        mask[i, :n] = True
    return x, s, mask


class HazardCausalCNN(nn.Module):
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
        self.head = nn.Conv1d(hidden, N_STATES, kernel_size=1)
        self.receptive_field = 1 + n_layers * (kernel_size - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Returns (B, T, N_STATES)
        return self.head(self.stack(x)).transpose(1, 2)


def survival_loss(logits: torch.Tensor, states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid_logits = logits[mask]
    valid_states = states[mask]
    ce = F.cross_entropy(valid_logits, valid_states)
    probs = F.softmax(valid_logits, dim=-1)
    # Cumulative survival probabilities P(state >= k) for k = 1 .. N_STATES - 1
    cum_probs = torch.flip(torch.cumsum(torch.flip(probs, dims=[-1]), dim=-1), dims=[-1])[:, 1:]
    cum_probs = cum_probs.clamp(1e-6, 1.0 - 1e-6)
    thresholds = torch.arange(1, N_STATES, device=valid_states.device)[None, :]
    cum_targets = (valid_states[:, None] >= thresholds).float()
    ordinal_bce = F.binary_cross_entropy(cum_probs, cum_targets)
    return 0.5 * ce + 0.5 * ordinal_bce


def train_epoch(model, loader, optimizer, device) -> float:
    model.train()
    total = 0.0
    hours = 0
    for features, states, mask in loader:
        features = augment(features.to(device))
        states = states.to(device)
        mask = mask.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(features)
        loss = survival_loss(logits, states, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        n = int(mask.sum().item())
        total += float(loss.detach().item()) * n
        hours += n
    return total / hours


@torch.no_grad()
def eval_split(model, loader, gain_tensor: torch.Tensor, device) -> tuple[float, list[np.ndarray]]:
    model.eval()
    total = 0.0
    hours = 0
    expected_gains = []
    for features, states, mask in loader:
        features = features.to(device)
        states = states.to(device)
        mask = mask.to(device)
        logits = model(features)
        loss = survival_loss(logits, states, mask)
        n = int(mask.sum().item())
        total += float(loss.item()) * n
        hours += n
        probs = F.softmax(logits, dim=-1)
        expected = (probs * gain_tensor[None, None, :]).sum(dim=-1).cpu().numpy()
        valid = mask.cpu().numpy()
        for i in range(expected.shape[0]):
            length = int(valid[i].sum())
            expected_gains.append(expected[i, :length].astype(np.float64))
    return total / hours, expected_gains


def save_scores(path: Path, scores: dict[str, list[np.ndarray]]) -> None:
    payload = {}
    for split, rows in scores.items():
        payload[split] = np.concatenate(rows).astype(np.float32)
        payload[f"{split}_len"] = np.asarray([len(row) for row in rows], dtype=np.int32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def main() -> None:
    prepare()
    table = verify_gain_identity()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}", flush=True)
    gain_tensor = torch.tensor(table, dtype=torch.float32, device=device)

    generator = torch.Generator()
    generator.manual_seed(SEED)
    batch = CONFIG["batch_size"]
    train_set = HazardStayDataset("train")
    dev_set = HazardStayDataset("dev")
    test_set = HazardStayDataset("test")
    train_loader = DataLoader(train_set, batch_size=batch, shuffle=True, collate_fn=collate_states, generator=generator)
    ordered_train = DataLoader(train_set, batch_size=batch, shuffle=False, collate_fn=collate_states)
    dev_loader = DataLoader(dev_set, batch_size=batch, shuffle=False, collate_fn=collate_states)
    test_loader = DataLoader(test_set, batch_size=batch, shuffle=False, collate_fn=collate_states)

    model = HazardCausalCNN(
        N_FEATURES,
        hidden=CONFIG["hidden"],
        kernel_size=CONFIG["kernel_size"],
        n_layers=CONFIG["n_layers"],
        dropout=CONFIG["dropout"],
        activation=SWInSiLU(CONFIG["swin_a"], CONFIG["swin_omega"]),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    parameters = sum(p.numel() for p in model.parameters())
    print(f"parameters {parameters}, receptive field {model.receptive_field}h, states {N_STATES}", flush=True)

    dev_labels = load_label_sequences("dev")
    positive, negative, inaction, denom = utility_tables(dev_labels)
    best_utility = float("-inf")
    best_epoch = 0
    best_threshold = 0.0
    best_state = None
    history = []

    for epoch in range(1, EPOCHS + 1):
        loss = train_epoch(model, train_loader, optimizer, device)
        dev_loss, dev_scores = eval_split(model, dev_loader, gain_tensor, device)
        flat_dev = np.concatenate(dev_scores)
        threshold, utility = best_cutoff(flat_dev, positive, negative, inaction, denom)
        zero_util = float(normalized_utility(dev_labels, [row >= 0.0 for row in dev_scores]))
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(loss),
                "dev_loss": float(dev_loss),
                "dev_utility": float(utility),
                "dev_utility_at_zero": zero_util,
                "threshold": float(threshold),
            }
        )
        print(
            f"epoch {epoch:02d}  train {loss:.4f}  dev {dev_loss:.4f}  "
            f"dev util {utility:.4f} (at 0.0: {zero_util:.4f})  cut {threshold:.4f}",
            flush=True,
        )
        if utility > best_utility:
            best_utility = float(utility)
            best_epoch = epoch
            best_threshold = float(threshold)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    print(f"\nselected epoch {best_epoch}  dev utility {best_utility:.4f}  cutoff {best_threshold:.4f}", flush=True)

    scored = {}
    hospitals = {}
    zero_cutoff = {}
    saved_scores = {}
    for split, loader in (("dev", dev_loader), ("test", test_loader), ("train", ordered_train)):
        _, seqs = eval_split(model, loader, gain_tensor, device)
        saved_scores[split] = seqs
        labels = load_label_sequences(split)
        overall = operating_metrics(labels, seqs, best_threshold)
        overall["patients"] = len(labels)
        sites = by_hospital(labels, seqs, hospital_names(split), best_threshold)
        scored[split] = overall
        hospitals[split] = sites
        zero_cutoff[split] = float(normalized_utility(labels, [row >= 0.0 for row in seqs]))
        print_scores(f"hazard cnn {split}", overall, sites)
        print(f"  theoretical Bayes cutoff 0.0 utility: {zero_cutoff[split]:.4f}", flush=True)

    RUN.mkdir(parents=True, exist_ok=True)
    save_scores(RUN / "probabilities.npz", saved_scores)
    torch.save(
        {
            "state_dict": best_state,
            "config": CONFIG,
            "threshold": best_threshold,
            "epoch": best_epoch,
            "gain_table": table,
        },
        RUN / "model.pt",
    )

    # Also check whether swapping the hazard CNN into the Signature + trees + CNN blend improves dev.
    parts = {
        "signature": load_scores(SIGNATURE),
        "trees": load_one("trees"),
        "hazard_cnn": {
            "dev_flat": np.concatenate(saved_scores["dev"]),
            "test_flat": np.concatenate(saved_scores["test"]),
        },
    }
    names = ("signature", "trees", "hazard_cnn")
    scaled = {"dev": {}, "test": {}}
    for name in names:
        scaled["dev"][name], _, _ = standardize(parts[name]["dev_flat"], parts[name]["dev_flat"])
        scaled["test"][name], _, _ = standardize(parts[name]["dev_flat"], parts[name]["test_flat"])
    rng = np.random.default_rng(230)
    best_blend = None
    for weights in weight_grid(names, rng):
        flat = blend_columns([scaled["dev"][n] for n in names], weights)
        cut, util = best_cutoff(flat, positive, negative, inaction, denom)
        if best_blend is None or util > best_blend["dev_utility"]:
            best_blend = {
                "weights": {n: float(w) for n, w in zip(names, weights)},
                "threshold": float(cut),
                "dev_utility": float(util),
            }
    print(
        f"\nblend(signature, trees, hazard_cnn) dev {best_blend['dev_utility']:.4f} "
        f"(champion dev {CHAMPION_DEV:.4f})  weights {best_blend['weights']}",
        flush=True,
    )
    blend_test = None
    if best_blend["dev_utility"] > CHAMPION_DEV:
        chosen = np.array([best_blend["weights"][n] for n in names])
        test_flat = blend_columns([scaled["test"][n] for n in names], chosen)
        test_labels = load_label_sequences("test")
        rows = []
        pos = 0
        for row in test_labels:
            rows.append(test_flat[pos : pos + len(row)])
            pos += len(row)
        blend_test = operating_metrics(test_labels, rows, best_blend["threshold"])
        blend_test["patients"] = len(test_labels)
        print(f"blend(signature, trees, hazard_cnn) test {blend_test['utility']:.4f}", flush=True)

    payload = {
        "model": "discrete-time onset-offset causal CNN with calibrated ordinal survival loss and Bayes expected-utility decoding",
        "config": CONFIG,
        "seed": SEED,
        "epochs": EPOCHS,
        "n_states": N_STATES,
        "parameters": parameters,
        "best_epoch": best_epoch,
        "threshold": best_threshold,
        "history": history,
        "train": scored["train"],
        "dev": scored["dev"],
        "test": scored["test"],
        "hospitals": hospitals,
        "utility_at_zero_cutoff": zero_cutoff,
        "blend_with_signature_trees": {
            "selected": best_blend,
            "test": blend_test,
        },
        "regularized_cnn_dev_utility": REGULARIZED_CNN_DEV,
        "regularized_cnn_test_utility": REGULARIZED_CNN_TEST,
        "champion_dev_utility": CHAMPION_DEV,
        "champion_test_utility": CHAMPION_TEST,
    }
    (RUN / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {RUN / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
