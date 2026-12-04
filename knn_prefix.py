"""Score each hour by the septic fraction of similar training stays.

At hour t the query is the prefix of this stay through t: the latest
forward-filled values, their mean over the prefix, and how often each
variable was measured. Neighbors are training stays at the same hour, and
the distance uses only those prefixes. A neighbor counts as septic if that
training stay ever has a positive label. The neighbor count and the alarm
threshold are chosen on development utility. Test is scored once.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from dataset import N_PHYSIO, PROCESSED
from train_cnn_baseline import operating_metrics
from train_lstm import by_hospital, hospital_names, print_scores
from utility import choose_threshold
from winner_data import labels_of, load_raw

RUN = Path(__file__).resolve().parent / "runs" / "knn_prefix"
KS = (15, 31, 63, 127, 255)
HOUR = 9


def training_scale() -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    stats = np.load(PROCESSED / "stats.npz")
    mean = np.asarray(stats["mean"], dtype=np.float64)
    std = np.asarray(stats["std"], dtype=np.float64)
    median = np.asarray(stats["median"], dtype=np.float64)
    std = np.where(std < 1e-6, 1.0, std)
    return mean, std, median, float(stats["age_mean"]), float(stats["age_std"])


def prefixes(split: str, mean, std, median, age_mean, age_std) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values, labels, offsets = load_raw(split)
    width = N_PHYSIO * 3 + 2
    embedded = np.empty((int(offsets[-1]), width), dtype=np.float32)
    ever = np.zeros(offsets.size - 1, dtype=np.float32)
    for stay, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        raw = np.asarray(values[int(start) : int(end)], dtype=np.float64)
        observed = np.isfinite(raw[:, :N_PHYSIO])
        index = np.where(observed, np.arange(raw.shape[0])[:, None], -1)
        np.maximum.accumulate(index, axis=0, out=index)
        safe = np.where(observed, raw[:, :N_PHYSIO], 0.0)
        filled = np.where(index < 0, median, np.take_along_axis(safe, np.clip(index, 0, None), axis=0))
        scaled = (filled - mean) / std
        count = np.arange(1, raw.shape[0] + 1, dtype=np.float64)[:, None]
        averaged = np.cumsum(scaled, axis=0) / count
        rates = np.cumsum(observed, axis=0) / count
        age = raw[0, N_PHYSIO]
        age = 0.0 if not np.isfinite(age) else (age - age_mean) / age_std
        gender = raw[0, N_PHYSIO + 1]
        gender = 0.0 if not np.isfinite(gender) else float(gender)
        block = np.concatenate(
            [scaled, averaged, rates, np.full((raw.shape[0], 1), age), np.full((raw.shape[0], 1), gender)],
            axis=1,
        )
        embedded[int(start) : int(end)] = block.astype(np.float32)
        ever[stay] = float(np.any(labels[int(start) : int(end)]))
        if (stay + 1) % 8000 == 0:
            print(f"prefixes {split} {stay + 1}/{offsets.size - 1}", flush=True)
    return embedded, offsets, ever


def standardize(train: np.ndarray, others: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    mu = train.mean(axis=0).astype(np.float32)
    sd = train.std(axis=0).astype(np.float32)
    sd[sd < 1e-6] = 1.0
    scaled = [(train - mu) / sd]
    scaled.extend((block - mu) / sd for block in others)
    return scaled[0], scaled[1:]


def rows_at(embedded: np.ndarray, offsets: np.ndarray, lengths: np.ndarray, hour: int) -> tuple[np.ndarray, np.ndarray]:
    stays = np.flatnonzero(lengths > hour)
    return stays, np.asarray(embedded[offsets[stays] + hour], dtype=np.float32)


def normalize(block: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(block))
    norm = tensor.norm(dim=1, keepdim=True).clamp_min(1e-6)
    return tensor / norm


def fractions(query, query_offsets, train, train_offsets, train_ever, exclude_self: bool, device) -> dict[int, np.ndarray]:
    lengths_q = np.diff(query_offsets)
    lengths_t = np.diff(train_offsets)
    output = {k: np.empty(query.shape[0], dtype=np.float64) for k in KS}
    base = float(train_ever.mean())
    ever = torch.from_numpy(train_ever.astype(np.float32)).to(device)
    max_hour = int(max(lengths_q.max(), lengths_t.max()))
    for hour in range(max_hour):
        query_stays, query_rows = rows_at(query, query_offsets, lengths_q, hour)
        train_stays, train_rows = rows_at(train, train_offsets, lengths_t, hour)
        if query_stays.size == 0:
            continue
        positions = query_offsets[query_stays] + hour
        if train_stays.size == 0:
            for k in KS:
                output[k][positions] = base
            continue
        train_unit = normalize(train_rows).to(device)
        train_labels = ever[torch.from_numpy(train_stays.astype(np.int64)).to(device)]
        taken = min(max(KS), int(train_stays.size))
        for start in range(0, query_stays.size, 1024):
            stop = min(query_stays.size, start + 1024)
            query_unit = normalize(query_rows[start:stop]).to(device)
            similarity = query_unit @ train_unit.T
            if exclude_self:
                rows = torch.arange(stop - start, device=device)
                similarity[rows, rows + start] = -1e9
            neighbors = torch.topk(similarity, k=taken, dim=1).indices
            votes = train_labels[neighbors]
            cumulative = votes.cumsum(dim=1)
            for k in KS:
                used = min(k, taken)
                output[k][positions[start:stop]] = cumulative[:, used - 1].detach().cpu().numpy() / used
        if hour % 25 == 0:
            print(f"hour {hour:>3}  queries {query_stays.size:>6}  train {train_stays.size:>6}", flush=True)
    return output


def sequences(flat: np.ndarray, offsets: np.ndarray) -> list[np.ndarray]:
    return [flat[int(a) : int(b)] for a, b in zip(offsets[:-1], offsets[1:])]


def hour_separation(flat: np.ndarray, offsets: np.ndarray, ever: np.ndarray, split: str) -> dict:
    values, _, raw_offsets = load_raw(split)
    if not np.array_equal(offsets, raw_offsets):
        raise RuntimeError(f"{split} embedding offsets do not match the raw hours")
    iculos = np.asarray(values[:, N_PHYSIO + 5])
    scores = []
    septic = []
    for stay, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        local = iculos[int(start) : int(end)]
        hit = np.flatnonzero(local == HOUR)
        if hit.size == 0:
            continue
        scores.append(float(flat[int(start) + int(hit[0])]))
        septic.append(float(ever[stay]))
    scores = np.asarray(scores, dtype=np.float64)
    septic = np.asarray(septic, dtype=np.float64)
    return {
        "hour": HOUR,
        "stays": int(scores.size),
        "mean_score_septic": float(scores[septic == 1].mean()) if np.any(septic == 1) else None,
        "mean_score_quiet": float(scores[septic == 0].mean()) if np.any(septic == 0) else None,
        "auroc": float(roc_auc_score(septic, scores)) if len(np.unique(septic)) > 1 else None,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}", flush=True)
    mean, std, median, age_mean, age_std = training_scale()
    print("building prefixes", flush=True)
    train, train_offsets, train_ever = prefixes("train", mean, std, median, age_mean, age_std)
    dev, dev_offsets, dev_ever = prefixes("dev", mean, std, median, age_mean, age_std)
    test, test_offsets, test_ever = prefixes("test", mean, std, median, age_mean, age_std)
    train, (dev, test) = standardize(train, [dev, test])
    print(f"embedding width {train.shape[1]}, train septic rate {train_ever.mean():.4f}", flush=True)
    print("\nscoring dev", flush=True)
    dev_scores = fractions(dev, dev_offsets, train, train_offsets, train_ever, False, device)
    dev_labels = labels_of("dev")
    candidates = []
    best = None
    for k in KS:
        rows = sequences(dev_scores[k], dev_offsets)
        threshold, utility = choose_threshold(dev_labels, rows)
        row = {"k": k, "threshold": float(threshold), "dev_utility": float(utility)}
        candidates.append(row)
        print(f"k {k:>3}  dev utility {utility:.4f}  threshold {threshold:.3f}", flush=True)
        if best is None or utility > best["dev_utility"] or (utility == best["dev_utility"] and k > best["k"]):
            best = row
    print(f"\nselected k {best['k']}  threshold {best['threshold']:.3f}", flush=True)
    print("\nscoring test", flush=True)
    test_scores = fractions(test, test_offsets, train, train_offsets, train_ever, False, device)
    print("\nscoring train", flush=True)
    train_scores = fractions(train, train_offsets, train, train_offsets, train_ever, True, device)
    banks = {"dev": (dev_scores, dev_offsets, dev_ever), "test": (test_scores, test_offsets, test_ever), "train": (train_scores, train_offsets, train_ever)}
    labels = {"dev": dev_labels, "test": labels_of("test"), "train": labels_of("train")}
    scored = {}
    hospitals = {}
    separation = {}
    for split, (bank, offsets, ever) in banks.items():
        rows = sequences(bank[best["k"]], offsets)
        overall = operating_metrics(labels[split], rows, best["threshold"])
        overall["patients"] = len(labels[split])
        sites = by_hospital(labels[split], rows, hospital_names(split), best["threshold"])
        scored[split] = overall
        hospitals[split] = sites
        separation[split] = hour_separation(bank[best["k"]], offsets, ever, split)
        print_scores(f"knn k={best['k']} {split}", overall, sites)
        sep = separation[split]
        print(
            f"hour {HOUR}  septic score {sep['mean_score_septic']:.4f}  "
            f"quiet score {sep['mean_score_quiet']:.4f}  AUROC {sep['auroc']:.4f}",
            flush=True,
        )
    payload = {
        "model": "causal prefix nearest neighbors, septic fraction of training stays at the same hour",
        "embedding": "latest forward-filled z-score, prefix mean, observation rate, age, gender",
        "neighbors": KS,
        "candidates": candidates,
        "selected_k": best["k"],
        "threshold": best["threshold"],
        "train_septic_rate": float(train_ever.mean()),
        "hour_9_separation": separation,
        "train": scored["train"],
        "dev": scored["dev"],
        "test": scored["test"],
        "hospitals": hospitals,
        "signature_test_utility": 0.4145699762042179,
        "champion_blend_test_utility": 0.42963009810819663,
    }
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"test {scored['test']['utility']:.4f}", flush=True)
    print(f"wrote {RUN / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
