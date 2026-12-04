"""Blend Signature with the causal models already scored.

Signature predicts a utility gain, not a probability, so each model's dev scores
are z-scored before the weighted sum. The mean and standard deviation, the
simplex weights, and the alarm threshold all come from dev. Test is scored
once for each pre-specified family.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from lightgbm import LGBMRegressor

from dataset import PROCESSED
from ensemble_causal import load_one, utility_tables
from train_cnn_baseline import operating_metrics
from train_lstm import by_hospital, hospital_names, print_scores
from train_winners import SEED, utility_target
from winner_data import load_raw, sequences

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "blends_signature"
SIGNATURE = ROOT / "runs" / "signature"
FAMILIES = {
    "signature_trees_cnn": ("signature", "trees", "cnn"),
    "signature_trees": ("signature", "trees"),
    "signature_cnn": ("signature", "cnn"),
    "signature_plus_five": ("signature", "cnn", "lstm", "attention", "gat", "trees"),
}
CACHED = ("cnn", "lstm", "attention", "gat", "trees")
SPLITS = ("dev", "test")


def save_scores(path: Path, scores: dict[str, list[np.ndarray]]) -> None:
    payload = {}
    for split, rows in scores.items():
        payload[split] = np.concatenate(rows).astype(np.float32)
        payload[f"{split}_len"] = np.asarray([len(row) for row in rows], dtype=np.int32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def load_scores(path: Path) -> dict[str, list[np.ndarray] | np.ndarray]:
    stored = np.load(path)
    output = {}
    for split in SPLITS:
        flat = stored[split].astype(np.float64)
        rows = []
        start = 0
        for length in stored[f"{split}_len"]:
            rows.append(flat[start : start + int(length)])
            start += int(length)
        output[split] = rows
        output[f"{split}_flat"] = flat
    return output


def fit_signature() -> dict[str, list[np.ndarray] | np.ndarray]:
    cached = SIGNATURE / "probabilities.npz"
    if cached.exists():
        print(f"loaded {cached}", flush=True)
        return load_scores(cached)
    print("training signature on cached features", flush=True)
    matrix = np.load(PROCESSED / "sig_train.npy", mmap_mode="r")
    target = utility_target("train")
    if matrix.shape[0] != target.shape[0]:
        raise RuntimeError(f"signature rows {matrix.shape[0]} do not match {target.shape[0]} labels")
    model = LGBMRegressor(
        n_estimators=160,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=200,
        feature_fraction=0.4,
        bagging_fraction=0.8,
        bagging_freq=1,
        n_jobs=8,
        verbose=-1,
        random_state=SEED,
    )
    model.fit(matrix, target)
    SIGNATURE.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(SIGNATURE / "model.txt"))
    scores = {"train": sequences(model.predict(matrix), load_raw("train")[2])}
    del matrix
    for split in ("dev", "test"):
        held = np.load(PROCESSED / f"sig_{split}.npy", mmap_mode="r")
        scores[split] = sequences(model.predict(held), load_raw(split)[2])
        print(f"signature {split}", flush=True)
    save_scores(cached, scores)
    print(f"cached {cached}", flush=True)
    return load_scores(cached)


def standardize(reference: np.ndarray, column: np.ndarray) -> tuple[np.ndarray, float, float]:
    center = float(reference.mean())
    scale = float(reference.std())
    if scale < 1e-6:
        scale = 1.0
    return (column - center) / scale, center, scale


def best_cutoff(flat: np.ndarray, positive: np.ndarray, negative: np.ndarray, inaction: float, denom: float):
    grid = np.unique(np.quantile(flat, np.linspace(0.0, 1.0, 251)))
    alarm = flat[None, :] >= grid[:, None]
    totals = np.where(alarm, positive, negative).sum(axis=1)
    utilities = (totals - inaction) / denom
    index = int(len(utilities) - 1 - np.argmax(utilities[::-1]))
    return float(grid[index]), float(utilities[index])


def weight_grid(names: tuple[str, ...], rng: np.random.Generator) -> list[np.ndarray]:
    size = len(names)
    weights = [np.eye(size)[i] for i in range(size)]
    weights.append(np.full(size, 1.0 / size))
    for _ in range(1200):
        weights.append(rng.dirichlet(np.ones(size)))
    return weights


def blend_columns(columns: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    mixed = np.zeros(columns[0].shape[0], dtype=np.float64)
    for weight, column in zip(weights, columns):
        mixed += float(weight) * column
    return mixed


def main() -> None:
    from winner_data import labels_of

    parts = {name: load_one(name) for name in CACHED}
    parts["signature"] = fit_signature()
    labels = {split: labels_of(split) for split in SPLITS}
    for name, part in parts.items():
        for split in SPLITS:
            if len(part[split]) != len(labels[split]):
                raise RuntimeError(f"{name} {split} has {len(part[split])} stays, labels have {len(labels[split])}")
    positive, negative, inaction, denom = utility_tables(labels["dev"])
    centers = {}
    scaled = {split: {} for split in SPLITS}
    for name, part in parts.items():
        dev_scaled, center, scale = standardize(part["dev_flat"], part["dev_flat"])
        centers[name] = {"mean": center, "std": scale}
        scaled["dev"][name] = dev_scaled
        scaled["test"][name], _, _ = standardize(part["dev_flat"], part["test_flat"])
    rng = np.random.default_rng(SEED)
    families = {}
    for family, names in FAMILIES.items():
        best = None
        for weights in weight_grid(names, rng):
            flat = blend_columns([scaled["dev"][name] for name in names], weights)
            threshold, utility = best_cutoff(flat, positive, negative, inaction, denom)
            if best is None or utility > best["dev_utility"]:
                best = {
                    "weights": {name: float(weight) for name, weight in zip(names, weights)},
                    "threshold": threshold,
                    "dev_utility": float(utility),
                }
        print(
            f"{family} dev {best['dev_utility']:.4f}  "
            + " ".join(f"{name}={weight:.2f}" for name, weight in best["weights"].items()),
            flush=True,
        )
        chosen = np.array([best["weights"][name] for name in names])
        scored = {}
        hospitals = {}
        for split in SPLITS:
            flat = blend_columns([scaled[split][name] for name in names], chosen)
            rows = []
            start = 0
            for label in labels[split]:
                rows.append(flat[start : start + len(label)])
                start += len(label)
            overall = operating_metrics(labels[split], rows, best["threshold"])
            overall["patients"] = len(labels[split])
            sites = by_hospital(labels[split], rows, hospital_names(split), best["threshold"])
            scored[split] = overall
            hospitals[split] = sites
            print_scores(f"{family} {split}", overall, sites)
        families[family] = {
            "members": list(names),
            "selected": best,
            "dev": scored["dev"],
            "test": scored["test"],
            "hospitals": hospitals,
        }
        RUN.mkdir(parents=True, exist_ok=True)
        (RUN / "metrics.json").write_text(
            json.dumps({"families": families, "centers": centers}, indent=2), encoding="utf-8"
        )
    payload = {
        "scale": "each model z-scored with the mean and standard deviation of its dev scores",
        "selection": "simplex weights and alarm threshold chosen on dev utility, separately for each family",
        "signature_n_jobs": 8,
        "centers": centers,
        "families": families,
    }
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {RUN / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
