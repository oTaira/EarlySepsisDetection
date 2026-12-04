"""Retrain the causal window trees with the positive region moved earlier.

The features, the kept columns, and the five-fold undersampled XGBoost setup
match the causal Separatrix-plus-labs model. Only the training target changes.
A shift of three hours is the CTL target. A shift of six hours lines the
training label up with the left edge of the utility window. Development
utility picks the shift. Test is scored once, on the original labels.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from xgboost import XGBClassifier

from ensemble_cnn_separatrix import separatrix_probabilities
from train_cnn_baseline import operating_metrics
from train_lstm import by_hospital, hospital_names, print_scores
from train_separatrix_causal import causal_labs, causal_separatrix
from train_separatrix_labs import gather
from train_winners import SEED, _hours, _undersample
from utility import choose_threshold
from winner_data import labels_of, load_raw, sequences, shift_labels, training_means

RUN = Path(__file__).resolve().parent / "runs" / "label_shift"
NORM = Path(__file__).resolve().parent / "runs" / "separatrix_causal" / "norm.npz"
SHIFTS = (3, 6)
REFERENCE_DEV = 0.39206822528394775
REFERENCE_TEST = 0.39677215339979377


def flat_target(hours: int) -> np.ndarray:
    return np.concatenate(shift_labels(labels_of("train"), hours)).astype(np.int32)


def fit(separatrix, labs, mu, sd, labels, offsets, keep):
    rng = np.random.default_rng(SEED)
    patients = np.arange(offsets.size - 1)
    rng.shuffle(patients)
    held_out = max(1, int(0.10 * patients.size))
    models = []
    for fold, ids in enumerate(np.array_split(patients[held_out:], 5)):
        sample = _undersample(labels, _hours(ids, offsets), rng)
        model = XGBClassifier(
            n_estimators=80,
            max_depth=4,
            learning_rate=0.1,
            tree_method="hist",
            n_jobs=8,
            random_state=SEED + fold,
        )
        model.fit(gather(separatrix, labs, mu, sd, sample)[:, keep], labels[sample], verbose=False)
        models.append(model)
        print(f"fold {fold + 1}/5  rows {sample.size}", flush=True)
    return models


def probabilities(models, keep, mu, sd, separatrix, labs, split: str):
    _, _, offsets = load_raw(split)
    flat = np.empty(separatrix.shape[0], dtype=np.float64)
    kept = np.asarray(keep)
    for start in range(0, separatrix.shape[0], 65_536):
        end = min(separatrix.shape[0], start + 65_536)
        block = gather(separatrix, labs, mu, sd, slice(start, end))
        flat[start:end] = separatrix_probabilities(models, block[:, kept])
    return sequences(flat, offsets)


def score(label_seqs, probability_seqs, threshold: float, split: str) -> tuple[dict, dict]:
    overall = operating_metrics(label_seqs, probability_seqs, threshold)
    overall["patients"] = len(label_seqs)
    hospitals = by_hospital(label_seqs, probability_seqs, hospital_names(split), threshold)
    return overall, hospitals


def main() -> None:
    means = training_means()
    print("loading causal window features", flush=True)
    separatrix = {split: causal_separatrix(split, means) for split in ("train", "dev", "test")}
    labs = {split: causal_labs(split, means) for split in ("train", "dev", "test")}
    norm = np.load(NORM)
    mu = np.asarray(norm["mu"], dtype=np.float32)
    sd = np.asarray(norm["sd"], dtype=np.float32)
    keep = np.asarray(norm["keep"], dtype=np.int64)
    print(f"kept {keep.size} columns", flush=True)
    _, _, offsets = load_raw("train")
    original = flat_target(0)
    dev_labels = labels_of("dev")
    candidates = []
    for hours in SHIFTS:
        target = flat_target(hours)
        added = int((target > original).sum())
        print(f"\nshift {hours}h  added positive hours {added}", flush=True)
        models = fit(separatrix["train"], labs["train"], mu, sd, target, offsets, keep)
        dev_probs = probabilities(models, keep, mu, sd, separatrix["dev"], labs["dev"], "dev")
        threshold, utility = choose_threshold(dev_labels, dev_probs)
        print(f"shift {hours}h  dev utility {utility:.4f}  threshold {threshold:.3f}", flush=True)
        folder = RUN / f"shift_{hours}"
        folder.mkdir(parents=True, exist_ok=True)
        for index, model in enumerate(models):
            model.save_model(folder / f"fold_{index}.json")
        candidates.append(
            {
                "hours": hours,
                "added_positive_hours": added,
                "threshold": float(threshold),
                "dev_utility": float(utility),
                "models": models,
                "dev_probs": dev_probs,
            }
        )
    winner = max(candidates, key=lambda row: (row["dev_utility"], -row["hours"]))
    print(f"\nselected shift {winner['hours']}h on dev utility {winner['dev_utility']:.4f}", flush=True)
    scored = {}
    hospitals = {}
    for split in ("dev", "test", "train"):
        if split == "dev":
            probs = winner["dev_probs"]
        else:
            probs = probabilities(
                winner["models"], keep, mu, sd, separatrix[split], labs[split], split
            )
        overall, sites = score(labels_of(split), probs, winner["threshold"], split)
        scored[split] = overall
        hospitals[split] = sites
        print_scores(f"shift {winner['hours']}h {split}", overall, sites)
    payload = {
        "model": "causal window trees, training labels shifted earlier, scored on original labels",
        "kept_columns": int(keep.size),
        "shifts": [
            {
                "hours": row["hours"],
                "added_positive_hours": row["added_positive_hours"],
                "dev_utility": row["dev_utility"],
                "threshold": row["threshold"],
            }
            for row in candidates
        ],
        "selected_hours": winner["hours"],
        "threshold": winner["threshold"],
        "train": scored["train"],
        "dev": scored["dev"],
        "test": scored["test"],
        "hospitals": hospitals,
        "unshifted_window_trees_dev_utility": REFERENCE_DEV,
        "unshifted_window_trees_test_utility": REFERENCE_TEST,
    }
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"test {scored['test']['utility']:.4f}", flush=True)
    print(f"wrote {RUN / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
