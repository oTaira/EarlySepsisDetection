"""5-fold patient-CV undersampled XGBoost classifiers on window and combined features.

Earlier blends showed that keeping an undersampled XGBoost classifier alongside
utility regressors and the CNN substantially helps Hospital B (+0.016 utility),
but that classifier was only trained on the 229 window features and lacked
aligned 5-fold out-of-fold predictions on the training stays.

This script trains two 5-fold patient-CV undersampled XGBoost classifiers using
the exact same stratification as train_bagged_utility.py, train_bagged_xgb.py,
and train_bagged_seq.py:
  1. bagged_clf_window:    229 causal window features
  2. bagged_clf_combined:  1,376 combined features (1,147 Signature + 229 window)

Each fold undersamples quiet hours 1:1 with positive hours on its 4/5 training
patients, early-stops on the held-out fold's full (non-undersampled) AUPRC,
and predicts calibrated out-of-fold, dev, and test probabilities.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from blend_signature import best_cutoff
from dataset import PROCESSED
from ensemble_causal import utility_tables
from improve import rows_from_flat, score_rows, tree_features
from train_bagged_utility import (
    N_FOLDS,
    build_combined_rows,
    build_single_rows,
    hour_indices,
    patient_strata,
    save_flat,
)
from train_lstm import hospital_names, print_scores
from train_winners import SEED, _undersample, flat_labels
from winner_data import labels_of, training_means

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "bagged_clf"
TREES = ROOT / "runs" / "separatrix_causal"


def predict_proba_chunked(model, matrix, chunk: int = 100_000) -> np.ndarray:
    out = np.empty(matrix.shape[0], dtype=np.float64)
    for start in range(0, matrix.shape[0], chunk):
        stop = min(matrix.shape[0], start + chunk)
        out[start:stop] = model.predict_proba(np.asarray(matrix[start:stop], dtype=np.float32))[:, 1]
    return out


def predict_proba_combined_chunked(model, sig, win, chunk: int = 100_000) -> np.ndarray:
    out = np.empty(sig.shape[0], dtype=np.float64)
    for start in range(0, sig.shape[0], chunk):
        stop = min(sig.shape[0], start + chunk)
        block = np.concatenate(
            [np.asarray(sig[start:stop], dtype=np.float32), np.asarray(win[start:stop], dtype=np.float32)],
            axis=1,
        )
        out[start:stop] = model.predict_proba(block)[:, 1]
    return out


def run_one(
    name: str,
    combined: bool,
    sig_splits: dict,
    win_splits: dict,
    y_train: np.ndarray,
    offsets: np.ndarray,
    strata: np.ndarray,
    labels: dict,
    dev_tables,
    colsample: float,
) -> dict:
    print(f"\n=== {name} ({N_FOLDS}-fold patient CV, 1:1 undersampled XGBoost) ===", flush=True)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    rng = np.random.default_rng(SEED)
    patients = np.arange(strata.size)

    oof = np.zeros(y_train.shape[0], dtype=np.float64)
    dev_log = np.zeros(int(sum(len(r) for r in labels["dev"])), dtype=np.float64)
    test_log = np.zeros(int(sum(len(r) for r in labels["test"])), dtype=np.float64)
    iterations = []

    fold_dir = RUN / name
    fold_dir.mkdir(parents=True, exist_ok=True)

    for fold, (tr_p, va_p) in enumerate(skf.split(patients, strata)):
        tr_all = hour_indices(tr_p, offsets)
        tr_idx = _undersample(y_train, tr_all, rng)
        va_idx = hour_indices(va_p, offsets)

        if combined:
            x_tr = build_combined_rows(sig_splits["train"], win_splits["train"], tr_idx)
            x_va = build_combined_rows(sig_splits["train"], win_splits["train"], va_idx)
        else:
            x_tr = build_single_rows(win_splits["train"], tr_idx)
            x_va = build_single_rows(win_splits["train"], va_idx)

        model = XGBClassifier(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.05,
            min_child_weight=50,
            subsample=0.8,
            colsample_bytree=colsample,
            reg_alpha=1.0,
            reg_lambda=5.0,
            tree_method="hist",
            eval_metric="aucpr",
            early_stopping_rounds=40,
            n_jobs=8,
            random_state=SEED + fold,
        )
        model.fit(x_tr, y_train[tr_idx], eval_set=[(x_va, y_train[va_idx])], verbose=False)
        best_it = int(model.best_iteration + 1) if getattr(model, "best_iteration", None) is not None else model.n_estimators
        iterations.append(best_it)

        oof[va_idx] = np.clip(model.predict_proba(x_va)[:, 1], 1e-6, 1.0 - 1e-6)
        del x_tr, x_va
        gc.collect()

        if combined:
            dev_p = np.clip(predict_proba_combined_chunked(model, sig_splits["dev"], win_splits["dev"]), 1e-6, 1.0 - 1e-6)
            test_p = np.clip(predict_proba_combined_chunked(model, sig_splits["test"], win_splits["test"]), 1e-6, 1.0 - 1e-6)
        else:
            dev_p = np.clip(predict_proba_chunked(model, win_splits["dev"]), 1e-6, 1.0 - 1e-6)
            test_p = np.clip(predict_proba_chunked(model, win_splits["test"]), 1e-6, 1.0 - 1e-6)
        # Geometric mean across folds (matching Separatrix)
        dev_log += np.log(dev_p) / N_FOLDS
        test_log += np.log(test_p) / N_FOLDS

        model.save_model(fold_dir / f"fold_{fold}.json")
        print(f"  fold {fold + 1}/{N_FOLDS}  train_rows {tr_idx.size}  best_iter {best_it}", flush=True)
        del model
        gc.collect()

    dev_pred = np.exp(dev_log)
    test_pred = np.exp(test_log)
    save_flat(RUN / f"{name}.npz", {"oof": oof, "dev": dev_pred, "test": test_pred})

    positive, negative, inaction, denom = dev_tables
    cutoff, _ = best_cutoff(dev_pred, positive, negative, inaction, denom)
    oof_m, oof_s = score_rows(labels["train"], rows_from_flat(oof, labels["train"]), hospital_names("train"), cutoff)
    dev_m, dev_s = score_rows(labels["dev"], rows_from_flat(dev_pred, labels["dev"]), hospital_names("dev"), cutoff)
    test_m, test_s = score_rows(labels["test"], rows_from_flat(test_pred, labels["test"]), hospital_names("test"), cutoff)
    print_scores(f"{name} oof-train", oof_m, oof_s)
    print_scores(f"{name} dev", dev_m, dev_s)
    print_scores(f"{name} test", test_m, test_s)
    return {
        "iterations": iterations,
        "mean_iteration": float(np.mean(iterations)),
        "threshold": float(cutoff),
        "oof_train": oof_m,
        "dev": dev_m,
        "test": test_m,
        "hospitals": {"oof_train": oof_s, "dev": dev_s, "test": test_s},
    }


def main() -> None:
    offsets, strata = patient_strata()
    y_train = flat_labels("train")
    labels = {split: labels_of(split) for split in ("train", "dev", "test")}
    dev_tables = utility_tables(labels["dev"])

    sig_splits = {split: np.load(PROCESSED / f"sig_{split}.npy", mmap_mode="r") for split in ("train", "dev", "test")}
    means = training_means()
    norm = np.load(TREES / "norm.npz")
    keep = norm["keep"].astype(int)
    print("loading standardized 229 causal window features", flush=True)
    win_splits = {split: tree_features(split, means, norm["mu"], norm["sd"], keep) for split in ("train", "dev", "test")}

    payload = {"folds": N_FOLDS, "models": {}}
    payload["models"]["bagged_clf_window"] = run_one(
        "bagged_clf_window", False, sig_splits, win_splits, y_train, offsets, strata, labels, dev_tables, 0.50
    )
    payload["models"]["bagged_clf_combined"] = run_one(
        "bagged_clf_combined", True, sig_splits, win_splits, y_train, offsets, strata, labels, dev_tables, 0.30
    )
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {RUN / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
