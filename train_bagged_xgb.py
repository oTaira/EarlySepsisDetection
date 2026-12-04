"""5-fold patient-CV depth-wise XGBoost utility regressor on combined features.

Uses the exact same 5-fold patient stratification and 1,376 combined features
(1,147 Signature + 229 causal window columns) as bagged_combined in
train_bagged_utility.py, giving a second tree geometry (depth-wise XGBoost vs
leaf-wise LightGBM) with aligned out-of-fold predictions on all 28,235 training
stays.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBRegressor

from blend_signature import best_cutoff
from dataset import PROCESSED
from ensemble_causal import utility_tables
from improve import rows_from_flat, score_rows, tree_features
from train_bagged_utility import (
    N_FOLDS,
    build_combined_rows,
    hour_indices,
    patient_strata,
    predict_combined_chunked,
    save_flat,
)
from train_lstm import hospital_names, print_scores
from train_winners import SEED, utility_target
from winner_data import labels_of, training_means

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "bagged_xgb"
TREES = ROOT / "runs" / "separatrix_causal"


def main() -> None:
    offsets, strata = patient_strata()
    y_train = utility_target("train")
    labels = {split: labels_of(split) for split in ("train", "dev", "test")}
    dev_hours = int(sum(len(row) for row in labels["dev"]))
    test_hours = int(sum(len(row) for row in labels["test"]))

    sig_splits = {split: np.load(PROCESSED / f"sig_{split}.npy", mmap_mode="r") for split in ("train", "dev", "test")}
    means = training_means()
    norm = np.load(TREES / "norm.npz")
    keep = norm["keep"].astype(int)
    print("loading standardized 229 causal window features", flush=True)
    win_splits = {split: tree_features(split, means, norm["mu"], norm["sd"], keep) for split in ("train", "dev", "test")}

    print(f"\n=== bagged_xgb_combined ({N_FOLDS}-fold patient CV, depth-wise XGBoost) ===", flush=True)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    patients = np.arange(strata.size)
    oof = np.zeros(y_train.shape[0], dtype=np.float64)
    dev_pred = np.zeros(dev_hours, dtype=np.float64)
    test_pred = np.zeros(test_hours, dtype=np.float64)
    iterations = []

    fold_dir = RUN / "bagged_xgb_combined"
    fold_dir.mkdir(parents=True, exist_ok=True)

    for fold, (tr_p, va_p) in enumerate(skf.split(patients, strata)):
        tr_idx = hour_indices(tr_p, offsets)
        va_idx = hour_indices(va_p, offsets)
        x_tr = build_combined_rows(sig_splits["train"], win_splits["train"], tr_idx)
        x_va = build_combined_rows(sig_splits["train"], win_splits["train"], va_idx)

        model = XGBRegressor(
            n_estimators=600,
            max_depth=5,
            learning_rate=0.03,
            min_child_weight=400,
            subsample=0.8,
            colsample_bytree=0.25,
            reg_alpha=1.0,
            reg_lambda=5.0,
            tree_method="hist",
            grow_policy="depthwise",
            early_stopping_rounds=40,
            n_jobs=8,
            random_state=SEED + fold,
        )
        model.fit(x_tr, y_train[tr_idx], eval_set=[(x_va, y_train[va_idx])], verbose=False)
        best_it = int(model.best_iteration + 1) if getattr(model, "best_iteration", None) is not None else model.n_estimators
        iterations.append(best_it)
        oof[va_idx] = model.predict(x_va)
        del x_tr, x_va
        gc.collect()

        dev_pred += predict_combined_chunked(model, sig_splits["dev"], win_splits["dev"]) / N_FOLDS
        test_pred += predict_combined_chunked(model, sig_splits["test"], win_splits["test"]) / N_FOLDS
        model.save_model(fold_dir / f"fold_{fold}.json")
        print(f"  fold {fold + 1}/{N_FOLDS}  best_iter {best_it}", flush=True)
        del model
        gc.collect()

    save_flat(RUN / "bagged_xgb_combined.npz", {"oof": oof, "dev": dev_pred, "test": test_pred})
    positive, negative, inaction, denom = utility_tables(labels["dev"])
    cutoff, _ = best_cutoff(dev_pred, positive, negative, inaction, denom)
    oof_m, oof_s = score_rows(labels["train"], rows_from_flat(oof, labels["train"]), hospital_names("train"), cutoff)
    dev_m, dev_s = score_rows(labels["dev"], rows_from_flat(dev_pred, labels["dev"]), hospital_names("dev"), cutoff)
    test_m, test_s = score_rows(labels["test"], rows_from_flat(test_pred, labels["test"]), hospital_names("test"), cutoff)
    print_scores("bagged_xgb_combined oof-train", oof_m, oof_s)
    print_scores("bagged_xgb_combined dev", dev_m, dev_s)
    print_scores("bagged_xgb_combined test", test_m, test_s)

    payload = {
        "model": "5-fold patient-CV depth-wise XGBoost utility regressor on 1,376 combined features",
        "folds": N_FOLDS,
        "iterations": iterations,
        "mean_iteration": float(np.mean(iterations)),
        "threshold": float(cutoff),
        "oof_train": oof_m,
        "dev": dev_m,
        "test": test_m,
        "hospitals": {"oof_train": oof_s, "dev": dev_s, "test": test_s},
    }
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {RUN / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
