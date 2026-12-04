"""5-fold patient-level CV bagged, regularized LightGBM utility regressors.

Replaces the single unregularized Signature regressor (which overfit train
AUPRC 0.313 vs dev 0.120) with three 5-fold patient-CV bagged models, each
early-stopped on its held-out training patient fold:
  1. bagged_signature:       1,147 Signature features
  2. bagged_window_utility:  229 causal window features
  3. bagged_combined:        1,147 Signature + 229 causal window features

Also fits a dev-selected simplex blend combining the bagged models with the
regularized CNN (and optionally the undersampled window trees). Each completed
step is cached to runs/bagged_utility/ so the run is resumable.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
from lightgbm import LGBMRegressor, early_stopping
from sklearn.model_selection import StratifiedKFold

from blend_signature import best_cutoff, blend_columns, load_scores, standardize, weight_grid
from dataset import PROCESSED
from ensemble_causal import load_one, utility_tables
from improve import rows_from_flat, score_rows, tree_features
from train_lstm import hospital_names, print_scores
from train_winners import SEED, utility_target
from winner_data import labels_of, load_raw, training_means

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "bagged_utility"
TREES = ROOT / "runs" / "separatrix_causal"
CHAMPION_DEV = 0.4154022091253276
CHAMPION_TEST = 0.42963009810819663
N_FOLDS = 5


def patient_strata() -> tuple[np.ndarray, np.ndarray]:
    _, labels, offsets = load_raw("train")
    hospitals = hospital_names("train")
    n_patients = offsets.size - 1
    strata = np.zeros(n_patients, dtype=np.int32)
    for i, (a, b) in enumerate(zip(offsets[:-1], offsets[1:])):
        septic = 1 if np.any(labels[int(a) : int(b)]) else 0
        hosp = 1 if hospitals[i] == "A" else 0
        strata[i] = 2 * hosp + septic
    return offsets, strata


def hour_indices(patient_ids: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    return np.concatenate([np.arange(int(offsets[i]), int(offsets[i + 1]), dtype=np.int64) for i in patient_ids])


def load_metrics() -> dict:
    path = RUN / "metrics.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "folds": N_FOLDS,
        "champion_dev_utility": CHAMPION_DEV,
        "champion_test_utility": CHAMPION_TEST,
        "models": {},
        "blends": {},
    }


def save_metrics(payload: dict) -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_flat(path: Path, scores: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: v.astype(np.float32) for k, v in scores.items()})


def load_flat(path: Path) -> dict[str, np.ndarray]:
    stored = np.load(path)
    return {k: stored[k].astype(np.float64) for k in stored.files}


def predict_chunked(model, matrix, chunk: int = 100_000) -> np.ndarray:
    out = np.empty(matrix.shape[0], dtype=np.float64)
    for start in range(0, matrix.shape[0], chunk):
        stop = min(matrix.shape[0], start + chunk)
        out[start:stop] = model.predict(np.asarray(matrix[start:stop], dtype=np.float32))
    return out


def predict_combined_chunked(model, sig, win, chunk: int = 100_000) -> np.ndarray:
    out = np.empty(sig.shape[0], dtype=np.float64)
    for start in range(0, sig.shape[0], chunk):
        stop = min(sig.shape[0], start + chunk)
        block = np.concatenate(
            [np.asarray(sig[start:stop], dtype=np.float32), np.asarray(win[start:stop], dtype=np.float32)],
            axis=1,
        )
        out[start:stop] = model.predict(block)
    return out


def build_combined_rows(sig, win, index: np.ndarray) -> np.ndarray:
    out = np.empty((index.size, sig.shape[1] + win.shape[1]), dtype=np.float32)
    step = 150_000
    for start in range(0, index.size, step):
        stop = min(index.size, start + step)
        idx = index[start:stop]
        out[start:stop, : sig.shape[1]] = sig[idx]
        out[start:stop, sig.shape[1] :] = win[idx]
    return out


def build_single_rows(mat, index: np.ndarray) -> np.ndarray:
    out = np.empty((index.size, mat.shape[1]), dtype=np.float32)
    step = 150_000
    for start in range(0, index.size, step):
        stop = min(index.size, start + step)
        out[start:stop] = mat[index[start:stop]]
    return out


def run_bagged(
    name: str,
    kind: str,
    sig_splits: dict,
    win_splits: dict,
    y_train: np.ndarray,
    offsets: np.ndarray,
    strata: np.ndarray,
    labels: dict,
    dev_tables,
    colsample: float,
) -> tuple[dict, dict[str, np.ndarray]]:
    cache = RUN / f"{name}.npz"
    print(f"\n=== {name} ({N_FOLDS}-fold patient CV) ===", flush=True)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    patients = np.arange(strata.size)
    oof = np.zeros(y_train.shape[0], dtype=np.float64)
    dev_pred = np.zeros(labels["dev_hours"], dtype=np.float64)
    test_pred = np.zeros(labels["test_hours"], dtype=np.float64)
    iterations = []

    for fold, (tr_p, va_p) in enumerate(skf.split(patients, strata)):
        tr_idx = hour_indices(tr_p, offsets)
        va_idx = hour_indices(va_p, offsets)
        if kind == "signature":
            x_tr = build_single_rows(sig_splits["train"], tr_idx)
            x_va = build_single_rows(sig_splits["train"], va_idx)
        elif kind == "window":
            x_tr = build_single_rows(win_splits["train"], tr_idx)
            x_va = build_single_rows(win_splits["train"], va_idx)
        else:
            x_tr = build_combined_rows(sig_splits["train"], win_splits["train"], tr_idx)
            x_va = build_combined_rows(sig_splits["train"], win_splits["train"], va_idx)

        model = LGBMRegressor(
            n_estimators=500,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=400,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=colsample,
            reg_alpha=1.0,
            reg_lambda=5.0,
            n_jobs=8,
            verbose=-1,
            random_state=SEED + fold,
        )
        model.fit(
            x_tr,
            y_train[tr_idx],
            eval_set=[(x_va, y_train[va_idx])],
            callbacks=[early_stopping(40, verbose=False)],
        )
        best_it = int(model.best_iteration_ or model.n_estimators)
        iterations.append(best_it)
        oof[va_idx] = model.predict(x_va)
        del x_tr, x_va
        gc.collect()

        if kind == "signature":
            dev_pred += predict_chunked(model, sig_splits["dev"]) / N_FOLDS
            test_pred += predict_chunked(model, sig_splits["test"]) / N_FOLDS
        elif kind == "window":
            dev_pred += predict_chunked(model, win_splits["dev"]) / N_FOLDS
            test_pred += predict_chunked(model, win_splits["test"]) / N_FOLDS
        else:
            dev_pred += predict_combined_chunked(model, sig_splits["dev"], win_splits["dev"]) / N_FOLDS
            test_pred += predict_combined_chunked(model, sig_splits["test"], win_splits["test"]) / N_FOLDS

        fold_dir = RUN / name
        fold_dir.mkdir(parents=True, exist_ok=True)
        model.booster_.save_model(str(fold_dir / f"fold_{fold}.txt"))
        print(f"  fold {fold + 1}/{N_FOLDS}  best_iter {best_it}", flush=True)
        del model
        gc.collect()

    scores = {"oof": oof, "dev": dev_pred, "test": test_pred}
    save_flat(cache, scores)

    positive, negative, inaction, denom = dev_tables
    cutoff, _dev_u = best_cutoff(dev_pred, positive, negative, inaction, denom)
    dev_m, dev_s = score_rows(labels["dev"], rows_from_flat(dev_pred, labels["dev"]), hospital_names("dev"), cutoff)
    test_m, test_s = score_rows(labels["test"], rows_from_flat(test_pred, labels["test"]), hospital_names("test"), cutoff)
    oof_m, oof_s = score_rows(labels["train"], rows_from_flat(oof, labels["train"]), hospital_names("train"), cutoff)
    print_scores(f"{name} oof-train", oof_m, oof_s)
    print_scores(f"{name} dev", dev_m, dev_s)
    print_scores(f"{name} test", test_m, test_s)
    record = {
        "iterations": iterations,
        "mean_iteration": float(np.mean(iterations)),
        "threshold": float(cutoff),
        "oof_train": oof_m,
        "dev": dev_m,
        "test": test_m,
        "hospitals": {"oof_train": oof_s, "dev": dev_s, "test": test_s},
    }
    return record, scores


def eval_blend(name: str, member_names: tuple[str, ...], bank: dict, labels: dict, dev_tables) -> dict:
    positive, negative, inaction, denom = dev_tables
    scaled = {"dev": {}, "test": {}}
    for m in member_names:
        scaled["dev"][m], _, _ = standardize(bank[m]["dev"], bank[m]["dev"])
        scaled["test"][m], _, _ = standardize(bank[m]["dev"], bank[m]["test"])
    rng = np.random.default_rng(SEED)
    best = None
    for weights in weight_grid(member_names, rng):
        flat = blend_columns([scaled["dev"][m] for m in member_names], weights)
        cutoff, utility = best_cutoff(flat, positive, negative, inaction, denom)
        if best is None or utility > best["dev_utility"]:
            best = {
                "weights": {m: float(w) for m, w in zip(member_names, weights)},
                "threshold": float(cutoff),
                "dev_utility": float(utility),
            }
    chosen = np.array([best["weights"][m] for m in member_names], dtype=np.float64)
    dev_flat = blend_columns([scaled["dev"][m] for m in member_names], chosen)
    test_flat = blend_columns([scaled["test"][m] for m in member_names], chosen)
    dev_m, dev_s = score_rows(labels["dev"], rows_from_flat(dev_flat, labels["dev"]), hospital_names("dev"), best["threshold"])
    test_m, test_s = score_rows(labels["test"], rows_from_flat(test_flat, labels["test"]), hospital_names("test"), best["threshold"])
    print(
        f"\nblend {name}  dev {dev_m['utility']:.4f}  test {test_m['utility']:.4f}  "
        + " ".join(f"{m}={w:.2f}" for m, w in best["weights"].items()),
        flush=True,
    )
    print_scores(f"blend {name} test", test_m, test_s)
    return {
        "members": list(member_names),
        "selected": best,
        "dev": dev_m,
        "test": test_m,
        "hospitals": {"dev": dev_s, "test": test_s},
    }


def main() -> None:
    payload = load_metrics()
    offsets, strata = patient_strata()
    y_train = utility_target("train")
    labels = {split: labels_of(split) for split in ("train", "dev", "test")}
    labels["dev_hours"] = int(sum(len(row) for row in labels["dev"]))
    labels["test_hours"] = int(sum(len(row) for row in labels["test"]))
    dev_tables = utility_tables(labels["dev"])

    sig_splits = {split: np.load(PROCESSED / f"sig_{split}.npy", mmap_mode="r") for split in ("train", "dev", "test")}
    means = training_means()
    norm = np.load(TREES / "norm.npz")
    keep = norm["keep"].astype(int)
    win_splits = None

    specs = [
        ("bagged_signature", "signature", 0.30),
        ("bagged_window_utility", "window", 0.40),
        ("bagged_combined", "combined", 0.25),
    ]
    bank = {}
    for name, kind, colsample in specs:
        cache = RUN / f"{name}.npz"
        if name in payload["models"] and cache.exists():
            print(f"loaded cached {name}", flush=True)
            bank[name] = load_flat(cache)
            continue
        if kind in ("window", "combined") and win_splits is None:
            print("loading standardized 229 causal window features", flush=True)
            win_splits = {
                split: tree_features(split, means, norm["mu"], norm["sd"], keep) for split in ("train", "dev", "test")
            }
        record, scores = run_bagged(
            name, kind, sig_splits, win_splits, y_train, offsets, strata, labels, dev_tables, colsample
        )
        payload["models"][name] = record
        bank[name] = scores
        save_metrics(payload)

    # Load existing models for clean dev-selected blends
    trees_old = load_one("trees")
    cnn_old = load_one("cnn")
    bank["trees"] = {"dev": trees_old["dev_flat"], "test": trees_old["test_flat"]}
    bank["cnn"] = {"dev": cnn_old["dev_flat"], "test": cnn_old["test_flat"]}

    blend_specs = {
        "bagged_sig_trees_cnn": ("bagged_signature", "trees", "cnn"),
        "bagged_sig_winutil_cnn": ("bagged_signature", "bagged_window_utility", "cnn"),
        "bagged_combined_trees_cnn": ("bagged_combined", "trees", "cnn"),
        "bagged_all_trees_cnn": ("bagged_signature", "bagged_window_utility", "bagged_combined", "trees", "cnn"),
    }
    for bname, members in blend_specs.items():
        payload["blends"][bname] = eval_blend(bname, members, bank, labels, dev_tables)
        save_metrics(payload)

    print(f"\nwrote {RUN / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
