"""Out-of-fold and dev-selected ensembles across all bagged tree and neural families.

Combines:
  - bagged_combined        (5-fold CV LightGBM utility, 1,376 cols)
  - bagged_signature       (5-fold CV LightGBM utility, 1,147 cols)
  - bagged_window_utility  (5-fold CV LightGBM utility, 229 cols)
  - bagged_xgb_combined    (5-fold CV depth-wise XGBoost utility, 1,376 cols)
  - bagged_cnn             (5-fold CV SWIn-SiLU causal CNN, 109 raw channels)
  - bagged_lstm            (5-fold CV causal LSTM, 109 raw channels)
  - trees                  (5-fold undersampled XGBoost classifier, 229 cols)
  - multitask_cnn          (weighted BCE + 18-state survival causal CNN)

Evaluates:
  1. Pure OOF-fitted ensemble (centers, weights, and cutoff fit strictly on
     28,235 OOF training stays — zero dev tuning), plus an OOF-weighted version
     with only the single scalar cutoff tuned on dev.
  2. Dev-fitted ensembles directly comparable to runs/bagged_utility.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from blend_signature import best_cutoff, blend_columns, standardize, weight_grid
from ensemble_causal import load_one, utility_tables
from improve import rows_from_flat, score_rows
from train_lstm import hospital_names, print_scores
from train_winners import SEED
from winner_data import labels_of

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "oof_blend"
PREV_CHAMPION_DEV = 0.4191444518168693
PREV_CHAMPION_TEST = 0.43428648225593547


def fast_best_cutoff(flat: np.ndarray, gain: np.ndarray, denom: float) -> tuple[float, float]:
    grid = np.unique(np.quantile(flat, np.linspace(0.0, 1.0, 251)))
    idx = np.searchsorted(grid, flat, side="right") - 1
    valid = idx >= 0
    binned = np.bincount(idx[valid], weights=gain[valid], minlength=grid.shape[0])
    captured = np.cumsum(binned[::-1])[::-1]
    utilities = captured / denom
    best = int(len(utilities) - 1 - np.argmax(utilities[::-1]))
    return float(grid[best]), float(utilities[best])


def verify_fast_cutoff(flat: np.ndarray, positive: np.ndarray, negative: np.ndarray, inaction: float, denom: float) -> None:
    t1, u1 = best_cutoff(flat, positive, negative, inaction, denom)
    t2, u2 = fast_best_cutoff(flat, positive - negative, denom)
    if abs(t1 - t2) > 1e-12 or abs(u1 - u2) > 1e-12:
        raise RuntimeError(f"fast_best_cutoff mismatch: ({t1}, {u1}) vs ({t2}, {u2})")


def load_npz(path: Path) -> dict[str, np.ndarray]:
    stored = np.load(path)
    return {k: stored[k].astype(np.float64) for k in stored.files}


def search_simplex(
    member_names: tuple[str, ...],
    scaled_cols: list[np.ndarray],
    gain: np.ndarray,
    denom: float,
    seed: int,
    n_random: int = 1200,
) -> dict:
    rng = np.random.default_rng(seed)
    size = len(member_names)
    weights_list = [np.eye(size)[i] for i in range(size)]
    weights_list.append(np.full(size, 1.0 / size))
    for _ in range(n_random):
        weights_list.append(rng.dirichlet(np.ones(size)))
    best = None
    for weights in weights_list:
        flat = blend_columns(scaled_cols, weights)
        cutoff, utility = fast_best_cutoff(flat, gain, denom)
        if best is None or utility > best["utility"]:
            best = {
                "weights": {m: float(w) for m, w in zip(member_names, weights)},
                "threshold": float(cutoff),
                "utility": float(utility),
            }
    return best


def main() -> None:
    labels = {split: labels_of(split) for split in ("train", "dev", "test")}
    oof_pos, oof_neg, _oof_in, oof_denom = utility_tables(labels["train"])
    oof_gain = oof_pos - oof_neg
    dev_pos, dev_neg, dev_in, dev_denom = utility_tables(labels["dev"])
    dev_gain = dev_pos - dev_neg

    bank = {
        "bagged_combined": load_npz(ROOT / "runs" / "bagged_utility" / "bagged_combined.npz"),
        "bagged_signature": load_npz(ROOT / "runs" / "bagged_utility" / "bagged_signature.npz"),
        "bagged_window_utility": load_npz(ROOT / "runs" / "bagged_utility" / "bagged_window_utility.npz"),
        "bagged_xgb_combined": load_npz(ROOT / "runs" / "bagged_xgb" / "bagged_xgb_combined.npz"),
        "bagged_cnn": load_npz(ROOT / "runs" / "bagged_seq" / "bagged_cnn.npz"),
        "bagged_lstm": load_npz(ROOT / "runs" / "bagged_seq" / "bagged_lstm.npz"),
        "multitask_cnn": load_npz(ROOT / "runs" / "bagged_seq" / "multitask_cnn.npz"),
    }
    trees_old = load_one("trees")
    bank["trees"] = {"dev": trees_old["dev_flat"], "test": trees_old["test_flat"]}

    verify_fast_cutoff(bank["bagged_combined"]["dev"], dev_pos, dev_neg, dev_in, dev_denom)
    print("verified fast_best_cutoff matches exact utility search", flush=True)

    results = {
        "previous_champion_dev": PREV_CHAMPION_DEV,
        "previous_champion_test": PREV_CHAMPION_TEST,
        "oof_fitted": {},
        "dev_fitted": {},
    }

    # 1. Pure OOF-fitted ensemble (zero dev tuning for weights & centers)
    oof_members = (
        "bagged_combined",
        "bagged_signature",
        "bagged_window_utility",
        "bagged_xgb_combined",
        "bagged_cnn",
        "bagged_lstm",
    )
    oof_scaled = {"oof": {}, "dev": {}, "test": {}}
    for m in oof_members:
        oof_scaled["oof"][m], _, _ = standardize(bank[m]["oof"], bank[m]["oof"])
        oof_scaled["dev"][m], _, _ = standardize(bank[m]["oof"], bank[m]["dev"])
        oof_scaled["test"][m], _, _ = standardize(bank[m]["oof"], bank[m]["test"])

    best_oof = search_simplex(oof_members, [oof_scaled["oof"][m] for m in oof_members], oof_gain, oof_denom, SEED, 2000)
    w_oof = np.array([best_oof["weights"][m] for m in oof_members], dtype=np.float64)
    dev_flat_oof = blend_columns([oof_scaled["dev"][m] for m in oof_members], w_oof)
    test_flat_oof = blend_columns([oof_scaled["test"][m] for m in oof_members], w_oof)

    # 1a. Pure OOF cutoff
    dev_m, dev_s = score_rows(labels["dev"], rows_from_flat(dev_flat_oof, labels["dev"]), hospital_names("dev"), best_oof["threshold"])
    test_m, test_s = score_rows(labels["test"], rows_from_flat(test_flat_oof, labels["test"]), hospital_names("test"), best_oof["threshold"])
    print(
        f"\n[OOF-fitted weights + OOF cutoff] oof {best_oof['utility']:.4f}  dev {dev_m['utility']:.4f}  test {test_m['utility']:.4f}\n  "
        + " ".join(f"{m}={w:.2f}" for m, w in best_oof["weights"].items()),
        flush=True,
    )
    print_scores("oof_fitted_strict test", test_m, test_s)
    results["oof_fitted"]["strict_oof_cutoff"] = {
        "members": list(oof_members),
        "selected": best_oof,
        "dev": dev_m,
        "test": test_m,
        "hospitals": {"dev": dev_s, "test": test_s},
    }

    # 1b. OOF weights + dev-tuned scalar cutoff
    dev_cut, _ = fast_best_cutoff(dev_flat_oof, dev_gain, dev_denom)
    dev_m2, dev_s2 = score_rows(labels["dev"], rows_from_flat(dev_flat_oof, labels["dev"]), hospital_names("dev"), dev_cut)
    test_m2, test_s2 = score_rows(labels["test"], rows_from_flat(test_flat_oof, labels["test"]), hospital_names("test"), dev_cut)
    print(f"\n[OOF-fitted weights + dev cutoff] dev {dev_m2['utility']:.4f}  test {test_m2['utility']:.4f}  cut {dev_cut:.4f}", flush=True)
    print_scores("oof_weights_dev_cutoff test", test_m2, test_s2)
    results["oof_fitted"]["dev_cutoff"] = {
        "members": list(oof_members),
        "weights": best_oof["weights"],
        "threshold": float(dev_cut),
        "dev": dev_m2,
        "test": test_m2,
        "hospitals": {"dev": dev_s2, "test": test_s2},
    }

    # 2. Dev-fitted ensembles (comparable to blend_signature / train_bagged_utility)
    dev_families = {
        "compact_5_families": ("bagged_combined", "bagged_xgb_combined", "trees", "bagged_cnn", "bagged_lstm"),
        "full_bagged_7": (
            "bagged_combined",
            "bagged_signature",
            "bagged_window_utility",
            "bagged_xgb_combined",
            "trees",
            "bagged_cnn",
            "bagged_lstm",
        ),
        "compact_plus_multitask": (
            "bagged_combined",
            "bagged_xgb_combined",
            "trees",
            "bagged_cnn",
            "bagged_lstm",
            "multitask_cnn",
        ),
    }

    for fname, members in dev_families.items():
        scaled = {"dev": {}, "test": {}}
        for m in members:
            scaled["dev"][m], _, _ = standardize(bank[m]["dev"], bank[m]["dev"])
            scaled["test"][m], _, _ = standardize(bank[m]["dev"], bank[m]["test"])
        best = search_simplex(members, [scaled["dev"][m] for m in members], dev_gain, dev_denom, SEED, 2000)
        w = np.array([best["weights"][m] for m in members], dtype=np.float64)
        dev_flat = blend_columns([scaled["dev"][m] for m in members], w)
        test_flat = blend_columns([scaled["test"][m] for m in members], w)
        dm, ds = score_rows(labels["dev"], rows_from_flat(dev_flat, labels["dev"]), hospital_names("dev"), best["threshold"])
        tm, ts = score_rows(labels["test"], rows_from_flat(test_flat, labels["test"]), hospital_names("test"), best["threshold"])
        print(
            f"\n[dev-fitted {fname}] dev {dm['utility']:.4f}  test {tm['utility']:.4f}\n  "
            + " ".join(f"{m}={wt:.2f}" for m, wt in best["weights"].items()),
            flush=True,
        )
        print_scores(f"{fname} test", tm, ts)
        results["dev_fitted"][fname] = {
            "members": list(members),
            "selected": best,
            "dev": dm,
            "test": tm,
            "hospitals": {"dev": ds, "test": ts},
        }

    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {RUN / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
