"""Coordinate-ascent simplex optimization on aligned 5-fold OOF and dev sets.

Fixes two limitations of blend_oof.py:
  1. Includes aligned 5-fold patient-CV undersampled XGBoost classifiers
     (bagged_clf_window and bagged_clf_combined) in the OOF set so the
     zero-dev-tuning ensemble has the classifier diversity that helps Hospital B.
  2. Replaces sparse high-dimensional random Dirichlet draws with pairwise
     simplex coordinate ascent from multiple starts.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from blend_oof import fast_best_cutoff, load_npz
from blend_signature import blend_columns, standardize
from ensemble_causal import load_one, utility_tables
from improve import rows_from_flat, score_rows
from train_lstm import hospital_names, print_scores
from train_winners import SEED
from winner_data import labels_of

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "oof_refined"
PREV_CHAMPION_DEV = 0.4191444518168693
PREV_CHAMPION_TEST = 0.43428648225593547


def coordinate_ascent_simplex(
    member_names: tuple[str, ...],
    cols: list[np.ndarray],
    gain: np.ndarray,
    denom: float,
    seed: int,
    extra_starts: list[np.ndarray] | None = None,
    n_random: int = 400,
) -> dict:
    m = len(member_names)
    rng = np.random.default_rng(seed)

    starts = [np.eye(m)[i] for i in range(m)]
    starts.append(np.full(m, 1.0 / m))
    if extra_starts:
        starts.extend(extra_starts)

    # Evaluate random starts quickly and take top 4 as additional polish seeds
    scored_rand = []
    for _ in range(n_random):
        w = rng.dirichlet(np.ones(m))
        flat = blend_columns(cols, w)
        cut, u = fast_best_cutoff(flat, gain, denom)
        scored_rand.append((u, cut, w))
    scored_rand.sort(key=lambda x: -x[0])
    for _, _, w in scored_rand[:4]:
        starts.append(w)

    # Deduplicate / keep top 6 starts overall to polish
    init_evals = []
    for w in starts:
        w = np.asarray(w, dtype=np.float64)
        w = np.maximum(w, 0.0)
        w = w / w.sum()
        flat = blend_columns(cols, w)
        cut, u = fast_best_cutoff(flat, gain, denom)
        init_evals.append((u, cut, w))
    init_evals.sort(key=lambda x: -x[0])

    best_u, best_cut, best_w = init_evals[0]
    for start_u, start_cut, start_w in init_evals[:5]:
        w = start_w.copy()
        u = start_u
        cut = start_cut
        flat = blend_columns(cols, w)
        for step in (0.10, 0.05, 0.02, 0.01):
            improved = True
            while improved:
                improved = False
                best_move = None
                for i in range(m):
                    for j in range(m):
                        if i == j or w[j] <= 1e-9:
                            continue
                        delta = min(step, w[j])
                        cand_flat = flat + delta * (cols[i] - cols[j])
                        c_cut, c_u = fast_best_cutoff(cand_flat, gain, denom)
                        if c_u > u + 1e-7:
                            u = c_u
                            cut = c_cut
                            best_move = (i, j, delta, cand_flat)
                if best_move is not None:
                    i, j, delta, new_flat = best_move
                    w[i] += delta
                    w[j] -= delta
                    flat = new_flat
                    improved = True
        if u > best_u:
            best_u, best_cut, best_w = u, cut, w.copy()

    return {
        "weights": {name: float(val) for name, val in zip(member_names, best_w)},
        "threshold": float(best_cut),
        "utility": float(best_u),
    }


def main() -> None:
    labels = {split: labels_of(split) for split in ("train", "dev", "test")}
    oof_pos, oof_neg, _, oof_denom = utility_tables(labels["train"])
    oof_gain = oof_pos - oof_neg
    dev_pos, dev_neg, _, dev_denom = utility_tables(labels["dev"])
    dev_gain = dev_pos - dev_neg

    bank = {
        "bagged_combined": load_npz(ROOT / "runs" / "bagged_utility" / "bagged_combined.npz"),
        "bagged_signature": load_npz(ROOT / "runs" / "bagged_utility" / "bagged_signature.npz"),
        "bagged_window_utility": load_npz(ROOT / "runs" / "bagged_utility" / "bagged_window_utility.npz"),
        "bagged_xgb_combined": load_npz(ROOT / "runs" / "bagged_xgb" / "bagged_xgb_combined.npz"),
        "bagged_clf_window": load_npz(ROOT / "runs" / "bagged_clf" / "bagged_clf_window.npz"),
        "bagged_clf_combined": load_npz(ROOT / "runs" / "bagged_clf" / "bagged_clf_combined.npz"),
        "bagged_cnn": load_npz(ROOT / "runs" / "bagged_seq" / "bagged_cnn.npz"),
        "bagged_lstm": load_npz(ROOT / "runs" / "bagged_seq" / "bagged_lstm.npz"),
    }
    trees_old = load_one("trees")
    cnn_old = load_one("cnn")
    bank["trees"] = {"dev": trees_old["dev_flat"], "test": trees_old["test_flat"]}
    bank["cnn"] = {"dev": cnn_old["dev_flat"], "test": cnn_old["test_flat"]}

    results = {
        "previous_champion_dev": PREV_CHAMPION_DEV,
        "previous_champion_test": PREV_CHAMPION_TEST,
        "oof_fitted": {},
        "dev_fitted": {},
    }

    # 1. Pure OOF-fitted coordinate-ascent blend across ALL 8 aligned OOF families
    oof_members = (
        "bagged_combined",
        "bagged_xgb_combined",
        "bagged_clf_combined",
        "bagged_clf_window",
        "bagged_signature",
        "bagged_window_utility",
        "bagged_cnn",
        "bagged_lstm",
    )
    oof_scaled = {"oof": {}, "dev": {}, "test": {}}
    for m in oof_members:
        oof_scaled["oof"][m], _, _ = standardize(bank[m]["oof"], bank[m]["oof"])
        oof_scaled["dev"][m], _, _ = standardize(bank[m]["oof"], bank[m]["dev"])
        oof_scaled["test"][m], _, _ = standardize(bank[m]["oof"], bank[m]["test"])

    best_oof = coordinate_ascent_simplex(
        oof_members, [oof_scaled["oof"][m] for m in oof_members], oof_gain, oof_denom, SEED
    )
    w_oof = np.array([best_oof["weights"][m] for m in oof_members], dtype=np.float64)
    dev_flat_oof = blend_columns([oof_scaled["dev"][m] for m in oof_members], w_oof)
    test_flat_oof = blend_columns([oof_scaled["test"][m] for m in oof_members], w_oof)

    dm, ds = score_rows(labels["dev"], rows_from_flat(dev_flat_oof, labels["dev"]), hospital_names("dev"), best_oof["threshold"])
    tm, ts = score_rows(labels["test"], rows_from_flat(test_flat_oof, labels["test"]), hospital_names("test"), best_oof["threshold"])
    print(
        f"\n[OOF-fitted 8-family + OOF cutoff] oof {best_oof['utility']:.4f}  dev {dm['utility']:.4f}  test {tm['utility']:.4f}\n  "
        + " ".join(f"{m}={wt:.2f}" for m, wt in best_oof["weights"].items() if wt > 0.005),
        flush=True,
    )
    print_scores("oof_refined_strict test", tm, ts)
    results["oof_fitted"]["strict_oof_cutoff"] = {
        "members": list(oof_members),
        "selected": best_oof,
        "dev": dm,
        "test": tm,
        "hospitals": {"dev": ds, "test": ts},
    }

    # 1b. Same OOF weights, re-tune only single scalar cutoff on dev
    dev_cut, _ = fast_best_cutoff(dev_flat_oof, dev_gain, dev_denom)
    dm2, ds2 = score_rows(labels["dev"], rows_from_flat(dev_flat_oof, labels["dev"]), hospital_names("dev"), dev_cut)
    tm2, ts2 = score_rows(labels["test"], rows_from_flat(test_flat_oof, labels["test"]), hospital_names("test"), dev_cut)
    print(f"\n[OOF-fitted 8-family + dev cutoff] dev {dm2['utility']:.4f}  test {tm2['utility']:.4f}  cut {dev_cut:.4f}", flush=True)
    print_scores("oof_refined_dev_cutoff test", tm2, ts2)
    results["oof_fitted"]["dev_cutoff"] = {
        "members": list(oof_members),
        "weights": best_oof["weights"],
        "threshold": float(dev_cut),
        "dev": dm2,
        "test": tm2,
        "hospitals": {"dev": ds2, "test": ts2},
    }

    # 2. Dev-fitted coordinate-ascent blend seeded from the previous champion + new models
    # Keep a clean compact set (all 5 previous champion members + bagged_xgb_combined + bagged_clf_combined + bagged_cnn)
    dev_members = (
        "bagged_combined",
        "bagged_signature",
        "bagged_window_utility",
        "trees",
        "cnn",
        "bagged_xgb_combined",
        "bagged_clf_combined",
        "bagged_cnn",
    )
    champ_start = np.array([0.368, 0.161, 0.060, 0.212, 0.199, 0.0, 0.0, 0.0], dtype=np.float64)
    dev_scaled = {"dev": {}, "test": {}}
    for m in dev_members:
        dev_scaled["dev"][m], _, _ = standardize(bank[m]["dev"], bank[m]["dev"])
        dev_scaled["test"][m], _, _ = standardize(bank[m]["dev"], bank[m]["test"])

    best_dev = coordinate_ascent_simplex(
        dev_members,
        [dev_scaled["dev"][m] for m in dev_members],
        dev_gain,
        dev_denom,
        SEED,
        extra_starts=[champ_start],
    )
    w_dev = np.array([best_dev["weights"][m] for m in dev_members], dtype=np.float64)
    dev_flat = blend_columns([dev_scaled["dev"][m] for m in dev_members], w_dev)
    test_flat = blend_columns([dev_scaled["test"][m] for m in dev_members], w_dev)
    dm3, ds3 = score_rows(labels["dev"], rows_from_flat(dev_flat, labels["dev"]), hospital_names("dev"), best_dev["threshold"])
    tm3, ts3 = score_rows(labels["test"], rows_from_flat(test_flat, labels["test"]), hospital_names("test"), best_dev["threshold"])
    print(
        f"\n[dev-fitted coordinate ascent] dev {dm3['utility']:.4f}  test {tm3['utility']:.4f}\n  "
        + " ".join(f"{m}={wt:.2f}" for m, wt in best_dev["weights"].items() if wt > 0.005),
        flush=True,
    )
    print_scores("dev_refined test", tm3, ts3)
    results["dev_fitted"]["champion_plus_new"] = {
        "members": list(dev_members),
        "selected": best_dev,
        "dev": dm3,
        "test": tm3,
        "hospitals": {"dev": ds3, "test": ts3},
    }

    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {RUN / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
