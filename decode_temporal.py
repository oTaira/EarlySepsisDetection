"""Test causal temporal decoding on the champion blend scores.

The champion blend (Signature + causal window trees + regularized CNN) scores
each hour pointwise. This script evaluates two strictly causal post-processors
on the development set:
  1. Trailing exponential moving average (EMA) over the score stream.
  2. Hysteresis (turn on at a higher cutoff, turn off at a lower cutoff),
     applied to both the raw blend and the best EMA stream.

All parameters are selected on development utility. Test is scored once for
the winning rule.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numba import njit

from blend_signature import SIGNATURE, best_cutoff, blend_columns, load_scores, standardize
from ensemble_causal import load_one, utility_tables
from improve import rows_from_flat, score_alarm
from train_lstm import print_scores
from winner_data import labels_of

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "temporal_decode"
CHAMPION_WEIGHTS = {
    "signature": 0.4729813074925469,
    "trees": 0.31725771795398855,
    "cnn": 0.20976097455346449,
}
CHAMPION_THRESHOLD = 0.5391442216993361
CHAMPION_DEV = 0.4154022091253276
CHAMPION_TEST = 0.42963009810819663
ALPHAS = (1.0, 0.85, 0.70, 0.55, 0.40, 0.30, 0.20, 0.15)


@njit
def apply_ema(flat: np.ndarray, lengths: np.ndarray, alpha: float) -> np.ndarray:
    out = np.empty_like(flat)
    pos = 0
    for i in range(lengths.shape[0]):
        n = int(lengths[i])
        if n == 0:
            continue
        val = flat[pos]
        out[pos] = val
        for j in range(1, n):
            val = alpha * flat[pos + j] + (1.0 - alpha) * val
            out[pos + j] = val
        pos += n
    return out


@njit
def apply_hysteresis(flat: np.ndarray, lengths: np.ndarray, on_cut: float, off_cut: float) -> np.ndarray:
    alarm = np.zeros(flat.shape[0], dtype=np.bool_)
    pos = 0
    for i in range(lengths.shape[0]):
        n = int(lengths[i])
        state = False
        for j in range(n):
            v = flat[pos + j]
            if state:
                if v < off_cut:
                    state = False
            else:
                if v >= on_cut:
                    state = True
            alarm[pos + j] = state
        pos += n
    return alarm


def check_causal() -> None:
    lengths = np.array([10], dtype=np.int64)
    a = np.arange(10, dtype=np.float64)
    b = a.copy()
    b[6:] = 999.0
    if not np.allclose(apply_ema(a, lengths, 0.4)[:6], apply_ema(b, lengths, 0.4)[:6]):
        raise RuntimeError("EMA leaked future hours")
    if not np.array_equal(apply_hysteresis(a, lengths, 4.0, 2.0)[:6], apply_hysteresis(b, lengths, 4.0, 2.0)[:6]):
        raise RuntimeError("hysteresis leaked future hours")


def search_hysteresis(flat, lengths, positive, negative, inaction, denom):
    grid = np.unique(np.quantile(flat, np.linspace(0.60, 0.99, 60)))
    best = None
    for i, on_cut in enumerate(grid):
        for off_cut in grid[: i + 1]:
            alarm = apply_hysteresis(flat, lengths, float(on_cut), float(off_cut))
            utility = float((np.where(alarm, positive, negative).sum() - inaction) / denom)
            if best is None or utility > best["dev_utility"]:
                best = {
                    "on_threshold": float(on_cut),
                    "off_threshold": float(off_cut),
                    "dev_utility": utility,
                }
    return best


def champion_streams():
    parts = {name: load_one(name) for name in ("trees", "cnn")}
    parts["signature"] = load_scores(SIGNATURE / "probabilities.npz")
    names = ("signature", "trees", "cnn")
    weights = np.array([CHAMPION_WEIGHTS[name] for name in names], dtype=np.float64)
    streams = {}
    for split in ("dev", "test"):
        scaled = [standardize(parts[name]["dev_flat"], parts[name][f"{split}_flat"])[0] for name in names]
        streams[split] = blend_columns(scaled, weights)
    return streams, parts


def main() -> None:
    check_causal()
    labels = {split: labels_of(split) for split in ("dev", "test")}
    lengths = {split: np.asarray([len(row) for row in labels[split]], dtype=np.int64) for split in ("dev", "test")}
    positive, negative, inaction, denom = utility_tables(labels["dev"])
    streams, parts = champion_streams()

    raw_dev_alarm = streams["dev"] >= CHAMPION_THRESHOLD
    raw_dev_util = float((np.where(raw_dev_alarm, positive, negative).sum() - inaction) / denom)
    if abs(raw_dev_util - CHAMPION_DEV) > 1e-6:
        raise RuntimeError(f"champion dev mismatch: {raw_dev_util} vs {CHAMPION_DEV}")
    print(f"verified champion dev utility {raw_dev_util:.4f}", flush=True)

    print("\n1. EMA on champion blend", flush=True)
    ema_rows = []
    for alpha in ALPHAS:
        smoothed = apply_ema(streams["dev"], lengths["dev"], alpha)
        cutoff, utility = best_cutoff(smoothed, positive, negative, inaction, denom)
        ema_rows.append({"alpha": alpha, "threshold": cutoff, "dev_utility": utility})
        print(f"  alpha {alpha:.2f}  dev {utility:.4f}  threshold {cutoff:.4f}", flush=True)
    best_ema = max(ema_rows, key=lambda row: (row["dev_utility"], row["alpha"]))

    print("\n2. Hysteresis on raw blend", flush=True)
    hyst_raw = search_hysteresis(streams["dev"], lengths["dev"], positive, negative, inaction, denom)
    print(
        f"  raw hysteresis  dev {hyst_raw['dev_utility']:.4f}  "
        f"on {hyst_raw['on_threshold']:.4f}  off {hyst_raw['off_threshold']:.4f}",
        flush=True,
    )

    print("\n3. Hysteresis on best EMA blend", flush=True)
    best_ema_dev = apply_ema(streams["dev"], lengths["dev"], best_ema["alpha"])
    hyst_ema = search_hysteresis(best_ema_dev, lengths["dev"], positive, negative, inaction, denom)
    hyst_ema["alpha"] = best_ema["alpha"]
    print(
        f"  ema({best_ema['alpha']:.2f}) hysteresis  dev {hyst_ema['dev_utility']:.4f}  "
        f"on {hyst_ema['on_threshold']:.4f}  off {hyst_ema['off_threshold']:.4f}",
        flush=True,
    )

    print("\n4. EMA on Signature alone (diagnostic on dev)", flush=True)
    sig_ema_rows = []
    for alpha in ALPHAS:
        smoothed = apply_ema(parts["signature"]["dev_flat"], lengths["dev"], alpha)
        cutoff, utility = best_cutoff(smoothed, positive, negative, inaction, denom)
        sig_ema_rows.append({"alpha": alpha, "threshold": cutoff, "dev_utility": utility})
        print(f"  sig alpha {alpha:.2f}  dev {utility:.4f}  threshold {cutoff:.5f}", flush=True)

    candidates = [
        ("ema", best_ema["dev_utility"], best_ema),
        ("hysteresis_raw", hyst_raw["dev_utility"], hyst_raw),
        ("hysteresis_ema", hyst_ema["dev_utility"], hyst_ema),
    ]
    winner_name, winner_dev, winner_cfg = max(candidates, key=lambda item: item[1])
    print(f"\nselected {winner_name} on dev {winner_dev:.4f} (champion {CHAMPION_DEV:.4f})", flush=True)

    scored = {}
    hospitals = {}
    for split in ("dev", "test"):
        if winner_name == "ema":
            score_stream = apply_ema(streams[split], lengths[split], winner_cfg["alpha"])
            alarm = score_stream >= winner_cfg["threshold"]
        elif winner_name == "hysteresis_raw":
            score_stream = streams[split]
            alarm = apply_hysteresis(score_stream, lengths[split], winner_cfg["on_threshold"], winner_cfg["off_threshold"])
        else:
            score_stream = apply_ema(streams[split], lengths[split], winner_cfg["alpha"])
            alarm = apply_hysteresis(score_stream, lengths[split], winner_cfg["on_threshold"], winner_cfg["off_threshold"])
        overall, sites = score_alarm(split, alarm, score_stream)
        scored[split] = overall
        hospitals[split] = sites
        print_scores(f"{winner_name} {split}", overall, sites)

    payload = {
        "champion_dev_utility": CHAMPION_DEV,
        "champion_test_utility": CHAMPION_TEST,
        "ema_grid": ema_rows,
        "hysteresis_raw": hyst_raw,
        "hysteresis_ema": hyst_ema,
        "signature_ema_dev": sig_ema_rows,
        "selected": {"kind": winner_name, "config": winner_cfg},
        "dev": scored["dev"],
        "test": scored["test"],
        "hospitals": hospitals,
    }
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {RUN / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
