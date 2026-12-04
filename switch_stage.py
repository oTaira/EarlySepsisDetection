"""Switch from the window trees to Signature at a learned hour.

Hours with ICULOS at or below the boundary use the tree score. Later hours use
the Signature score. Each side has its own threshold. The boundary and both
thresholds are chosen on development utility. Test is scored once for that rule.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from improve import rows_from_flat, stay_values
from train_lstm import hospital_names
from utility import normalized_utility
from winner_data import labels_of

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "stage_switch"
SIGNATURE = ROOT / "runs" / "signature" / "probabilities.npz"
TREES = ROOT / "runs" / "ensemble_causal" / "trees_probabilities.npz"
TREES_TRAIN = ROOT / "runs" / "improve" / "trees_train.npy"
BOUNDARIES = (0, 6, 9, 12, 18, 24, 36, 48, 72)


def flat_scores(path: Path, split: str) -> np.ndarray:
    stored = np.load(path)
    if split not in stored.files:
        raise RuntimeError(f"{path.name} has no {split} scores")
    return stored[split].astype(np.float64)


def best_threshold(scores: np.ndarray, gain: np.ndarray) -> tuple[float, float]:
    """Threshold maximizing captured utility gain. Ties keep the higher cutoff."""
    if scores.size == 0:
        return float("nan"), 0.0
    grid = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, 251)))
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    suffix = np.cumsum(gain[order][::-1])[::-1]
    index = np.searchsorted(sorted_scores, grid, side="left")
    captured = np.zeros(grid.shape[0], dtype=np.float64)
    valid = index < sorted_scores.size
    captured[valid] = suffix[index[valid]]
    chosen = int(len(captured) - 1 - np.argmax(captured[::-1]))
    return float(grid[chosen]), float(captured[chosen])


def search(trees: np.ndarray, signature: np.ndarray, iculos: np.ndarray, gain: np.ndarray, denom: float):
    limit = float(np.max(iculos))
    boundaries = list(BOUNDARIES)
    if limit not in boundaries:
        boundaries.append(limit)
    rows = []
    for boundary in boundaries:
        early = iculos <= boundary
        tree_threshold, early_gain = best_threshold(trees[early], gain[early])
        signature_threshold, late_gain = best_threshold(signature[~early], gain[~early])
        utility = float((early_gain + late_gain) / denom)
        rows.append(
            {
                "boundary": float(boundary),
                "tree_threshold": tree_threshold,
                "signature_threshold": signature_threshold,
                "early_hours": int(early.sum()),
                "dev_utility": utility,
            }
        )
        print(
            f"boundary {boundary:>6.0f}  dev {utility:.4f}  "
            f"tree {tree_threshold:.4f}  signature {signature_threshold:.4f}",
            flush=True,
        )
    return rows


def select(rows: list[dict]) -> dict:
    best = max(row["dev_utility"] for row in rows)

    def rank(row: dict) -> tuple[float, float]:
        return (abs(row["boundary"] - 9.0), row["boundary"])

    tied = [row for row in rows if row["dev_utility"] == best]
    return min(tied, key=rank)


def alarm_for(trees: np.ndarray, signature: np.ndarray, iculos: np.ndarray, chosen: dict) -> np.ndarray:
    early = iculos <= chosen["boundary"]
    tree_alarm = trees >= chosen["tree_threshold"]
    signature_alarm = signature >= chosen["signature_threshold"]
    if not np.isfinite(chosen["tree_threshold"]):
        tree_alarm = np.zeros(trees.shape[0], dtype=bool)
    if not np.isfinite(chosen["signature_threshold"]):
        signature_alarm = np.zeros(signature.shape[0], dtype=bool)
    return np.where(early, tree_alarm, signature_alarm)


def operating(labels, alarms) -> dict:
    true_positives = 0
    positive = 0
    false_alarms = 0
    nonseptic_hours = 0
    for row_labels, row_alarm in zip(labels, alarms):
        row_labels = np.asarray(row_labels).astype(np.int32)
        row_alarm = np.asarray(row_alarm).astype(bool)
        true_positives += int(np.sum((row_labels == 1) & row_alarm))
        positive += int(np.sum(row_labels == 1))
        if not np.any(row_labels):
            false_alarms += int(np.sum(row_alarm))
            nonseptic_hours += int(row_labels.shape[0])
    return {
        "utility": float(normalized_utility(labels, alarms)),
        "hour_sensitivity": float(true_positives / max(positive, 1)),
        "fp_per_100_nonseptic_hours": float(100.0 * false_alarms / max(nonseptic_hours, 1)),
        "patients": len(labels),
    }


def score_split(split: str, trees: np.ndarray, signature: np.ndarray, iculos: np.ndarray, chosen: dict) -> tuple[dict, dict]:
    labels = labels_of(split)
    alarms = rows_from_flat(alarm_for(trees, signature, iculos, chosen), labels)
    overall = operating(labels, alarms)
    sites = {}
    hospitals = hospital_names(split)
    for name in ("A", "B"):
        chosen_rows = [hospital == name for hospital in hospitals]
        group_labels = [row for row, keep in zip(labels, chosen_rows) if keep]
        group_alarms = [row for row, keep in zip(alarms, chosen_rows) if keep]
        sites[name] = operating(group_labels, group_alarms)
    return overall, sites


def print_scores(title: str, overall: dict, hospitals: dict) -> None:
    print(f"\n{title}", flush=True)
    print(f"{'group':<8}{'patients':>10}{'utility':>10}{'sens':>8}{'FP/100':>10}", flush=True)
    for name, row in (("all", overall), ("A", hospitals["A"]), ("B", hospitals["B"])):
        print(
            f"{name:<8}{row['patients']:10d}{row['utility']:10.4f}"
            f"{row['hour_sensitivity']:8.3f}{row['fp_per_100_nonseptic_hours']:10.2f}",
            flush=True,
        )


def main() -> None:
    labels = labels_of("dev")
    from ensemble_causal import utility_tables

    positive, negative, _inaction, denom = utility_tables(labels)
    gain = positive - negative
    trees = flat_scores(TREES, "dev")
    signature = flat_scores(SIGNATURE, "dev")
    iculos, _, _ = stay_values("dev")
    if not (trees.shape[0] == signature.shape[0] == iculos.shape[0] == gain.shape[0]):
        raise RuntimeError("dev scores, ICULOS, and utility gains have different lengths")
    rows = search(trees, signature, iculos, gain, denom)
    chosen = select(rows)
    print(
        f"\nselected boundary {chosen['boundary']:.0f}  "
        f"tree {chosen['tree_threshold']:.4f}  signature {chosen['signature_threshold']:.4f}  "
        f"dev {chosen['dev_utility']:.4f}",
        flush=True,
    )
    scored = {}
    hospitals = {}
    available = {
        "dev": (trees, signature, iculos),
        "test": (flat_scores(TREES, "test"), flat_scores(SIGNATURE, "test"), stay_values("test")[0]),
    }
    if TREES_TRAIN.exists():
        train_trees = np.load(TREES_TRAIN).astype(np.float64)
        train_signature = flat_scores(SIGNATURE, "train")
        train_iculos = stay_values("train")[0]
        if train_trees.shape[0] == train_signature.shape[0] == train_iculos.shape[0]:
            available["train"] = (train_trees, train_signature, train_iculos)
    for split in ("dev", "test", "train"):
        if split not in available:
            continue
        split_trees, split_signature, split_iculos = available[split]
        if split_trees.shape[0] != split_iculos.shape[0]:
            raise RuntimeError(f"{split} tree scores do not match ICULOS")
        overall, sites = score_split(split, split_trees, split_signature, split_iculos, chosen)
        scored[split] = overall
        hospitals[split] = sites
        print_scores(f"switch {split}", overall, sites)
    dev_check = abs(scored["dev"]["utility"] - chosen["dev_utility"])
    if dev_check > 1e-6:
        raise RuntimeError(f"search utility {chosen['dev_utility']} disagrees with the scored rule {scored['dev']['utility']}")
    payload = {
        "rule": "ICULOS at or below the boundary uses the window-tree score; later hours use Signature",
        "boundaries": rows,
        "selected": chosen,
        "tie_break": "closest boundary to 9 hours, then the earlier boundary",
        "dev": scored["dev"],
        "test": scored["test"],
        "hospitals": hospitals,
        "signature_dev_utility": 0.3946739003161482,
        "trees_dev_utility": 0.39206822528394775,
        "signature_trees_blend_dev_utility": 0.4080387182389453,
        "champion_blend_dev_utility": 0.4154022091253276,
        "signature_test_utility": 0.4145699762042179,
        "trees_test_utility": 0.39677215339979377,
        "signature_trees_blend_test_utility": 0.41847216842038787,
        "champion_blend_test_utility": 0.42963009810819663,
    }
    if "train" in scored:
        payload["train"] = scored["train"]
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"test {scored['test']['utility']:.4f}", flush=True)
    print(f"wrote {RUN / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
