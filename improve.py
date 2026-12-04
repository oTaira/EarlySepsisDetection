"""Search a fixed list of improvements over the Signature, tree, and CNN blend.

Nothing in the list is chosen because of a test score. Within a step, weights
and thresholds are chosen on dev. Test is scored once after that choice is
frozen. A finished step is skipped on the next launch.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping
from torch.utils.data import DataLoader

from blend_signature import SIGNATURE, best_cutoff, blend_columns, load_scores, standardize, weight_grid
from dataset import N_FEATURES, StayDataset, collate, prepare
from ensemble_causal import utility_tables
from model import SWInSiLU, SimpleCausalCNN
from train_cnn_baseline import operating_metrics, predict
from train_lstm import by_hospital, hospital_names, print_scores
from train_separatrix_causal import causal_labs, causal_separatrix
from train_separatrix_labs import predict_split
from train_winners import SEED, positive_weight, utility_target
from winner_data import _index, labels_of, load_raw, training_means

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "improve"
TREES = ROOT / "runs" / "separatrix_causal"
BLEND = {
    "signature": 0.4729813074925469,
    "trees": 0.31725771795398855,
    "cnn": 0.20976097455346449,
}
NAMES = ("signature", "trees", "cnn")


def load_metrics() -> dict:
    path = RUN / "metrics.json"
    if not path.exists():
        return {"steps": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def save_metrics(payload: dict) -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_flat(path: Path, scores: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{split: values.astype(np.float32) for split, values in scores.items()})


def load_flat(path: Path) -> dict[str, np.ndarray]:
    stored = np.load(path)
    return {split: stored[split].astype(np.float64) for split in stored.files}


def centers_from_dev(parts: dict[str, dict]) -> dict[str, dict[str, float]]:
    centers = {}
    for name, part in parts.items():
        _scaled, center, scale = standardize(part["dev_flat"], part["dev_flat"])
        centers[name] = {"mean": center, "std": scale}
    return centers


def blend_flat(parts: dict[str, dict], centers: dict, weights: dict[str, float], split: str) -> np.ndarray:
    columns = []
    ordered = []
    for name in NAMES:
        column, _, _ = standardize(parts[name]["dev_flat"], parts[name][f"{split}_flat"])
        columns.append(column)
        ordered.append(weights[name])
    return blend_columns(columns, np.asarray(ordered))


def rows_from_flat(flat: np.ndarray, labels) -> list[np.ndarray]:
    rows = []
    start = 0
    for label in labels:
        rows.append(flat[start : start + len(label)])
        start += len(label)
    if start != flat.shape[0]:
        raise RuntimeError(f"scores cover {flat.shape[0]} hours, labels cover {start}")
    return rows


def score_rows(labels, rows, hospitals, threshold: float) -> tuple[dict, dict]:
    overall = operating_metrics(labels, rows, threshold)
    overall["patients"] = len(labels)
    sites = by_hospital(labels, rows, hospitals, threshold)
    return overall, sites


def cohort_utility(alarm: np.ndarray, positive: np.ndarray, negative: np.ndarray, inaction: float, denom: float) -> float:
    return float((np.where(alarm, positive, negative).sum() - inaction) / denom)


def stay_values(split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _values, _labels, offsets = load_raw(split)
    iculos = np.asarray(_values[:, _index("ICULOS")], dtype=np.float32)
    hospitals = hospital_names(split)
    hospital = np.concatenate(
        [np.full(int(b - a), 1.0 if name == "A" else 0.0, dtype=np.float32) for name, a, b in zip(hospitals, offsets[:-1], offsets[1:])]
    )
    if hospital.shape[0] != iculos.shape[0]:
        raise RuntimeError(f"{split} hospital length does not match the raw hours")
    return iculos, hospital, offsets


def grid_thresholds(reference: np.ndarray, count: int) -> np.ndarray:
    return np.unique(np.quantile(reference, np.linspace(0.02, 0.98, count)))


def best_hospital_thresholds(scores, hospital, positive, negative, inaction, denom) -> tuple[float, float, float]:
    grid = grid_thresholds(scores, 41)
    best = None
    is_a = hospital > 0.5
    for threshold_a in grid:
        alarm_a = scores >= threshold_a
        for threshold_b in grid:
            alarm = np.where(is_a, alarm_a, scores >= threshold_b)
            utility = cohort_utility(alarm, positive, negative, inaction, denom)
            if best is None or utility > best[0]:
                best = (utility, float(threshold_a), float(threshold_b))
    return best


def best_stage_thresholds(scores, iculos, positive, negative, inaction, denom) -> tuple[float, float, float, float]:
    grid = grid_thresholds(scores, 15)
    early = iculos <= 9
    middle = (iculos > 9) & (iculos <= 49)
    late = iculos > 49
    best = None
    for threshold_early in grid:
        alarm_early = scores >= threshold_early
        for threshold_middle in grid:
            alarm_middle = scores >= threshold_middle
            for threshold_late in grid:
                alarm = np.where(early, alarm_early, np.where(middle, alarm_middle, scores >= threshold_late))
                utility = cohort_utility(alarm, positive, negative, inaction, denom)
                if best is None or utility > best[0]:
                    best = (utility, float(threshold_early), float(threshold_middle), float(threshold_late))
    return best


def apply_hospital(scores, hospital, threshold_a: float, threshold_b: float) -> np.ndarray:
    return np.where(hospital > 0.5, scores >= threshold_a, scores >= threshold_b)


def apply_stage(scores, iculos, threshold_early: float, threshold_middle: float, threshold_late: float) -> np.ndarray:
    early = iculos <= 9
    middle = (iculos > 9) & (iculos <= 49)
    return np.where(early, scores >= threshold_early, np.where(middle, scores >= threshold_middle, scores >= threshold_late))


def metrics_with_alarm(labels, scores, alarms) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    from utility import normalized_utility

    y_parts = []
    p_parts = []
    true_positives = 0
    positive = 0
    false_alarms = 0
    nonseptic_hours = 0
    for row_labels, row_scores, row_alarm in zip(labels, scores, alarms):
        row_labels = np.asarray(row_labels).astype(np.int32)
        row_alarm = np.asarray(row_alarm).astype(bool)
        y_parts.append(row_labels)
        p_parts.append(np.asarray(row_scores, dtype=np.float64))
        true_positives += int(np.sum((row_labels == 1) & row_alarm))
        positive += int(np.sum(row_labels == 1))
        if not np.any(row_labels):
            false_alarms += int(np.sum(row_alarm))
            nonseptic_hours += int(row_labels.shape[0])
    y = np.concatenate(y_parts)
    p = np.concatenate(p_parts)
    return {
        "utility": float(normalized_utility(labels, alarms)),
        "auprc": float(average_precision_score(y, p)),
        "auroc": float(roc_auc_score(y, p)),
        "hour_sensitivity": float(true_positives / max(positive, 1)),
        "fp_per_100_nonseptic_hours": float(100.0 * false_alarms / max(nonseptic_hours, 1)),
        "patients": len(labels),
    }


def score_alarm(split: str, alarm: np.ndarray, scores: np.ndarray) -> tuple[dict, dict]:
    labels = labels_of(split)
    rows_alarm = rows_from_flat(alarm.astype(bool), labels)
    rows_score = rows_from_flat(scores, labels)
    overall = metrics_with_alarm(labels, rows_score, rows_alarm)
    sites = {}
    hospitals = hospital_names(split)
    for name in ("A", "B"):
        chosen = [hospital == name for hospital in hospitals]
        group_labels = [row for row, keep in zip(labels, chosen) if keep]
        group_scores = [row for row, keep in zip(rows_score, chosen) if keep]
        group_alarm = [row for row, keep in zip(rows_alarm, chosen) if keep]
        sites[name] = metrics_with_alarm(group_labels, group_scores, group_alarm)
    return overall, sites


def tree_features(split: str, means, mu, sd, keep) -> np.ndarray:
    separatrix = causal_separatrix(split, means)
    labs = causal_labs(split, means)
    count = separatrix.shape[0]
    kept = np.asarray(keep, dtype=np.int64)
    output = np.empty((count, kept.size), dtype=np.float32)
    width = separatrix.shape[1]
    for start in range(0, count, 200_000):
        end = min(count, start + 200_000)
        block = np.concatenate([np.asarray(separatrix[start:end]), np.asarray(labs[start:end])], axis=1)
        output[start:end] = (block[:, kept] - mu[kept]) / sd[kept]
    if width + labs.shape[1] != mu.shape[0]:
        raise RuntimeError("normalization width does not match the causal features")
    return output


def cnn_train_scores(device) -> np.ndarray:
    path = RUN / "cnn_train.npy"
    if path.exists():
        return np.load(path).astype(np.float64)
    saved = torch.load(ROOT / "runs" / "cnn_regularized" / "model.pt", map_location=device, weights_only=False)
    config = saved["config"]
    model = SimpleCausalCNN(
        N_FEATURES,
        hidden=config["hidden"],
        kernel_size=config["kernel_size"],
        n_layers=config["n_layers"],
        dropout=config["dropout"],
        activation=SWInSiLU(config["swin_a"], config["swin_omega"]),
    ).to(device)
    model.load_state_dict(saved["state_dict"])
    loader = DataLoader(StayDataset("train"), batch_size=128, shuffle=False, collate_fn=collate)
    rows = predict(model, loader, device)
    flat = np.concatenate(rows).astype(np.float32)
    np.save(path, flat)
    print(f"cached {path}", flush=True)
    del model
    return flat.astype(np.float64)


def tree_train_scores(means) -> np.ndarray:
    path = RUN / "trees_train.npy"
    if path.exists():
        return np.load(path).astype(np.float64)
    from xgboost import XGBClassifier

    norm = np.load(TREES / "norm.npz")
    models = []
    for index in range(5):
        model = XGBClassifier()
        model.load_model(TREES / f"fold_{index}.json")
        models.append(model)
    separatrix = causal_separatrix("train", means)
    labs = causal_labs("train", means)
    flat = predict_split(models, norm["keep"].astype(int), norm["mu"], norm["sd"], separatrix, labs).astype(np.float32)
    np.save(path, flat)
    print(f"cached {path}", flush=True)
    return flat.astype(np.float64)


def stacker_matrix(signature, trees, cnn, iculos, hospital) -> np.ndarray:
    return np.column_stack([signature, trees, cnn, iculos / 24.0, hospital]).astype(np.float32)


def main() -> None:
    torch.set_float32_matmul_precision("high")
    prepare()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}", flush=True)
    payload = load_metrics()
    steps = payload["steps"]
    parts = {name: load_scores(ROOT / "runs" / "ensemble_causal" / f"{name}_probabilities.npz") for name in ("trees", "cnn")}
    signature = load_scores(SIGNATURE / "probabilities.npz")
    stored = np.load(SIGNATURE / "probabilities.npz")
    if "train" not in stored.files:
        raise RuntimeError("signature train scores were not cached")
    signature["train_flat"] = stored["train"].astype(np.float64)
    parts["signature"] = signature
    centers = centers_from_dev(parts)
    labels = {split: labels_of(split) for split in ("dev", "test")}
    dev_scores = blend_flat(parts, centers, BLEND, "dev")
    positive, negative, inaction, denom = utility_tables(labels["dev"])
    threshold, utility = best_cutoff(dev_scores, positive, negative, inaction, denom)
    print(f"rebuilt blend dev {utility:.4f} at {threshold:.4f}", flush=True)
    if abs(utility - 0.4154022091253276) > 1e-4:
        raise RuntimeError(f"blend reconstruction {utility} does not match the saved blend")

    if "hospital_thresholds" not in steps:
        iculos, hospital, _offsets = stay_values("dev")
        dev_utility, threshold_a, threshold_b = best_hospital_thresholds(dev_scores, hospital, positive, negative, inaction, denom)
        test_scores = blend_flat(parts, centers, BLEND, "test")
        _iculos_test, hospital_test, _offsets_test = stay_values("test")
        alarm = apply_hospital(test_scores, hospital_test, threshold_a, threshold_b)
        overall, sites = score_alarm("test", alarm, test_scores)
        dev_alarm = apply_hospital(dev_scores, hospital, threshold_a, threshold_b)
        dev_overall, dev_sites = score_alarm("dev", dev_alarm, dev_scores)
        steps["hospital_thresholds"] = {
            "threshold_a": threshold_a,
            "threshold_b": threshold_b,
            "dev_search_utility": dev_utility,
            "dev": dev_overall,
            "test": overall,
            "hospitals": {"dev": dev_sites, "test": sites},
        }
        save_metrics(payload)
        print(f"hospital thresholds A {threshold_a:.3f} B {threshold_b:.3f} dev {dev_overall['utility']:.4f} test {overall['utility']:.4f}", flush=True)
        print_scores("hospital thresholds test", overall, sites)

    if "stage_thresholds" not in steps:
        iculos, _hospital, _offsets = stay_values("dev")
        dev_utility, early, middle, late = best_stage_thresholds(dev_scores, iculos, positive, negative, inaction, denom)
        test_scores = blend_flat(parts, centers, BLEND, "test")
        iculos_test, _hospital_test, _offsets_test = stay_values("test")
        dev_overall, dev_sites = score_alarm("dev", apply_stage(dev_scores, iculos, early, middle, late), dev_scores)
        overall, sites = score_alarm("test", apply_stage(test_scores, iculos_test, early, middle, late), test_scores)
        steps["stage_thresholds"] = {
            "early": early,
            "middle": middle,
            "late": late,
            "dev_search_utility": dev_utility,
            "dev": dev_overall,
            "test": overall,
            "hospitals": {"dev": dev_sites, "test": sites},
        }
        save_metrics(payload)
        print(
            f"stage thresholds {early:.3f} {middle:.3f} {late:.3f} dev {dev_overall['utility']:.4f} test {overall['utility']:.4f}",
            flush=True,
        )
        print_scores("stage thresholds test", overall, sites)

    means = training_means()
    if "utility_trees" not in steps:
        norm = np.load(TREES / "norm.npz")
        keep = norm["keep"].astype(int)
        print("training utility regression on the causal window features", flush=True)
        model = LGBMRegressor(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=400,
            feature_fraction=0.5,
            bagging_fraction=0.8,
            bagging_freq=1,
            n_jobs=-1,
            verbose=-1,
            random_state=SEED,
        )
        model.fit(
            tree_features("train", means, norm["mu"], norm["sd"], keep),
            utility_target("train"),
            eval_set=[(tree_features("dev", means, norm["mu"], norm["sd"], keep), utility_target("dev"))],
            callbacks=[early_stopping(40, verbose=False)],
        )
        model.booster_.save_model(str(RUN / "utility_trees.txt"))
        scores = {}
        for split in ("dev", "test"):
            scores[split] = model.predict(tree_features(split, means, norm["mu"], norm["sd"], keep))
        save_flat(RUN / "utility_trees.npz", scores)
        dev_rows = rows_from_flat(scores["dev"], labels["dev"])
        cutoff, _dev_utility = best_cutoff(scores["dev"], positive, negative, inaction, denom)
        dev_metrics, dev_sites = score_rows(labels["dev"], dev_rows, hospital_names("dev"), cutoff)
        test_rows = rows_from_flat(scores["test"], labels["test"])
        test_metrics, test_sites = score_rows(labels["test"], test_rows, hospital_names("test"), cutoff)
        steps["utility_trees"] = {
            "best_iteration": int(model.best_iteration_ or model.n_estimators),
            "threshold": cutoff,
            "dev": dev_metrics,
            "test": test_metrics,
            "hospitals": {"dev": dev_sites, "test": test_sites},
        }
        save_metrics(payload)
        print(f"utility trees dev {dev_metrics['utility']:.4f} test {test_metrics['utility']:.4f}", flush=True)
        print_scores("utility trees test", test_metrics, test_sites)

    if "full_classifier" not in steps:
        norm = np.load(TREES / "norm.npz")
        keep = norm["keep"].astype(int)
        y_train = np.concatenate(labels_of("train")).astype(np.int32)
        y_dev = np.concatenate(labels["dev"]).astype(np.int32)
        print("training a classifier on every causal-window hour", flush=True)
        model = LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=400,
            feature_fraction=0.5,
            bagging_fraction=0.8,
            bagging_freq=1,
            scale_pos_weight=positive_weight(y_train),
            n_jobs=-1,
            verbose=-1,
            random_state=SEED,
        )
        model.fit(
            tree_features("train", means, norm["mu"], norm["sd"], keep),
            y_train,
            eval_set=[(tree_features("dev", means, norm["mu"], norm["sd"], keep), y_dev)],
            callbacks=[early_stopping(40, verbose=False)],
        )
        model.booster_.save_model(str(RUN / "full_classifier.txt"))
        scores = {}
        for split in ("dev", "test"):
            scores[split] = model.predict_proba(tree_features(split, means, norm["mu"], norm["sd"], keep))[:, 1]
        save_flat(RUN / "full_classifier.npz", scores)
        cutoff, _dev_utility = best_cutoff(scores["dev"], positive, negative, inaction, denom)
        dev_metrics, dev_sites = score_rows(labels["dev"], rows_from_flat(scores["dev"], labels["dev"]), hospital_names("dev"), cutoff)
        test_metrics, test_sites = score_rows(labels["test"], rows_from_flat(scores["test"], labels["test"]), hospital_names("test"), cutoff)
        steps["full_classifier"] = {
            "best_iteration": int(model.best_iteration_ or model.n_estimators),
            "pos_weight": positive_weight(y_train),
            "threshold": cutoff,
            "dev": dev_metrics,
            "test": test_metrics,
            "hospitals": {"dev": dev_sites, "test": test_sites},
        }
        save_metrics(payload)
        print(f"full classifier dev {dev_metrics['utility']:.4f} test {test_metrics['utility']:.4f}", flush=True)
        print_scores("full classifier test", test_metrics, test_sites)

    if "stacker" not in steps:
        print("training a stacker on the three scores, ICU hour, and hospital", flush=True)
        train_signature = signature["train_flat"]
        train_trees = tree_train_scores(means)
        train_cnn = cnn_train_scores(device)
        iculos, hospital, offsets = stay_values("train")
        if train_signature.shape[0] != iculos.shape[0]:
            raise RuntimeError("train scores do not match the raw hours")
        y_train = np.concatenate(labels_of("train")).astype(np.int32)
        y_dev = np.concatenate(labels["dev"]).astype(np.int32)
        dev_iculos, dev_hospital, _dev_offsets = stay_values("dev")
        x_dev = stacker_matrix(parts["signature"]["dev_flat"], parts["trees"]["dev_flat"], parts["cnn"]["dev_flat"], dev_iculos, dev_hospital)
        model = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=500,
            n_jobs=-1,
            verbose=-1,
            random_state=SEED,
        )
        model.fit(
            stacker_matrix(train_signature, train_trees, train_cnn, iculos, hospital),
            y_train,
            eval_set=[(x_dev, y_dev)],
            callbacks=[early_stopping(30, verbose=False)],
        )
        model.booster_.save_model(str(RUN / "stacker.txt"))
        scores = {"dev": model.predict_proba(x_dev)[:, 1]}
        test_iculos, test_hospital, _test_offsets = stay_values("test")
        scores["test"] = model.predict_proba(
            stacker_matrix(parts["signature"]["test_flat"], parts["trees"]["test_flat"], parts["cnn"]["test_flat"], test_iculos, test_hospital)
        )[:, 1]
        save_flat(RUN / "stacker.npz", scores)
        cutoff, _dev_utility = best_cutoff(scores["dev"], positive, negative, inaction, denom)
        dev_metrics, dev_sites = score_rows(labels["dev"], rows_from_flat(scores["dev"], labels["dev"]), hospital_names("dev"), cutoff)
        test_metrics, test_sites = score_rows(labels["test"], rows_from_flat(scores["test"], labels["test"]), hospital_names("test"), cutoff)
        steps["stacker"] = {
            "best_iteration": int(model.best_iteration_ or model.n_estimators),
            "threshold": cutoff,
            "dev": dev_metrics,
            "test": test_metrics,
            "hospitals": {"dev": dev_sites, "test": test_sites},
        }
        save_metrics(payload)
        print(f"stacker dev {dev_metrics['utility']:.4f} test {test_metrics['utility']:.4f}", flush=True)
        print_scores("stacker test", test_metrics, test_sites)
        del offsets

    if "final_blend" not in steps:
        members = dict(parts)
        for name in ("utility_trees", "full_classifier", "stacker"):
            flat = load_flat(RUN / f"{name}.npz")
            members[name] = {"dev_flat": flat["dev"], "test_flat": flat["test"]}
        order = list(members)
        scaled = {split: {} for split in ("dev", "test")}
        for name, part in members.items():
            scaled["dev"][name], center, scale = standardize(part["dev_flat"], part["dev_flat"])
            scaled["test"][name] = (part["test_flat"] - center) / scale
        rng = np.random.default_rng(SEED)
        best = None
        for weights in weight_grid(tuple(order), rng):
            flat = blend_columns([scaled["dev"][name] for name in order], weights)
            cutoff, dev_utility = best_cutoff(flat, positive, negative, inaction, denom)
            if best is None or dev_utility > best["dev_utility"]:
                best = {"weights": {name: float(weight) for name, weight in zip(order, weights)}, "threshold": cutoff, "dev_utility": float(dev_utility)}
        chosen = np.asarray([best["weights"][name] for name in order])
        scored = {}
        hospitals = {}
        for split in ("dev", "test"):
            flat = blend_columns([scaled[split][name] for name in order], chosen)
            metrics, sites = score_rows(labels[split], rows_from_flat(flat, labels[split]), hospital_names(split), best["threshold"])
            scored[split] = metrics
            hospitals[split] = sites
            print_scores(f"final blend {split}", metrics, sites)
        steps["final_blend"] = {"members": order, "selected": best, "dev": scored["dev"], "test": scored["test"], "hospitals": hospitals}
        save_metrics(payload)
        print(f"final blend dev {scored['dev']['utility']:.4f} test {scored['test']['utility']:.4f}", flush=True)
        print("weights " + " ".join(f"{name}={weight:.2f}" for name, weight in best["weights"].items()), flush=True)
    print(f"wrote {RUN / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
