"""Cross-hospital transfer audit (A -> B and B -> A) across model families.

Trains each model family strictly on one source hospital (source train split
for fitting, source dev split for early stopping and alarm threshold selection;
zero target-hospital data used during training or thresholding), then evaluates:
  1. In-site test performance on the source hospital (source threshold).
  2. Zero-shot cross-site transfer on the target hospital (source threshold).
  3. Recalibrated cross-site transfer on the target hospital (re-tuning ONLY
     the single scalar alarm threshold on the target hospital's dev split),
     separating calibration shift from feature/representation shift.

Model families compared in both A -> B and B -> A:
  - cnn:               Regularized SWIn-SiLU causal CNN (109 raw channels)
  - window_clf:        1:1 undersampled XGBoost classifier (229 window cols)
  - window_utility:    LightGBM utility regressor (229 window cols)
  - signature:         LightGBM utility regressor (1,147 signature cols)
  - combined_utility:  LightGBM utility regressor (1,376 combined cols)
  - blend:             Equal-weight z-scored blend of combined_utility + window_clf + cnn
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lightgbm import LGBMRegressor, early_stopping
from torch.utils.data import DataLoader, Subset
from xgboost import XGBClassifier

from blend_oof import fast_best_cutoff
from dataset import N_FEATURES, PROCESSED, StayDataset, collate, load_label_sequences, prepare
from ensemble_causal import utility_tables
from improve import rows_from_flat, tree_features
from model import SWInSiLU, SimpleCausalCNN
from train_bagged_utility import build_combined_rows, build_single_rows, hour_indices
from train_cnn_baseline import operating_metrics, predict, set_seed
from train_cnn_regularized import CONFIG as CNN_CONFIG
from train_cnn_regularized import SEED as CNN_SEED
from train_cnn_regularized import augment
from train_lstm import hospital_names
from train_winners import SEED, _undersample, flat_labels, utility_target
from winner_data import labels_of, load_raw, training_means

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "hospital_transfer"
TREES = ROOT / "runs" / "separatrix_causal"
CNN_EPOCHS = 10


def site_patient_ids(split: str, site: str) -> np.ndarray:
    names = hospital_names(split)
    return np.asarray([i for i, h in enumerate(names) if h == site], dtype=np.int64)


def subset_labels(all_labels: list[np.ndarray], pids: np.ndarray) -> list[np.ndarray]:
    return [all_labels[int(i)] for i in pids]


def score_subset(lbls: list[np.ndarray], flat_scores: np.ndarray, threshold: float) -> dict:
    m = operating_metrics(lbls, rows_from_flat(flat_scores, lbls), threshold)
    m["patients"] = len(lbls)
    return m


def evaluate_transfer(
    name: str,
    source: str,
    target: str,
    scores: dict[str, np.ndarray],
    site_labels: dict,
    site_tables: dict,
) -> dict:
    src_cut, _ = fast_best_cutoff(scores["src_dev"], site_tables["src_dev"][0], site_tables["src_dev"][1])
    tgt_cut, _ = fast_best_cutoff(scores["tgt_dev"], site_tables["tgt_dev"][0], site_tables["tgt_dev"][1])

    in_site = score_subset(site_labels["src_test"], scores["src_test"], src_cut)
    zero_shot = score_subset(site_labels["tgt_test"], scores["tgt_test"], src_cut)
    recalibrated = score_subset(site_labels["tgt_test"], scores["tgt_test"], tgt_cut)

    print(
        f"  {name:<18} in-site({source}) {in_site['utility']:.4f}  "
        f"zero-shot({source}->{target}) {zero_shot['utility']:.4f} (FP {zero_shot['fp_per_100_nonseptic_hours']:.1f})  "
        f"recal({target}) {recalibrated['utility']:.4f} (AUROC {recalibrated['auroc']:.3f}, AUPRC {recalibrated['auprc']:.3f})",
        flush=True,
    )
    return {
        "source_threshold": float(src_cut),
        "target_recal_threshold": float(tgt_cut),
        "in_site_test": in_site,
        "zero_shot_transfer_test": zero_shot,
        "recalibrated_transfer_test": recalibrated,
        "zero_shot_drop": float(in_site["utility"] - zero_shot["utility"]),
        "recalibrated_drop": float(in_site["utility"] - recalibrated["utility"]),
    }


def train_site_cnn(source: str, target: str, pids: dict, site_labels: dict, site_tables: dict, device) -> dict[str, np.ndarray]:
    set_seed(CNN_SEED)
    train_set = StayDataset("train")
    dev_set = StayDataset("dev")
    test_set = StayDataset("test")

    src_tr_labels = subset_labels(load_label_sequences("train"), pids["src_train"])
    flat_y = np.concatenate(src_tr_labels)
    pos_w = float((flat_y == 0).sum() / max(int((flat_y == 1).sum()), 1))
    pos_weight = torch.tensor([pos_w], device=device)

    gen = torch.Generator()
    gen.manual_seed(CNN_SEED)
    tr_loader = DataLoader(
        Subset(train_set, pids["src_train"].tolist()),
        batch_size=CNN_CONFIG["batch_size"],
        shuffle=True,
        collate_fn=collate,
        generator=gen,
    )
    src_dev_loader = DataLoader(Subset(dev_set, pids["src_dev"].tolist()), batch_size=128, shuffle=False, collate_fn=collate)
    tgt_dev_loader = DataLoader(Subset(dev_set, pids["tgt_dev"].tolist()), batch_size=128, shuffle=False, collate_fn=collate)
    src_test_loader = DataLoader(Subset(test_set, pids["src_test"].tolist()), batch_size=128, shuffle=False, collate_fn=collate)
    tgt_test_loader = DataLoader(Subset(test_set, pids["tgt_test"].tolist()), batch_size=128, shuffle=False, collate_fn=collate)

    model = SimpleCausalCNN(
        N_FEATURES,
        hidden=CNN_CONFIG["hidden"],
        kernel_size=CNN_CONFIG["kernel_size"],
        n_layers=CNN_CONFIG["n_layers"],
        dropout=CNN_CONFIG["dropout"],
        activation=SWInSiLU(CNN_CONFIG["swin_a"], CNN_CONFIG["swin_omega"]),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=CNN_CONFIG["lr"], weight_decay=CNN_CONFIG["weight_decay"])

    best_u = float("-inf")
    best_state = None
    for _epoch in range(1, CNN_EPOCHS + 1):
        model.train()
        for features, labels, mask in tr_loader:
            features = augment(features.to(device))
            labels = labels.to(device)
            mask = mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = F.binary_cross_entropy_with_logits(logits[mask], labels[mask], pos_weight=pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        src_dev_p = np.concatenate(predict(model, src_dev_loader, device))
        _, u = fast_best_cutoff(src_dev_p, site_tables["src_dev"][0], site_tables["src_dev"][1])
        if u > best_u:
            best_u = u
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    out = {
        "src_dev": np.concatenate(predict(model, src_dev_loader, device)),
        "tgt_dev": np.concatenate(predict(model, tgt_dev_loader, device)),
        "src_test": np.concatenate(predict(model, src_test_loader, device)),
        "tgt_test": np.concatenate(predict(model, tgt_test_loader, device)),
    }
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def train_site_window_clf(win_splits, hidx, y_bin_tr, y_bin_dev) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(SEED)
    tr_sub = _undersample(y_bin_tr, hidx["src_train"], rng)
    x_tr = build_single_rows(win_splits["train"], tr_sub)
    x_sd = build_single_rows(win_splits["dev"], hidx["src_dev"])
    x_td = build_single_rows(win_splits["dev"], hidx["tgt_dev"])
    x_st = build_single_rows(win_splits["test"], hidx["src_test"])
    x_tt = build_single_rows(win_splits["test"], hidx["tgt_test"])

    model = XGBClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        min_child_weight=50,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_alpha=1.0,
        reg_lambda=5.0,
        tree_method="hist",
        eval_metric="aucpr",
        early_stopping_rounds=40,
        n_jobs=8,
        random_state=SEED,
    )
    model.fit(x_tr, y_bin_tr[tr_sub], eval_set=[(x_sd, y_bin_dev[hidx["src_dev"]])], verbose=False)
    out = {
        "src_dev": model.predict_proba(x_sd)[:, 1].astype(np.float64),
        "tgt_dev": model.predict_proba(x_td)[:, 1].astype(np.float64),
        "src_test": model.predict_proba(x_st)[:, 1].astype(np.float64),
        "tgt_test": model.predict_proba(x_tt)[:, 1].astype(np.float64),
    }
    del model, x_tr, x_sd, x_td, x_st, x_tt
    gc.collect()
    return out


def train_site_lgbm(kind: str, sig_splits, win_splits, hidx, y_util_tr, y_util_dev, colsample: float) -> dict[str, np.ndarray]:
    if kind == "window":
        x_tr = build_single_rows(win_splits["train"], hidx["src_train"])
        x_sd = build_single_rows(win_splits["dev"], hidx["src_dev"])
        x_td = build_single_rows(win_splits["dev"], hidx["tgt_dev"])
        x_st = build_single_rows(win_splits["test"], hidx["src_test"])
        x_tt = build_single_rows(win_splits["test"], hidx["tgt_test"])
    elif kind == "signature":
        x_tr = build_single_rows(sig_splits["train"], hidx["src_train"])
        x_sd = build_single_rows(sig_splits["dev"], hidx["src_dev"])
        x_td = build_single_rows(sig_splits["dev"], hidx["tgt_dev"])
        x_st = build_single_rows(sig_splits["test"], hidx["src_test"])
        x_tt = build_single_rows(sig_splits["test"], hidx["tgt_test"])
    else:
        x_tr = build_combined_rows(sig_splits["train"], win_splits["train"], hidx["src_train"])
        x_sd = build_combined_rows(sig_splits["dev"], win_splits["dev"], hidx["src_dev"])
        x_td = build_combined_rows(sig_splits["dev"], win_splits["dev"], hidx["tgt_dev"])
        x_st = build_combined_rows(sig_splits["test"], win_splits["test"], hidx["src_test"])
        x_tt = build_combined_rows(sig_splits["test"], win_splits["test"], hidx["tgt_test"])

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
        random_state=SEED,
    )
    model.fit(
        x_tr,
        y_util_tr[hidx["src_train"]],
        eval_set=[(x_sd, y_util_dev[hidx["src_dev"]])],
        callbacks=[early_stopping(40, verbose=False)],
    )
    out = {
        "src_dev": model.predict(x_sd).astype(np.float64),
        "tgt_dev": model.predict(x_td).astype(np.float64),
        "src_test": model.predict(x_st).astype(np.float64),
        "tgt_test": model.predict(x_tt).astype(np.float64),
    }
    del model, x_tr, x_sd, x_td, x_st, x_tt
    gc.collect()
    return out


def blend_equal(models_scores: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    # Z-score each member using source-dev mean and std only (zero target-site leakage)
    out = {k: np.zeros_like(models_scores[0][k]) for k in ("src_dev", "tgt_dev", "src_test", "tgt_test")}
    w = 1.0 / len(models_scores)
    for m in models_scores:
        mu = float(m["src_dev"].mean())
        sd = max(float(m["src_dev"].std()), 1e-6)
        for k in out:
            out[k] += w * (m[k] - mu) / sd
    return out


def main() -> None:
    prepare()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}", flush=True)

    offsets = {split: load_raw(split)[2] for split in ("train", "dev", "test")}
    all_labels = {split: labels_of(split) for split in ("train", "dev", "test")}
    y_bin_tr = flat_labels("train")
    y_bin_dev = flat_labels("dev")
    y_util_tr = utility_target("train")
    y_util_dev = utility_target("dev")

    sig_splits = {split: np.load(PROCESSED / f"sig_{split}.npy", mmap_mode="r") for split in ("train", "dev", "test")}
    means = training_means()
    norm = np.load(TREES / "norm.npz")
    keep = norm["keep"].astype(int)
    print("loading standardized 229 causal window features", flush=True)
    win_splits = {split: tree_features(split, means, norm["mu"], norm["sd"], keep) for split in ("train", "dev", "test")}

    report = {
        "protocol": (
            "Each model is trained strictly on source-hospital training stays, with early stopping and alarm "
            "threshold chosen strictly on source-hospital dev stays. Zero-shot transfer applies that frozen "
            "source threshold to target-hospital test stays; recalibrated transfer re-tunes only the single "
            "scalar cutoff on target-hospital dev stays."
        ),
        "note": (
            "Pre-computed feature matrices used A+B training means for initial imputation before the first "
            "measurement; all model weights, early stopping, standardization for blending, and thresholds "
            "are strictly single-hospital."
        ),
        "regimes": {},
    }

    for source, target in (("A", "B"), ("B", "A")):
        regime = f"{source}_to_{target}"
        print(f"\n================ {regime} ================", flush=True)
        pids = {
            "src_train": site_patient_ids("train", source),
            "src_dev": site_patient_ids("dev", source),
            "tgt_dev": site_patient_ids("dev", target),
            "src_test": site_patient_ids("test", source),
            "tgt_test": site_patient_ids("test", target),
        }
        hidx = {
            "src_train": hour_indices(pids["src_train"], offsets["train"]),
            "src_dev": hour_indices(pids["src_dev"], offsets["dev"]),
            "tgt_dev": hour_indices(pids["tgt_dev"], offsets["dev"]),
            "src_test": hour_indices(pids["src_test"], offsets["test"]),
            "tgt_test": hour_indices(pids["tgt_test"], offsets["test"]),
        }
        site_labels = {
            "src_dev": subset_labels(all_labels["dev"], pids["src_dev"]),
            "tgt_dev": subset_labels(all_labels["dev"], pids["tgt_dev"]),
            "src_test": subset_labels(all_labels["test"], pids["src_test"]),
            "tgt_test": subset_labels(all_labels["test"], pids["tgt_test"]),
        }
        sd_pos, sd_neg, _, sd_den = utility_tables(site_labels["src_dev"])
        td_pos, td_neg, _, td_den = utility_tables(site_labels["tgt_dev"])
        site_tables = {
            "src_dev": (sd_pos - sd_neg, sd_den),
            "tgt_dev": (td_pos - td_neg, td_den),
        }

        scores_by_model = {}
        scores_by_model["cnn"] = train_site_cnn(source, target, pids, site_labels, site_tables, device)
        scores_by_model["window_clf"] = train_site_window_clf(win_splits, hidx, y_bin_tr, y_bin_dev)
        scores_by_model["window_utility"] = train_site_lgbm("window", sig_splits, win_splits, hidx, y_util_tr, y_util_dev, 0.40)
        scores_by_model["signature"] = train_site_lgbm("signature", sig_splits, win_splits, hidx, y_util_tr, y_util_dev, 0.30)
        scores_by_model["combined_utility"] = train_site_lgbm("combined", sig_splits, win_splits, hidx, y_util_tr, y_util_dev, 0.25)
        scores_by_model["blend_equal"] = blend_equal(
            [scores_by_model["combined_utility"], scores_by_model["window_clf"], scores_by_model["cnn"]]
        )

        regime_res = {}
        for mname, sc in scores_by_model.items():
            regime_res[mname] = evaluate_transfer(mname, source, target, sc, site_labels, site_tables)
        report["regimes"][regime] = regime_res

        RUN.mkdir(parents=True, exist_ok=True)
        (RUN / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nwrote {RUN / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
