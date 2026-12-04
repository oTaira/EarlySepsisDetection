"""Source-only hospital transfer: values/trends, measurement cadence, or both.

Run: python -u audit_source_only.py
Only raw hourly arrays and split indices are inputs. Freeze all six fits before
opening test. No target recalibration or pooled feature selection.
"""
import csv
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from dataset import PHYSIO, PROCESSED
from utility import DT_OPTIMAL, best_predictions, hour_utility, normalized_utility
from winner_data import load_raw

RUN = Path(__file__).resolve().parent / "runs" / "source_only_transfer"
ARMS = ("values", "cadence", "both")
SEED = 230
PARAMS = dict(objective="regression", metric="l2", learning_rate=.03,
              num_leaves=31, min_data_in_leaf=400, lambda_l1=1., lambda_l2=5.,
              feature_fraction=1., bagging_fraction=.8, bagging_freq=1,
              num_threads=8, seed=SEED, deterministic=True, force_col_wise=True, verbosity=-1)
VALUE_FIELDS = ("current", "mean6", "mean24", "change6", "change24")
CADENCE_FIELDS = ("observed", "count6", "count24", "hours_since_capped24")


def cohort(split, site):
    raw, y, offsets = load_raw(split)
    with (PROCESSED / f"{split}_index.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    np.testing.assert_array_equal([int(r["start"]) for r in rows], offsets[:-1])
    np.testing.assert_array_equal([int(r["n_hours"]) for r in rows], np.diff(offsets))
    ids, stays, labels = [], [], []
    for r, a, b in zip(rows, offsets[:-1], offsets[1:]):
        if r["hospital"] == site:
            ids.append(r["patient_id"])
            stays.append(raw[a:b])
            labels.append(y[a:b])
    assert ids and len(set(ids)) == len(ids)
    return ids, stays, labels


def imputer(stays):
    phys = np.concatenate([r[:, :len(PHYSIO)] for r in stays])
    keep = np.flatnonzero(np.isfinite(phys).any(axis=0))
    med = np.array([np.median(col[np.isfinite(col)]) for col in phys.T[keep]], dtype="f4")
    return keep, med


def features(raw, channels, med):
    """Current and past within a single stay. Missing values never cross stays."""
    v = raw[:, channels]
    obs = np.isfinite(v)
    t = raw[:, -1]  # ICULOS in the raw 40-column matrix (no label column)
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Expected finite, strictly increasing ICU hours")
    row = np.arange(len(t))
    last = np.maximum.accumulate(np.where(obs, row[:, None], -1), axis=0)
    safe = np.maximum(last, 0)
    filled = np.where(last >= 0, np.take_along_axis(v, safe, axis=0), med)
    sum_v = np.vstack([np.zeros(len(channels)), np.cumsum(filled, axis=0, dtype="d")])
    sum_m = np.vstack([np.zeros(len(channels), dtype=int), np.cumsum(obs, axis=0)])
    means, changes, counts = [], [], []
    for w in (6, 24):
        start = np.searchsorted(t, t-w, side="right")
        n = (row+1-start)[:, None]
        means.append((sum_v[1:] - sum_v[start]) / n)
        changes.append(filled - filled[np.maximum(start-1, 0)])
        counts.append(sum_m[1:] - sum_m[start])
    since = np.where(last < 0, 24, np.minimum(24, t[:, None]-t[safe]))
    return np.column_stack([filled, *means, *changes, obs, *counts, since]).astype("f4")


def matrix(stays, ch, med):
    width = len(ch) * (len(VALUE_FIELDS) + len(CADENCE_FIELDS))
    out = np.empty((sum(map(len, stays)), width), dtype="f4")
    p = 0
    for stay in stays:
        out[p:p+len(stay)] = features(stay, ch, med)
        p += len(stay)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite engineered feature")
    return out


def targets(labels):
    return np.concatenate([np.subtract(*hour_utility(y)) for y in labels])


def best_threshold(score, gain):
    """Exact source-dev utility optimum, including silence, across distinct scores."""
    idx = np.argsort(-score, kind="stable")
    s = score[idx]
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
    earned = np.r_[0., np.cumsum(gain[idx])[ends]]
    cuts = np.r_[np.nextafter(s[0], np.inf), s[ends]]
    return float(cuts[np.argmax(earned)])


def evaluate(labels, score, threshold):
    cuts = np.cumsum([len(y) for y in labels])[:-1]
    alarms = np.split(score >= threshold, cuts)
    # Columns: gain over silence, oracle gain, false alarms, quiet-stay hours,
    # warned strictly before onset, septic stays, warned in 12h before onset.
    by_stay = []
    for y, a in zip(labels, alarms):
        gain = np.subtract(*hour_utility(y))
        septic = bool(y.any())
        onset = int(y.argmax() - DT_OPTIMAL) if septic else 0
        by_stay.append([gain @ a, gain @ best_predictions(y),
                        0 if septic else a.sum(), 0 if septic else len(y),
                        a[:onset].any(), septic, a[max(0, onset-12):onset].any()])
    per = np.asarray(by_stay, dtype=float)
    g, oracle, fp, quiet, warned, septic, timely = per.sum(axis=0)
    u = normalized_utility(labels, alarms)
    np.testing.assert_allclose(g/oracle, u, atol=1e-10)
    return dict(utility=u, fp_per_100=100*fp/quiet, warned_fraction=warned/septic,
                warned_12h_fraction=timely/septic, warned=int(warned), septic=int(septic),
                patients=len(labels)), per


def paired_ci(both, values):
    """Percentile CI on paired utility difference; resample patients, not hours."""
    np.testing.assert_array_equal(both[:, 1], values[:, 1])
    delta, denom = both[:, 0]-values[:, 0], both[:, 1]
    rng = np.random.default_rng(SEED)
    sim = []
    for _ in range(50):
        ids = rng.integers(len(delta), size=(100, len(delta)))
        sim.extend(delta[ids].sum(axis=1)/denom[ids].sum(axis=1))
    return dict(delta=float(delta.sum()/denom.sum()), ci95=np.quantile(sim, [.025,.975]).tolist())


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def fit(site):
    ids, stays, train_y = cohort("train", site)
    d_ids, d_stays, dev_y = cohort("dev", site)
    assert set(ids).isdisjoint(d_ids)
    ch, med = imputer(stays)
    x, xd = matrix(stays, ch, med), matrix(d_stays, ch, med)
    g, gd = targets(train_y), targets(dev_y)
    varying = x.min(axis=0) != x.max(axis=0)
    width = len(ch)*len(VALUE_FIELDS)
    names = [f"{PHYSIO[i]}:{field}" for field in VALUE_FIELDS+CADENCE_FIELDS for i in ch]
    record = dict(train_patients=len(ids), dev_patients=len(d_ids), channels=ch.tolist(),
                  source_medians=med.tolist(), dropped_variables=[v for i,v in enumerate(PHYSIO) if i not in ch],
                  arms={})
    for arm in ARMS:
        selected = varying.copy()
        if arm == "values":
            selected[width:] = False
        if arm == "cadence":
            selected[:width] = False
        cols = np.flatnonzero(selected)
        tr = lgb.Dataset(np.ascontiguousarray(x[:, cols]), label=g)
        dv = lgb.Dataset(np.ascontiguousarray(xd[:, cols]), label=gd, reference=tr)
        model = lgb.train(PARAMS, tr, num_boost_round=500, valid_sets=[dv],
                          callbacks=[lgb.early_stopping(40, verbose=False)])
        pred = model.predict(xd[:, cols], num_threads=8)
        cutoff = best_threshold(pred, gd)
        dev, _ = evaluate(dev_y, pred, cutoff)
        model.save_model(str(RUN / f"{site}_{arm}.txt"))
        record["arms"][arm] = dict(columns=cols.tolist(), names=[names[i] for i in cols],
                                   trees=model.best_iteration, cutoff=cutoff, dev=dev)
        print(f"{site} {arm}: froze {model.best_iteration} trees / {len(cols)} columns; "
              f"cut={cutoff:.5f}, source dev utility={dev['utility']:.4f}", flush=True)
    return record


def test(source, site, record):
    ids, stays, labels = cohort("test", site)
    x = matrix(stays, np.array(record["channels"]), np.array(record["source_medians"], dtype="f4"))
    report, per = {}, {}
    for arm, cfg in record["arms"].items():
        model = lgb.Booster(model_file=str(RUN / f"{source}_{arm}.txt"))
        scores = model.predict(x[:, cfg["columns"]], num_threads=8)
        report[arm], per[arm] = evaluate(labels, scores, cfg["cutoff"])
        print(f"{source}->{site} {arm}: {report[arm]}", flush=True)
    assert len(ids) == len(per["both"])
    report["both_minus_values"] = paired_ci(per["both"], per["values"])
    print(f"{source}->{site} both minus values: {report['both_minus_values']}", flush=True)
    return report


def checks():
    v = np.array([[np.nan, 7, 1], [1, np.nan, 2], [np.nan, 8, 3], [3, 5, 7]], dtype="f4")
    c, m = np.arange(2), np.array([2, 6])
    all_x = features(v, c, m)
    for n in range(1, len(v)+1):
        np.testing.assert_array_equal(all_x[:n], features(v[:n], c, m))
    alt = v.copy()
    alt[:, :2] *= 3
    np.testing.assert_array_equal(features(alt,c,m)[:,10:], all_x[:,10:])
    np.testing.assert_array_equal(all_x[:, :2], [[2,7],[1,7],[1,8],[3,5]])
    np.testing.assert_array_equal(all_x[-1,12:14], [2,2])  # trailing (1,7]
    np.testing.assert_array_equal(all_x[0,-2:], [24,0])
    s = np.array([.5,.5,.7,.9])
    for g in (np.array([3.,-4.,2.,-1.]), -np.ones(4)):
        threshold = best_threshold(s, g)
        assert g @ (s >= threshold) == max(g @ (s >= k) for k in [*s, 1.])
    y = [np.zeros(2, dtype=int), np.r_[np.zeros(2,dtype=int), np.ones(8,dtype=int)]]
    # Onset at index 8: alarm at 8 is not a pre-onset warning; at 7 is.
    p = np.zeros(12); p[[0,10]]=1
    a, _ = evaluate(y,p,.5)
    assert a["warned"] == 0 and a["fp_per_100"] == 50
    p[9]=1
    assert evaluate(y,p,.5)[0]["warned"] == 1


def main():
    checks()
    RUN.mkdir(parents=True, exist_ok=True)
    frozen = {s: fit(s) for s in ("A","B")}
    save(RUN / "frozen.json", dict(params=PARAMS, sources=frozen))
    results = {src: {site: test(src,site,frozen[src]) for site in ("A","B")} for src in ("A","B")}
    save(RUN / "metrics.json", dict(
        protocol="Raw physiology only; source train medians and nonconstant columns; source dev L2 early "
                 "stopping and utility cutoff; all six fits frozen before test. No target recalibration.",
        endpoints="Official normalized utility; FP per 100 hours on never-septic stays; any alarm strictly "
                  "before scorer-implied onset, and separately in [onset-12,onset), among all septic stays.",
        feature_groups=dict(values=VALUE_FIELDS, cadence=CADENCE_FIELDS),
        paired_interval="5000 paired bootstrap samples of whole stays per test hospital, fixed fitted models.",
        results=results))


if __name__ == "__main__":
    main()
