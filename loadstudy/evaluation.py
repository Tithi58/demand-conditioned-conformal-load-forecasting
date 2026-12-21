"""Evaluate original and purged REFIT fits with both re-ranked and fixed high-demand subsets."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .conformal import (
    construct,
    evaluate,
    point_metrics,
    scenarios,
    top_quarter,
)
from .data import HORIZONS, HOUR, load_refit, split
from .tests_paired import study_tests

MEASURES = [
    "PICP",
    "MPIW",
    "IntervalScore",
    "Q4_PICP",
    "Q4_MPIW",
    "Q4_IS",
    "CoverageError",
    "Q4_CoverageError",
    "Q4_Shortfall",
    "LowerMiss",
    "UpperMiss",
    "Q4_LowerMiss",
    "Q4_UpperMiss",
]


def read_cache(path):
    with np.load(path, allow_pickle=False) as z:
        d = {key: z[key] for key in z.files}
    for key, x in d.items():
        assert np.isfinite(x).all(), key
    return d


def verify_split(d, parts, k):
    train, scale, cal, test = parts
    assert (int(d["train_n"]), int(d["scale_n"])) == (len(train), len(scale))
    assert pd.DatetimeIndex(d["test_time"]).equals(test.index)
    for name, part in [("cal", cal), ("test", test)]:
        np.testing.assert_array_equal(d["y_" + name], part[f"Target_{k}h"])
        assert (d["sigma_" + name] >= 0.02).all()
        assert (d[name + "_lower"] <= d[name + "_upper"]).all()


def point_results(key, d, s):
    k = key["Horizon"]
    t = pd.DatetimeIndex(d["test_time"])
    obs = d["y_test"]
    preds = {"LightGBM": d["pred_test"], "Persistence": s.reindex(t).to_numpy()}
    for lag in (24, 168):
        preds[f"Seasonal_{lag}h"] = s.reindex(t + (k - lag) * HOUR).to_numpy()
    if k == 24:
        np.testing.assert_array_equal(preds["Persistence"], preds["Seasonal_24h"])
    ok = np.isfinite(np.vstack([obs, *preds.values()])).all(axis=0)
    for name, values in preds.items():
        yield dict(**key, Model=name, **point_metrics(obs[ok], values[ok]))


def mean_scores(frame):
    by = frame.groupby(["Horizon", "Method"])
    result = by[MEASURES].mean()
    result["Min_Q4"] = by.Q4_PICP.min()
    result["Homes_ge_90"] = by.Q4_PICP.apply(lambda x: int((x >= 0.9).sum()))
    return result.reset_index()


def original_sensitivity(d, q4, key):
    for exp, g, alpha, frac, rep, ids in scenarios(key["Household"], len(d["y_cal"])):
        bounds, diag = construct(d, g, alpha, ids)
        for method, pair in bounds.items():
            yield dict(
                **key,
                Experiment=exp,
                Method=method,
                Groups=g,
                Alpha=alpha,
                Calibration_Fraction=frac,
                Repetition=rep,
                **diag,
                **evaluate(d, q4, pair, alpha),
            )


def run(hourly, root):
    power, original, multi, cuts = load_refit(hourly)
    assert sum(map(len, original.values())) == 201760
    assert sum(map(len, multi.values())) == 197467
    counts, robust, repairs, partition_log = [], [], [], []
    sample_sets = ["original", "purged", "fixed_q4"]
    score = {x: [] for x in sample_sets}
    point = {x: [] for x in sample_sets}
    for k in HORIZONS:
        for home in cuts:
            key = dict(Horizon=k, Household=home)
            for label in ["original", "purged"]:
                d = read_cache(root / label / f"H{k}_HH{home}.npz")
                parts = split(multi, cuts, home, k, label == "purged")
                verify_split(d, parts, k)
                point[label].extend(point_results(key, d, power[home]))
                q4 = top_quarter(d["pred_test"])
                bounds, _ = construct(d, 4, 0.1, slice(None))
                if label == "original":
                    start = d
                    base_q4 = q4
                    robust.extend(original_sensitivity(d, q4, key))
                    for policy in ["midpoint", "sort", "base_quantile"]:
                        repairs.append(
                            dict(
                                **key,
                                Repair=policy,
                                **evaluate(d, q4, bounds["AD-CQR"], 0.1, policy),
                            )
                        )
                else:
                    for field in ["test_time", "y_cal", "y_test"]:
                        np.testing.assert_array_equal(start[field], d[field])
                    drop_train = int(start["train_n"] - d["train_n"])
                    drop_scale = int(start["scale_n"] - d["scale_n"])
                    assert 0 <= drop_train <= 19 * k and 0 <= drop_scale <= 19 * k
                    counts.append(
                        dict(
                            **key,
                            Original_train=int(start["train_n"]),
                            Original_scale=int(start["scale_n"]),
                            Removed_train=drop_train,
                            Removed_scale=drop_scale,
                            Cal=len(d["y_cal"]),
                            Test=len(d["y_test"]),
                            Q4=int(q4.sum()),
                            Retained_Q4=int((q4 & base_q4).sum()),
                        )
                    )
                for method, pair in bounds.items():
                    score[label].append(
                        dict(**key, Method=method, **evaluate(d, q4, pair, 0.1))
                    )
                    if label == "purged":
                        score["fixed_q4"].append(
                            dict(
                                **key, Method=method, **evaluate(d, base_q4, pair, 0.1)
                            )
                        )
            for src, frame in multi.items():
                if src == home:
                    continue
                eligible = frame.iloc[
                    : frame.index.searchsorted(cuts[home] - 24 * HOUR)
                ]
                if len(eligible) < 500:
                    continue
                a, b = int(0.6 * len(eligible)), int(0.8 * len(eligible))
                for section, left, right in [("train", 0, a), ("scale", a, b)]:
                    t = eligible.index[left:right]
                    boundary = eligible.index[right]
                    targets = t + k * HOUR
                    before = targets[targets < boundary]
                    assert len(before) > 0
                    partition_log.append(
                        dict(
                            **key,
                            Source=src,
                            Section=section,
                            Original=len(t),
                            Removed=len(t) - len(before),
                            At_boundary=int((targets == boundary).sum()),
                            After_boundary=int((targets > boundary).sum()),
                            Min_gap_hours=(boundary - before[-1]) / HOUR,
                        )
                    )
        print(f"Evaluated {k}h", flush=True)
    counts = pd.DataFrame(counts)
    boundaries = pd.DataFrame(partition_log)
    assert len(boundaries) == 2280 and (boundaries.Min_gap_hours >= 1).all()
    assert (
        boundaries.Removed == boundaries.At_boundary + boundaries.After_boundary
    ).all()
    for section in ["train", "scale"]:
        actual = (
            boundaries[boundaries.Section == section]
            .groupby(["Horizon", "Household"])
            .Removed.sum()
        )
        np.testing.assert_array_equal(
            actual,
            counts.set_index(["Horizon", "Household"]).sort_index()[
                "Removed_" + section
            ],
        )
    counts.to_csv(root / "counts.csv", index=False)
    boundaries.to_csv(root / "boundaries.csv", index=False)
    assert counts.groupby("Horizon").Test.sum().eq(38630).all()
    assert len(robust) == 7140 and len(repairs) == 180
    robust = pd.DataFrame(robust)
    robust.to_csv(root / "sensitivity.csv", index=False)
    pd.DataFrame(repairs).to_csv(root / "repair.csv", index=False)
    for column, code in [
        ("Groups", "9A"),
        ("Alpha", "9B"),
        ("Calibration_Fraction", "9C"),
    ]:
        part = robust[robust.Experiment.str.startswith(code)]
        agg = part.groupby(["Horizon", "Method", column], as_index=False)[
            MEASURES
        ].mean()
        agg.to_csv(root / (column + ".csv"), index=False)
    for label in sample_sets:
        dest = root / label
        dest.mkdir(exist_ok=True)
        data = pd.DataFrame(score[label])
        forecasts = pd.DataFrame(point["purged" if label == "fixed_q4" else label])
        assert len(data) == 420 and len(forecasts) == 240
        tests, rmse = study_tests(data, forecasts)
        assert len(tests) == 72 and len(rmse) == 8
        for df, name in [
            (data, "intervals"),
            (mean_scores(data), "means"),
            (tests, "tests"),
            (forecasts, "points"),
            (rmse, "rmse_tests"),
        ]:
            df.to_csv(dest / (name + ".csv"), index=False)
        print(
            label, int(tests.Significant.sum()), "interval tests below .05 after Holm"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("hourly", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.hourly, args.output)
