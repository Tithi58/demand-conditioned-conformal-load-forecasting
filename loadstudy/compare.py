"""Paired summary of origin-only and label-separated experiments."""

import argparse
from pathlib import Path

import pandas as pd

DESIGNS = ["original", "purged", "fixed_q4"]
KEYS = ["Horizon", "Baseline", "Candidate", "Metric"]


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def collect(root, dest):
    dest.mkdir(exist_ok=True, parents=True)
    counts = read(root / "counts.csv")
    totals = counts.drop(columns="Household").groupby("Horizon").sum()
    totals["Retained_Q4_pct"] = 100 * totals.Retained_Q4 / totals.Q4
    for stage in ["train", "scale"]:
        totals["Removed_" + stage + "_pct"] = (
            100 * totals["Removed_" + stage] / totals["Original_" + stage]
        )
    totals.to_csv(dest / "sample_counts.csv")

    def aggregate(file, external=False, tags=DESIGNS):
        parent = root / "external" if external else root
        return pd.concat(
            [read(parent / x / (file + ".csv")).assign(Design=x) for x in tags],
            ignore_index=True,
        )

    tests = aggregate("tests")
    tests.to_csv(dest / "interval_tests.csv", index=False)
    sig = tests.pivot(index=KEYS, columns="Design", values="Holm_P")[DESIGNS]
    decisions = sig < 0.05
    sig["original_to_purged_changed"] = decisions.original != decisions.purged
    sig["original_to_fixed_changed"] = decisions.original != decisions.fixed_q4
    sig.to_csv(dest / "holm_comparison.csv")
    headline = tests[(tests.Metric == "Q4_PICP") & (tests.Baseline == "NCP")].copy()
    headline["Gain_pp"] = headline.Mean_Change * 100
    headline.to_csv(dest / "q4_gains.csv", index=False)
    print(
        headline[["Design", "Horizon", "Gain_pp", "Holm_P", "Significant"]].to_string(
            index=False
        )
    )
    print("Holm counts", decisions.sum().to_dict())
    print(sig[sig.original_to_purged_changed].to_string())
    means = aggregate("means")
    means.to_csv(dest / "interval_summary.csv", index=False)
    by = means.set_index(["Design", "Horizon", "Method"])
    diff = (by.loc["purged"] - by.loc["original"]).reset_index()
    diff.to_csv(dest / "purged_minus_original.csv", index=False)
    rmse = aggregate("rmse_tests", tags=DESIGNS[:2])
    rmse.to_csv(dest / "rmse_tests.csv", index=False)
    points = aggregate("points", tags=DESIGNS[:2])
    p = points.groupby(["Design", "Horizon", "Model"])
    mean = p[["MAE", "RMSE", "R2"]].mean()
    mean["Matched"] = p.N_Test.sum()
    mean.to_csv(dest / "point_summary.csv")
    external = aggregate("intervals", True)
    external.to_csv(dest / "external_intervals.csv", index=False)
    aggregate("points", True, tags=DESIGNS[:2]).to_csv(
        dest / "external_points.csv", index=False
    )
    boot = aggregate("bootstrap", True)
    boot.to_csv(dest / "external_bootstrap.csv", index=False)
    x = boot[
        (boot.Metric == "Q4_PICP")
        & (boot.Baseline == "NCP")
        & (boot.Protocol == "REFIT-to-UCI")
    ].copy()
    x[["Observed_Change", "CI_Lower", "CI_Upper"]] *= 100
    x["Unit"] = "pp"
    x.to_csv(dest / "transfer_q4_gain_pp.csv", index=False)
    print(
        x[
            ["Design", "Block_Days", "Observed_Change", "CI_Lower", "CI_Upper"]
        ].to_string(index=False)
    )
    assert all(decisions.count() == 72) and len(boot) == 288


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    collect(args.runs, args.destination)
