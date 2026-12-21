"""Export tables 4–9 and study plots from model outputs, with rounding only at display."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import PercentFormatter

from .compare import read
from .data import HORIZONS as horizons
from .tests_paired import pairs


def save(frame, dest, name):
    frame.to_csv(dest / (name + ".csv"), index=False)


def build(root, output):
    tables = output / "tables"
    fig = output / "figures"
    for child in [fig, tables]:
        child.mkdir(exist_ok=True, parents=True)
    methods = ["SCP", "NCP", "DC-NCP", "CQR", "DC-CQR", "A-CQR", "AD-CQR"]
    main = root / "original"
    ext = root / "external" / "original"
    points = read(main / "points.csv")
    hh = read(main / "intervals.csv")
    mean = read(main / "means.csv").set_index(["Horizon", "Method"])
    tests = read(main / "tests.csv")
    groups = read(root / "Groups.csv").set_index(["Horizon", "Method", "Groups"])
    external = read(ext / "intervals.csv").set_index(["Protocol", "Method"])
    rows = []
    for h in horizons:
        for m in ["LightGBM", "Persistence", "Seasonal_24h", "Seasonal_168h"]:
            if h == 24 and m == "Seasonal_24h":
                continue
            selected = points[(points.Horizon == h) & (points.Model == m)]
            name = "Persistence and daily" if h == 24 and m == "Persistence" else m
            rows.append(
                {
                    "Hours": h,
                    "Matched rows": selected.N_Test.sum(),
                    "Method": name,
                    **{
                        col: f"{selected[col].mean():.4f}"
                        for col in ["MAE", "RMSE", "R2"]
                    },
                }
            )
    save(pd.DataFrame(rows), tables, "Table4_point_forecasting")
    t5, t6, t8, t9 = [], [], [], []
    for m in methods:
        row = {"Method": m}
        for h in horizons:
            r = mean.loc[(h, m)]
            row[f"{h}h PICP %"] = f"{100 * r.PICP:.2f}"
            row[f"{h}h MPIW"] = f"{r.MPIW:.3f}"
            row[f"{h}h IntervalScore"] = f"{r.IntervalScore:.3f}"
        t5.append(row)
        t6.append(
            {
                "Method": m,
                **{
                    f"{h}h Minimum %": f"{100 * mean.at[(h, m), 'Min_Q4']:.2f}"
                    for h in horizons
                },
                **{
                    f"{h}h Homes at least 90%": int(mean.at[(h, m), "Homes_ge_90"])
                    for h in horizons
                },
            }
        )
        row = {"Method": m}
        for protocol in ("REFIT-to-UCI", "UCI-to-UCI"):
            e = external.loc[(protocol, m)]
            row[protocol + " PICP %"] = f"{100 * e.PICP:.2f}"
            row[protocol + " MPIW"] = f"{e.MPIW:.3f}"
            row[protocol + " IntervalScore"] = f"{e.IntervalScore:.3f}"
            row[protocol + " Q4 %"] = f"{100 * e.Q4_PICP:.2f}"
        t8.append(row)
        if m in ("DC-NCP", "DC-CQR", "AD-CQR"):
            t9.append(
                {
                    "Method": m,
                    **{
                        f"{h}h {g} groups %": f"{100 * groups.at[(h, m, g), 'Q4_PICP']:.2f}"
                        for h in horizons
                        for g in [2, 4, 8]
                    },
                }
            )
    save(pd.DataFrame(t5), tables, "Table5_intervals")
    save(pd.DataFrame(t6), tables, "Table6_household_Q4")
    rows = []
    for r in tests[tests.Significant].itertuples():
        is_rate = r.Metric in ("Q4_PICP", "CoverageError", "Q4_Shortfall")
        rows.append(
            dict(
                Hours=r.Horizon,
                Baseline=r.Baseline,
                Candidate=r.Candidate,
                Metric=r.Metric,
                Unit="pp" if is_rate else "kW",
                Change=f"{100 * r.Mean_Change:.3f}"
                if is_rate
                else f"{r.Mean_Change:.4f}",
                Holm_p=f"{r.Holm_P:.5f}",
            )
        )
    save(pd.DataFrame(rows), tables, "Table7_significant_tests")
    save(pd.DataFrame(t8), tables, "Table8_external")
    save(pd.DataFrame(t9), tables, "Table9_group_sensitivity")
    boot = read(ext / "bootstrap.csv")
    g = read(ext / "demand_groups.csv")
    means = (
        mean.reset_index()
        .pivot(index="Method", columns="Horizon", values="Q4_PICP")
        .loc[methods]
    )
    focus = boot[
        (boot.Protocol == "REFIT-to-UCI")
        & (boot.Metric.isin(["PICP", "Q4_PICP", "IntervalScore", "Q4_IS"]))
    ].copy()
    coverage = focus.Metric.str.endswith("PICP")
    focus["Unit"] = np.where(coverage, "pp", "kW")
    cols = ["Observed_Change", "CI_Lower", "CI_Upper"]
    focus.loc[coverage, cols] *= 100
    save(focus, output, "transfer_confidence_intervals")
    # Verification views. Use unrounded data for plots.
    ink = "#153047"
    teal = "#00796f"
    blue = "#295d9a"
    rust = "#bc4d29"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#aabac5",
            "axes.labelcolor": ink,
            "text.color": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.titleweight": "bold",
            "axes.titlecolor": ink,
        }
    )

    def start(f, title, sub):
        f.text(0.045, 0.953, title, fontsize=16, weight="bold", va="top")
        f.text(0.045, 0.889, sub, fontsize=10, va="top", color="#445e70")

    def finish(f, name):
        f.savefig(fig / (name + ".png"), dpi=200, facecolor="white")
        plt.close(f)

    f, ax = plt.subplots(figsize=(10, 5.2))
    start(
        f,
        "Q4 coverage by forecast horizon",
        "REFIT   /   Each of the 20 households receives equal weight. The dashed line marks the 90% target.",
    )
    f.subplots_adjust(left=0.14, right=0.97, bottom=0.13, top=0.73)
    y = np.arange(len(methods))
    for i, (h, color, marker) in enumerate(
        zip(horizons, [blue, rust, teal], ["o", "s", "^"])
    ):
        ax.scatter(
            100 * means[h],
            y + 0.21 * (i - 1),
            color=color,
            marker=marker,
            s=42,
            label=f"{h} hour" + ("" if h == 1 else "s"),
            zorder=3,
        )
    ax.set_yticks(y, methods)
    ax.invert_yaxis()
    ax.axvline(90, linestyle="--", color=ink, lw=1.2)
    ax.set_xlim(78.5, 92.5)
    ax.xaxis.set_major_formatter(PercentFormatter(100, 0))
    ax.grid(axis="x", lw=0.6, color="#d3dfe5")
    ax.legend(
        frameon=False,
        ncol=3,
        loc="lower left",
        bbox_to_anchor=(0, 1),
        borderaxespad=0.15,
    )
    finish(f, "Figure2_Q4_coverage")
    f, axs = plt.subplots(1, 3, figsize=(13, 7.5))
    start(
        f,
        "Q4 coverage across households",
        "REFIT   /   Cells show coverage in percent. The colour scale is centred at the 90% target.",
    )
    f.subplots_adjust(left=0.08, right=0.91, top=0.80, bottom=0.14, wspace=0.11)
    for i, (h, ax) in enumerate(zip(horizons, axs)):
        wide = (
            hh[hh.Horizon == h].pivot(
                index="Household", columns="Method", values="Q4_PICP"
            )[methods]
            * 100
        )
        norm = TwoSlopeNorm(vmin=40, vcenter=90, vmax=100)
        im = ax.imshow(wide, cmap="RdBu", norm=norm, aspect="auto")
        for j, row in enumerate(wide.to_numpy()):
            for k, v in enumerate(row):
                rgb = im.cmap(norm(v))[:3]
                textcolor = (
                    "white" if np.dot(rgb, [0.299, 0.587, 0.114]) < 0.53 else "#101f32"
                )
                ax.text(
                    k,
                    j,
                    f"{v:.1f}",
                    ha="center",
                    va="center",
                    color=textcolor,
                    fontsize=7.5,
                )
        ax.set_xticks(range(7), methods, rotation=42, ha="right", fontsize=8)
        ax.set_yticks(range(20), wide.index if i == 0 else [""] * 20, fontsize=9)
        ax.tick_params(length=0)
        if i == 0:
            ax.set_ylabel("Household")
        ax.set_title(f"{h} hour" + ("" if h == 1 else "s"), pad=9)
    cb = f.colorbar(
        im, cax=f.add_axes([0.93, 0.14, 0.012, 0.66]), ticks=[40, 60, 80, 90, 95, 100]
    )
    cb.ax.tick_params(labelsize=8)
    finish(f, "Figure3_households")
    g = g[g.Protocol == "REFIT-to-UCI"]
    f, ax = plt.subplots(figsize=(9.4, 5.2))
    start(
        f,
        "Source-defined demand groups",
        f"Transfer calibration places {g.Test_rows.iloc[-1]:,} of {g.Test_rows.sum():,} UCI test hours in G4. The shared Q4 contains {g.Shared_Q4_rows.sum():,} hours.",
    )
    f.subplots_adjust(left=0.09, right=0.97, top=0.73, bottom=0.11)
    for i, (label, col, color) in enumerate(
        [
            ("REFIT calibration", "Calibration_rows", blue),
            ("UCI test", "Test_rows", teal),
        ]
    ):
        bars = ax.bar(
            g.Group + (i - 0.5) * 0.36,
            100 * g[col] / g[col].sum(),
            width=0.34,
            color=color,
            label=label,
        )
        ax.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=9)
    ax.set_xticks(range(1, 5), ["G1", "G2", "G3", "G4"])
    ax.yaxis.set_major_formatter(PercentFormatter(100, 0))
    ax.set_ylim(0, 73)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d3dfe5", lw=0.6)
    ax.legend(ncol=2, frameon=False, loc="lower left", bbox_to_anchor=(0, 1))
    finish(f, "Figure4_demand_groups")
    f, axs = plt.subplots(2, 2, figsize=(12.5, 7.8))
    start(
        f,
        "REFIT-to-UCI transfer effects",
        "Candidate minus baseline, with 95% pointwise intervals from 5,000 paired calendar-block draws. Lower scores indicate better intervals.",
    )
    f.subplots_adjust(
        left=0.18, right=0.97, bottom=0.13, top=0.78, hspace=0.45, wspace=0.2
    )
    for j, (ax, metric, title) in enumerate(
        zip(
            axs.flat,
            ["PICP", "Q4_PICP", "IntervalScore", "Q4_IS"],
            [
                "Overall coverage (pp)",
                "Q4 coverage (pp)",
                "Overall interval score (kW)",
                "Q4 interval score (kW)",
            ],
        )
    ):
        ax.set_title(title, loc="left", fontsize=11, pad=9)
        ax.axvline(0, color=ink, ls="--", lw=1)
        for i, (days, color, marker) in enumerate([(7, blue, "o"), (14, rust, "s")]):
            v = (
                focus[(focus.Metric == metric) & (focus.Block_Days == days)]
                .set_index(["Baseline", "Candidate"])
                .loc[pairs]
            )
            ax.errorbar(
                v.Observed_Change,
                np.arange(4) + 0.24 * (i - 0.5),
                xerr=np.stack(
                    [v.Observed_Change - v.CI_Lower, v.CI_Upper - v.Observed_Change]
                ),
                fmt=marker,
                ms=5,
                lw=1.8,
                capsize=3,
                color=color,
                label=f"{days}-day blocks",
            )
        ax.set_yticks(
            range(4),
            [y + " vs " + x for x, y in pairs] if j % 2 == 0 else [""] * 4,
            fontsize=9,
        )
        ax.set_ylim(3.5, -0.5)
        ax.grid(axis="x", lw=0.5, color="#d3dfe5")
        ax.tick_params(labelsize=9)
    axs[0, 0].legend(
        frameon=False,
        ncol=2,
        bbox_to_anchor=(0.525, 0.01),
        bbox_transform=f.transFigure,
        loc="lower center",
    )
    finish(f, "Figure5_transfer_effects")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    build(args.runs, args.output)
