"""Two-sided signed ranks with separate Holm families for intervals and point RMSE."""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .data import HORIZONS as H

pairs = [
    ("NCP", "DC-NCP"),
    ("CQR", "DC-CQR"),
    ("A-CQR", "AD-CQR"),
    ("DC-CQR", "AD-CQR"),
]


def paired_test(a, b):
    assert len(a) == len(b) == 20 and np.isfinite([a, b]).all()
    difference = np.round(b - a, 12)
    if (difference == 0).all():
        return difference, 0.0, 1.0
    w, p = wilcoxon(
        difference, alternative="two-sided", zero_method="wilcox", method="auto"
    )
    return difference, w, p


def holm(rows):
    d = pd.DataFrame(rows)
    ps = d.P_Value.to_numpy()
    order = np.argsort(ps)
    corrected = np.empty(len(ps))
    corrected[order] = np.minimum(
        1.0, np.maximum.accumulate(ps[order] * np.arange(len(ps), 0, -1))
    )
    return d.assign(Holm_P=corrected, Significant=corrected < 0.05)


def study_tests(main, points):
    interval_tests, point_tests = [], []
    for k in H:
        for baseline, candidate in pairs:
            for metric in [
                "IntervalScore",
                "MPIW",
                "CoverageError",
                "Q4_PICP",
                "Q4_IS",
                "Q4_Shortfall",
            ]:
                x = main[main.Horizon == k].pivot(
                    index="Household", columns="Method", values=metric
                )
                a, b = x[baseline].to_numpy(), x[candidate].to_numpy()
                delta, w, p = paired_test(a, b)
                interval_tests.append(
                    dict(
                        Horizon=k,
                        Baseline=baseline,
                        Candidate=candidate,
                        Metric=metric,
                        N_Households=len(a),
                        Baseline_Mean=a.mean(),
                        Candidate_Mean=b.mean(),
                        Mean_Change=delta.mean(),
                        Median_Change=np.median(delta),
                        N_Higher=(delta > 0).sum(),
                        N_Lower=(delta < 0).sum(),
                        N_Tied=(delta == 0).sum(),
                        Wilcoxon_W=w,
                        P_Value=p,
                    )
                )
        x = points[points.Horizon == k].pivot(
            index="Household", columns="Model", values="RMSE"
        )
        for baseline in ["Persistence", "Seasonal_24h", "Seasonal_168h"]:
            if k == 24 and baseline == "Seasonal_24h":
                continue
            a, b = x[baseline].to_numpy(), x.LightGBM.to_numpy()
            delta, w, p = paired_test(a, b)
            point_tests.append(
                dict(
                    Horizon=k,
                    Baseline=baseline,
                    Baseline_RMSE=a.mean(),
                    LightGBM_RMSE=b.mean(),
                    RMSE_Change=delta.mean(),
                    RMSE_Reduction_Percent=-100 * delta.mean() / a.mean(),
                    Households_Improved=(delta < 0).sum(),
                    Wilcoxon_W=w,
                    P_Value=p,
                )
            )
    tests = holm(interval_tests)
    rmse = holm(point_tests)
    return tests, rmse
