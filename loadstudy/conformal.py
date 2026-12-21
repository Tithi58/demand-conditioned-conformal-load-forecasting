"""Finite-sample calibration, scoring and sensitivity settings."""

import numpy as np
import pandas as pd


def top_quarter(pred):
    return (
        pd.qcut(pd.Series(pred).rank(method="first"), 4, labels=False).to_numpy() == 3
    )


def cutoff_score(score, alpha):
    n = len(score)
    rank = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if rank > n else np.partition(score, rank - 1)[rank - 1]


def assignment(x, y, g):
    edges = np.quantile(x, np.arange(1, g) / g)
    return (
        edges,
        edges.searchsorted(x, side="right"),
        edges.searchsorted(y, side="right"),
    )


def construct(d, g, alpha, ids):
    y, p, s, lo, hi = (
        d[k][ids] for k in ("y_cal", "pred_cal", "sigma_cal", "cal_lower", "cal_upper")
    )
    pred, w, l, u = (
        d[k] for k in ("pred_test", "sigma_test", "test_lower", "test_upper")
    )
    _, gc, gt = assignment(p, pred, g)
    sizes = np.bincount(gc, minlength=g)

    def corrections(score, tail):
        master = cutoff_score(score, tail)
        by_group = [
            cutoff_score(score[gc == i], tail) if n >= 100 else master
            for i, n in enumerate(sizes)
        ]
        return master, np.array(by_group)[gt]

    residual = np.abs(y - p)
    q = cutoff_score(residual, alpha)
    nq, ng = corrections(residual / s, alpha)
    cq, cg = corrections(np.maximum(lo - y, y - hi), alpha)
    lq, lg = corrections(lo - y, alpha / 2)
    uq, ug = corrections(y - hi, alpha / 2)
    methods = {
        "SCP": (pred - q, pred + q),
        "NCP": (pred - w * nq, pred + w * nq),
        "DC-NCP": (pred - w * ng, pred + w * ng),
        "CQR": (l - cq, u + cq),
        "DC-CQR": (l - cg, u + cg),
        "A-CQR": (l - lq, u + uq),
        "AD-CQR": (l - lg, u + ug),
    }
    extra = dict(
        SymmetricCorrection=cq,
        LowerCorrection=lq,
        UpperCorrection=uq,
        SmallestGroup=sizes.min(),
        FallbackGroups=int((sizes < 100).sum()),
    )
    return methods, extra


def evaluate(d, q4, limits, alpha, repair="midpoint"):
    y = d["y_test"]
    low, high = (arr.copy() for arr in limits)
    inv = low > high
    if repair == "midpoint":
        low[inv] = high[inv] = (low[inv] + high[inv]) / 2
    elif repair == "sort":
        low[inv], high[inv] = high[inv], low[inv]
    elif repair == "base_quantile":
        low[inv], high[inv] = d["test_lower"][inv], d["test_upper"][inv]
    else:
        raise ValueError(repair)
    assert (high >= low).all()
    below, above = y < low, y > high
    ok = ~(below | above)
    width = high - low
    score = width + 2 / alpha * (np.maximum(low - y, 0) + np.maximum(y - high, 0))
    c, c4 = ok.mean(), ok[q4].mean()
    return dict(
        N_Test=len(y),
        N_Q4=int(q4.sum()),
        Hits=int(ok.sum()),
        Q4_Hits=int(ok[q4].sum()),
        InvertedIntervals=int(inv.sum()),
        InvertedQ4=int(inv[q4].sum()),
        PICP=c,
        MPIW=width.mean(),
        IntervalScore=score.mean(),
        CoverageError=abs(c - (1 - alpha)),
        Q4_PICP=c4,
        Q4_MPIW=width[q4].mean(),
        Q4_IS=score[q4].mean(),
        Q4_CoverageError=abs(c4 - (1 - alpha)),
        LowerMiss=below.mean(),
        UpperMiss=above.mean(),
        Q4_LowerMiss=below[q4].mean(),
        Q4_UpperMiss=above[q4].mean(),
        Q4_Shortfall=max(0, 1 - alpha - c4),
    )


def scenarios(h, n):
    for g in (2, 4, 8):
        yield "9A_Demand_Groups", g, 0.10, 1.0, 0, slice(None)
    for a in (0.20, 0.10, 0.05):
        yield "9B_Nominal_Coverage", 4, a, 1.0, 0, slice(None)
    for rep in range(5):
        perm = np.random.default_rng(42 + 100 * h + rep).permutation(n)
        for frac in (0.25, 0.50):
            yield (
                "9C_Calibration_Size",
                4,
                0.10,
                frac,
                rep,
                np.sort(perm[: int(frac * n)]),
            )
    yield "9C_Calibration_Size", 4, 0.10, 1.0, 0, slice(None)


def point_metrics(y, p):
    e = y - p
    return dict(
        N_Test=len(e),
        MAE=np.mean(np.abs(e)),
        RMSE=np.sqrt(np.mean(e**2)),
        R2=1 - (e**2).sum() / ((y - y.mean()) ** 2).sum(),
    )
