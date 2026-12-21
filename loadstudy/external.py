"""External one-hour transfer and local validation on the same UCI test series."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .bootstrap import paired_blocks
from .conformal import assignment, construct, evaluate, point_metrics, top_quarter
from .data import HOUR, features, load_refit, partition
from .fit import fit_predict


def local_parts(path):
    with ZipFile(path) as z:
        (name,) = [
            x for x in z.namelist() if Path(x).name == "household_power_consumption.txt"
        ]
        with z.open(name) as f:
            raw = pd.read_csv(
                f,
                sep=";",
                usecols=["Date", "Time", "Global_active_power"],
                na_values=["?"],
            )
    index = pd.to_datetime(raw.Date + " " + raw.Time, format="%d/%m/%Y %H:%M:%S")
    assert index.is_unique and index.diff().dropna().eq(pd.Timedelta(minutes=1)).all()
    power = pd.Series(raw.Global_active_power.to_numpy(), index=index)
    hours = power.resample("1h").agg(["mean", "count"])
    data = features(hours["mean"].where(hours["count"] == 60))
    end = int(0.80 * len(data))
    test = data.iloc[end:]
    train, scale, cal = partition(data.iloc[:end], 1, True)
    cal = cal[cal.index + HOUR < test.index[0]]
    assert list(map(len, [train, scale, cal, test])) == [15137, 5045, 5046, 6308]
    assert cal.index[-1] + HOUR < test.index[0]
    return train, scale, cal, test


def transfer_parts(original, purge):
    parts = [partition(df, 1, purge) for df in original.values()]
    return tuple(pd.concat(group) for group in zip(*parts))


def score(datasets, common, times, directory):
    directory.mkdir(exist_ok=True, parents=True)
    intervals, points, groups = [], [], []
    values = {}
    for protocol, d in datasets.items():
        y = d["y_test"]
        points.append(
            dict(
                Protocol=protocol,
                N_Train=int(d["train_n"]),
                N_Scale=int(d["scale_n"]),
                N_Cal=len(d["y_cal"]),
                **point_metrics(y, d["pred_test"]),
            )
        )
        _, gc, gt = assignment(d["pred_cal"], d["pred_test"], 4)
        for group in range(4):
            groups.append(
                dict(
                    Protocol=protocol,
                    Group=group + 1,
                    Calibration_rows=int((gc == group).sum()),
                    Test_rows=int((gt == group).sum()),
                    Shared_Q4_rows=int(((gt == group) & common).sum()),
                )
            )
        bounds, _ = construct(d, 4, 0.10, slice(None))
        for m, (l, u) in bounds.items():
            intervals.append(
                dict(Protocol=protocol, Method=m, **evaluate(d, common, (l, u), 0.10))
            )
            inv = l > u
            midpoint = (l + u) / 2
            lower, upper = np.where(inv, midpoint, l), np.where(inv, midpoint, u)
            values[protocol, m] = dict(
                PICP=((lower <= y) & (y <= upper)).astype(float),
                MPIW=upper - lower,
                IntervalScore=upper
                - lower
                + 20 * np.maximum(lower - y, 0)
                + 20 * np.maximum(y - upper, 0),
            )
    boots = paired_blocks(times, common, values)
    assert len(boots) == 96 and (boots.N_Valid == 5000).all()
    for label, df in [
        ("intervals", intervals),
        ("points", points),
        ("demand_groups", groups),
        ("bootstrap", boots),
    ]:
        pd.DataFrame(df).to_csv(directory / (label + ".csv"), index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("hourly", type=Path)
    p.add_argument("uci", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    _, original, _, _ = load_refit(args.hourly)
    local = local_parts(args.uci)
    test = local[-1]
    args.output.mkdir(exist_ok=True, parents=True)
    local_fit = fit_predict(*local, 1, threads=1)
    np.savez_compressed(args.output / "local.npz", **local_fit)
    first = None
    for label, purge in [("original", False), ("purged", True)]:
        parts = transfer_parts(original, purge)
        fit = fit_predict(*parts, test, 1, threads=1)
        np.savez_compressed(args.output / (label + "_transfer.npz"), **fit)
        np.testing.assert_array_equal(fit["y_test"], local_fit["y_test"])
        datasets = {"REFIT-to-UCI": fit, "UCI-to-UCI": local_fit}
        q = top_quarter(fit["pred_test"])
        if not purge:
            first = q
            first_cal = fit["y_cal"]
        else:
            np.testing.assert_array_equal(first_cal, fit["y_cal"])
            score(datasets, first, test.index, args.output / "fixed_q4")
        score(datasets, q, test.index, args.output / label)
        print(
            label,
            "source rows",
            [len(p) for p in parts],
            "Q4 membership retained",
            int((q & first).sum()),
            "of",
            int(first.sum()),
            flush=True,
        )


if __name__ == "__main__":
    main()
