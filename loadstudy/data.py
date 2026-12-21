"""Meter readings, forecast origins and per-household temporal splits."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

HORIZONS = (1, 6, 24)
HOUR = pd.Timedelta(hours=1)
FEATURES = [
    "Power_kW",
    "Hour",
    "DayOfWeek",
    "Month",
    "Weekend",
    "Hour_sin",
    "Hour_cos",
    "DOW_sin",
    "DOW_cos",
    "Month_sin",
    "Month_cos",
    "Lag_1h",
    "Lag_2h",
    "Lag_3h",
    "Lag_24h",
    "Lag_48h",
    "Lag_168h",
    "Rolling_Mean_3h",
    "Rolling_Mean_6h",
    "Rolling_Mean_12h",
    "Rolling_Mean_24h",
    "Rolling_Std_24h",
]


def features(s):
    """Naive local timestamps on a complete hourly grid. Missing power stays missing."""
    t = s.index
    assert t.is_unique and ((t[1:] - t[:-1]) == HOUR).all()
    d = pd.DataFrame(
        dict(
            Power_kW=s,
            Hour=t.hour,
            DayOfWeek=t.dayofweek,
            Month=t.month,
            Weekend=(t.dayofweek >= 5).astype(int),
        )
    )
    for name, x, period in [
        ("Hour", t.hour, 24),
        ("DOW", t.dayofweek, 7),
        ("Month", t.month - 1, 12),
    ]:
        angle = 2 * np.pi * x / period
        d[name + "_sin"] = np.sin(angle)
        d[name + "_cos"] = np.cos(angle)
    for k in [1, 2, 3, 24, 48, 168]:
        d[f"Lag_{k}h"] = s.shift(k)
    for k in [3, 6, 12, 24]:
        d[f"Rolling_Mean_{k}h"] = s.shift(1).rolling(k).mean()
    d["Rolling_Std_24h"] = s.shift(1).rolling(24).std()
    assert list(d.columns) == FEATURES
    for k in HORIZONS:
        d[f"Target_{k}h"] = s.shift(-k)
    return d.dropna(subset=FEATURES + ["Target_1h"])


def load_refit(path):
    """Read either the hourly CSV or a study backup that contains the CSV."""
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as z, z.open("Input_Data/Original_REFIT_Hourly.csv") as f:
            raw = pd.read_csv(f, parse_dates=["Time"])
    else:
        raw = pd.read_csv(path, parse_dates=["Time"])
    raw = raw.sort_values(["Household", "Time"])
    power = {
        int(h): p.set_index("Time").Aggregate / 1000
        for h, p in raw.groupby("Household")
    }
    original = {h: features(s) for h, s in power.items()}
    multi = {h: d.dropna() for h, d in original.items()}
    cuts = {h: d.index[int(0.8 * len(d))] for h, d in original.items()}
    return power, original, multi, cuts


def partition(frame, horizon, purge):
    """Fix origin-based boundaries. Remove earlier labels at or beyond the next origin."""
    a, b = int(0.60 * len(frame)), int(0.80 * len(frame))
    train, scale, cal = frame.iloc[:a], frame.iloc[a:b], frame.iloc[b:]
    boundary1, boundary2 = scale.index[0], cal.index[0]
    if purge:
        train = train[train.index + horizon * HOUR < boundary1]
        scale = scale[scale.index + horizon * HOUR < boundary2]
        assert train.index[-1] + horizon * HOUR < boundary1
        assert scale.index[-1] + horizon * HOUR < boundary2
    return train, scale, cal


def split(multi, cuts, held, horizon, purge):
    """Split each source separately. The common target evaluation set never changes."""
    cutoff = cuts[held]
    test = multi[held].loc[cutoff:]
    parts = []
    for home, data in sorted(multi.items()):
        if home == held:
            continue
        eligible = data.iloc[: data.index.searchsorted(cutoff - 24 * HOUR)]
        if len(eligible) < 500:
            continue
        assert eligible.index[-1] + 24 * HOUR < cutoff <= test.index[0]
        parts.append(partition(eligible, horizon, purge))
    assert len(parts) == 19
    return (*[pd.concat(seq) for seq in zip(*parts)], test)
