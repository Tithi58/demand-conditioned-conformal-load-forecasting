"""Convert the public Processed_Data_CSV House_N files to the study hourly grid (watts)."""

import argparse
import re
from pathlib import Path

import pandas as pd


def hourly_house(path, house, chunk_size=500_000):
    pieces = []
    for readings in pd.read_csv(
        path, usecols=["Time", "Aggregate"], chunksize=chunk_size
    ):
        readings["Time"] = pd.to_datetime(readings.Time, errors="coerce")
        readings["Aggregate"] = pd.to_numeric(readings.Aggregate, errors="coerce")
        valid = readings.dropna(subset=["Time", "Aggregate"])
        if len(valid):
            pieces.append(
                valid.set_index("Time").Aggregate.resample("1h").agg(["sum", "count"])
            )
    if not pieces:
        raise ValueError(f"No valid observations in {path}")
    sums = pd.concat(pieces).groupby(level=0).sum().asfreq("1h")
    # Sums and counts are combined before division. Gaps never become zero power.
    power = (sums["sum"] / sums["count"].where(sums["count"] > 0)).rename("Aggregate")
    return power.reset_index().assign(Household=house)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Directory of extracted House_N.csv files")
    p.add_argument("output", type=Path, help="Hourly CSV destination")
    args = p.parse_args()
    files = {}
    for path in args.source.rglob("House_*.csv"):
        match = re.fullmatch(r"House_(\d+)\.csv", path.name)
        if match:
            home = int(match[1])
            if home in files:
                raise ValueError(f"Duplicate input for home {home}")
            files[home] = path
    if set(files) != set(range(1, 22)) - {14}:
        raise ValueError(
            "Expected the 20 processed REFIT homes, IDs 1 through 21 except 14."
        )
    hourly = pd.concat(
        [hourly_house(files[i], i) for i in sorted(files)], ignore_index=True
    )
    hourly["Aggregate_kW"] = hourly.Aggregate / 1000
    args.output.parent.mkdir(exist_ok=True, parents=True)
    hourly.to_csv(args.output, index=False)
    print("Hourly records", len(hourly), "missing", hourly.Aggregate.isna().sum())
    if (len(hourly), hourly.Aggregate.isna().sum()) != (261064, 29094):
        raise ValueError(
            "Check the input edition before fitting. Hourly counts differ from the study."
        )


if __name__ == "__main__":
    main()
