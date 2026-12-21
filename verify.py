"""Compare generated numerical outputs to reference files without accessing meter data."""

import argparse
from pathlib import Path

import pandas as pd

REFERENCE = Path(__file__).resolve().parent / "reference"


def compare(output, reference=REFERENCE):
    count = 0
    failures = []
    for src in sorted(reference.rglob("*.csv")):
        target = output / src.relative_to(reference)
        if not target.exists():
            failures.append(f"Missing {target}")
            continue
        old = pd.read_csv(src, float_precision="round_trip")
        new = pd.read_csv(target, float_precision="round_trip")
        try:
            pd.testing.assert_frame_equal(
                old, new, atol=1e-10, rtol=1e-10, check_dtype=False
            )
            count += 1
        except AssertionError as err:
            failures.append(f"{target.name} differs. {str(err)[:320]}")
    if failures:
        raise ValueError("\n".join(failures))
    if not count:
        raise ValueError("No reference CSV files found")
    print(count, "reference files matched")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary", type=Path)
    compare(p.parse_args().summary)
