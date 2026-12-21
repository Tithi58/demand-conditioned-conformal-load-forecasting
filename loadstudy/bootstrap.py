"""Paired calendar-block bootstrap with common draws across methods."""

import numpy as np
import pandas as pd

from .tests_paired import pairs


def paired_blocks(times, common, arrays):
    records = []
    for days in (7, 14):
        blocks, ids = np.unique(
            (times - times.min().normalize()).days // days, return_inverse=True
        )
        draws = np.random.default_rng(42 + days).integers(
            0, len(blocks), size=(5000, len(blocks))
        )
        for protocol in ("REFIT-to-UCI", "UCI-to-UCI"):
            for a, b in pairs:
                for field in ["PICP", "MPIW", "IntervalScore"]:
                    delta = arrays[(protocol, b)][field] - arrays[(protocol, a)][field]
                    for use_q4 in [False, True]:
                        mask = common if use_q4 else np.ones(len(times), bool)
                        name = (
                            ("Q4_" + ("IS" if field == "IntervalScore" else field))
                            if use_q4
                            else field
                        )
                        sums = np.bincount(
                            ids[mask], weights=delta[mask], minlength=len(blocks)
                        )
                        sizes = np.bincount(ids[mask], minlength=len(blocks))
                        den = sizes[draws].sum(axis=1)
                        valid = den > 0
                        changes = sums[draws].sum(axis=1)[valid] / den[valid]
                        low, high = np.quantile(changes, [0.025, 0.975])
                        records.append(
                            dict(
                                Protocol=protocol,
                                Block_Days=days,
                                Baseline=a,
                                Candidate=b,
                                Metric=name,
                                Observed_Change=delta[mask].mean(),
                                CI_Lower=low,
                                CI_Upper=high,
                                CI_Excludes_Zero=low > 0 or high < 0,
                                N_Blocks=len(blocks),
                                N_Valid=valid.sum(),
                            )
                        )
    return pd.DataFrame(records)
