"""Small deterministic checks requiring no meter files or archived predictions."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from loadstudy.bootstrap import paired_blocks
from loadstudy.conformal import (
    assignment,
    construct,
    cutoff_score,
    evaluate,
    scenarios,
    top_quarter,
)
from loadstudy.data import FEATURES, HOUR, features, partition, split
from loadstudy.fit import fit_predict
from loadstudy.prepare import hourly_house
from loadstudy.tests_paired import holm, paired_test, pairs


class Inputs(unittest.TestCase):
    def test_weighted_meter_hours_with_gap(self):
        with TemporaryDirectory() as folder:
            f = Path(folder) / "House_1.csv"
            f.write_text(
                "Time,Aggregate\n2020-01-01 00:00:00,100\n2020-01-01 00:30:00,400\n"
                "2020-01-01 00:50:00,100\n2020-01-01 02:00:00,300\n"
            )
            frame = hourly_house(f, 1, chunk_size=2)
        np.testing.assert_allclose(frame.Aggregate, [200, np.nan, 300], equal_nan=True)

    def test_no_future_in_features(self):
        t = pd.date_range("2014-01-01", periods=600, freq="h")
        s = pd.Series(np.arange(600.0), index=t)
        f = features(s)
        self.assertEqual(len(FEATURES), 22)
        self.assertEqual(f.at[t[200], "Rolling_Mean_3h"], 198)
        self.assertEqual(f.at[t[200], "Target_24h"], 224)
        s.iloc[201:] += 500
        np.testing.assert_allclose(
            f.loc[t[200], FEATURES], features(s).loc[t[200], FEATURES]
        )
        s.iloc[185] = np.nan
        self.assertNotIn(t[200], features(s).index)

    def test_strict_boundaries(self):
        frame = pd.DataFrame(index=pd.date_range("2014-01-01", periods=1000, freq="h"))
        train0, scale0, cal0 = partition(frame, 24, False)
        self.assertEqual((len(train0), len(scale0), len(cal0)), (600, 200, 200))
        for k in (1, 6, 24):
            a, b, c = partition(frame, k, True)
            self.assertEqual((len(a), len(b)), (600 - k, 200 - k))
            self.assertLess(a.index[-1] + k * HOUR, b.index[0])
            self.assertLess(b.index[-1] + k * HOUR, c.index[0])
            pd.testing.assert_frame_equal(c, cal0)

    def test_gap_at_boundary_does_not_cost_extra_rows(self):
        start = pd.date_range("2015-01-01", periods=600, freq="h")
        times = start.append(
            pd.date_range(start[-1] + 30 * HOUR, periods=400, freq="h")
        )
        frame = pd.DataFrame(index=times)
        self.assertEqual(len(partition(frame, 24, True)[0]), 600)

    def test_held_out_home(self):
        t = pd.date_range("2014-01-01", periods=1000, freq="h")
        data = {i: pd.DataFrame({"home": i}, index=t) for i in range(20)}
        cuts = {0: t[850]}
        for mode in [False, True]:
            *parts, test = split(data, cuts, 0, 6, mode)
            self.assertEqual(len(test), 150)
            self.assertTrue(test.home.eq(0).all())
            for part in parts:
                self.assertFalse(part.home.eq(0).any())
                self.assertLess(part.index.max() + 24 * HOUR, test.index[0])


class Intervals(unittest.TestCase):
    def test_conformal_rank(self):
        self.assertEqual(cutoff_score(np.arange(10), 0.1), 9)
        self.assertTrue(np.isinf(cutoff_score(np.arange(7), 0.1)))

    def test_group_is_distinct_from_retrospective_q4(self):
        x = np.arange(8.0)
        edges, _, group = assignment(x, np.array([1.75, 6, 6, 6]), 4)
        np.testing.assert_equal(edges, [1.75, 3.5, 5.25])
        np.testing.assert_equal(group, [1, 3, 3, 3])
        np.testing.assert_equal(
            top_quarter([1.75, 6, 6, 6]), [False, False, False, True]
        )

    def test_fallback_and_inversion(self):
        cache = {
            "y_cal": np.arange(40.0),
            "pred_cal": np.zeros(40),
            "sigma_cal": np.ones(40),
            "cal_lower": np.zeros(40),
            "cal_upper": np.zeros(40),
            "pred_test": np.ones(4),
            "sigma_test": np.ones(4),
            "test_lower": np.zeros(4),
            "test_upper": np.ones(4),
            "y_test": np.array([1.0, 2.0, 3.0, 4.0]),
        }
        methods, extra = construct(cache, 4, 0.1, slice(None))
        self.assertEqual(len(methods), 7)
        self.assertEqual(extra["FallbackGroups"], 4)
        for x, y in pairs[:3]:
            np.testing.assert_allclose(methods[x], methods[y])
        r = evaluate(
            cache,
            np.array([False, False, False, True]),
            (np.array([2.0, 2.0, 0.0, 0.0]), np.array([0.0, 2.0, 3.0, 3.0])),
            0.1,
        )
        self.assertEqual(r["InvertedIntervals"], 1)
        self.assertEqual(r["PICP"], 0.75)
        self.assertEqual(r["Q4_IS"], 23)
        self.assertEqual(len(list(scenarios(1, 400))), 17)

    def test_paired_statistics(self):
        d = holm([{"P_Value": x} for x in [0.04, 0.001, 0.03]])
        np.testing.assert_allclose(d.Holm_P, [0.06, 0.003, 0.06])
        self.assertEqual(paired_test(np.zeros(20), np.zeros(20))[2], 1)

    def test_block_resampling(self):
        times = pd.date_range("2010-01-01", periods=24 * 90, freq="h")
        common = np.arange(len(times)) % 4 == 0
        names = ["NCP", "DC-NCP", "CQR", "DC-CQR", "A-CQR", "AD-CQR"]
        arrays = {
            (p, m): {
                f: np.full(len(times), float(i))
                for f in ("PICP", "MPIW", "IntervalScore")
            }
            for p in ["REFIT-to-UCI", "UCI-to-UCI"]
            for i, m in enumerate(names)
        }
        result = paired_blocks(times, common, arrays)
        self.assertEqual(len(result), 96)
        self.assertTrue(result.N_Valid.eq(5000).all())
        np.testing.assert_equal(
            result.CI_Lower.to_numpy(), result.Observed_Change.to_numpy()
        )
        np.testing.assert_equal(
            result.CI_Upper.to_numpy(), result.Observed_Change.to_numpy()
        )

    def test_end_to_end_small_fit(self):
        t = pd.date_range("2017-01-01", periods=1250, freq="h")
        d = features(
            pd.Series(np.random.default_rng(42).uniform(0.1, 1, len(t)), index=t)
        ).dropna()
        train, scale, cal = partition(d.iloc[:-100], 6, True)
        pred = fit_predict(train, scale, cal, d.iloc[-100:], 6)
        self.assertTrue((pred["sigma_test"] >= 0.02).all())
        self.assertTrue((pred["test_upper"] >= pred["test_lower"]).all())
        self.assertEqual(len(pred["pred_test"]), 100)
        self.assertEqual(top_quarter(pred["pred_test"]).sum(), 25)
