import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from aero_twin.data import CLASSES, SENSORS, read_flight, split_groups, verify_manifest
from aero_twin.evaluation import cusum
from aero_twin.physics import eligible, features, filled, fit_thermal, forecasts
from aero_twin.pipeline import AeroTwin


class TwinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = threadpool_limits(limits=2)
        rng = np.random.default_rng(2026)
        n = 180
        rpm = rng.uniform(1100, 2500, n)
        fuel = rng.uniform(6, 14, n)
        temp = np.zeros((n, 4))
        temp[0] = [290, 300, 310, 320]
        for i in range(1, n):
            temp[i] = .98*temp[i-1] + .1*fuel[i-1] + .0005*rpm[i-1] + np.arange(4)*.1 + 4
        cls.x = np.column_stack((rpm, fuel, temp))
        cls.coefficients, _ = fit_thermal([cls.x])
        matrix, _, _ = features(cls.x, cls.coefficients)
        mask = eligible(matrix)
        labels = np.arange(n)[mask] % 3
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(matrix[mask], labels)
        cls.artifact = {"classifier": model, "coefficients": cls.coefficients,
                        "width": matrix.shape[1], "classes": CLASSES}

    @classmethod
    def tearDownClass(cls):
        cls.threads.restore_original_limits()

    def test_schema(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            path = Path(tmp) / "flight.csv"
            frame = pd.DataFrame(self.x, columns=SENSORS)
            frame.to_csv(path, index=False)
            self.assertEqual(read_flight(path).shape, self.x.shape)
            frame.drop(columns=SENSORS[-1]).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                read_flight(path)

    def test_label_formats(self):
        from aero_twin.data import TRACE
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            path = Path(tmp) / "flight.csv"
            frame = pd.DataFrame([[1] * 12, [1] * 12], columns=SENSORS + TRACE)
            frame.assign(label=["0", "1,2"]).to_csv(path, index=False)
            np.testing.assert_array_equal(read_flight(path, 1)[1], [0, 1])
            with self.assertRaises(ValueError):
                read_flight(path, 2)
            frame.assign(label=[0, 1]).to_csv(path, index=False)
            np.testing.assert_array_equal(read_flight(path, 2)[1], [0, 2])

    def test_split_integrity(self):
        groups = [f'C172R/{i}' for i in range(30)]
        assigned = split_groups(groups)
        self.assertEqual(assigned, split_groups(groups[::-1]))
        variants = [{"group": key, "split": value, "family": family}
                    for key, value in assigned.items() for family in ("baseline", "throttle", "thermal_drop", "thermal_rise")]
        table = pd.DataFrame(variants)
        verify_manifest(table)
        table.loc[0, "split"] = "test" if table.loc[0, "split"] != "test" else "train"
        with self.assertRaises(ValueError):
            verify_manifest(table)

    def test_causality(self):
        original = features(self.x, self.coefficients)[0]
        modified = self.x.copy()
        modified[75:] += 100
        alternative = features(modified, self.coefficients)[0]
        np.testing.assert_array_equal(original[:75], alternative[:75])
        for h in (1, 5, 30):
            self.assertTrue(np.isnan(forecasts(filled(self.x), self.coefficients, h)[:h]).all())
            np.testing.assert_array_equal(forecasts(filled(self.x), self.coefficients, h)[75],
                                          forecasts(filled(modified), self.coefficients, h)[75])

    def test_thermal_stability(self):
        poles = 1 - self.coefficients[:, 2]
        self.assertTrue(np.all((poles > 0) & (poles < 1)))
        np.testing.assert_allclose(poles, .98, atol=.004)

    def test_residual(self):
        _, preds, residual = features(self.x, self.coefficients)
        np.testing.assert_allclose(residual, filled(self.x)[:, 2:] - preds[1], equal_nan=True)

    def test_cusum_direction_and_reset(self):
        inp = np.array([0., 2., 2., 0., np.nan, 0., -2., -2.])[:, None]
        np.testing.assert_allclose(cusum(inp, .5), [0, 1.5, 3, 2.5, np.nan, 0, 1.5, 3], equal_nan=True)

    def test_flight_reset(self):
        twin = AeroTwin(self.artifact)
        for rpm, fuel, *cht in self.x[:60]:
            twin.update(rpm, fuel, cht)
        twin.reset()
        result = twin.update(*self.x[0, :2], self.x[0, 2:])
        self.assertTrue(result["warm_up"])
        self.assertIsNone(result["class"])
        self.assertEqual(result["predicted_cht"], [None] * 4)

    def test_serialization(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            joblib.dump(self.artifact, Path(tmp) / "aero_twin.joblib")
            twin = AeroTwin.load(tmp)
            np.testing.assert_array_equal(twin.coefficients, self.coefficients)

    def test_streaming_consistency_and_missing(self):
        x = self.x.copy()
        x[:4, 0] = np.nan
        x[50, 3] = np.nan
        x[80:90, 2] = np.nan
        matrix, _, _ = features(x, self.coefficients)
        twin = AeroTwin(self.artifact)
        results = [twin.update(rpm, fuel, cht) for rpm, fuel, *cht in x]
        mask = eligible(matrix)
        self.assertEqual([r["class"] is not None for r in results], mask.tolist())
        np.testing.assert_allclose(twin.classifier.predict_proba(matrix[mask, :twin.width]),
                                   [list(r["probabilities"].values()) for r in results if r["class"] is not None],
                                   rtol=1e-6, atol=1e-7)
        self.assertEqual(results[50]["data_quality"], "filled_history")
        self.assertIsNone(results[50]["observed_cht"][1])
        self.assertIsNone(results[50]["thermal_residuals"][1])
        self.assertEqual(results[89]["data_quality"], "unavailable")
        self.assertIsNotNone(results[-1]["class"])


if __name__ == "__main__":
    unittest.main()


