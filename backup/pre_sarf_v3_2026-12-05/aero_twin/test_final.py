"""Tests for the final decision policy and serialized inference without training assets."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .advanced import F3, extended_names, extract, on_v1_population, public_probs
from .alarm import Alarm, Policy, decide
from .data import CLASSES
from .physics import eligible, feature_names
from .pipeline import AeroTwin

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "aero_twin/v2/models/final"


class AlarmTests(unittest.TestCase):
    def test_activation_release_and_reset(self):
        policy = Policy(throttle=.6, thermal=.6, gate=.65, thermal_confirm=2, hold=2, release_fraction=.7)
        alarm = Alarm(policy)
        sequence = [[.2,.7,.1],[.35,.50,.15],[.35,.50,.15],[.35,.50,.15],
                    [.2,.1,.7],[.2,.1,.7],[.4,.1,.5],[.7,.1,.2]]
        self.assertEqual([alarm.update(np.asarray(row)) for row in sequence], [1,1,1,0,0,2,2,0])
        self.assertIsNone(alarm.update(None))
        self.assertEqual(alarm.update(np.array([.2,.1,.7])), 0)

    def test_batch_matches_stream_with_gaps(self):
        rng = np.random.default_rng(42)
        probabilities = rng.dirichlet([1.2,1.2,1.2], 470)
        starts = rng.random(len(probabilities)) < .06
        starts[0] = True
        for policy in (Policy(argmax=True), Policy(.3,.45,0), Policy(.45,.4,.54,3,2)):
            alarm = Alarm(policy)
            actual = []
            for row,start in zip(probabilities,starts):
                if start:
                    alarm.reset()
                actual.append(alarm.update(row))
            np.testing.assert_array_equal(decide(probabilities, starts, policy), actual)


class FinalModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = threadpool_limits(2)
        cls.twin = AeroTwin.load(MODEL)
        cls.meta = json.loads((MODEL/"metadata.json").read_text(encoding="utf-8"))
        t = np.arange(110)
        cls.raw = np.column_stack((2260+18*np.sin(t/15), 10+.35*np.sin(t/18),
                                   *[300+i*4+.21*t+.3*np.sin(t/7+i) for i in range(4)]))

    @classmethod
    def tearDownClass(cls):
        cls.threads.restore_original_limits()

    def test_final_manifest_and_order(self):
        twin = self.twin
        self.assertIsNotNone(twin.alarm)
        self.assertEqual(self.meta["classes"], CLASSES)
        expected = (extended_names() if twin.extended else feature_names())[:twin.width]
        self.assertEqual(self.meta["features"], expected)
        self.assertEqual(self.meta["features"][:6], feature_names()[:6])

    def test_feature_causality(self):
        old = extract(self.raw, self.twin.coefficients, True)[0]
        changed = self.raw.copy()
        changed[69:] += 19
        new = extract(changed, self.twin.coefficients, True)[0]
        np.testing.assert_array_equal(old[:69], new[:69])
        self.assertEqual(old.shape[1], len(extended_names()))

    def test_streaming_probabilities_and_missing(self):
        twin = self.twin
        twin.reset()
        data = self.raw.copy()
        data[42,3] = np.nan
        data[57:66,0] = np.nan
        m = extract(data, twin.coefficients, twin.extended)[0]
        keep = eligible(m[:,:F3])
        p = public_probs(twin.classifier, on_v1_population(m[keep])[:,:twin.width]).astype(np.float32)
        result = [twin.update(*row[:2], row[2:]) for row in data]
        self.assertEqual(result[42]["data_quality"],"filled_history")
        self.assertIsNone(result[42]["observed_cht"][1])
        self.assertEqual(result[65]["data_quality"],"unavailable")
        np.testing.assert_array_equal([r["class"] is not None for r in result],keep)
        scored = [r for r in result if r["class"] is not None]
        idx = np.flatnonzero(keep)
        np.testing.assert_allclose([list(r["probabilities"].values()) for r in scored],p,rtol=1e-6,atol=1e-7)
        np.testing.assert_array_equal([r["class"] for r in scored],decide(p,np.r_[True,np.diff(idx)!=1],twin.alarm.policy))
        twin.reset()
        self.assertIsNone(twin.update(*data[0,:2],data[0,2:])["class"])

    def test_json_serialization(self):
        self.twin.reset()
        for row in self.raw[:55]:
            result = self.twin.update(*row[:2], row[2:])
            json.dumps(result, allow_nan=False)
        self.assertFalse(result["probabilities_calibrated"])
        self.assertAlmostEqual(result["anomaly_score"],sum(list(result["probabilities"].values())[1:]),places=6)

    def test_checksum_rejects_changed_artifact(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            model = Path(tmp)
            shutil.copyfile(MODEL/"metadata.json", model/"metadata.json")
            (model/"aero_twin.joblib").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError,"checksum"):
                AeroTwin.load(model)

    def test_isolated_inference(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            directory = Path(tmp)
            for name in ("aero_twin.joblib","metadata.json"):
                shutil.copyfile(MODEL/name,directory/name)
            shutil.copytree(MODEL/"aero_twin", directory/"aero_twin")
            script = ("import json; from aero_twin.pipeline import AeroTwin; "
                      "t=AeroTwin.load('.'); result=[t.update(2200,10.5,[310,315,308,312]) for _ in range(40)][-1]; "
                      "assert result['class'] is not None; print(json.dumps(result,allow_nan=False))")
            env = {**os.environ, "OPENBLAS_NUM_THREADS":"2", "OMP_NUM_THREADS":"2"}
            env.pop("PYTHONPATH",None)
            child = subprocess.run([sys.executable,"-c",script],cwd=directory,env=env,capture_output=True,text=True,check=True)
            self.assertIn(json.loads(child.stdout)["class"],range(3))


