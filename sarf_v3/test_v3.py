"""Validation of simulator provenance, feature causality and portable inference."""

import hashlib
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

from .core import FINAL,HISTORY,REPORTS,ROOT,SENSORS,TARGETS
from .evaluation import representative,slice_run,verify_replay
from .features import CONTROL,SPECIALISTS,extract,forecast,masks
from .generator import simulate,verify
from .inference import AeroTwin,Alarm,FUSION_INPUT,decisions
from .train import RAW_WIDTH,read


class V3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool=threadpool_limits(limits=2)
        cls.table,cls.data=read(ROOT/"main")
        cls.bundle=joblib.load(ROOT/"main/trained.joblib")
        cls.artifact=joblib.load(FINAL/"aero_twin.joblib")
        cls.reference=cls.bundle["reference"]
        cls.raw=simulate(11,1)[0]

    @classmethod
    def tearDownClass(cls):
        cls.pool.restore_original_limits()

    def test_generation_reproducibility(self):
        a=simulate(102,3)
        b=simulate(102,3)
        for x,y in zip(a[:3],b[:3]):
            np.testing.assert_array_equal(x,y)
        self.assertEqual(a[3],b[3])
        self.assertFalse(np.array_equal(a[0],simulate(103,3)[0]))

    def test_sample_labels(self):
        for c in range(4):
            _,y,s,meta=simulate(190,c)
            onset=meta["onset_s"]
            if not c:
                self.assertFalse(y.any())
                self.assertEqual(onset,-1)
            else:
                self.assertTrue((y[:onset]==0).all())
                self.assertTrue((y[onset:]==c).all())
                self.assertEqual(s[onset],0.)
                self.assertGreater(s[-1],0)

    def test_group_partition(self):
        verify(self.table)
        self.assertEqual(self.table.split.value_counts().to_dict(),
                         {"train":240,"test":80,"validation":80,"robustness":96})
        for split in ("train","test","validation"):
            subset=self.table[self.table.split==split]
            self.assertEqual(len(set(subset.mission_class.value_counts())),1)

    def test_oof_integrity(self):
        train=set(self.table[self.table.split=="train"].engine_id)
        index=self.table.set_index("engine_id").mission_class
        held=[]
        for split in self.bundle["oof_summary"]:
            a,b=set(split["fit"]),set(split["held"])
            self.assertFalse(a&b)
            self.assertEqual(a|b,train)
            ref=set(split["reference_normal_ids"])
            self.assertEqual(ref,{i for i in a if index[i]==0})
            held.extend(b)
        self.assertEqual(sorted(held),sorted(train))

    def test_causality(self):
        a=extract(self.raw,self.reference)[0]
        x=self.raw.copy()
        x[90:]+=500
        b=extract(x,self.reference)[0]
        np.testing.assert_array_equal(a[:90],b[:90])
        self.assertFalse(np.isfinite(a[HISTORY-2]).all())
        self.assertTrue(np.isfinite(a[HISTORY-1]).all())

    def test_thermal_stability(self):
        for i,target in enumerate(TARGETS):
            _,pole=self.reference["coefficients"][i]
            if target in (2,3,5):
                self.assertGreater(pole,0)
                self.assertLess(pole,1)

    def test_residual(self):
        fm,names,_,pred=extract(self.raw,self.reference)
        for j,target in enumerate(TARGETS):
            k=names.index(f"{SENSORS[target]} residual 1s signed")
            np.testing.assert_allclose(fm[:,k],self.raw[:,target]-pred[1][:,j],rtol=1e-6,atol=1e-7)

    def test_specialist_input_isolation(self):
        m,_,sources,_=extract(self.raw,self.reference)
        for i,(columns,allowed) in enumerate(zip(masks(sources,m.shape[1]),SPECIALISTS)):
            changed=self.raw.copy()
            outside=sorted(set(range(len(SENSORS)))-set(allowed))
            changed[:,outside]+=50
            n=extract(changed,self.reference)[0]
            np.testing.assert_array_equal(m[:,columns],n[:,columns])
            self.assertGreater(len(columns),len(allowed)*10)
        self.assertEqual(RAW_WIDTH,80)

    def test_fusion_input_order(self):
        self.assertEqual(FUSION_INPUT,("global:0","global:1","global:2","global:3","thermal","lubrication","combustion"))
        self.assertEqual(self.bundle["fusion"]["M4"].n_features_in_,7)
        self.assertEqual(self.bundle["fusion"]["M3"].n_features_in_,8)

    def test_serialized_model(self):
        twin=AeroTwin.load(FINAL)
        meta=json.loads((FINAL/"metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(twin.artifact["variant"],meta["variant"])
        self.assertEqual(hashlib.sha256((FINAL/"aero_twin.joblib").read_bytes()).hexdigest(),meta["sha256"])
        self.assertEqual(len(meta["features"]),twin.artifact["width"])

    def test_streaming_batch(self):
        row=representative(self.table[self.table.split=="test"],1)
        replay,_=verify_replay(FINAL,self.data["x"][slice_run(row)],self.artifact)
        self.assertTrue(replay["class_parity"])
        self.assertLess(replay["max_abs_probability_delta"],1e-6)

    def test_alarm_and_missing_reset(self):
        alarm=Alarm({"thresholds":[.6,.6,.6],"confirm":2,"hold":2})
        p=np.array([[.1,.8,.05,.05],[.1,.8,.05,.05],[.4,.5,.05,.05],[.4,.5,.05,.05],[.4,.5,.05,.05]])
        self.assertEqual(decisions(p,np.zeros(len(p)),alarm.policy).tolist(),[0,1,1,1,0])
        self.assertEqual(decisions(p,np.arange(len(p)),alarm.policy).tolist(),[0]*len(p))
        twin=AeroTwin.load(FINAL)
        for row in self.raw[:HISTORY]:
            twin.update(dict(zip(SENSORS,row)))
        self.assertIsNone(twin.update({})["class"])
        twin.reset()
        self.assertTrue(twin.update(dict(zip(SENSORS,self.raw[0])))["warm_up"])

    def test_isolated_inference_without_training_data(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            here=Path(temp)/"package"
            shutil.copytree(FINAL,here)
            lines=("import json; from sarf_v3.inference import AeroTwin; from sarf_v3.core import SENSORS; "
                   "t=AeroTwin.load('.'); d=dict(zip(SENSORS,[5000,25,110,780,58,95,.5,25])); "
                   "o=[t.update(d) for _ in range(45)][-1]; assert o['class'] is not None; print(json.dumps(o,allow_nan=False))")
            env={**os.environ,"OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"2","LOKY_MAX_CPU_COUNT":"2"}
            env.pop("PYTHONPATH",None)
            result=subprocess.run([sys.executable,"-c",lines],cwd=here,env=env,capture_output=True,text=True,check=True)
            self.assertIn(json.loads(result.stdout)["class"],range(4))


if __name__=="__main__":
    unittest.main()
