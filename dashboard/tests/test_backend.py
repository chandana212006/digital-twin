"""Stage 2 pytest suite verifying SARF V3 wrapper, endpoints, D3-D8, and hard rules."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

DASHBOARD_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DASHBOARD_DIR.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(DASHBOARD_DIR))

from sarf_v3.core import CLASSES, HISTORY, SENSORS
from sarf_v3.features import extract
from sarf_v3.inference import decisions, scores

from backend.app import app, get_service
from backend.config_loader import CONFIG_DIR, DATA_DIR, load_cusum_config, load_limits
from backend.monitors import compute_time_to_limit


@pytest.fixture(scope="module")
def service():
    return get_service()


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_rest_endpoints_and_schema(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    h = r.json()
    assert h["status"] == "ok"
    assert h["model_variant"] == "M5"
    assert h["mock_mode"] is False
    assert h["probabilities_calibrated"] is False
    assert "SYNTHETIC" in h["data_notice"]
    assert "ADVISORY ONLY" in h["data_notice"]

    runs = client.get("/api/runs").json()
    assert len(runs["runs"]) == 176  # 80 test + 96 robustness ONLY
    assert all(run["split"] in ("test", "robustness") for run in runs["runs"])
    assert set(runs["featured_test"].keys()) == {"0", "1", "2", "3"}
    assert set(runs["featured_robustness"].keys()) == {"nominal", "noise", "weak", "combined"}

    metrics = client.get("/api/metrics").json()
    assert metrics["label"] == "reported, synthetic"
    assert round(metrics["test"]["M5"]["macro_f1"] * 100, 2) == 88.68

    comp = client.get("/api/comparison").json()
    assert set(comp["monitors"].keys()) == {"M5", "CUSUM", "FIXED_LIMIT"}


def test_warmup_44_and_first_decision_at_45th(service):
    session = service.create_session()
    session.load_run("engine_132")
    samples = [session.step() for _ in range(45)]
    for idx in range(44):
        s = samples[idx]
        assert s["t"] == idx
        assert s["warm_up"] is True
        assert s["status"] == "WARMING_UP"
        assert s["m5_class"] is None
        assert s["m4_class"] is None
        assert s["fused_scores"] is None
        assert s["cusum"]["alarm"] is None
        assert s["health"] is None

    s44 = samples[44]
    assert s44["t"] == 44
    assert s44["warm_up"] is False
    assert s44["status"] in ("NORMAL", "THERMAL", "LUBRICATION", "VIBRATION")
    assert s44["m5_class"] is not None
    assert s44["fused_scores"] is not None
    assert s44["cusum"]["alarm"] is not None
    assert s44["health"] is not None


def test_reset_between_runs(service):
    session = service.create_session()
    session.load_run("engine_132")
    for _ in range(180):
        session.step()
    assert session.t == 179

    # Load another run and verify all state resets
    session.load_run("engine_2")
    assert session.t == -1
    assert session._m4_alarm_starts == 0
    assert session._m5_alarm_starts == 0
    assert session.cusum.alarm_starts == 0
    assert all(v == 0.0 for v in session.cusum.s_plus.values())
    assert all(v == 0.0 for v in session.cusum.s_minus.values())
    assert len(session.health._windows["thermal"]) == 0
    s0 = session.step()
    assert s0["t"] == 0
    assert s0["warm_up"] is True
    assert s0["status"] == "WARMING_UP"


def test_seek_equals_straight_replay(service):
    s_straight = service.create_session()
    s_straight.load_run("engine_132")
    target_t = 220
    straight_sample = None
    for _ in range(target_t + 1):
        straight_sample = s_straight.step()

    s_seek = service.create_session()
    s_seek.load_run("engine_132")
    seek_sample = s_seek.seek(target_t)

    assert straight_sample is not None
    for key in straight_sample:
        if key == "latency_ms":
            continue
        assert seek_sample[key] == straight_sample[key], f"Mismatch on {key}"


def test_missing_input_gives_unavailable_until_valid_history(service):
    session = service.create_session()
    session.load_run("engine_132")
    # Warm up completely
    for _ in range(HISTORY):
        s = session.step()
    assert s["status"] != "UNAVAILABLE"

    # Inject missing value on step 45
    valid_row = {col: float(session._x[45, i]) for i, col in enumerate(SENSORS)}
    missing_row = {**valid_row, "cht_c": None}
    out_missing = session.process_reading(missing_row, 45)
    assert out_missing["status"] == "UNAVAILABLE"
    assert out_missing["m5_class"] is None
    assert out_missing["fused_scores"] is None
    assert out_missing["cusum"]["alarm"] is None
    assert out_missing["health"] is None

    # Requires full HISTORY (45) consecutive valid samples to recover
    for k in range(HISTORY - 1):
        rec = session.process_reading(valid_row, 46 + k)
        assert rec["status"] == "UNAVAILABLE"
    recovered = session.process_reading(valid_row, 46 + HISTORY - 1)
    assert recovered["status"] in ("NORMAL", "THERMAL", "LUBRICATION", "VIBRATION")
    assert recovered["m5_class"] is not None


def test_replay_vs_batch_parity(service):
    session = service.create_session()
    session.load_run("engine_132")
    x, _, _, _ = service.repo.get_run_arrays("engine_132")
    art = service._shared_artifact

    fm, *_ = extract(x, art["reference"])
    m = fm[HISTORY - 1 :, : art["width"]]
    batch_prob, _ = scores(art["models"], m, art["variant"])
    batch_pred = decisions(batch_prob, np.zeros(len(batch_prob)), art["policy"])

    replay_rows = [session.step() for _ in range(len(x))]
    eligible = replay_rows[HISTORY - 1 :]
    assert [r["m5_class"] for r in eligible] == batch_pred.tolist()
    replay_probs = np.array([[r["fused_scores"][c] for c in CLASSES] for r in eligible])
    np.testing.assert_allclose(replay_probs, batch_prob, atol=1e-7, rtol=1e-6)


def test_no_truth_fields_reach_model(service):
    session = service.create_session()
    session.load_run("engine_132")
    seen_keys = []
    orig_update = session.twin.update

    def spy_update(readings):
        seen_keys.append(tuple(readings.keys()))
        return orig_update(readings)

    session.twin.update = spy_update
    row = {col: float(session._x[0, i]) for i, col in enumerate(SENSORS)}
    poisoned = {
        **row,
        "y": 3,
        "severity": 99.9,
        "onset_s": 0,
        "mission_class": 3,
        "run_id": "fake",
        "mission_phase": "climb",
    }
    session.process_reading(poisoned, 0, truth={"y": 3, "severity": 99.9})
    assert len(seen_keys) == 1
    assert seen_keys[0] == SENSORS


def test_cusum_tuned_without_test_data():
    cusum_cfg = load_cusum_config(CONFIG_DIR)
    assert cusum_cfg["tuning_split"] == "validation_healthy_only"
    assert cusum_cfg["frozen"] is True
    assert cusum_cfg["k"] == 0.5
    assert cusum_cfg["validation_achieved_false_starts_per_hour"] <= 5.0

    manifest = pd.read_csv(REPO_ROOT / "sarf_v3" / "work" / "main" / "split_manifest.csv")
    val_healthy_ids = set(manifest[(manifest["split"] == "validation") & (manifest["mission_class"] == 0)]["engine_id"])
    test_ids = set(manifest[manifest["split"].isin(["test", "robustness"])]["engine_id"])
    tuned_ids = set(cusum_cfg["validation_engine_ids"])
    assert tuned_ids <= val_healthy_ids
    assert tuned_ids.isdisjoint(test_ids)


def test_health_formula(service):
    session = service.create_session()
    session.load_run("engine_132")
    history_scores = []
    for _ in range(70):
        out = session.step()
        if out["fused_scores"] is not None:
            history_scores.append(out["fused_scores"])
            win = history_scores[-15:]
            exp_t = 100.0 * (1.0 - float(np.mean([w[CLASSES[1]] for w in win])))
            exp_l = 100.0 * (1.0 - float(np.mean([w[CLASSES[2]] for w in win])))
            exp_v = 100.0 * (1.0 - float(np.mean([w[CLASSES[3]] for w in win])))
            assert out["health"]["thermal"] == pytest.approx(exp_t, abs=1e-9)
            assert out["health"]["lubrication"] == pytest.approx(exp_l, abs=1e-9)
            assert out["health"]["vibration"] == pytest.approx(exp_v, abs=1e-9)
            assert out["health"]["overall"] == pytest.approx(min(exp_t, exp_l, exp_v), abs=1e-9)


def test_empty_limits_handled_and_theilsen_when_set(client):
    limits = load_limits(CONFIG_DIR)
    assert all(v is None for v in limits.values())

    # D7 mission simulator with empty limits
    req = {
        "segments": [
            {"name": "Climb", "duration_s": 30, "rpm": 5300, "map_inhg": 27.0, "ambient_c": 25.0},
            {"name": "Out of range", "duration_s": 20, "rpm": 6200, "map_inhg": 28.0, "ambient_c": 55.0},
        ]
    }
    res = client.post("/api/mission", json=req)
    assert res.status_code == 200
    body = res.json()
    assert body["limits_configured"] is False
    assert body["margins"]["cht_c"]["message"] == "Limit not set"
    assert len(body["warnings"]) >= 2  # rpm 6200 and ambient_c 55.0 exceed training range

    # D6 with empty limits during alarm
    ttl_empty = compute_time_to_limit(1, [{"cht_c": 110.0}] * 20, limits)
    assert ttl_empty["message"] == "Limit not set"

    # D6 with configured limit and clear rising trend -> estimated seconds + range
    rising_hist = [{"cht_c": 100.0 + 0.5 * i} for i in range(60)]
    ttl_est = compute_time_to_limit(1, rising_hist, {**limits, "cht_c_max": 150.0})
    assert ttl_est["channels"]["cht_c"]["status"] == "estimated"
    assert ttl_est["channels"]["cht_c"]["estimated_s"] == pytest.approx((150.0 - 129.5) / 0.5, abs=0.5)

    # D6 with flat/noisy trend -> No clear trend
    flat_hist = [{"cht_c": 100.0 + (0.2 if i % 2 == 0 else -0.2)} for i in range(60)]
    ttl_flat = compute_time_to_limit(1, flat_hist, {**limits, "cht_c_max": 150.0})
    assert ttl_flat["channels"]["cht_c"]["message"] == "No clear trend"


def test_websocket_replay_protocol(client):
    with client.websocket_connect("/ws/replay") as ws:
        state_msg = ws.receive_json()
        assert state_msg["type"] == "state"
        sample_msg = ws.receive_json()
        assert sample_msg["type"] == "sample"
        assert sample_msg["data"]["t"] == 0
        assert sample_msg["data"]["status"] == "WARMING_UP"

        ws.send_json({"action": "seek", "t": 100})
        seek_state = ws.receive_json()
        seek_sample = ws.receive_json()
        assert seek_state["t"] == 100
        assert seek_sample["data"]["t"] == 100
        assert seek_sample["data"]["warm_up"] is False

        ws.send_json({"action": "step"})
        step_state = ws.receive_json()
        step_sample = ws.receive_json()
        assert step_state["t"] == 101
        assert step_sample["data"]["t"] == 101

        ws.send_json({"action": "load", "run_id": "engine_2"})
        load_state = ws.receive_json()
        load_sample = ws.receive_json()
        assert load_state["run_id"] == "engine_2"
        assert load_sample["data"]["t"] == 0
