"""Automated verification tests for ML inference, correlation engine, containment guards, and live detection."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from ml.predict import score_feature_vector
from monitor.containment import is_safe_target_pid, restore_sandbox_permissions
from monitor.engine import CorrelationEngine, FileEvent
from monitor.entropy import shannon_entropy_bytes
from monitor.simulator import seed_sandbox
from monitor.watcher import RansomwareMonitor


def test_shannon_entropy_distinguishes_plaintext_from_random():
    plaintext = b"Hello world, this is normal low-entropy text data. " * 40
    random_like = bytes((i * 131 + 17) % 256 for i in range(4096))
    assert shannon_entropy_bytes(b"") == 0.0
    assert shannon_entropy_bytes(plaintext) < 4.5
    assert shannon_entropy_bytes(random_like) > 7.5


def test_correlation_engine_benign_produces_no_alerts():
    eng = CorrelationEngine()
    now = time.time()
    for i in range(3):
        dec = eng.process_event(
            FileEvent(
                event_type="modified",
                path=f"/tmp/sandbox/note_{i}.txt",
                entropy=3.8,
                timestamp=now + i * 2.0,
            )
        )
        assert dec is None


def test_correlation_engine_canary_triggers_immediate_kill():
    eng = CorrelationEngine()
    dec = eng.process_event(
        FileEvent(
            event_type="modified",
            path=f"/tmp/sandbox/{config.CANARY_FILENAMES[0]}",
            entropy=7.9,
            timestamp=time.time(),
        )
    )
    assert dec is not None
    assert dec.recommended_action == "KILL"
    assert dec.severity == "CRITICAL"
    assert any(r["id"] == "100100" for r in dec.triggered_rules)


def test_correlation_engine_burst_and_entropy_spike():
    eng = CorrelationEngine()
    eng.register_baseline("/tmp/sandbox/doc_1.txt", 3.9)
    now = time.time()
    alerts = []
    for i in range(5):
        dec = eng.process_event(
            FileEvent(
                event_type="modified",
                path=f"/tmp/sandbox/doc_{i}.txt",
                dest_path=f"/tmp/sandbox/doc_{i}.txt.alphv",
                entropy=7.9,
                timestamp=now + i * 0.5,
            )
        )
        if dec is not None:
            alerts.append(dec)
    # Event 0 triggers immediate KILL; subsequent events within 5s cooldown are deduplicated
    assert len(alerts) == 1
    assert alerts[0].recommended_action in ("SUSPEND", "KILL")
    assert alerts[0].distinct_rules_120s >= 2

    # Also verify pure 5-file/60s burst detection (rule 100120) without suspicious extension
    eng2 = CorrelationEngine()
    burst_alerts = []
    for i in range(5):
        dec = eng2.process_event(
            FileEvent(
                event_type="modified",
                path=f"/tmp/sandbox/plain_{i}.txt",
                entropy=4.0,
                timestamp=now + i * 2.0,
            )
        )
        if dec is not None:
            burst_alerts.append(dec)
    assert len(burst_alerts) == 1
    assert any(r["id"] == "100120" for r in burst_alerts[0].triggered_rules)


def test_containment_safety_guards_block_protected_pids():
    import os

    for pid in (0, 1, os.getpid(), os.getppid()):
        safe, _ = is_safe_target_pid(pid)
        assert safe is False


def test_end_to_end_live_monitor_auto_stops_simulator(tmp_path: Path):
    sandbox_sub = config.SANDBOX_DIR / "_pytest_live"
    events_log = tmp_path / "events.jsonl"
    alerts_log = tmp_path / "alerts.jsonl"
    containment_log = tmp_path / "containment.jsonl"
    hb_log = tmp_path / "hb.json"

    try:
        seed_sandbox(sandbox_sub, num_files=24, heartbeat_path=hb_log)
        mon = RansomwareMonitor(
            sandbox_dir=sandbox_sub,
            auto_contain=True,
            kill_on_high=True,
            lock_files=True,
            events_log=events_log,
            alerts_log=alerts_log,
            containment_log=containment_log,
            heartbeat_log=hb_log,
        )
        mon.start()
        time.sleep(0.3)

        sim_proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                (
                    "import sys; sys.path.insert(0, '.'); "
                    f"from pathlib import Path; from monitor.simulator import run_simulation; "
                    f"run_simulation('lockbit', Path({sandbox_sub.as_posix()!r}), Path({hb_log.as_posix()!r}), delay_override=0.3)"
                ),
            ],
            cwd=str(ROOT_DIR),
        )
        ret = sim_proc.wait(timeout=12)
        time.sleep(0.4)
        mon.stop()

        # Expect simulator was actually terminated by signal (negative returncode)
        assert ret != 0, f"Expected simulator to be auto-killed, got exit code {ret}"
        assert alerts_log.exists()
        assert containment_log.exists()

        cont_records = [
            json.loads(ln)
            for ln in containment_log.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert any(r["status"] == "CONTAINED" and r["pid"] == sim_proc.pid for r in cont_records)

        # Verify majority of dummy files were saved
        encrypted = [
            p for p in sandbox_sub.rglob("*") if p.is_file() and p.name.endswith(".lockbit")
        ]
        assert len(encrypted) < 12, f"Too many files encrypted before containment: {len(encrypted)}"
    finally:
        if sandbox_sub.exists():
            import shutil

            restore_sandbox_permissions(sandbox_sub)
            shutil.rmtree(sandbox_sub)


def test_benign_simulator_triggers_zero_alerts(tmp_path: Path):
    sandbox_sub = config.SANDBOX_DIR / "_pytest_benign"
    events_log = tmp_path / "events.jsonl"
    alerts_log = tmp_path / "alerts.jsonl"
    containment_log = tmp_path / "containment.jsonl"
    hb_log = tmp_path / "hb.json"

    try:
        seed_sandbox(sandbox_sub, num_files=10, heartbeat_path=hb_log)
        mon = RansomwareMonitor(
            sandbox_dir=sandbox_sub,
            auto_contain=True,
            kill_on_high=True,
            lock_files=True,
            events_log=events_log,
            alerts_log=alerts_log,
            containment_log=containment_log,
            heartbeat_log=hb_log,
        )
        mon.start()
        time.sleep(0.3)

        sim_proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                (
                    "import sys; sys.path.insert(0, '.'); "
                    "from pathlib import Path; from monitor.simulator import run_simulation; "
                    f"run_simulation('benign', Path({sandbox_sub.as_posix()!r}), Path({hb_log.as_posix()!r}), delay_override=0.2)"
                ),
            ],
            cwd=str(ROOT_DIR),
        )
        ret = sim_proc.wait(timeout=10)
        time.sleep(0.3)
        mon.stop()

        assert ret == 0, f"Benign workload should finish normally, got {ret}"
        assert not alerts_log.exists(), "Benign workload triggered false-positive alerts!"
        assert not containment_log.exists(), "Benign workload triggered false-positive containment!"
    finally:
        if sandbox_sub.exists():
            import shutil

            restore_sandbox_permissions(sandbox_sub)
            shutil.rmtree(sandbox_sub)


def test_ml_inference_runs_when_models_exist():
    if not (config.MODELS_DIR / "binary_best_all.joblib").exists():
        pytest.skip("Models not trained yet.")
    te = pd.read_csv(config.TEST_CSV)
    row = te.iloc[0]
    feats = {c: int(row[c]) for c in te.columns if c not in config.ID_AND_LABEL_COLS}
    res_all = score_feature_vector(feats, mode="all")
    assert 0.0 <= res_all["probability"] <= 1.0
    assert res_all["risk_tier"] in ("LOW", "MEDIUM", "HIGH", "CRITICAL")
    assert "type_prediction" in res_all

    res_behav = score_feature_vector(feats, mode="behavioral")
    assert 0.0 <= res_behav["probability"] <= 1.0
