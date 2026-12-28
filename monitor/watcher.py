"""Real-time watchdog filesystem monitor + PID attribution + auto-containment runner."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Optional

import psutil
from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from monitor.containment import append_jsonl, execute_containment
from monitor.engine import CorrelationEngine, FileEvent
from monitor.entropy import file_entropy


def _norm_path(p: str | Path) -> str:
    return os.path.normcase(str(Path(p).resolve()))


def _read_simulator_heartbeat(
    sandbox_dir: Path, heartbeat_path: Path = config.SIM_HEARTBEAT_LOG
) -> Optional[Dict]:
    if not heartbeat_path.exists():
        return None
    try:
        data = json.loads(heartbeat_path.read_text(encoding="utf-8"))
        pid = int(data.get("pid", 0))
        hb_sandbox = _norm_path(data.get("sandbox_dir", ""))
        if pid <= 1 or hb_sandbox != _norm_path(sandbox_dir):
            return None
        if time.time() - float(data.get("updated_at", 0)) > 15.0:
            return None
        if not psutil.pid_exists(pid):
            return None
        return data
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def attribute_pid(
    file_path: str,
    sandbox_dir: Path,
    heartbeat_path: Path = config.SIM_HEARTBEAT_LOG,
) -> tuple[Optional[int], Optional[str]]:
    """Attribute a filesystem write inside `sandbox_dir` to a process PID.

    Checks active simulator heartbeat first for sub-millisecond reliability, then
    falls back to inspecting open file descriptors via psutil.
    """
    hb = _read_simulator_heartbeat(sandbox_dir, heartbeat_path)
    if hb and hb.get("role") != "seeder":
        pid = int(hb["pid"])
        try:
            return pid, psutil.Process(pid).name()
        except psutil.Error:
            return pid, hb.get("profile", "simulator")

    target_resolved = _norm_path(file_path)
    sandbox_prefix = _norm_path(sandbox_dir)
    self_pid = os.getpid()
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            if proc.info["pid"] == self_pid:
                continue
            for open_f in proc.open_files():
                open_norm = os.path.normcase(open_f.path)
                if open_norm == target_resolved or open_norm.startswith(sandbox_prefix):
                    return proc.info["pid"], proc.info["name"]
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return None, None


class _SandboxEventHandler(FileSystemEventHandler):
    def __init__(self, monitor: "RansomwareMonitor") -> None:
        super().__init__()
        self.monitor = monitor

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self.monitor.handle_fs_event("created", event.src_path)

    def on_modified(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self.monitor.handle_fs_event("modified", event.src_path)

    def on_deleted(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self.monitor.handle_fs_event("deleted", event.src_path)

    def on_moved(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self.monitor.handle_fs_event("moved", event.src_path, getattr(event, "dest_path", None))


class RansomwareMonitor:
    """Real-time filesystem monitor wired to CorrelationEngine and automated containment."""

    def __init__(
        self,
        sandbox_dir: Path = config.SANDBOX_DIR,
        auto_contain: bool = config.DEFAULT_AUTO_CONTAIN,
        kill_on_high: bool = config.DEFAULT_KILL_ON_HIGH,
        lock_files: bool = True,
        events_log: Path = config.EVENTS_LOG,
        alerts_log: Path = config.ALERTS_LOG,
        containment_log: Path = config.CONTAINMENT_LOG,
        heartbeat_log: Path = config.SIM_HEARTBEAT_LOG,
    ) -> None:
        self.sandbox_dir = sandbox_dir.resolve()
        self.auto_contain = auto_contain
        self.kill_on_high = kill_on_high
        self.lock_files = lock_files
        self.events_log = events_log
        self.alerts_log = alerts_log
        self.containment_log = containment_log
        self.heartbeat_log = heartbeat_log

        self.engine = CorrelationEngine()
        self._observer: Optional[Observer] = None
        self._lock = threading.Lock()
        self._contained_pids: set[int] = set()
        self._primed_mtimes: Dict[str, float] = {}
        self.running = False

    def prime_baselines(self) -> int:
        """Scan existing sandbox files to capture baseline Shannon entropy values."""
        self.sandbox_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        for p in self.sandbox_dir.rglob("*"):
            if p.is_file() and not p.name.startswith(".DS_Store"):
                ent = file_entropy(p)
                if ent is not None:
                    self.engine.register_baseline(p, ent)
                    try:
                        self._primed_mtimes[_norm_path(p)] = p.stat().st_mtime_ns
                    except OSError:
                        pass
                    count += 1
        return count

    def handle_fs_event(
        self, event_type: str, src_path: str, dest_path: Optional[str] = None
    ) -> None:
        name = Path(dest_path or src_path).name
        if name in (".DS_Store", ".monitor.pid") or name.endswith(".swp"):
            return

        # Skip stale OS notifications (e.g. delayed macOS FSEvents) for files unchanged since priming
        if event_type in ("created", "modified") and dest_path is None:
            norm_src = _norm_path(src_path)
            primed_mtime = self._primed_mtimes.get(norm_src)
            if primed_mtime is not None:
                try:
                    if Path(src_path).stat().st_mtime_ns <= primed_mtime:
                        return
                except OSError:
                    pass

        # Skip events produced explicitly by sandbox seeding
        hb = _read_simulator_heartbeat(self.sandbox_dir, self.heartbeat_log)
        if hb and hb.get("role") == "seeder":
            if event_type in ("created", "modified"):
                ent = file_entropy(dest_path or src_path)
                if ent is not None:
                    self.engine.register_baseline(dest_path or src_path, ent)
            return

        now = time.time()
        target = dest_path or src_path
        entropy = None if event_type == "deleted" else file_entropy(target)
        pid, pname = attribute_pid(target, self.sandbox_dir, self.heartbeat_log)

        event_record = {
            "timestamp": now,
            "event_type": event_type,
            "path": src_path,
            "dest_path": dest_path,
            "filename": name,
            "entropy": entropy,
            "pid": pid,
            "process_name": pname,
        }
        append_jsonl(self.events_log, event_record)

        with self._lock:
            decision = self.engine.process_event(
                FileEvent(
                    event_type=event_type,
                    path=src_path,
                    dest_path=dest_path,
                    entropy=entropy,
                    timestamp=now,
                    pid=pid,
                    process_name=pname,
                )
            )
            if decision is None:
                return

            append_jsonl(self.alerts_log, decision.to_dict())
            print(
                f"[ALERT] {decision.severity} risk={decision.risk_score} action={decision.recommended_action} "
                f"pid={pid} file={name} | {decision.summary}",
                flush=True,
            )

            if decision.recommended_action in ("SUSPEND", "KILL"):
                if pid is not None and pid in self._contained_pids:
                    return
                res = execute_containment(
                    action=decision.recommended_action,
                    pid=pid,
                    reason=decision.summary,
                    risk_score=decision.risk_score,
                    trigger_ts=now,
                    auto_contain=self.auto_contain,
                    kill_on_high=self.kill_on_high,
                    lock_files=self.lock_files,
                    sandbox_dir=self.sandbox_dir,
                    log_path=self.containment_log,
                )
                print(
                    f"[CONTAIN] status={res['status']} exec={res['executed_action']} "
                    f"pid={pid} latency={res['containment_latency_ms']}ms | {res['details']}",
                    flush=True,
                )
                if pid is not None and res["status"] in ("CONTAINED", "SUSPENDED"):
                    self._contained_pids.add(pid)

    def start(self) -> None:
        config.ensure_directories()
        self.sandbox_dir.mkdir(parents=True, exist_ok=True)
        self.prime_baselines()
        handler = _SandboxEventHandler(self)
        self._observer = Observer()
        self._observer.schedule(handler, str(self.sandbox_dir), recursive=True)
        self._observer.start()
        self.running = True

    def stop(self) -> None:
        self.running = False
        if self._observer is not None:
            self._observer.stop()
            self._observer.join(timeout=3.0)
            self._observer = None


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time behavioral ransomware monitor")
    parser.add_argument("--sandbox", type=Path, default=config.SANDBOX_DIR)
    parser.add_argument("--no-auto-contain", action="store_true")
    parser.add_argument("--suspend-only", action="store_true", help="Suspend process instead of terminating")
    parser.add_argument("--no-lock", action="store_true", help="Do not mark remaining files read-only")
    args = parser.parse_args()

    monitor = RansomwareMonitor(
        sandbox_dir=args.sandbox,
        auto_contain=not args.no_auto_contain,
        kill_on_high=not args.suspend_only,
        lock_files=not args.no_lock,
    )
    stop_event = threading.Event()

    def _handle_sig(_signum, _frame) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _handle_sig)

    monitor.start()
    print(
        f"[monitor] Watching {monitor.sandbox_dir} | auto_contain={monitor.auto_contain} "
        f"| kill_on_high={monitor.kill_on_high} | pid={os.getpid()}",
        flush=True,
    )
    try:
        while not stop_event.is_set():
            time.sleep(0.25)
    finally:
        monitor.stop()
        print("[monitor] Stopped cleanly.", flush=True)


if __name__ == "__main__":
    main()
