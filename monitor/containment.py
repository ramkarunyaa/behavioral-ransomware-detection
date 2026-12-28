"""Graduated automated containment engine with strict PID safety guards."""

from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path
from typing import Dict, List, Optional, Set

import psutil

import config

PROTECTED_PROCESS_NAMES = frozenset(
    {
        "launchd",
        "kernel_task",
        "windowserver",
        "finder",
        "dock",
        "loginwindow",
        "systemuiserver",
        "systemd",
        "init",
        "sshd",
        "terminal",
        "iterm2",
        "code",
        "antigravity",
        "streamlit",
    }
)


def _protected_pids() -> Set[int]:
    """Return PIDs that must NEVER be suspended or terminated (self, ancestors, PID <= 1)."""
    pids = {0, 1, os.getpid(), os.getppid()}
    try:
        proc = psutil.Process(os.getpid())
        for parent in proc.parents():
            pids.add(parent.pid)
    except psutil.Error:
        pass
    return pids


def is_safe_target_pid(pid: Optional[int], extra_protected: Optional[Set[int]] = None) -> tuple[bool, str]:
    """Validate that `pid` is alive and safe to signal."""
    if pid is None:
        return False, "No PID attributed"
    protected = _protected_pids() | (extra_protected or set())
    if pid in protected or pid <= 1:
        return False, f"PID {pid} is protected (self/ancestor/system)"
    try:
        proc = psutil.Process(pid)
        name = (proc.name() or "").lower()
        if name in PROTECTED_PROCESS_NAMES:
            return False, f"Process '{name}' (PID {pid}) is on protected allowlist"
        cmdline = " ".join(proc.cmdline()).lower()
        if "streamlit" in cmdline or "monitor.watcher" in cmdline or "monitor/watcher.py" in cmdline:
            return False, f"Process PID {pid} is part of monitor/dashboard"
        return True, f"Verified target '{proc.name()}' (PID {pid})"
    except psutil.NoSuchProcess:
        return False, f"PID {pid} already exited"
    except psutil.AccessDenied:
        return False, f"Access denied inspecting PID {pid}"


def append_jsonl(path: Path, record: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def protect_remaining_sandbox_files(sandbox_dir: Path) -> List[str]:
    """Make remaining non-encrypted files read-only inside the sandbox directory only."""
    resolved = sandbox_dir.resolve()
    if resolved != config.ALLOWED_SANDBOX_ROOT and config.ALLOWED_SANDBOX_ROOT not in resolved.parents:
        return []
    locked: List[str] = []
    for p in resolved.rglob("*"):
        if not p.is_file():
            continue
        lower = p.name.lower()
        if any(lower.endswith(ext) for ext in config.SUSPICIOUS_EXTENSIONS):
            continue
        try:
            os.chmod(p, 0o444)
            locked.append(p.name)
        except OSError:
            continue
    return locked


def restore_sandbox_permissions(sandbox_dir: Path = config.SANDBOX_DIR) -> int:
    """Restore writable permissions on sandbox files after a containment demo."""
    resolved = sandbox_dir.resolve()
    if resolved != config.ALLOWED_SANDBOX_ROOT and config.ALLOWED_SANDBOX_ROOT not in resolved.parents:
        return 0
    restored = 0
    for p in resolved.rglob("*"):
        if p.is_file():
            try:
                os.chmod(p, 0o644)
                restored += 1
            except OSError:
                continue
    return restored


def execute_containment(
    action: str,
    pid: Optional[int],
    reason: str,
    risk_score: int,
    trigger_ts: float,
    auto_contain: bool = config.DEFAULT_AUTO_CONTAIN,
    kill_on_high: bool = config.DEFAULT_KILL_ON_HIGH,
    lock_files: bool = True,
    sandbox_dir: Path = config.SANDBOX_DIR,
    log_path: Path = config.CONTAINMENT_LOG,
    extra_protected: Optional[Set[int]] = None,
) -> Dict:
    """Execute graduated containment (`ALLOW`, `ALERT`, `SUSPEND`, `KILL`) safely."""
    t_start = time.perf_counter()
    now = time.time()
    result: Dict = {
        "timestamp": now,
        "requested_action": action,
        "executed_action": "NONE",
        "status": "SKIPPED",
        "pid": pid,
        "process_name": None,
        "risk_score": risk_score,
        "reason": reason,
        "details": "",
        "files_locked": 0,
        "containment_latency_ms": 0.0,
        "detection_to_action_ms": round(max(0.0, (now - trigger_ts) * 1000.0), 2),
    }

    if action in ("ALLOW", "ALERT"):
        result["executed_action"] = action
        result["status"] = "LOGGED"
        result["details"] = "No process signal needed for low/medium threshold."
    elif not auto_contain:
        result["executed_action"] = "ALERT_ONLY"
        result["status"] = "DRY_RUN"
        result["details"] = "Auto-containment is disabled; alert logged for analyst review."
    else:
        safe, msg = is_safe_target_pid(pid, extra_protected=extra_protected)
        if not safe:
            result["status"] = "BLOCKED_BY_GUARD"
            result["details"] = msg
        else:
            assert pid is not None
            try:
                proc = psutil.Process(pid)
                result["process_name"] = proc.name()
                if action == "KILL" and kill_on_high:
                    # Immediate suspend first to halt writes, then terminate
                    os.kill(pid, signal.SIGSTOP)
                    os.kill(pid, signal.SIGKILL)
                    result["executed_action"] = "SIGSTOP+SIGKILL"
                    result["status"] = "CONTAINED"
                    result["details"] = f"Suspended and terminated PID {pid} ({proc.name()})."
                else:
                    os.kill(pid, signal.SIGSTOP)
                    result["executed_action"] = "SIGSTOP"
                    result["status"] = "SUSPENDED"
                    result["details"] = f"Suspended PID {pid} ({proc.name()}) pending review."
            except ProcessLookupError:
                result["status"] = "EXITED"
                result["details"] = f"PID {pid} exited before signal delivery."
            except PermissionError as exc:
                result["status"] = "ERROR"
                result["details"] = f"Permission denied signalling PID {pid}: {exc}"

        if lock_files and action == "KILL":
            locked = protect_remaining_sandbox_files(sandbox_dir)
            result["files_locked"] = len(locked)
            if locked:
                result["details"] += f" Locked {len(locked)} remaining sandbox file(s) read-only."

    result["containment_latency_ms"] = round((time.perf_counter() - t_start) * 1000.0, 3)
    append_jsonl(log_path, result)
    return result


def resume_process(pid: int) -> tuple[bool, str]:
    safe, msg = is_safe_target_pid(pid)
    if not safe:
        return False, msg
    try:
        os.kill(pid, signal.SIGCONT)
        return True, f"Resumed PID {pid} (SIGCONT)."
    except (ProcessLookupError, PermissionError) as exc:
        return False, str(exc)


def terminate_process(pid: int) -> tuple[bool, str]:
    safe, msg = is_safe_target_pid(pid)
    if not safe:
        return False, msg
    try:
        os.kill(pid, signal.SIGKILL)
        return True, f"Terminated PID {pid} (SIGKILL)."
    except (ProcessLookupError, PermissionError) as exc:
        return False, str(exc)
