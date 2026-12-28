"""Cross-platform graduated automated containment engine with strict PID safety guards.

Works on Windows (psutil NtSuspendProcess/TerminateProcess), macOS, and Linux (SIGSTOP/SIGKILL).
"""

from __future__ import annotations

import json
import os
import stat
import time
from pathlib import Path
from typing import Dict, List, Optional, Set

import psutil

import config

PROTECTED_PROCESS_NAMES = frozenset(
    {
        # macOS / Linux core processes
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
        # Windows core processes
        "system",
        "system idle process",
        "smss.exe",
        "csrss.exe",
        "wininit.exe",
        "services.exe",
        "lsass.exe",
        "svchost.exe",
        "winlogon.exe",
        "explorer.exe",
        "dwm.exe",
        "taskmgr.exe",
        "windowsterminal.exe",
        "code.exe",
        "msmpeng.exe",
        "wazuh-agent.exe",
    }
)

_MIN_USER_PID = 5 if os.name == "nt" else 2  # Protect Windows System (PID 4) and POSIX init (PID 1)


def _protected_pids() -> Set[int]:
    """Return PIDs that must NEVER be suspended or terminated (self, ancestors, system)."""
    pids = {0, 1, os.getpid(), os.getppid()}
    if os.name == "nt":
        pids.add(4)
    try:
        proc = psutil.Process(os.getpid())
        for parent in proc.parents():
            pids.add(parent.pid)
    except psutil.Error:
        pass
    return pids


def is_safe_target_pid(pid: Optional[int], extra_protected: Optional[Set[int]] = None) -> tuple[bool, str]:
    """Validate that `pid` is alive and safe to suspend or terminate."""
    if pid is None:
        return False, "No PID attributed"
    protected = _protected_pids() | (extra_protected or set())
    if pid in protected or pid < _MIN_USER_PID:
        return False, f"PID {pid} is protected (self/ancestor/system)"
    try:
        proc = psutil.Process(pid)
        name = (proc.name() or "").lower()
        if name in PROTECTED_PROCESS_NAMES:
            return False, f"Process '{name}' (PID {pid}) is on protected allowlist"
        cmdline = " ".join(proc.cmdline()).lower()
        if "streamlit" in cmdline or "monitor.watcher" in cmdline or "monitor/watcher.py" in cmdline or "monitor\\watcher.py" in cmdline:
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
    allowed = config.ALLOWED_SANDBOX_ROOT
    if resolved != allowed and allowed not in resolved.parents:
        return []
    locked: List[str] = []
    ro_mode = stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH
    for p in resolved.rglob("*"):
        if not p.is_file():
            continue
        lower = p.name.lower()
        if any(lower.endswith(ext) for ext in config.SUSPICIOUS_EXTENSIONS):
            continue
        try:
            os.chmod(p, ro_mode)
            locked.append(p.name)
        except OSError:
            continue
    return locked


def restore_sandbox_permissions(sandbox_dir: Path = config.SANDBOX_DIR) -> int:
    """Restore writable permissions on sandbox files after a containment demo."""
    resolved = sandbox_dir.resolve()
    allowed = config.ALLOWED_SANDBOX_ROOT
    if resolved != allowed and allowed not in resolved.parents:
        return 0
    restored = 0
    rw_mode = stat.S_IREAD | stat.S_IWRITE | stat.S_IRGRP | stat.S_IROTH
    for p in resolved.rglob("*"):
        if p.is_file():
            try:
                os.chmod(p, rw_mode)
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
    """Execute graduated containment (`ALLOW`, `ALERT`, `SUSPEND`, `KILL`) safely cross-platform."""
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
                    # Suspend first to halt writes immediately, then terminate
                    proc.suspend()
                    proc.kill()
                    result["executed_action"] = "SUSPEND+KILL"
                    result["status"] = "CONTAINED"
                    result["details"] = f"Suspended and terminated PID {pid} ({proc.name()})."
                else:
                    proc.suspend()
                    result["executed_action"] = "SUSPEND"
                    result["status"] = "SUSPENDED"
                    result["details"] = f"Suspended PID {pid} ({proc.name()}) pending review."
            except (psutil.NoSuchProcess, ProcessLookupError):
                result["status"] = "EXITED"
                result["details"] = f"PID {pid} exited before containment."
            except (psutil.AccessDenied, PermissionError) as exc:
                result["status"] = "ERROR"
                result["details"] = f"Permission denied containing PID {pid}: {exc}"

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
        psutil.Process(pid).resume()
        return True, f"Resumed PID {pid}."
    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError) as exc:
        return False, str(exc)


def terminate_process(pid: int) -> tuple[bool, str]:
    safe, msg = is_safe_target_pid(pid)
    if not safe:
        return False, msg
    try:
        psutil.Process(pid).kill()
        return True, f"Terminated PID {pid}."
    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError) as exc:
        return False, str(exc)
