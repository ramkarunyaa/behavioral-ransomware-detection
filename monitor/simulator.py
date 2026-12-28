"""SAFE, NON-DESTRUCTIVE ransomware behavior simulator strictly confined to ./sandbox/.

NO real malware is used. Every simulated file contains harmless dummy text or random bytes,
and the script refuses to operate outside `config.ALLOWED_SANDBOX_ROOT`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from monitor.containment import restore_sandbox_permissions

PROFILES: Dict[str, Dict] = {
    "lockbit": {
        "label": "LockBit 3.0 (Simulated)",
        "ext": ".lockbit",
        "delay_sec": 0.35,
        "max_files": 25,
        "touch_canary": True,
        "high_entropy": True,
    },
    "alphv": {
        "label": "ALPHV / BlackCat (Simulated)",
        "ext": ".alphv",
        "delay_sec": 0.45,
        "max_files": 20,
        "touch_canary": False,
        "high_entropy": True,
    },
    "akira": {
        "label": "Akira (Simulated)",
        "ext": ".akira",
        "delay_sec": 0.50,
        "max_files": 20,
        "touch_canary": True,
        "high_entropy": True,
    },
    "cl0p": {
        "label": "Cl0p (Simulated)",
        "ext": ".cl0p",
        "delay_sec": 0.40,
        "max_files": 20,
        "touch_canary": False,
        "high_entropy": True,
    },
    "benign": {
        "label": "Normal User Activity (Benign Control)",
        "ext": "",
        "delay_sec": 0.60,
        "max_files": 3,
        "touch_canary": False,
        "high_entropy": False,
    },
}


def _assert_safe_sandbox(sandbox_dir: Path) -> Path:
    resolved = sandbox_dir.resolve()
    allowed = config.ALLOWED_SANDBOX_ROOT
    if resolved != allowed and allowed not in resolved.parents:
        raise ValueError(
            f"Refusing to run outside allowed sandbox root ({allowed}). Got: {resolved}"
        )
    return resolved


def _write_heartbeat(
    sandbox_dir: Path,
    role: str,
    profile: str,
    status: str,
    files_touched: int,
    heartbeat_path: Path = config.SIM_HEARTBEAT_LOG,
) -> None:
    heartbeat_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pid": os.getpid(),
        "sandbox_dir": str(sandbox_dir.resolve()),
        "role": role,
        "profile": profile,
        "status": status,
        "files_touched": files_touched,
        "updated_at": time.time(),
    }
    heartbeat_path.write_text(json.dumps(payload), encoding="utf-8")


def seed_sandbox(
    sandbox_dir: Path = config.SANDBOX_DIR,
    num_files: int = 36,
    heartbeat_path: Path = config.SIM_HEARTBEAT_LOG,
) -> Dict:
    """Reset `./sandbox/` and populate harmless dummy files + canary decoy tripwires."""
    target = _assert_safe_sandbox(sandbox_dir)
    if target.exists():
        restore_sandbox_permissions(target)
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    _write_heartbeat(target, role="seeder", profile="seed", status="RUNNING", files_touched=0, heartbeat_path=heartbeat_path)

    docs_dir = target / "Documents"
    downloads_dir = target / "Downloads"
    docs_dir.mkdir(exist_ok=True)
    downloads_dir.mkdir(exist_ok=True)

    sample_sentences = [
        "Quarterly budget notes for student mini project testing.\n",
        "Meeting agenda: review behavioral detection metrics and dashboard layout.\n",
        "Dataset summary: MLRan contains 4880 Windows sandbox samples.\n",
        "Normal low-entropy plaintext document created for safe simulation.\n",
    ]
    created = 0
    for i in range(1, num_files + 1):
        folder = docs_dir if i % 2 == 0 else downloads_dir
        ext = [".txt", ".csv", ".md", ".log"][i % 4]
        fp = folder / f"sample_doc_{i:02d}{ext}"
        fp.write_text("".join(sample_sentences) * 8 + f"Document ID: {i}\n", encoding="utf-8")
        created += 1

    # Canary decoy files (matches BehaviorGuard naming pattern)
    canary_paths = [
        docs_dir / config.CANARY_FILENAMES[0],
        docs_dir / config.CANARY_FILENAMES[1],
        downloads_dir / config.CANARY_FILENAMES[2],
    ]
    for cp in canary_paths:
        cp.write_text(
            "DECOY CANARY FILE — DO NOT MODIFY. Used to detect unauthorized encryption.\n" * 6,
            encoding="utf-8",
        )

    _write_heartbeat(target, role="seeder", profile="seed", status="DONE", files_touched=created + len(canary_paths), heartbeat_path=heartbeat_path)
    return {"dummy_files": created, "canary_files": len(canary_paths), "sandbox": str(target)}


def run_simulation(
    profile_key: str,
    sandbox_dir: Path = config.SANDBOX_DIR,
    heartbeat_path: Path = config.SIM_HEARTBEAT_LOG,
    delay_override: float | None = None,
) -> Dict:
    """Execute a safe simulated workload inside `./sandbox/` using real file ops."""
    if profile_key not in PROFILES:
        raise ValueError(f"Unknown profile '{profile_key}'. Choose from: {list(PROFILES)}")
    target = _assert_safe_sandbox(sandbox_dir)
    if not target.exists():
        seed_sandbox(target, heartbeat_path=heartbeat_path)

    cfg = PROFILES[profile_key]
    delay = cfg["delay_sec"] if delay_override is None else delay_override
    canary_set = {c.lower() for c in config.CANARY_FILENAMES}

    candidates = sorted(
        p
        for p in target.rglob("*")
        if p.is_file()
        and not p.name.startswith(".DS_Store")
        and not any(p.name.lower().endswith(ext) for ext in config.SUSPICIOUS_EXTENSIONS)
    )
    canary_files = [p for p in candidates if p.name.lower() in canary_set]
    regular_files = [p for p in candidates if p.name.lower() not in canary_set]

    role = "benign" if profile_key == "benign" else "simulator"
    touched = 0
    _write_heartbeat(target, role=role, profile=profile_key, status="RUNNING", files_touched=0, heartbeat_path=heartbeat_path)
    print(f"[simulator] PID={os.getpid()} starting '{cfg['label']}' in {target}", flush=True)

    # Order targets: optionally touch a canary file early for immediate detection demo
    if cfg["touch_canary"] and canary_files:
        plan = regular_files[:1] + [canary_files[0]] + regular_files[1:]
    else:
        plan = regular_files

    plan = plan[: cfg["max_files"]]
    rng = random.Random(42)

    for fp in plan:
        try:
            if cfg["high_entropy"]:
                # Overwrite harmless dummy file with pseudo-random high-entropy bytes + rename
                fp.write_bytes(rng.randbytes(4096))
                dest = fp.with_name(fp.name + cfg["ext"])
                fp.rename(dest)
                print(f"[simulator] Encrypted (simulated): {dest.name}", flush=True)
            else:
                # Normal benign low-entropy edit
                with fp.open("a", encoding="utf-8") as fh:
                    fh.write(f"Benign edit saved at {time.strftime('%H:%M:%S')}.\n")
                print(f"[simulator] Benign edit: {fp.name}", flush=True)

            touched += 1
            _write_heartbeat(
                target, role=role, profile=profile_key, status="RUNNING", files_touched=touched, heartbeat_path=heartbeat_path
            )
            time.sleep(delay)
        except PermissionError:
            print(f"[simulator] Blocked by read-only containment lock on {fp.name}", flush=True)
            break

    _write_heartbeat(
        target, role=role, profile=profile_key, status="COMPLETED", files_touched=touched, heartbeat_path=heartbeat_path
    )
    print(f"[simulator] Completed '{profile_key}' — files touched: {touched}", flush=True)
    return {"profile": profile_key, "pid": os.getpid(), "files_touched": touched}


def main() -> None:
    parser = argparse.ArgumentParser(description="Safe sandbox ransomware behavior simulator")
    parser.add_argument("--action", choices=["seed", "run", "restore"], required=True)
    parser.add_argument("--profile", choices=list(PROFILES.keys()), default="lockbit")
    parser.add_argument("--sandbox", type=Path, default=config.SANDBOX_DIR)
    parser.add_argument("--files", type=int, default=36)
    parser.add_argument("--delay", type=float, default=None)
    args = parser.parse_args()

    if args.action == "seed":
        info = seed_sandbox(args.sandbox, num_files=args.files)
        print(f"[simulator] Seeded {info['dummy_files']} dummy files + {info['canary_files']} canary files in {info['sandbox']}")
    elif args.action == "restore":
        n = restore_sandbox_permissions(args.sandbox)
        print(f"[simulator] Restored writable permissions on {n} sandbox files.")
    else:
        run_simulation(args.profile, args.sandbox, delay_override=args.delay)


if __name__ == "__main__":
    main()
