"""Temporal correlation & graduated risk-scoring engine (mirrors & extends BehaviorGuard)."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import config
from monitor.entropy import strip_known_extensions

RULE_METADATA: Dict[str, Dict] = {
    "100100": {
        "name": "Canary file modified",
        "mitre": "T1485 / T1486",
        "base_score": 85,
        "severity": "CRITICAL",
    },
    "100110": {
        "name": "Suspicious ransomware extension",
        "mitre": "T1486",
        "base_score": 40,
        "severity": "HIGH",
    },
    "100120": {
        "name": "Mass file write burst",
        "mitre": "T1486",
        "base_score": 35,
        "severity": "HIGH",
    },
    "100121": {
        "name": "Mass file deletion / rename",
        "mitre": "T1485 / T1486",
        "base_score": 30,
        "severity": "MEDIUM",
    },
    "100150": {
        "name": "High-entropy file write",
        "mitre": "T1486",
        "base_score": 25,
        "severity": "MEDIUM",
    },
    "100151": {
        "name": "Sudden file entropy spike",
        "mitre": "T1486",
        "base_score": 35,
        "severity": "HIGH",
    },
    "100222": {
        "name": "Multi-indicator temporal correlation",
        "mitre": "T1486 / T1490",
        "base_score": 20,
        "severity": "CRITICAL",
    },
}

ACTION_ORDER = {"ALLOW": 0, "ALERT": 1, "SUSPEND": 2, "KILL": 3}


@dataclass
class FileEvent:
    event_type: str  # created, modified, deleted, moved
    path: str
    dest_path: Optional[str] = None
    entropy: Optional[float] = None
    timestamp: float = field(default_factory=time.time)
    pid: Optional[int] = None
    process_name: Optional[str] = None


@dataclass
class AlertDecision:
    timestamp: float
    risk_score: int
    severity: str
    recommended_action: str  # ALLOW, ALERT, SUSPEND, KILL
    triggered_rules: List[Dict]
    path: str
    event_type: str
    entropy: Optional[float]
    pid: Optional[int]
    process_name: Optional[str]
    burst_count_60s: int
    distinct_rules_120s: int
    summary: str

    def to_dict(self) -> Dict:
        return {
            "timestamp": self.timestamp,
            "risk_score": self.risk_score,
            "severity": self.severity,
            "recommended_action": self.recommended_action,
            "triggered_rules": self.triggered_rules,
            "path": self.path,
            "event_type": self.event_type,
            "entropy": self.entropy,
            "pid": self.pid,
            "process_name": self.process_name,
            "burst_count_60s": self.burst_count_60s,
            "distinct_rules_120s": self.distinct_rules_120s,
            "summary": self.summary,
        }


class CorrelationEngine:
    """Sliding-window behavioral detector combining canary, burst, entropy, and correlation."""

    def __init__(
        self,
        canary_filenames: Tuple[str, ...] = config.CANARY_FILENAMES,
        suspicious_exts: frozenset[str] = config.SUSPICIOUS_EXTENSIONS,
    ) -> None:
        self.canary_names_lower = {name.lower() for name in canary_filenames}
        self.suspicious_exts = suspicious_exts
        self.baseline_entropy: Dict[str, float] = {}

        self._write_times: Deque[Tuple[float, str]] = deque()
        self._delete_times: Deque[Tuple[float, str]] = deque()
        self._rule_history: Deque[Tuple[float, str]] = deque()
        self._last_alert_ts: float = 0.0
        self._last_action_emitted: str = "ALLOW"

    def reset(self) -> None:
        self.baseline_entropy.clear()
        self._write_times.clear()
        self._delete_times.clear()
        self._rule_history.clear()
        self._last_alert_ts = 0.0
        self._last_action_emitted = "ALLOW"

    def register_baseline(self, path: str | Path, entropy: float) -> None:
        p = Path(path)
        stem = strip_known_extensions(p.name, self.suspicious_exts)
        self.baseline_entropy[stem] = entropy

    def _prune(self, now: float) -> None:
        while self._write_times and now - self._write_times[0][0] > config.BURST_WINDOW_SECONDS:
            self._write_times.popleft()
        while self._delete_times and now - self._delete_times[0][0] > 30.0:
            self._delete_times.popleft()
        while (
            self._rule_history
            and now - self._rule_history[0][0] > config.MULTI_INDICATOR_WINDOW_SECONDS
        ):
            self._rule_history.popleft()

    def _is_canary(self, path_str: str) -> bool:
        name = Path(path_str).name.lower()
        stripped = strip_known_extensions(name, self.suspicious_exts)
        return name in self.canary_names_lower or stripped in self.canary_names_lower

    def _has_suspicious_ext(self, path_str: str) -> bool:
        lower = Path(path_str).name.lower()
        return any(lower.endswith(ext) for ext in self.suspicious_exts)

    def _score_to_action(self, score: int) -> Tuple[str, str]:
        if score >= config.RISK_HIGH_THRESHOLD:
            return "CRITICAL", "KILL"
        if score >= config.RISK_MEDIUM_THRESHOLD:
            return "HIGH", "SUSPEND"
        if score >= config.RISK_LOW_THRESHOLD:
            return "MEDIUM", "ALERT"
        return "LOW", "ALLOW"

    def process_event(self, event: FileEvent) -> Optional[AlertDecision]:
        now = event.timestamp
        self._prune(now)

        target_path = event.dest_path or event.path
        matched_rules: List[str] = []

        # 1. Canary decoy file tripwire (immediate Level-15 equivalent)
        if self._is_canary(event.path) or (event.dest_path and self._is_canary(event.dest_path)):
            matched_rules.append("100100")

        # 2. Suspicious ransomware file extension
        if self._has_suspicious_ext(target_path):
            matched_rules.append("100110")

        # 3. Sliding-window distinct-file write / delete tracking
        # (Deduplicates OS-level duplicate created+modified events such as macOS FSEvents.)
        distinct_writes_60s = len({p for _, p in self._write_times})
        if event.event_type in ("created", "modified", "moved"):
            self._write_times.append((now, target_path))
            distinct_writes_60s = len({p for _, p in self._write_times})
            distinct_writes_10s = len(
                {p for t, p in self._write_times if now - t <= config.FAST_BURST_WINDOW_SECONDS}
            )
            if (
                distinct_writes_60s >= config.BURST_WRITE_COUNT_THRESHOLD
                or distinct_writes_10s >= config.FAST_BURST_COUNT_THRESHOLD
            ):
                matched_rules.append("100120")

        if event.event_type in ("deleted", "moved"):
            self._delete_times.append((now, event.path))
            distinct_deletes_30s = len({p for _, p in self._delete_times})
            if distinct_deletes_30s >= 4:
                matched_rules.append("100121")

        # 4. Entropy inspection & spike relative to baseline
        stem = strip_known_extensions(Path(target_path).name, self.suspicious_exts)
        if event.entropy is not None:
            base_ent = self.baseline_entropy.get(stem)
            if event.entropy >= config.ENTROPY_HIGH_THRESHOLD:
                matched_rules.append("100150")
            if base_ent is not None and (event.entropy - base_ent) >= config.ENTROPY_DELTA_THRESHOLD:
                matched_rules.append("100151")
            elif base_ent is None and event.event_type == "created":
                # Record baseline for newly created low-entropy files only
                if event.entropy < config.ENTROPY_HIGH_THRESHOLD:
                    self.baseline_entropy[stem] = event.entropy

        if not matched_rules:
            return None

        # Record rules inside 120s correlation window
        for r_id in matched_rules:
            self._rule_history.append((now, r_id))

        distinct_recent = {r_id for _, r_id in self._rule_history if r_id != "100222"}
        if len(distinct_recent) >= config.MULTI_INDICATOR_MIN_DISTINCT:
            matched_rules.append("100222")

        # Score = sum of distinct active rules triggered + small boost for distinct recent context
        unique_matched = list(dict.fromkeys(matched_rules))
        score = sum(RULE_METADATA[r]["base_score"] for r in unique_matched)
        # Keep non-canary single high-entropy writes from immediately triggering kill
        risk_score = min(100, int(score))
        severity, action = self._score_to_action(risk_score)

        # Deduplicate noisy alerts during cooldown unless action escalated
        escalated = ACTION_ORDER[action] > ACTION_ORDER[self._last_action_emitted]
        if not escalated and (now - self._last_alert_ts) < config.ALERT_COOLDOWN_SECONDS:
            return None

        self._last_alert_ts = now
        self._last_action_emitted = action

        rule_objs = [{"id": r_id, **RULE_METADATA[r_id]} for r_id in unique_matched]
        summary = " + ".join(RULE_METADATA[r_id]["name"] for r_id in unique_matched)

        return AlertDecision(
            timestamp=now,
            risk_score=risk_score,
            severity=severity,
            recommended_action=action,
            triggered_rules=rule_objs,
            path=target_path,
            event_type=event.event_type,
            entropy=event.entropy,
            pid=event.pid,
            process_name=event.process_name,
            burst_count_60s=distinct_writes_60s,
            distinct_rules_120s=len(distinct_recent),
            summary=summary,
        )
