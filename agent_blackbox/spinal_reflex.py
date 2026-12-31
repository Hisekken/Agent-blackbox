"""Sub-2ms spinal reflex arc and watchdog escalation for Agent Blackbox."""

from __future__ import annotations

import hashlib
import math
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from .firewall import redact_value

__all__ = [
    "ACTION_ALLOW",
    "ACTION_ESCALATE_FALLBACK",
    "ACTION_HALT_LOOP",
    "ACTION_REPAIR_JSON",
    "ReflexConfig",
    "ReflexDecision",
    "SpinalReflex",
    "is_json_format_error",
    "normalize_error_signature",
]

ACTION_ALLOW = "ALLOW"
ACTION_REPAIR_JSON = "REPAIR_JSON"
ACTION_ESCALATE_FALLBACK = "ESCALATE_FALLBACK"
ACTION_HALT_LOOP = "HALT_LOOP"

_HEX_ADDR_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_LINE_COL_RE = re.compile(r"\b(?:line|col|column|char|position|pos)\s+\d+\b", re.IGNORECASE)
_ISO_TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b")
_MULTISPACE_RE = re.compile(r"\s+")

_JSON_ERROR_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bjsondecodeerror\b", re.IGNORECASE),
    re.compile(r"\bexpecting\s+(?:value|property\s+name|','|':'|delimiter)\b", re.IGNORECASE),
    re.compile(r"\bunterminated\s+string\b", re.IGNORECASE),
    re.compile(r"\btrailing\s+comma\b", re.IGNORECASE),
    re.compile(r"\b(?:invalid|malformed|truncated|broken)\s+json\b", re.IGNORECASE),
    re.compile(r"\bextra\s+data\b.*json|\bjson\b.*\bextra\s+data\b", re.IGNORECASE),
    re.compile(r"\bmarkdown\s+fence\b", re.IGNORECASE),
    re.compile(r"\bschema\s+validation\s+failed\b", re.IGNORECASE),
)

_MAX_ERROR_TEXT_LEN = 2000


def _validate_positive_int(value: int, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _validate_positive_float(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite number > 0")
    return float(value)


def _validate_optional_nonneg_ms(value: float | None) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError("elapsed_ms must be a finite number >= 0 or None")
    return float(value)


def _redact_text(text: str, *, max_len: int = _MAX_ERROR_TEXT_LEN) -> str:
    clipped = text[:max_len] if len(text) > max_len else text
    return str(redact_value(clipped, max_str_len=0))


def is_json_format_error(error_text: str, raw_output: str | None = None) -> bool:
    """Return ``True`` when the error indicates malformed or truncated JSON output."""
    if not isinstance(error_text, str):
        return False
    if any(pat.search(error_text) for pat in _JSON_ERROR_PATTERNS):
        return True
    if isinstance(raw_output, str):
        stripped = raw_output.lstrip()
        if stripped.startswith(("```json", "```JSON", "```", "{", "[")):
            return "json" in error_text.lower() or "decode" in error_text.lower()
    return False


def normalize_error_signature(target: str, error_text: str) -> str:
    """Compute a deterministic SHA-256 fingerprint stripping volatile tokens."""
    safe_target = _redact_text(target if isinstance(target, str) else str(target), max_len=200)
    safe_error = _redact_text(error_text if isinstance(error_text, str) else str(error_text))
    canonical = _ISO_TS_RE.sub("<TS>", safe_error)
    canonical = _UUID_RE.sub("<UUID>", canonical)
    canonical = _HEX_ADDR_RE.sub("<HEX>", canonical)
    canonical = _LINE_COL_RE.sub("<POS>", canonical)
    canonical = _MULTISPACE_RE.sub(" ", canonical).strip().lower()
    payload = f"{safe_target.strip().lower()}::{canonical}".encode("utf-8", errors="replace")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class ReflexConfig:
    """Thresholds controlling the fast spinal reflex arc and watchdog timer."""

    repeat_error_threshold: int = 2
    halt_repeat_threshold: int = 3
    max_escalations_per_signature: int = 1
    reflex_budget_ms: float = 2.0
    watchdog_timeout_ms: float = 280.0
    max_tracked_signatures: int = 256
    auto_repair_json: bool = True

    def __post_init__(self) -> None:
        repeat_thr = _validate_positive_int(
            self.repeat_error_threshold, "repeat_error_threshold", minimum=2
        )
        halt_thr = _validate_positive_int(
            self.halt_repeat_threshold, "halt_repeat_threshold", minimum=repeat_thr
        )
        _validate_positive_int(
            self.max_escalations_per_signature, "max_escalations_per_signature", minimum=0
        )
        _validate_positive_float(self.reflex_budget_ms, "reflex_budget_ms")
        _validate_positive_float(self.watchdog_timeout_ms, "watchdog_timeout_ms")
        _validate_positive_int(self.max_tracked_signatures, "max_tracked_signatures", minimum=8)
        if halt_thr < repeat_thr:
            raise ValueError("halt_repeat_threshold must be >= repeat_error_threshold")


@dataclass(frozen=True, slots=True)
class ReflexDecision:
    """Deterministic action emitted by ``SpinalReflex.evaluate``."""

    action: str
    reason: str
    target: str
    signature: str
    repeat_count: int
    consecutive_errors: int
    escalations_for_signature: int
    latency_ms: float
    within_reflex_budget: bool
    watchdog_tripped: bool

    @property
    def should_repair_json(self) -> bool:
        """True when the reflex arc recommends zero-token local JSON repair."""
        return self.action == ACTION_REPAIR_JSON

    @property
    def should_escalate(self) -> bool:
        """True when the caller should escalate to a fallback model or path."""
        return self.action == ACTION_ESCALATE_FALLBACK

    @property
    def should_halt(self) -> bool:
        """True when execution must halt immediately to stop a hard loop."""
        return self.action == ACTION_HALT_LOOP

    def to_dict(self) -> dict[str, Any]:
        """Serialize the decision to a JSON-safe dictionary."""
        return {
            "action": self.action,
            "reason": self.reason,
            "target": self.target,
            "signature": self.signature,
            "repeat_count": self.repeat_count,
            "consecutive_errors": self.consecutive_errors,
            "escalations_for_signature": self.escalations_for_signature,
            "latency_ms": self.latency_ms,
            "within_reflex_budget": self.within_reflex_budget,
            "watchdog_tripped": self.watchdog_tripped,
        }


@dataclass(slots=True)
class _SignatureState:
    target_key: str = ""
    count: int = 0
    repair_suggested: int = 0
    escalations: int = 0


class SpinalReflex:
    """Thread-safe fast-path loop detector (<2 ms) with 280 ms watchdog escalation.

    Tracks normalized error signatures across consecutive turns so small local
    agents do not burn context windows repeating identical failures.
    """

    def __init__(self, config: ReflexConfig | None = None) -> None:
        self.config: ReflexConfig = config if config is not None else ReflexConfig()
        self._lock = threading.Lock()
        self._signatures: OrderedDict[str, _SignatureState] = OrderedDict()
        self._last_signature: str = ""
        self._consecutive_same: int = 0
        self._consecutive_errors: int = 0
        self._evaluations: int = 0
        self._repair_count: int = 0
        self._escalate_count: int = 0
        self._halt_count: int = 0
        self._watchdog_trips: int = 0

    def _get_or_create_state(self, signature: str, target_key: str) -> _SignatureState:
        state = self._signatures.get(signature)
        if state is not None:
            self._signatures.move_to_end(signature)
            return state
        state = _SignatureState(target_key=target_key)
        self._signatures[signature] = state
        while len(self._signatures) > self.config.max_tracked_signatures:
            self._signatures.popitem(last=False)
        return state

    def evaluate(
        self,
        target: str,
        error_text: str,
        *,
        raw_output: str | None = None,
        elapsed_ms: float | None = None,
        repair_attempted: bool = False,
    ) -> ReflexDecision:
        """Classify an error synchronously and choose the deterministic recovery action."""
        start = time.perf_counter()
        safe_target = _redact_text(target if isinstance(target, str) else str(target), max_len=160)
        safe_error = error_text if isinstance(error_text, str) else str(error_text)
        checked_elapsed = _validate_optional_nonneg_ms(elapsed_ms)
        watchdog_tripped = (
            checked_elapsed is not None and checked_elapsed >= self.config.watchdog_timeout_ms
        )
        sig = normalize_error_signature(safe_target, safe_error)
        json_err = self.config.auto_repair_json and is_json_format_error(safe_error, raw_output)

        with self._lock:
            self._evaluations += 1
            target_key = safe_target.strip().lower()
            state = self._get_or_create_state(sig, target_key)
            state.count += 1
            self._consecutive_errors += 1

            if sig == self._last_signature:
                self._consecutive_same += 1
            else:
                self._last_signature = sig
                self._consecutive_same = 1

            repeat_count = max(self._consecutive_same, state.count)
            consecutive_errors = self._consecutive_errors

            if watchdog_tripped:
                self._watchdog_trips += 1

            # Deterministic fast decision tree:
            # 1. Hard halt once repeat threshold is hit or fallback budget is exhausted.
            if repeat_count >= self.config.halt_repeat_threshold:
                action = ACTION_HALT_LOOP
                reason = "repeated_error_halt_threshold"
                self._halt_count += 1
            # 2. First attempt at malformed/truncated JSON uses 0-token local repair.
            elif json_err and not repair_attempted and state.repair_suggested == 0:
                action = ACTION_REPAIR_JSON
                reason = "malformed_json_local_repair"
                state.repair_suggested += 1
                self._repair_count += 1
            # 3. 2x consecutive identical error or watchdog timeout escalates to fallback.
            elif repeat_count >= self.config.repeat_error_threshold or watchdog_tripped:
                if state.escalations < self.config.max_escalations_per_signature:
                    action = ACTION_ESCALATE_FALLBACK
                    reason = (
                        "watchdog_timeout_exceeded"
                        if watchdog_tripped and repeat_count < self.config.repeat_error_threshold
                        else "repeated_error_escalate_fallback"
                    )
                    state.escalations += 1
                    self._escalate_count += 1
                else:
                    action = ACTION_HALT_LOOP
                    reason = "escalation_budget_exhausted"
                    self._halt_count += 1
            else:
                action = ACTION_ALLOW
                reason = "first_error_observed"

            escalations_for_sig = state.escalations

        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return ReflexDecision(
            action=action,
            reason=reason,
            target=safe_target,
            signature=sig,
            repeat_count=repeat_count,
            consecutive_errors=consecutive_errors,
            escalations_for_signature=escalations_for_sig,
            latency_ms=latency_ms,
            within_reflex_budget=(latency_ms <= self.config.reflex_budget_ms),
            watchdog_tripped=watchdog_tripped,
        )

    def check_watchdog(self, elapsed_ms: float, *, target: str = "step") -> ReflexDecision:
        """Check step latency against ``watchdog_timeout_ms`` without incrementing error count."""
        start = time.perf_counter()
        safe_target = _redact_text(target if isinstance(target, str) else str(target), max_len=160)
        checked_elapsed = _validate_optional_nonneg_ms(elapsed_ms)
        tripped = (
            checked_elapsed is not None and checked_elapsed >= self.config.watchdog_timeout_ms
        )
        sig = normalize_error_signature(
            safe_target, "watchdog_timeout" if tripped else "watchdog_ok"
        )
        with self._lock:
            self._evaluations += 1
            if tripped:
                self._watchdog_trips += 1
                self._escalate_count += 1
                action = ACTION_ESCALATE_FALLBACK
                reason = "watchdog_timeout_exceeded"
            else:
                action = ACTION_ALLOW
                reason = "within_watchdog_budget"
            consecutive_errors = self._consecutive_errors
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return ReflexDecision(
            action=action,
            reason=reason,
            target=safe_target,
            signature=sig,
            repeat_count=1 if tripped else 0,
            consecutive_errors=consecutive_errors,
            escalations_for_signature=1 if tripped else 0,
            latency_ms=latency_ms,
            within_reflex_budget=(latency_ms <= self.config.reflex_budget_ms),
            watchdog_tripped=tripped,
        )

    def record_success(self, target: str = "") -> None:
        """Reset consecutive error streaks after a healthy step succeeds."""
        target_key = _redact_text(target if isinstance(target, str) else str(target), max_len=160).strip().lower()
        with self._lock:
            self._last_signature = ""
            self._consecutive_same = 0
            self._consecutive_errors = 0
            if target_key:
                stale = [k for k, v in self._signatures.items() if v.target_key == target_key]
                for key in stale:
                    del self._signatures[key]
            else:
                self._signatures.clear()

    def reset(self) -> None:
        """Clear all tracked error signatures and counters."""
        with self._lock:
            self._signatures.clear()
            self._last_signature = ""
            self._consecutive_same = 0
            self._consecutive_errors = 0
            self._evaluations = 0
            self._repair_count = 0
            self._escalate_count = 0
            self._halt_count = 0
            self._watchdog_trips = 0

    def stats(self) -> dict[str, int | float]:
        """Return a thread-safe snapshot of reflex arc counters."""
        with self._lock:
            return {
                "evaluations": self._evaluations,
                "repair_json_count": self._repair_count,
                "escalate_fallback_count": self._escalate_count,
                "halt_loop_count": self._halt_count,
                "watchdog_trips": self._watchdog_trips,
                "consecutive_errors": self._consecutive_errors,
                "tracked_signatures": len(self._signatures),
                "reflex_budget_ms": self.config.reflex_budget_ms,
                "watchdog_timeout_ms": self.config.watchdog_timeout_ms,
            }
