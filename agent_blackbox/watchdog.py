"""Thread-safe anti-loop breaker and hard USD budget cap for Agent Blackbox."""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections import deque
from dataclasses import dataclass
from typing import Any

__all__ = [
    "BudgetExceededError",
    "LoopAndBudgetWatchdog",
    "LoopDetectedError",
    "WatchdogStatus",
]

_EPSILON = 1e-12


def _validate_usd(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite number >= 0")
    return float(value)


def _validate_int(value: int, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _to_canonical(obj: Any, seen: set[int] | None = None, depth: int = 0) -> Any:
    if depth > 32:
        return "[MAX_DEPTH]"
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj):
            return "[NAN]"
        if math.isinf(obj):
            return "[POS_INF]" if obj > 0 else "[NEG_INF]"
        return obj
    if isinstance(obj, (bytes, bytearray)):
        return {"__bytes__": bytes(obj).hex()}
    active_seen = set() if seen is None else seen
    obj_id = id(obj)
    if isinstance(obj, dict):
        if obj_id in active_seen:
            return "[CYCLE]"
        active_seen.add(obj_id)
        try:
            return {
                str(k): _to_canonical(v, active_seen, depth + 1)
                for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
            }
        finally:
            active_seen.discard(obj_id)
    if isinstance(obj, (list, tuple)):
        if obj_id in active_seen:
            return "[CYCLE]"
        active_seen.add(obj_id)
        try:
            return [_to_canonical(item, active_seen, depth + 1) for item in obj]
        finally:
            active_seen.discard(obj_id)
    if isinstance(obj, (set, frozenset)):
        if obj_id in active_seen:
            return "[CYCLE]"
        active_seen.add(obj_id)
        try:
            canonical_items = [_to_canonical(item, active_seen, depth + 1) for item in obj]
            return sorted(canonical_items, key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=False))
        finally:
            active_seen.discard(obj_id)
    return repr(obj)


def _call_signature(tool_name: str, args: Any) -> str:
    payload = {
        "tool": tool_name.strip().lower(),
        "args": _to_canonical(args),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class BudgetExceededError(RuntimeError):
    """Raised when an action would push session spend past ``max_budget_usd``."""

    def __init__(self, *, spent_usd: float, budget_usd: float, attempted_usd: float) -> None:
        self.spent_usd: float = round(spent_usd, 6)
        self.budget_usd: float = round(budget_usd, 6)
        self.attempted_usd: float = round(attempted_usd, 6)
        super().__init__(
            f"Budget exceeded: spent=${self.spent_usd:.4f} + attempted=${self.attempted_usd:.4f} "
            f"> limit=${self.budget_usd:.4f}"
        )


class LoopDetectedError(RuntimeError):
    """Raised when repeated identical calls or consecutive failures trigger the breaker."""

    def __init__(
        self,
        *,
        reason: str,
        tool_name: str,
        repeat_count: int = 0,
        consecutive_failures: int = 0,
        estimated_usd_saved: float = 0.0,
    ) -> None:
        self.reason: str = reason
        self.tool_name: str = tool_name
        self.repeat_count: int = repeat_count
        self.consecutive_failures: int = consecutive_failures
        self.estimated_usd_saved: float = round(max(0.0, estimated_usd_saved), 6)
        super().__init__(
            f"Loop detected on '{tool_name}' ({reason}; repeats={repeat_count}, "
            f"consecutive_failures={consecutive_failures})"
        )


@dataclass(frozen=True, slots=True)
class WatchdogStatus:
    """Snapshot of session budget and loop-breaker counters."""

    spent_usd: float
    budget_usd: float
    remaining_usd: float
    total_calls: int
    consecutive_failures: int
    loops_killed: int
    budget_blocks: int


class LoopAndBudgetWatchdog:
    """Detects retry storms in <1 ms and enforces a hard per-session USD ceiling."""

    def __init__(
        self,
        *,
        max_budget_usd: float = 5.0,
        max_identical_calls: int = 3,
        window_size: int = 12,
        max_consecutive_failures: int = 3,
    ) -> None:
        self.max_budget_usd: float = _validate_usd(max_budget_usd, "max_budget_usd")
        self.max_identical_calls: int = _validate_int(max_identical_calls, "max_identical_calls", minimum=2)
        self.window_size: int = _validate_int(window_size, "window_size", minimum=self.max_identical_calls)
        self.max_consecutive_failures: int = _validate_int(
            max_consecutive_failures, "max_consecutive_failures", minimum=1
        )
        self._lock = threading.Lock()
        self._recent_signatures: deque[str] = deque(maxlen=self.window_size)
        self._spent_usd: float = 0.0
        self._total_calls: int = 0
        self._consecutive_failures: int = 0
        self._loops_killed: int = 0
        self._budget_blocks: int = 0

    def status(self) -> WatchdogStatus:
        """Return a thread-safe snapshot of watchdog state."""
        with self._lock:
            remaining = max(0.0, self.max_budget_usd - self._spent_usd)
            return WatchdogStatus(
                spent_usd=round(self._spent_usd, 6),
                budget_usd=round(self.max_budget_usd, 6),
                remaining_usd=round(remaining, 6),
                total_calls=self._total_calls,
                consecutive_failures=self._consecutive_failures,
                loops_killed=self._loops_killed,
                budget_blocks=self._budget_blocks,
            )

    def check_and_charge(
        self,
        tool_name: str,
        args: Any,
        *,
        cost_usd: float = 0.0,
    ) -> None:
        """Verify loop breakers and USD cap, then atomically commit the call."""
        charge = _validate_usd(cost_usd, "cost_usd")
        sig = _call_signature(tool_name, args)

        with self._lock:
            if self._consecutive_failures >= self.max_consecutive_failures:
                self._loops_killed += 1
                raise LoopDetectedError(
                    reason="consecutive_failures_exceeded",
                    tool_name=tool_name,
                    repeat_count=0,
                    consecutive_failures=self._consecutive_failures,
                    estimated_usd_saved=charge,
                )

            seen_count = sum(1 for item in self._recent_signatures if item == sig)
            if seen_count + 1 >= self.max_identical_calls:
                self._loops_killed += 1
                raise LoopDetectedError(
                    reason="repeated_identical_call",
                    tool_name=tool_name,
                    repeat_count=seen_count + 1,
                    consecutive_failures=self._consecutive_failures,
                    estimated_usd_saved=charge,
                )

            if self._spent_usd + charge > self.max_budget_usd + _EPSILON:
                self._budget_blocks += 1
                raise BudgetExceededError(
                    spent_usd=self._spent_usd,
                    budget_usd=self.max_budget_usd,
                    attempted_usd=charge,
                )

            self._recent_signatures.append(sig)
            self._spent_usd += charge
            self._total_calls += 1

    def charge_llm_cost(self, cost_usd: float) -> None:
        """Atomically charge an LLM call against the same hard USD budget."""
        charge = _validate_usd(cost_usd, "cost_usd")
        with self._lock:
            if self._spent_usd + charge > self.max_budget_usd + _EPSILON:
                self._budget_blocks += 1
                raise BudgetExceededError(
                    spent_usd=self._spent_usd,
                    budget_usd=self.max_budget_usd,
                    attempted_usd=charge,
                )
            self._spent_usd += charge
            self._total_calls += 1

    def record_outcome(self, *, succeeded: bool) -> bool:
        """Record tool execution outcome.

        Returns ``False`` once ``consecutive_failures`` reaches the breaker limit.
        """
        with self._lock:
            if succeeded:
                self._consecutive_failures = 0
                return True
            self._consecutive_failures += 1
            return self._consecutive_failures < self.max_consecutive_failures

    def reset_failures(self) -> None:
        """Manually clear the consecutive failure counter after operator recovery."""
        with self._lock:
            self._consecutive_failures = 0
