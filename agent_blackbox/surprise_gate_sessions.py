"""Thread-safe bounded LRU session store for SurpriseGate filtering.

Designed for stateful tool-output filtering across sequential agent turns
(for example, inside an MCP server or CLI daemon) without unbounded memory
growth. Pure Python 3.10+ stdlib only — zero third-party dependencies.
"""

from __future__ import annotations

import threading
import unicodedata
from collections import OrderedDict
from typing import Any

from .surprise_gate import BLOCK_LOOP, PASS_HEAVY, SUPPRESS_ROUTINE, SurpriseGate

DEFAULT_MAX_SESSIONS = 64
MAX_ALLOWED_SESSIONS = 1024
DEFAULT_MAX_TEXT_CHARS = 2_000_000
DEFAULT_MAX_BATCH_ITEMS = 500
DEFAULT_MAX_BATCH_TOTAL_CHARS = 20_000_000
DEFAULT_SUMMARY_CHARS = 240
MAX_SUMMARY_CHARS = 2000
MAX_SESSION_ID_LENGTH = 128

_FLAG_SIGNAL_KEYS = (
    "critical_kw",
    "contradiction",
    "peak",
    "novelty",
    "anomalous",
    "semantic_change",
    "drift",
    "false_success",
    "json_issue",
    "line_count_change",
    "loop_match",
    "loop_block",
)


def _error(message: str) -> dict[str, Any]:
    return {"ok": False, "error": message}


def _is_valid_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_session_id(session_id: Any) -> tuple[str | None, str | None]:
    if not isinstance(session_id, str):
        return None, "session_id must be a string"
    if len(session_id) > MAX_SESSION_ID_LENGTH * 2:
        return None, f"session_id exceeds max length ({MAX_SESSION_ID_LENGTH})"
    cleaned = session_id.strip()
    if not cleaned:
        return None, "session_id must not be empty"
    if len(cleaned) > MAX_SESSION_ID_LENGTH:
        return None, f"session_id exceeds max length ({MAX_SESSION_ID_LENGTH})"
    if any(unicodedata.category(ch) in ("Cc", "Zl", "Zp") for ch in cleaned):
        return None, "session_id must not contain control characters"
    return cleaned, None


def _validate_summary_chars(summary_max_chars: Any) -> tuple[int | None, str | None]:
    if not _is_valid_int(summary_max_chars):
        return None, "summary_max_chars must be an integer"
    if summary_max_chars < 0 or summary_max_chars > MAX_SUMMARY_CHARS:
        return None, f"summary_max_chars must be between 0 and {MAX_SUMMARY_CHARS}"
    return summary_max_chars, None


def _first_line_preview(text: str, max_chars: int) -> str:
    if max_chars <= 0 or not text:
        return ""
    first_line = ""
    for line in text.splitlines():
        collapsed = " ".join(line.split())
        if collapsed:
            first_line = collapsed
            break
    if not first_line:
        return ""
    if len(first_line) <= max_chars:
        return first_line
    if max_chars <= 3:
        return first_line[:max_chars]
    return first_line[: max_chars - 3].rstrip() + "..."


def _build_summary(
    decision: str,
    reason: str,
    line_count: int,
    char_count: int,
    tokens_saved: int,
    text: str,
    summary_max_chars: int,
) -> str:
    header = (
        f"[{decision}: {reason} | {line_count} lines, {char_count} chars, "
        f"~{tokens_saved} tokens saved]"
    )
    preview = _first_line_preview(text, summary_max_chars)
    return f"{header} {preview}" if preview else header


def _compact_signals(signals: dict[str, Any]) -> dict[str, Any]:
    active = [key for key in _FLAG_SIGNAL_KEYS if signals.get(key)]
    compact: dict[str, Any] = {"flags": active}
    sem_keys = signals.get("semantic_change_keys")
    if sem_keys:
        compact["semantic_change_keys"] = list(sem_keys)
    for detail_key in ("drift_key", "false_success_reason", "json_reason"):
        val = signals.get(detail_key)
        if val is not None:
            compact[detail_key] = val
    return compact


def _format_decision(
    *,
    gate: SurpriseGate,
    text: str,
    session_id: str | None,
    include_text: bool,
    summary_max_chars: int,
    active_sessions: int,
    evicted_session: str | None = None,
) -> dict[str, Any]:
    result = gate.evaluate(text)
    decision = result["decision"]
    reason = result["reason"]
    tokens_estimate = result["tokens_estimate"]
    tokens_saved = result["tokens_saved"]
    char_count = len(text)
    line_count = len(text.splitlines()) if text else 0
    escalate = decision == PASS_HEAVY

    payload: dict[str, Any] = {
        "ok": True,
        "session_id": session_id,
        "turn": gate.turns,
        "decision": decision,
        "escalate": escalate,
        "reason": reason,
        "tokens_estimate": tokens_estimate,
        "tokens_saved": tokens_saved,
        "line_count": line_count,
        "char_count": char_count,
        "summary": _build_summary(
            decision,
            reason,
            line_count,
            char_count,
            tokens_saved,
            text,
            summary_max_chars,
        ),
        "active_sessions": active_sessions,
    }
    if escalate:
        payload["triggered_signals"] = _compact_signals(gate.last_signals)
        if include_text:
            payload["text"] = text
    if evicted_session is not None:
        payload["evicted_session"] = evicted_session
    return payload


class SurpriseGateSessionStore:
    """Thread-safe LRU pool of isolated :class:`SurpriseGate` sessions."""

    def __init__(
        self,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        *,
        max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
        max_batch_items: int = DEFAULT_MAX_BATCH_ITEMS,
        max_batch_total_chars: int = DEFAULT_MAX_BATCH_TOTAL_CHARS,
    ) -> None:
        if not _is_valid_int(max_sessions) or not (1 <= max_sessions <= MAX_ALLOWED_SESSIONS):
            raise ValueError(f"max_sessions must be an integer between 1 and {MAX_ALLOWED_SESSIONS}")
        if not _is_valid_int(max_text_chars) or max_text_chars < 1:
            raise ValueError("max_text_chars must be an integer >= 1")
        if not _is_valid_int(max_batch_items) or max_batch_items < 1:
            raise ValueError("max_batch_items must be an integer >= 1")
        if not _is_valid_int(max_batch_total_chars) or max_batch_total_chars < 1:
            raise ValueError("max_batch_total_chars must be an integer >= 1")

        self._max_sessions = max_sessions
        self._max_text_chars = max_text_chars
        self._max_batch_items = max_batch_items
        self._max_batch_total_chars = max_batch_total_chars
        self._lock = threading.RLock()
        self._sessions: OrderedDict[str, SurpriseGate] = OrderedDict()
        self._evictions_total = 0

    def _commit_new_locked(self, session_id: str, gate: SurpriseGate) -> str | None:
        evicted_session: str | None = None
        if len(self._sessions) >= self._max_sessions:
            evicted_session, _ = self._sessions.popitem(last=False)
            self._evictions_total += 1
        self._sessions[session_id] = gate
        return evicted_session

    def evaluate(
        self,
        text: str,
        session_id: str = "default",
        *,
        include_text: bool = True,
        summary_max_chars: int = DEFAULT_SUMMARY_CHARS,
    ) -> dict[str, Any]:
        """Evaluate one turn against a named LRU-managed SurpriseGate session."""
        if not isinstance(text, str):
            return _error("text must be a string")
        if len(text) > self._max_text_chars:
            return _error(f"text exceeds max length ({self._max_text_chars} chars)")
        if not isinstance(include_text, bool):
            return _error("include_text must be a boolean")

        clean_sid, sid_err = _validate_session_id(session_id)
        if sid_err is not None or clean_sid is None:
            return _error(sid_err or "invalid session_id")

        clean_summary_chars, sum_err = _validate_summary_chars(summary_max_chars)
        if sum_err is not None or clean_summary_chars is None:
            return _error(sum_err or "invalid summary_max_chars")

        with self._lock:
            existing = self._sessions.get(clean_sid)
            gate = existing if existing is not None else SurpriseGate()
            try:
                payload = _format_decision(
                    gate=gate,
                    text=text,
                    session_id=clean_sid,
                    include_text=include_text,
                    summary_max_chars=clean_summary_chars,
                    active_sessions=len(self._sessions),
                )
            except Exception as exc:  # noqa: BLE001 - isolate evaluator faults
                return _error(f"evaluation failed: {type(exc).__name__}")

            if existing is not None:
                self._sessions.move_to_end(clean_sid)
                evicted_session = None
            else:
                evicted_session = self._commit_new_locked(clean_sid, gate)

            payload["active_sessions"] = len(self._sessions)
            if evicted_session is not None:
                payload["evicted_session"] = evicted_session
            return payload

    def evaluate_batch(
        self,
        outputs: list[str],
        session_id: str = "default",
        *,
        stateless: bool = False,
        include_text: bool = True,
        summary_max_chars: int = DEFAULT_SUMMARY_CHARS,
    ) -> dict[str, Any]:
        """Evaluate a sequence of outputs in order, either stateful or stateless."""
        if not isinstance(outputs, list):
            return _error("outputs must be a list of strings")
        if not outputs:
            return _error("outputs must not be empty")
        if len(outputs) > self._max_batch_items:
            return _error(f"outputs exceeds max batch size ({self._max_batch_items})")
        total_chars = 0
        for idx, item in enumerate(outputs):
            if not isinstance(item, str):
                return _error(f"outputs[{idx}] must be a string")
            if len(item) > self._max_text_chars:
                return _error(
                    f"outputs[{idx}] exceeds max length ({self._max_text_chars} chars)"
                )
            total_chars += len(item)
            if total_chars > self._max_batch_total_chars:
                return _error(
                    f"outputs exceeds max total length ({self._max_batch_total_chars} chars)"
                )
        if not isinstance(stateless, bool):
            return _error("stateless must be a boolean")
        if not isinstance(include_text, bool):
            return _error("include_text must be a boolean")

        clean_summary_chars, sum_err = _validate_summary_chars(summary_max_chars)
        if sum_err is not None or clean_summary_chars is None:
            return _error(sum_err or "invalid summary_max_chars")

        clean_sid: str | None = None
        if not stateless:
            clean_sid, sid_err = _validate_session_id(session_id)
            if sid_err is not None or clean_sid is None:
                return _error(sid_err or "invalid session_id")

        results: list[dict[str, Any]] = []
        passed = 0
        suppressed = 0
        blocked = 0
        est_total = 0
        saved_total = 0
        evicted_session: str | None = None

        if stateless:
            gate = SurpriseGate()
            with self._lock:
                active = len(self._sessions)
            try:
                for item in outputs:
                    res = _format_decision(
                        gate=gate,
                        text=item,
                        session_id=None,
                        include_text=include_text,
                        summary_max_chars=clean_summary_chars,
                        active_sessions=active,
                    )
                    results.append(res)
            except Exception as exc:  # noqa: BLE001 - isolate evaluator faults
                return _error(f"evaluation failed: {type(exc).__name__}")
        else:
            assert clean_sid is not None
            with self._lock:
                existing = self._sessions.get(clean_sid)
                gate = existing if existing is not None else SurpriseGate()
                try:
                    for item in outputs:
                        res = _format_decision(
                            gate=gate,
                            text=item,
                            session_id=clean_sid,
                            include_text=include_text,
                            summary_max_chars=clean_summary_chars,
                            active_sessions=len(self._sessions),
                        )
                        results.append(res)
                except Exception as exc:  # noqa: BLE001 - isolate evaluator faults
                    return _error(f"evaluation failed: {type(exc).__name__}")

                if existing is not None:
                    self._sessions.move_to_end(clean_sid)
                    evicted_session = None
                else:
                    evicted_session = self._commit_new_locked(clean_sid, gate)

                active = len(self._sessions)
                for idx, res in enumerate(results):
                    res["active_sessions"] = active
                    if idx == 0 and evicted_session is not None:
                        res["evicted_session"] = evicted_session

        for res in results:
            decision = res["decision"]
            if decision == PASS_HEAVY:
                passed += 1
            elif decision == SUPPRESS_ROUTINE:
                suppressed += 1
            elif decision == BLOCK_LOOP:
                blocked += 1
            est_total += res["tokens_estimate"]
            saved_total += res["tokens_saved"]

        summary: dict[str, Any] = {
            "ok": True,
            "session_id": clean_sid,
            "stateless": stateless,
            "turns_processed": len(outputs),
            "passed_heavy": passed,
            "suppressed_routine": suppressed,
            "blocked_loop": blocked,
            "tokens_estimate_total": est_total,
            "tokens_saved_total": saved_total,
            "savings_ratio": round(saved_total / est_total, 4) if est_total > 0 else 0.0,
            "active_sessions": active,
            "results": results,
        }
        if evicted_session is not None:
            summary["evicted_session"] = evicted_session
        return summary

    def reset(
        self,
        session_id: str = "default",
        *,
        reset_all: bool = False,
    ) -> dict[str, Any]:
        """Reset one SurpriseGate session or clear all sessions."""
        if not isinstance(reset_all, bool):
            return _error("reset_all must be a boolean")

        with self._lock:
            if reset_all:
                count = len(self._sessions)
                self._sessions.clear()
                return {
                    "ok": True,
                    "session_id": None,
                    "reset_all": True,
                    "reset_count": count,
                    "active_sessions": 0,
                }

            clean_sid, sid_err = _validate_session_id(session_id)
            if sid_err is not None or clean_sid is None:
                return _error(sid_err or "invalid session_id")

            existed = self._sessions.pop(clean_sid, None) is not None
            return {
                "ok": True,
                "session_id": clean_sid,
                "reset_all": False,
                "reset_count": 1 if existed else 0,
                "active_sessions": len(self._sessions),
            }

    def stats(self) -> dict[str, Any]:
        """Return current session pool counts and LRU order."""
        with self._lock:
            return {
                "active_sessions": len(self._sessions),
                "max_sessions": self._max_sessions,
                "evictions_total": self._evictions_total,
                "session_ids": list(self._sessions.keys()),
            }
