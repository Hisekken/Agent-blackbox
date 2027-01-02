"""Unit tests for agent_blackbox.surprise_gate_sessions."""

from __future__ import annotations

import threading
import unittest
from unittest.mock import patch

from agent_blackbox import BLOCK_LOOP, PASS_HEAVY, SUPPRESS_ROUTINE
from agent_blackbox.surprise_gate import SurpriseGate
from agent_blackbox.surprise_gate_sessions import (
    MAX_ALLOWED_SESSIONS,
    SurpriseGateSessionStore,
)


def _routine_log(step: int, lines: int = 80) -> str:
    return "\n".join(
        f"2026-06-01T12:00:{i % 60:02d}Z INFO worker=alpha step={step} item={i} ok"
        for i in range(lines)
    )


class TestSurpriseGateSessionStore(unittest.TestCase):
    def test_sequential_session_suppresses_routine_and_omits_full_text(self) -> None:
        store = SurpriseGateSessionStore(max_sessions=4)
        log1 = _routine_log(1, lines=80)
        res1 = store.evaluate(log1, session_id="build-1")
        self.assertTrue(res1["ok"])
        self.assertEqual(res1["session_id"], "build-1")
        self.assertEqual(res1["turn"], 1)
        self.assertEqual(res1["decision"], SUPPRESS_ROUTINE)
        self.assertFalse(res1["escalate"])
        self.assertEqual(res1["reason"], "routine")
        self.assertGreater(res1["tokens_saved"], 0)
        self.assertEqual(res1["tokens_saved"], res1["tokens_estimate"])
        self.assertEqual(res1["line_count"], 80)
        self.assertNotIn("text", res1)
        self.assertIn("SUPPRESS_ROUTINE", res1["summary"])
        self.assertLess(len(res1["summary"]), len(log1))

        res2 = store.evaluate(_routine_log(2, lines=80), session_id="build-1")
        self.assertTrue(res2["ok"])
        self.assertEqual(res2["turn"], 2)
        self.assertEqual(res2["decision"], SUPPRESS_ROUTINE)

    def test_critical_error_passes_through_with_full_text_and_signals(self) -> None:
        store = SurpriseGateSessionStore()
        for step in range(3):
            self.assertEqual(
                store.evaluate(_routine_log(step), session_id="s-crit")["decision"],
                SUPPRESS_ROUTINE,
            )

        lines = _routine_log(4, lines=80).splitlines()
        lines[40] = "2026-06-01T12:04:00Z ERROR database connection refused"
        full_log = "\n".join(lines)
        res = store.evaluate(full_log, session_id="s-crit")
        self.assertTrue(res["ok"])
        self.assertEqual(res["decision"], PASS_HEAVY)
        self.assertTrue(res["escalate"])
        self.assertEqual(res["reason"], "critical_signal")
        self.assertEqual(res["tokens_saved"], 0)
        self.assertEqual(res["text"], full_log)
        self.assertIn("critical_kw", res["triggered_signals"]["flags"])

        # include_text=False keeps signaling clear without echoing the log.
        no_echo = store.evaluate(
            "2026-06-01T12:04:05Z FATAL disk full on /var",
            session_id="s-crit-noecho",
            include_text=False,
        )
        self.assertTrue(no_echo["ok"])
        self.assertEqual(no_echo["decision"], PASS_HEAVY)
        self.assertTrue(no_echo["escalate"])
        self.assertNotIn("text", no_echo)

    def test_repeated_known_failure_blocks_loop_and_saves_tokens(self) -> None:
        store = SurpriseGateSessionStore()
        fail_a = "2026-06-01T12:00:01Z INFO summary: 0 passed, 3 skipped in 0.12s"
        fail_b = "2026-06-01T12:00:09Z INFO summary: 0 passed, 3 skipped in 0.12s"

        first = store.evaluate(fail_a, session_id="ci")
        self.assertEqual(first["decision"], PASS_HEAVY)
        self.assertEqual(first["reason"], "false_success:zero_passed")
        self.assertEqual(first["text"], fail_a)

        second = store.evaluate(fail_b, session_id="ci")
        self.assertEqual(second["decision"], BLOCK_LOOP)
        self.assertFalse(second["escalate"])
        self.assertEqual(second["reason"], "loop_repeat")
        self.assertGreater(second["tokens_saved"], 0)
        self.assertNotIn("text", second)
        self.assertIn("BLOCK_LOOP", second["summary"])

    def test_session_isolation_and_lru_eviction(self) -> None:
        store = SurpriseGateSessionStore(max_sessions=3)
        store.evaluate("2026-06-01T12:00:01Z INFO status=ok latency_ms=10", session_id="s1")
        store.evaluate("2026-06-01T12:00:02Z INFO status=ok latency_ms=10", session_id="s2")
        store.evaluate("2026-06-01T12:00:03Z INFO status=ok latency_ms=10", session_id="s3")

        # Touch s1 so s2 becomes the least recently used session.
        touch_s1 = store.evaluate(
            "2026-06-01T12:00:04Z INFO status=ok latency_ms=10",
            session_id="s1",
        )
        self.assertEqual(touch_s1["turn"], 2)
        self.assertNotIn("evicted_session", touch_s1)

        # Adding s4 must evict s2, not s1.
        add_s4 = store.evaluate(
            "2026-06-01T12:00:05Z INFO status=ok latency_ms=10",
            session_id="s4",
        )
        self.assertEqual(add_s4["active_sessions"], 3)
        self.assertEqual(add_s4["evicted_session"], "s2")
        self.assertEqual(store.stats()["session_ids"], ["s3", "s1", "s4"])
        self.assertEqual(store.stats()["evictions_total"], 1)

        # Re-evaluating s2 starts fresh at turn 1 and evicts s3.
        re_s2 = store.evaluate(
            "2026-06-01T12:00:06Z INFO status=ok latency_ms=10",
            session_id="s2",
        )
        self.assertEqual(re_s2["turn"], 1)
        self.assertEqual(re_s2["evicted_session"], "s3")
        self.assertEqual(store.stats()["evictions_total"], 2)

    def test_reset_single_and_all(self) -> None:
        store = SurpriseGateSessionStore(max_sessions=4)
        store.evaluate("2026-06-01T12:00:01Z INFO ok", session_id="alpha")
        store.evaluate("2026-06-01T12:00:02Z INFO ok", session_id="beta")

        missing = store.reset("does-not-exist")
        self.assertTrue(missing["ok"])
        self.assertEqual(missing["reset_count"], 0)
        self.assertEqual(missing["active_sessions"], 2)

        one = store.reset("alpha")
        self.assertTrue(one["ok"])
        self.assertEqual(one["reset_count"], 1)
        self.assertEqual(one["active_sessions"], 1)

        after = store.evaluate("2026-06-01T12:00:03Z INFO ok", session_id="alpha")
        self.assertEqual(after["turn"], 1)

        cleared = store.reset(reset_all=True)
        self.assertTrue(cleared["ok"])
        self.assertTrue(cleared["reset_all"])
        self.assertEqual(cleared["reset_count"], 2)
        self.assertEqual(cleared["active_sessions"], 0)

    def test_batch_stateful_and_stateless(self) -> None:
        store = SurpriseGateSessionStore(max_sessions=4)
        outputs = [
            _routine_log(1, lines=20),
            "2026-06-01T12:00:05Z ERROR connection refused",
            "2026-06-01T12:00:09Z ERROR connection refused",
        ]

        stateless_res = store.evaluate_batch(outputs, stateless=True)
        self.assertTrue(stateless_res["ok"])
        self.assertTrue(stateless_res["stateless"])
        self.assertIsNone(stateless_res["session_id"])
        self.assertEqual(stateless_res["turns_processed"], 3)
        self.assertEqual(stateless_res["suppressed_routine"], 1)
        self.assertEqual(stateless_res["passed_heavy"], 1)
        self.assertEqual(stateless_res["blocked_loop"], 1)
        self.assertGreater(stateless_res["tokens_saved_total"], 0)
        self.assertEqual(store.stats()["active_sessions"], 0)
        self.assertNotIn("text", stateless_res["results"][0])
        self.assertEqual(stateless_res["results"][1]["text"], outputs[1])
        self.assertNotIn("text", stateless_res["results"][2])

        stateful_res = store.evaluate_batch(outputs, session_id="batch-1", stateless=False)
        self.assertTrue(stateful_res["ok"])
        self.assertEqual(stateful_res["session_id"], "batch-1")
        self.assertEqual(store.stats()["active_sessions"], 1)

        # Follow-up in same session sees the prior loop prototype.
        follow = store.evaluate(
            "2026-06-01T12:00:15Z ERROR connection refused",
            session_id="batch-1",
        )
        self.assertEqual(follow["decision"], BLOCK_LOOP)

    def test_empty_text_passes_through_as_empty_response(self) -> None:
        store = SurpriseGateSessionStore()
        res = store.evaluate("   ", session_id="empty-check")
        self.assertTrue(res["ok"])
        self.assertEqual(res["decision"], PASS_HEAVY)
        self.assertEqual(res["reason"], "empty_response")
        self.assertTrue(res["escalate"])
        self.assertEqual(res["text"], "   ")

    def test_invalid_inputs_and_summary_truncation(self) -> None:
        with self.assertRaises(ValueError):
            SurpriseGateSessionStore(max_sessions=0)
        with self.assertRaises(ValueError):
            SurpriseGateSessionStore(max_sessions=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SurpriseGateSessionStore(max_sessions=MAX_ALLOWED_SESSIONS + 1)
        with self.assertRaises(ValueError):
            SurpriseGateSessionStore(max_batch_total_chars=0)
        with self.assertRaises(ValueError):
            SurpriseGateSessionStore(max_batch_total_chars=True)  # type: ignore[arg-type]

        store = SurpriseGateSessionStore(
            max_sessions=4,
            max_text_chars=50,
            max_batch_items=2,
            max_batch_total_chars=60,
        )
        self.assertFalse(store.evaluate(123)["ok"])  # type: ignore[arg-type]
        self.assertFalse(store.evaluate(None)["ok"])  # type: ignore[arg-type]
        self.assertFalse(store.evaluate("ok", session_id="")["ok"])
        self.assertFalse(store.evaluate("ok", session_id="   ")["ok"])
        self.assertFalse(store.evaluate("ok", session_id="a\nb")["ok"])
        self.assertFalse(store.evaluate("ok", session_id="a\x85b")["ok"])
        self.assertFalse(store.evaluate("ok", session_id=" " * 300 + "a")["ok"])
        self.assertFalse(store.evaluate("ok", session_id="x" * 129)["ok"])
        self.assertFalse(store.evaluate("ok", session_id=123)["ok"])  # type: ignore[arg-type]
        self.assertFalse(store.evaluate("x" * 51)["ok"])
        self.assertFalse(store.evaluate("ok", include_text="yes")["ok"])  # type: ignore[arg-type]
        self.assertFalse(store.evaluate("ok", summary_max_chars=-1)["ok"])
        self.assertFalse(store.evaluate("ok", summary_max_chars=True)["ok"])  # type: ignore[arg-type]

        # Batch validation must be atomic (no session created on invalid batch).
        self.assertFalse(store.evaluate_batch([])["ok"])
        self.assertFalse(store.evaluate_batch("nope")["ok"])  # type: ignore[arg-type]
        self.assertFalse(store.evaluate_batch(["a", "b", "c"], session_id="bad")["ok"])
        self.assertFalse(store.evaluate_batch(["a" * 35, "b" * 35], session_id="bad")["ok"])
        self.assertFalse(store.evaluate_batch(["ok", 99], session_id="bad")["ok"])  # type: ignore[list-item]
        self.assertFalse(store.evaluate_batch(["ok"], stateless="yes")["ok"])  # type: ignore[arg-type]
        self.assertEqual(store.stats()["active_sessions"], 0)

        self.assertFalse(store.reset("")["ok"])
        self.assertFalse(store.reset(reset_all="yes")["ok"])  # type: ignore[arg-type]

        # summary_max_chars=0 emits header only, and tiny cap truncates safely.
        header_only = store.evaluate("INFO alpha beta gamma delta", summary_max_chars=0)
        self.assertTrue(header_only["ok"])
        self.assertTrue(header_only["summary"].endswith("]"))

        capped = store.evaluate("INFO alpha beta gamma delta", summary_max_chars=10)
        self.assertTrue(capped["ok"])
        self.assertTrue(capped["summary"].endswith("..."))

    def test_concurrent_evaluations_are_thread_safe(self) -> None:
        store = SurpriseGateSessionStore(max_sessions=4)
        errors: list[Exception] = []

        def worker(idx: int) -> None:
            try:
                for step in range(20):
                    res = store.evaluate(
                        f"2026-06-01T12:00:0{step % 10}Z INFO worker={idx} step={step} ok",
                        session_id=f"w-{idx % 6}",
                    )
                    if not res["ok"]:
                        raise AssertionError(res)
            except Exception as exc:  # noqa: BLE001 - captured for assertion
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        self.assertLessEqual(store.stats()["active_sessions"], 4)

    def test_evaluator_exception_does_not_evict_or_corrupt_lru(self) -> None:
        store = SurpriseGateSessionStore(max_sessions=2)
        store.evaluate("INFO ok", session_id="s1")
        store.evaluate("INFO ok", session_id="s2")

        with patch.object(SurpriseGate, "evaluate", side_effect=RuntimeError("boom")):
            err_eval = store.evaluate("INFO trigger", session_id="s3")
            err_existing = store.evaluate("INFO trigger", session_id="s1")
            err_batch = store.evaluate_batch(["INFO trigger"], session_id="s4")
            err_stateless = store.evaluate_batch(["INFO trigger"], stateless=True)

        self.assertFalse(err_eval["ok"])
        self.assertEqual(err_eval["error"], "evaluation failed: RuntimeError")
        self.assertFalse(err_existing["ok"])
        self.assertFalse(err_batch["ok"])
        self.assertFalse(err_stateless["ok"])
        self.assertEqual(store.stats()["session_ids"], ["s1", "s2"])
        self.assertEqual(store.stats()["evictions_total"], 0)


if __name__ == "__main__":
    unittest.main()
