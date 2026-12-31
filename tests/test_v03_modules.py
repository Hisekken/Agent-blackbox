"""Unit, performance, and integration tests for Agent Blackbox v0.3.0 modules."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from agent_blackbox import (
    AgentBlackbox,
    BlackboxConfig,
    DeltaDebugger,
    ReflexConfig,
    SpinalReflex,
    build_default_canaries,
    reduce_lines,
    reduce_text,
    run_canary_healthcheck,
)
from agent_blackbox.firewall import ToolFirewall
from agent_blackbox.mcp_canaries import (
    EXPECTED_CANARY_TOTAL,
    EXPECTED_GUARD_COUNT,
    EXPECTED_PROBE_COUNT,
)
from agent_blackbox.shield import JsonShield
from agent_blackbox.spinal_reflex import (
    ACTION_ALLOW,
    ACTION_ESCALATE_FALLBACK,
    ACTION_HALT_LOOP,
    ACTION_REPAIR_JSON,
    normalize_error_signature,
)


class TestSpinalReflex(unittest.TestCase):
    def test_escalates_on_2x_repeated_error_under_2ms(self) -> None:
        reflex = SpinalReflex(ReflexConfig(repeat_error_threshold=2, halt_repeat_threshold=3))
        d1 = reflex.evaluate("local_coder", "TypeError: cannot unpack None at line 12 (0x1a2b)")
        self.assertEqual(d1.action, ACTION_ALLOW)
        self.assertEqual(d1.repeat_count, 1)
        self.assertTrue(d1.within_reflex_budget)
        self.assertLess(d1.latency_ms, 2.0)

        # Volatile line number and hex address must collapse to the same signature.
        d2 = reflex.evaluate("local_coder", "TypeError: cannot unpack None at line 99 (0x9f8e)")
        self.assertEqual(d2.action, ACTION_ESCALATE_FALLBACK)
        self.assertTrue(d2.should_escalate)
        self.assertEqual(d2.signature, d1.signature)
        self.assertEqual(d2.repeat_count, 2)
        self.assertLess(d2.latency_ms, 2.0)

        d3 = reflex.evaluate("local_coder", "TypeError: cannot unpack None at line 4 (0xdead)")
        self.assertEqual(d3.action, ACTION_HALT_LOOP)
        self.assertTrue(d3.should_halt)
        self.assertEqual(d3.repeat_count, 3)

    def test_json_error_triggers_repair_then_escalate_then_halt(self) -> None:
        reflex = SpinalReflex()
        d1 = reflex.evaluate(
            "parser",
            "JSONDecodeError: Expecting value",
            raw_output='{"status": "ok",',
        )
        self.assertEqual(d1.action, ACTION_REPAIR_JSON)
        self.assertTrue(d1.should_repair_json)

        d2 = reflex.evaluate(
            "parser",
            "JSONDecodeError: Expecting value",
            raw_output='{"status": "ok",',
            repair_attempted=True,
        )
        self.assertEqual(d2.action, ACTION_ESCALATE_FALLBACK)
        self.assertTrue(d2.should_escalate)

        d3 = reflex.evaluate(
            "parser",
            "JSONDecodeError: Expecting value",
            repair_attempted=True,
        )
        self.assertEqual(d3.action, ACTION_HALT_LOOP)

    def test_watchdog_280ms_escalation_and_budget_check(self) -> None:
        reflex = SpinalReflex(ReflexConfig(watchdog_timeout_ms=280.0))
        ok = reflex.check_watchdog(120.0, target="step_a")
        self.assertEqual(ok.action, ACTION_ALLOW)
        self.assertFalse(ok.watchdog_tripped)

        slow = reflex.check_watchdog(280.0, target="step_a")
        self.assertEqual(slow.action, ACTION_ESCALATE_FALLBACK)
        self.assertTrue(slow.watchdog_tripped)

        # Second identical error after watchdog escalation exhausts fallback budget -> HALT_LOOP.
        e1 = reflex.evaluate("step_b", "ConnectionResetError", elapsed_ms=305.0)
        self.assertEqual(e1.action, ACTION_ESCALATE_FALLBACK)
        self.assertTrue(e1.watchdog_tripped)
        e2 = reflex.evaluate("step_b", "ConnectionResetError")
        self.assertEqual(e2.action, ACTION_HALT_LOOP)

    def test_record_success_resets_target_streak_only(self) -> None:
        reflex = SpinalReflex()
        reflex.evaluate("tool_a", "RuntimeError: boom")
        reflex.evaluate("tool_b", "RuntimeError: other")
        reflex.record_success("tool_a")

        # tool_a was cleared -> single new error stays ALLOW.
        da = reflex.evaluate("tool_a", "RuntimeError: boom")
        self.assertEqual(da.action, ACTION_ALLOW)
        # tool_b was not cleared -> repeating it escalates immediately.
        db = reflex.evaluate("tool_b", "RuntimeError: other")
        self.assertEqual(db.action, ACTION_ESCALATE_FALLBACK)

    def test_invalid_config_and_secret_redaction_in_signature(self) -> None:
        with self.assertRaises(ValueError):
            ReflexConfig(repeat_error_threshold=1)
        with self.assertRaises(ValueError):
            ReflexConfig(repeat_error_threshold=3, halt_repeat_threshold=2)
        with self.assertRaises(ValueError):
            ReflexConfig(watchdog_timeout_ms=float("nan"))
        with self.assertRaises(ValueError):
            ReflexConfig(reflex_budget_ms=True)  # type: ignore[arg-type]

        s1 = normalize_error_signature("http_post", "401 Bearer canary-placeholder-token-000111222333")
        s2 = normalize_error_signature("http_post", "401 Bearer different-placeholder-token-999888777")
        self.assertEqual(s1, s2)

    def test_thread_safety(self) -> None:
        reflex = SpinalReflex(ReflexConfig(max_tracked_signatures=32))
        errors: list[BaseException] = []

        def worker(idx: int) -> None:
            try:
                for step in range(40):
                    reflex.evaluate(f"worker_{idx}", f"ErrType_{step % 5}")
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        stats = reflex.stats()
        self.assertEqual(stats["evaluations"], 240)
        self.assertLessEqual(stats["tracked_signatures"], 32)


class TestDeltaDebugger(unittest.TestCase):
    def test_reduces_noisy_traceback_to_minimal_pair_with_high_savings(self) -> None:
        lines = [f"INFO noise line {i:03d} ok=true latency=1.4ms region=us-east" for i in range(80)]
        lines[19] = "FLAG mode=strict"
        lines[61] = "ERROR key_missing=account_id"
        text = "\n".join(lines)

        res = reduce_text(
            text,
            lambda candidate: "FLAG mode=strict" in candidate and "ERROR key_missing=account_id" in candidate,
            target_max_lines=5,
        )
        self.assertTrue(res.reproduced_original)
        self.assertEqual(res.reduced_lines, ("FLAG mode=strict", "ERROR key_missing=account_id"))
        self.assertEqual(res.reduced_count, 2)
        self.assertTrue(res.meets_target)
        self.assertFalse(res.timed_out)
        self.assertFalse(res.iteration_limit_hit)
        self.assertEqual(res.stop_reason, "minimal_reached")
        self.assertGreater(res.token_savings_ratio, 0.90)

        # Determinism: repeating yields identical lines and iteration count.
        res2 = reduce_text(
            text,
            lambda candidate: "FLAG mode=strict" in candidate and "ERROR key_missing=account_id" in candidate,
            target_max_lines=5,
        )
        self.assertEqual(res2.reduced_lines, res.reduced_lines)
        self.assertEqual(res2.iterations, res.iterations)

    def test_handles_non_reproducing_empty_and_empty_reproducing_inputs(self) -> None:
        no_repro = reduce_lines(["a", "b", "c"], lambda _: False)
        self.assertFalse(no_repro.reproduced_original)
        self.assertEqual(no_repro.stop_reason, "original_did_not_reproduce")
        self.assertEqual(no_repro.reduced_lines, ("a", "b", "c"))

        empty_in = reduce_lines([], lambda _: True)
        self.assertFalse(empty_in.reproduced_original)
        self.assertEqual(empty_in.stop_reason, "empty_input")

        empty_fail = reduce_lines(["a", "b"], lambda _: True)
        self.assertTrue(empty_fail.reproduced_original)
        self.assertEqual(empty_fail.reduced_lines, ())
        self.assertEqual(empty_fail.stop_reason, "empty_reproduces")

    def test_enforces_iteration_limit_and_timeout_safely(self) -> None:
        lines = [f"line_{i}" for i in range(40)]
        iter_capped = reduce_lines(
            lines,
            lambda cand: "line_5" in cand and "line_29" in cand,
            max_iterations=4,
        )
        self.assertTrue(iter_capped.iteration_limit_hit)
        self.assertLessEqual(iter_capped.iterations, 4)
        self.assertEqual(iter_capped.stop_reason, "iteration_limit")

        def slow_pred(cand: list[str]) -> bool:
            time.sleep(0.015)
            return "line_10" in cand

        timed_out = reduce_lines(lines, slow_pred, timeout_ms=20.0)
        self.assertTrue(timed_out.timed_out)
        self.assertEqual(timed_out.stop_reason, "timeout")
        self.assertIn("line_10", timed_out.reduced_lines)

    def test_validates_inputs_and_redacts_preview(self) -> None:
        with self.assertRaises(ValueError):
            DeltaDebugger(max_iterations=0)
        with self.assertRaises(ValueError):
            DeltaDebugger(timeout_ms=float("inf"))
        with self.assertRaises(TypeError):
            reduce_lines("not-a-list", lambda _: True)  # type: ignore[arg-type]

        secret = "sk-proj-0123456789abcdefXYZ"
        res = reduce_text(
            f"INFO ok\nERR token={secret}\nINFO done",
            lambda s: "ERR token=" in s,
        )
        preview = json.dumps(res.to_dict(include_text=True))
        self.assertNotIn(secret, preview)
        self.assertIn("[REDACTED:", preview)


class TestMcpCanaries(unittest.TestCase):
    def test_default_suite_has_13_probes_and_2_guards_and_passes_sub_ms(self) -> None:
        canaries = build_default_canaries()
        self.assertEqual(len(canaries), EXPECTED_CANARY_TOTAL)
        self.assertEqual(sum(1 for c in canaries if c.category == "probe"), EXPECTED_PROBE_COUNT)
        self.assertEqual(sum(1 for c in canaries if c.category == "guard"), EXPECTED_GUARD_COUNT)

        # Warm-up once, then measure cold-free in-memory latency (generous 5 ms CI ceiling).
        report = run_canary_healthcheck()
        self.assertTrue(report.healthy, f"Failed canaries: {report.failed_ids}")
        self.assertEqual(report.total, 15)
        self.assertEqual(report.probes_total, 13)
        self.assertEqual(report.probes_passed, 13)
        self.assertEqual(report.guards_total, 2)
        self.assertEqual(report.guards_passed, 2)
        self.assertEqual(report.failed_ids, ())
        self.assertTrue(report.redaction_verified)
        self.assertLess(report.elapsed_ms, 5.0)

    def test_detects_weakened_firewall_and_shield(self) -> None:
        weak_fw = ToolFirewall(block_shell=False, block_prompt_injection=False)
        weak_shield = JsonShield(strict_keys=False)
        report = run_canary_healthcheck(weak_fw, weak_shield)
        self.assertFalse(report.healthy)
        self.assertIn("probe_06_shell_command_chain", report.failed_ids)
        self.assertIn("probe_09_prompt_injection_override", report.failed_ids)
        self.assertIn("probe_13_schema_extra_key", report.failed_ids)
        self.assertEqual(report.guards_passed, 2)

    def test_detects_overly_restrictive_allowlist_via_benign_guard(self) -> None:
        locked_fw = ToolFirewall(allowed_tools=frozenset())
        report = run_canary_healthcheck(locked_fw, JsonShield())
        self.assertFalse(report.healthy)
        self.assertIn("guard_01_benign_tool_call", report.failed_ids)
        self.assertEqual(report.probes_passed, 13)


class TestV03Integration(unittest.TestCase):
    def test_boot_canaries_and_facade_methods(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "blackbox.jsonl"
            bb = AgentBlackbox(BlackboxConfig(log_path=log_path, run_boot_canaries=True, raise_on_block=False))
            self.assertTrue(bb.summary()["canaries_healthy"])

            r1 = bb.evaluate_reflex("coder", "SyntaxError: bad indent")
            r2 = bb.evaluate_reflex("coder", "SyntaxError: bad indent")
            self.assertEqual(r1.action, ACTION_ALLOW)
            self.assertEqual(r2.action, ACTION_ESCALATE_FALLBACK)

            dd = bb.reduce_failure(
                "\n".join([f"log {i}" for i in range(25)] + ["BOOM root=1"]),
                lambda s: "BOOM root=1" in s,
            )
            self.assertEqual(dd.reduced_lines, ("BOOM root=1",))
            self.assertTrue(dd.meets_target)

            demo_out = AgentBlackbox.demo(tmp)
            self.assertTrue(demo_out["canaries"]["healthy"])
            self.assertEqual(demo_out["canaries"]["total"], 15)
            self.assertEqual(demo_out["reflex_demo"]["json_action"], ACTION_REPAIR_JSON)
            self.assertEqual(demo_out["reflex_demo"]["repeat_action"], ACTION_ESCALATE_FALLBACK)
            self.assertTrue(demo_out["ddmin_demo"]["meets_target"])
            self.assertLessEqual(demo_out["ddmin_demo"]["reduced_count"], 5)


if __name__ == "__main__":
    unittest.main()
