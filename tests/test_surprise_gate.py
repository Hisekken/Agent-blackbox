"""Unit tests for agent_blackbox.surprise_gate."""

from __future__ import annotations

import unittest

from agent_blackbox import BLOCK_LOOP, PASS_HEAVY, SUPPRESS_ROUTINE, SurpriseGate
from agent_blackbox.surprise_gate import (
    DECISIONS,
    normalize_line,
    semantic_profile_line,
)


def _routine_log(idx: int, total_lines: int = 100) -> str:
    return "\n".join(
        f"2026-06-01T12:00:{i % 60:02d}Z INFO worker=alpha step={idx} item={i} ok"
        for i in range(total_lines)
    )


class TestSurpriseGate(unittest.TestCase):
    def test_public_decision_constants(self) -> None:
        self.assertEqual(DECISIONS, (PASS_HEAVY, SUPPRESS_ROUTINE, BLOCK_LOOP))

    def test_suppresses_routine_and_saves_tokens(self) -> None:
        gate = SurpriseGate()
        first = gate.evaluate(_routine_log(1))
        self.assertEqual(first["decision"], SUPPRESS_ROUTINE)
        self.assertEqual(first["reason"], "routine")
        self.assertGreater(first["tokens_saved"], 0)
        self.assertEqual(first["tokens_saved"], first["tokens_estimate"])
        self.assertFalse(gate.decide(_routine_log(2)))

    def test_detects_critical_anomaly_hidden_in_99pct_repeated_log(self) -> None:
        gate = SurpriseGate()
        for idx in range(3):
            res = gate.evaluate(_routine_log(idx, total_lines=100))
            self.assertEqual(res["decision"], SUPPRESS_ROUTINE)

        lines = _routine_log(4, total_lines=100).splitlines()
        lines[50] = (
            "2026-06-01T12:05:00Z ERROR database connection refused "
            "retry exhausted on primary"
        )
        res = gate.evaluate("\n".join(lines))
        self.assertEqual(res["decision"], PASS_HEAVY)
        self.assertEqual(res["reason"], "critical_signal")
        self.assertEqual(res["tokens_saved"], 0)
        self.assertTrue(gate.last_signals["critical_kw"])

    def test_detects_rare_numeric_peak(self) -> None:
        gate = SurpriseGate()
        for i in range(6):
            res = gate.evaluate(f"2026-06-01T12:00:0{i}Z INFO status=ok latency_ms=10")
            self.assertEqual(res["decision"], SUPPRESS_ROUTINE)

        spike = gate.evaluate("2026-06-01T12:00:10Z INFO status=ok latency_ms=250")
        self.assertEqual(spike["decision"], PASS_HEAVY)
        self.assertTrue(gate.last_signals["peak"])
        self.assertEqual(spike["reason"], "numeric_peak")

    def test_detects_gradual_numeric_drift(self) -> None:
        gate = SurpriseGate()
        # Four strictly rising turns with total delta >= 20 and ratio >= 0.25.
        for idx, value in enumerate((50, 60, 72, 85)):
            res = gate.evaluate(
                f"2026-06-01T12:00:0{idx}Z INFO status=ok latency_ms={value}"
            )
            if idx < 3:
                self.assertEqual(res["decision"], SUPPRESS_ROUTINE)
            else:
                self.assertEqual(res["decision"], PASS_HEAVY)
                self.assertEqual(res["reason"], "drift:latency_ms")
                self.assertTrue(gate.last_signals["drift"])

    def test_semantic_change_flags_path_port_url_and_ignores_rates_and_ratios(
        self,
    ) -> None:
        # Non-paths: fractions and throughput rates must not become path slots.
        for text in (
            "Processed 104/398 items in batch",
            "Throughput 13.23it/s steady",
            "Speed 12.3 it/s steady",
        ):
            _, slots = semantic_profile_line(text)
            self.assertEqual(slots, (), msg=f"unexpected semantic slot for {text!r}")

        # Real path change escalates.
        gate_path = SurpriseGate()
        self.assertEqual(
            gate_path.evaluate("2026-06-01T12:00:01Z INFO loaded /srv/app/v1.conf")[
                "decision"
            ],
            SUPPRESS_ROUTINE,
        )
        changed_path = gate_path.evaluate(
            "2026-06-01T12:00:02Z INFO loaded /srv/app/v2.conf"
        )
        self.assertEqual(changed_path["decision"], PASS_HEAVY)
        self.assertTrue(gate_path.last_signals["semantic_change"])
        self.assertIn("path", gate_path.last_signals["semantic_change_keys"])

        # Port change escalates.
        gate_port = SurpriseGate()
        self.assertEqual(
            gate_port.evaluate("2026-06-01T12:00:01Z INFO listen port=8080")[
                "decision"
            ],
            SUPPRESS_ROUTINE,
        )
        changed_port = gate_port.evaluate(
            "2026-06-01T12:00:02Z INFO listen port=9090"
        )
        self.assertEqual(changed_port["decision"], PASS_HEAVY)
        self.assertIn("port", gate_port.last_signals["semantic_change_keys"])

        # URL change escalates.
        gate_url = SurpriseGate()
        self.assertEqual(
            gate_url.evaluate(
                "2026-06-01T12:00:01Z INFO upstream https://api.example.com/v1"
            )["decision"],
            SUPPRESS_ROUTINE,
        )
        changed_url = gate_url.evaluate(
            "2026-06-01T12:00:02Z INFO upstream https://api.example.com/v2"
        )
        self.assertEqual(changed_url["decision"], PASS_HEAVY)
        self.assertIn("url", gate_url.last_signals["semantic_change_keys"])

        # Changing only ratios and spaced throughput rates stays routine.
        gate_rate = SurpriseGate()
        self.assertEqual(
            gate_rate.evaluate("2026-06-01T12:00:01Z INFO 104/398 at 12.3 it/s")[
                "decision"
            ],
            SUPPRESS_ROUTINE,
        )
        same_rate_shape = gate_rate.evaluate(
            "2026-06-01T12:00:02Z INFO 208/398 at 15.7 it/s"
        )
        self.assertEqual(same_rate_shape["decision"], SUPPRESS_ROUTINE)
        self.assertFalse(gate_rate.last_signals["semantic_change"])

        # Attached throughput unit (e.g. 13.23it/s) never triggers semantic_change.
        gate_rate.evaluate("2026-06-01T12:00:03Z INFO 312/398 at 13.23it/s")
        self.assertFalse(gate_rate.last_signals["semantic_change"])

    def test_tqdm_progress_bar_normalization_preserves_trailing_error(self) -> None:
        bar_a = " 42%|████▏     | 104/250 [00:08<00:11, 13.23it/s]"
        bar_b = "100%|██████████| 250/250 [00:19<00:00, 12.80it/s]"
        self.assertEqual(normalize_line(bar_a), "<progress>")
        self.assertEqual(normalize_line(bar_b), "<progress>")

        gate = SurpriseGate()
        self.assertEqual(gate.evaluate(bar_a)["decision"], SUPPRESS_ROUTINE)
        self.assertEqual(gate.evaluate(bar_b)["decision"], SUPPRESS_ROUTINE)

        with_error = f"{bar_b} RuntimeError: checksum mismatch"
        self.assertEqual(
            normalize_line(with_error),
            "<progress> runtimeerror: checksum mismatch",
        )
        escalated = gate.evaluate(with_error)
        self.assertEqual(escalated["decision"], PASS_HEAVY)
        self.assertEqual(escalated["reason"], "critical_signal")

    def test_false_success_and_loop_block(self) -> None:
        gate = SurpriseGate()
        first = gate.evaluate(
            "2026-06-01T12:00:01Z INFO summary: 0 passed, 3 skipped in 0.12s"
        )
        self.assertEqual(first["decision"], PASS_HEAVY)
        self.assertEqual(first["reason"], "false_success:zero_passed")
        self.assertTrue(gate.last_signals["false_success"])

        # Same failure repeated with only a new timestamp triggers BLOCK_LOOP.
        repeated = gate.evaluate(
            "2026-06-01T12:00:09Z INFO summary: 0 passed, 3 skipped in 0.12s"
        )
        self.assertEqual(repeated["decision"], BLOCK_LOOP)
        self.assertEqual(repeated["reason"], "loop_repeat")
        self.assertTrue(gate.last_signals["loop_block"])
        self.assertGreater(repeated["tokens_saved"], 0)

    def test_empty_and_dict_inputs(self) -> None:
        gate = SurpriseGate()
        empty = gate.evaluate("   ")
        self.assertEqual(empty["decision"], PASS_HEAVY)
        self.assertEqual(empty["reason"], "empty_response")

        none_res = gate.evaluate(None)
        self.assertEqual(none_res["decision"], PASS_HEAVY)
        self.assertEqual(none_res["reason"], "empty_response")

        dict_res = gate.evaluate({"output": "2026-06-01T12:00:01Z INFO ok"})
        self.assertEqual(dict_res["decision"], SUPPRESS_ROUTINE)

    def test_zero_error_scrub_does_not_suppress_nonzero_fractions(self) -> None:
        for routine in (
            "INFO summary: errors: 0, ok",
            "INFO summary: errors=0",
            "INFO summary: errors: 0.0",
            "INFO summary: errors: 0.0, ok",
            "INFO summary: errors: 0.",
            "INFO summary: 0 errors",
            "INFO summary: 0.0 errors",
            "INFO summary: 0 failures",
        ):
            res = SurpriseGate().evaluate(routine)
            self.assertEqual(
                res["decision"],
                SUPPRESS_ROUTINE,
                msg=f"false escalation for {routine!r}",
            )

        for critical in (
            "INFO summary: errors: 0.5",
            "INFO summary: errors=0.25",
            "INFO summary: failures: 0.1",
            "INFO summary: erros=0.05",
            "INFO summary: errors: 0-1",
            "INFO summary: errors: 0,5",
            "INFO summary: 1.0 errors",
            "INFO summary: 2.0 failures",
            "INFO summary: 10.0 erros",
            "INFO summary: 1,0 errors",
        ):
            fresh = SurpriseGate()
            res = fresh.evaluate(critical)
            self.assertEqual(
                res["decision"],
                PASS_HEAVY,
                msg=f"false suppression for {critical!r}",
            )
            self.assertEqual(res["reason"], "critical_signal")

    def test_huge_json_int_and_non_finite_floats_are_safe(self) -> None:
        huge = "9" * 5000
        for payload in (
            '{"x": ' + huge + "}",
            "```json\n[" + huge + "]\n```",
        ):
            res = SurpriseGate().evaluate(payload)
            self.assertEqual(res["decision"], PASS_HEAVY)
            self.assertEqual(res["reason"], "json:json_invalid_or_truncated")

        gate = SurpriseGate()
        huge_float = "9" * 400
        gate.evaluate(f"INFO latency_ms={huge_float} latency_ms=-{huge_float}")
        self.assertEqual(gate.num_history.get("latency_ms", []), [])
        self.assertEqual(gate.turn_series.get("latency_ms", []), [])

        for idx, value in enumerate((50, 60, 72, 85)):
            res = gate.evaluate(f"INFO latency_ms={value}")
            if idx == 3:
                self.assertEqual(res["decision"], PASS_HEAVY)
                self.assertEqual(res["reason"], "drift:latency_ms")

    def test_detect_false_success_handles_5000_digit_integers(self) -> None:
        huge_nonzero = "9" * 5000
        huge_zero = "0" * 5000

        for text in (
            f"INFO summary: {huge_nonzero} skipped",
            f"INFO summary: 2 skipped, {huge_zero} passed",
            f"INFO summary: 2 skipped, passed={huge_zero}",
        ):
            res = SurpriseGate().evaluate(text)
            self.assertEqual(res["decision"], PASS_HEAVY, msg=f"missed {text[:40]!r}")
            self.assertEqual(res["reason"], "false_success:all_skipped")

        for text in (
            f"INFO summary: {huge_zero} skipped",
            f"INFO summary: {huge_nonzero} skipped, {huge_nonzero} passed",
            f"INFO summary: 2 skipped, passed={huge_nonzero}",
        ):
            res = SurpriseGate().evaluate(text)
            self.assertEqual(
                res["decision"],
                SUPPRESS_ROUTINE,
                msg=f"false escalation for {text[:40]!r}",
            )

    def test_instance_isolation(self) -> None:
        first = SurpriseGate()
        second = SurpriseGate()
        first.evaluate("INFO status=ok latency_ms=10")
        self.assertEqual(first.turns, 1)
        self.assertEqual(second.turns, 0)
        self.assertEqual(second.last_state, {})
        self.assertEqual(len(second.window), 0)
        self.assertEqual(len(second.loop_prototypes), 0)


if __name__ == "__main__":
    unittest.main()
