"""Unit tests for Agent Blackbox v0.6.0 ConfidenceGate."""

from __future__ import annotations

import unittest

from agent_blackbox import ConfidenceGate, GateConfig, __version__


class TestConfidenceGate(unittest.TestCase):
    def test_version_is_0_6_0(self) -> None:
        self.assertEqual(__version__, "0.6.0")

    def test_high_confidence_stays_fast_local_under_1ms(self) -> None:
        gate = ConfidenceGate()
        # Strong top-1 token (logprob ~ -0.05 vs -3.5, -5.0)
        decision = gate.evaluate_logprobs([-0.05, -3.5, -5.0])
        self.assertEqual(decision.action, "FAST_LOCAL")
        self.assertTrue(decision.kv_reuse_eligible)
        self.assertGreater(decision.top2_margin, 0.8)
        self.assertLess(decision.latency_us, 1000.0)

    def test_ambiguous_first_token_escalates_deep(self) -> None:
        gate = ConfidenceGate()
        # Nearly flat distribution across 4 choices
        decision = gate.evaluate_logprobs([-1.35, -1.38, -1.40, -1.42])
        self.assertEqual(decision.action, "ESCALATE_DEEP")
        self.assertIn("high_entropy", decision.reason)
        self.assertIn("low_margin", decision.reason)

    def test_cusum_detects_sustained_borderline_drift(self) -> None:
        gate = ConfidenceGate(
            GateConfig(
                max_entropy_nats=1.20,
                min_top2_margin=0.05,
                cusum_slack=0.05,
                cusum_threshold=0.40,
            )
        )
        # Borderline turns that individually pass entropy/margin but drift over time
        decisions = [
            gate.evaluate_logprobs([-0.65, -0.95, -2.5]) for _ in range(5)
        ]
        self.assertTrue(any(d.action == "ESCALATE_DEEP" for d in decisions))
        self.assertIn("cusum_drift", decisions[-1].reason)


if __name__ == "__main__":
    unittest.main()
