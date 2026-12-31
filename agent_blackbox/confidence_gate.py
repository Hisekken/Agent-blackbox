"""Sub-millisecond first-token confidence probe and CUSUM routing gate.

Inspects first-token top-k logprobs (or probabilities) in microseconds to
decide whether a fast local model can answer directly (``FAST_LOCAL``) or
should escalate to a deeper/cloud model (``ESCALATE_DEEP``) with 1-token
KV-prefix reuse eligibility.

Pure Python 3.10+ stdlib only — zero third-party dependencies.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class GateConfig:
    """Thresholds for entropy, top-2 margin, and CUSUM drift escalation."""

    max_entropy_nats: float = 0.75
    min_top2_margin: float = 0.25
    cusum_slack: float = 0.15
    cusum_threshold: float = 0.80


@dataclass(frozen=True)
class GateDecision:
    """Deterministic routing decision from the first-token confidence probe."""

    action: str  # "FAST_LOCAL" or "ESCALATE_DEEP"
    entropy_nats: float
    top1_prob: float
    top2_margin: float
    cusum_score: float
    kv_reuse_eligible: bool
    reason: str
    latency_us: float


def _normalize_probs(logprobs: Sequence[float]) -> list[float]:
    if not logprobs:
        raise ValueError("logprobs must be non-empty")
    max_lp = max(logprobs)
    exps = [math.exp(lp - max_lp) for lp in logprobs]
    total = sum(exps)
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError("Invalid logprobs normalization")
    return sorted((e / total for e in exps), reverse=True)


class ConfidenceGate:
    """Microsecond-scale first-token entropy/margin/CUSUM routing gate."""

    def __init__(self, config: GateConfig | None = None) -> None:
        self.config = config or GateConfig()
        self._cusum: float = 0.0

    @property
    def cusum_score(self) -> float:
        return self._cusum

    def reset(self) -> None:
        self._cusum = 0.0

    def evaluate_logprobs(self, top_logprobs: Sequence[float]) -> GateDecision:
        """Evaluate first-token top-k logprobs and return a routing decision."""
        t0 = time.perf_counter()
        probs = _normalize_probs(top_logprobs)
        top1 = probs[0]
        top2 = probs[1] if len(probs) > 1 else 0.0
        margin = top1 - top2
        entropy = -sum(p * math.log(p) for p in probs if p > 0.0)

        # Update one-sided CUSUM on excess uncertainty
        uncertainty = max(0.0, entropy - self.config.max_entropy_nats * 0.5)
        self._cusum = max(0.0, self._cusum + uncertainty - self.config.cusum_slack)

        reasons: list[str] = []
        if entropy > self.config.max_entropy_nats:
            reasons.append(f"high_entropy({entropy:.3f})")
        if margin < self.config.min_top2_margin:
            reasons.append(f"low_margin({margin:.3f})")
        if self._cusum >= self.config.cusum_threshold:
            reasons.append(f"cusum_drift({self._cusum:.3f})")

        escalate = bool(reasons)
        action = "ESCALATE_DEEP" if escalate else "FAST_LOCAL"
        latency_us = (time.perf_counter() - t0) * 1_000_000.0
        return GateDecision(
            action=action,
            entropy_nats=entropy,
            top1_prob=top1,
            top2_margin=margin,
            cusum_score=self._cusum,
            kv_reuse_eligible=True,
            reason=", ".join(reasons) if reasons else "high_confidence",
            latency_us=latency_us,
        )
