"""Deterministic delta-debugging (ddmin) minimal reproducer with zero LLM tokens."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .firewall import redact_value

__all__ = [
    "DEFAULT_MAX_INPUT_LINES",
    "DEFAULT_MAX_ITERATIONS",
    "DEFAULT_TARGET_MAX_LINES",
    "DEFAULT_TIMEOUT_MS",
    "DeltaDebugger",
    "ReductionResult",
    "estimate_token_count",
    "reduce_lines",
    "reduce_text",
]

DEFAULT_MAX_ITERATIONS = 200
DEFAULT_TIMEOUT_MS = 500.0
DEFAULT_TARGET_MAX_LINES = 5
DEFAULT_MAX_INPUT_LINES = 20_000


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


def estimate_token_count(text: str) -> int:
    """Fast deterministic token estimate (~4 chars/token) with zero model calls."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _split_chunks(items: list[str], parts: int) -> list[list[str]]:
    total = len(items)
    clamped = max(1, min(parts, total))
    chunks: list[list[str]] = []
    start = 0
    for idx in range(clamped):
        chunk_size = (total // clamped) + (1 if idx < (total % clamped) else 0)
        end = start + chunk_size
        chunks.append(items[start:end])
        start = end
    return chunks


@dataclass(frozen=True, slots=True)
class ReductionResult:
    """Summary returned by ``DeltaDebugger.reduce`` and helper functions."""

    original_lines: tuple[str, ...]
    reduced_lines: tuple[str, ...]
    original_count: int
    reduced_count: int
    reduction_ratio: float
    original_tokens_est: int
    reduced_tokens_est: int
    tokens_saved_est: int
    token_savings_ratio: float
    iterations: int
    elapsed_ms: float
    reproduced_original: bool
    meets_target: bool
    timed_out: bool
    iteration_limit_hit: bool
    stop_reason: str

    @property
    def reduced_text(self) -> str:
        """Join reduced lines back into newline-separated text."""
        return "\n".join(self.reduced_lines)

    def to_dict(self, *, include_text: bool = True) -> dict[str, Any]:
        """Serialize a secret-redacted, JSON-safe summary dictionary."""
        data: dict[str, Any] = {
            "original_count": self.original_count,
            "reduced_count": self.reduced_count,
            "reduction_ratio": self.reduction_ratio,
            "original_tokens_est": self.original_tokens_est,
            "reduced_tokens_est": self.reduced_tokens_est,
            "tokens_saved_est": self.tokens_saved_est,
            "token_savings_ratio": self.token_savings_ratio,
            "iterations": self.iterations,
            "elapsed_ms": self.elapsed_ms,
            "reproduced_original": self.reproduced_original,
            "meets_target": self.meets_target,
            "timed_out": self.timed_out,
            "iteration_limit_hit": self.iteration_limit_hit,
            "stop_reason": self.stop_reason,
        }
        if include_text:
            data["reduced_preview"] = redact_value(self.reduced_text, max_str_len=1200)
        return data


def _build_result(
    original: list[str],
    reduced: list[str],
    *,
    target_max_lines: int,
    iterations: int,
    start_time: float,
    reproduced_original: bool,
    timed_out: bool,
    iteration_limit_hit: bool,
    stop_reason: str,
) -> ReductionResult:
    orig_count = len(original)
    red_count = len(reduced)
    orig_text = "\n".join(original)
    red_text = "\n".join(reduced)
    orig_tok = estimate_token_count(orig_text)
    red_tok = estimate_token_count(red_text)
    saved_tok = max(0, orig_tok - red_tok)
    red_ratio = round(1.0 - (red_count / orig_count), 4) if orig_count > 0 else 0.0
    tok_ratio = round(saved_tok / orig_tok, 4) if orig_tok > 0 else 0.0
    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
    return ReductionResult(
        original_lines=tuple(original),
        reduced_lines=tuple(reduced),
        original_count=orig_count,
        reduced_count=red_count,
        reduction_ratio=red_ratio,
        original_tokens_est=orig_tok,
        reduced_tokens_est=red_tok,
        tokens_saved_est=saved_tok,
        token_savings_ratio=tok_ratio,
        iterations=iterations,
        elapsed_ms=elapsed_ms,
        reproduced_original=reproduced_original,
        meets_target=(red_count <= target_max_lines),
        timed_out=timed_out,
        iteration_limit_hit=iteration_limit_hit,
        stop_reason=stop_reason,
    )


class DeltaDebugger:
    """Bounded, deterministic Zeller & Hildebrandt ``ddmin`` reducer.

    The predicate ``test_fn(candidate_lines)`` must return ``True`` when the
    candidate still reproduces the target failure and ``False`` otherwise.
    Runs strictly on CPU with zero LLM tokens and hard iteration/timeout caps.
    """

    def __init__(
        self,
        *,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        timeout_ms: float = DEFAULT_TIMEOUT_MS,
        target_max_lines: int = DEFAULT_TARGET_MAX_LINES,
        max_input_lines: int = DEFAULT_MAX_INPUT_LINES,
    ) -> None:
        self.max_iterations: int = _validate_positive_int(max_iterations, "max_iterations")
        self.timeout_ms: float = _validate_positive_float(timeout_ms, "timeout_ms")
        self.target_max_lines: int = _validate_positive_int(target_max_lines, "target_max_lines")
        self.max_input_lines: int = _validate_positive_int(max_input_lines, "max_input_lines")

    def reduce(
        self,
        lines: Sequence[str],
        test_fn: Callable[[list[str]], bool],
    ) -> ReductionResult:
        """Reduce ``lines`` deterministically to the smallest failing subset found."""
        if not callable(test_fn):
            raise TypeError("test_fn must be callable")
        if isinstance(lines, (str, bytes)):
            raise TypeError("lines must be a sequence of strings, not a single str/bytes")

        original = [item if isinstance(item, str) else str(item) for item in lines]
        if len(original) > self.max_input_lines:
            raise ValueError(
                f"Input exceeds max_input_lines ({len(original)} > {self.max_input_lines})"
            )

        start = time.perf_counter()
        deadline = start + (self.timeout_ms / 1000.0)
        cache: dict[tuple[str, ...], bool] = {}
        iterations = 0
        timed_out = False
        iteration_limit_hit = False

        def _probe(candidate: list[str]) -> bool | None:
            nonlocal iterations, timed_out, iteration_limit_hit
            key = tuple(candidate)
            if key in cache:
                return cache[key]
            if iterations >= self.max_iterations:
                iteration_limit_hit = True
                return None
            if time.perf_counter() >= deadline:
                timed_out = True
                return None
            iterations += 1
            matched = bool(test_fn(list(candidate)))
            cache[key] = matched
            return matched

        if not original:
            return _build_result(
                original,
                [],
                target_max_lines=self.target_max_lines,
                iterations=0,
                start_time=start,
                reproduced_original=False,
                timed_out=False,
                iteration_limit_hit=False,
                stop_reason="empty_input",
            )

        orig_fails = _probe(original)
        if orig_fails is None:
            return _build_result(
                original,
                original,
                target_max_lines=self.target_max_lines,
                iterations=iterations,
                start_time=start,
                reproduced_original=False,
                timed_out=timed_out,
                iteration_limit_hit=iteration_limit_hit,
                stop_reason="timeout" if timed_out else "iteration_limit",
            )
        if not orig_fails:
            return _build_result(
                original,
                original,
                target_max_lines=self.target_max_lines,
                iterations=iterations,
                start_time=start,
                reproduced_original=False,
                timed_out=False,
                iteration_limit_hit=False,
                stop_reason="original_did_not_reproduce",
            )

        # Short-circuit if even the empty payload fails the predicate.
        empty_fails = _probe([])
        if empty_fails is True:
            return _build_result(
                original,
                [],
                target_max_lines=self.target_max_lines,
                iterations=iterations,
                start_time=start,
                reproduced_original=True,
                timed_out=False,
                iteration_limit_hit=False,
                stop_reason="empty_reproduces",
            )
        if empty_fails is None:
            return _build_result(
                original,
                original,
                target_max_lines=self.target_max_lines,
                iterations=iterations,
                start_time=start,
                reproduced_original=True,
                timed_out=timed_out,
                iteration_limit_hit=iteration_limit_hit,
                stop_reason="timeout" if timed_out else "iteration_limit",
            )

        subset = list(original)
        n = 2
        stop_reason = "minimal_reached"

        while len(subset) >= 2:
            chunks = _split_chunks(subset, n)
            reduced = False

            # Phase 1: test each chunk directly (aggressive halving).
            for chunk in chunks:
                if len(chunk) >= len(subset):
                    continue
                hit = _probe(chunk)
                if hit is None:
                    stop_reason = "timeout" if timed_out else "iteration_limit"
                    return _build_result(
                        original,
                        subset,
                        target_max_lines=self.target_max_lines,
                        iterations=iterations,
                        start_time=start,
                        reproduced_original=True,
                        timed_out=timed_out,
                        iteration_limit_hit=iteration_limit_hit,
                        stop_reason=stop_reason,
                    )
                if hit:
                    subset = chunk
                    n = 2
                    reduced = True
                    break

            if reduced:
                continue

            # Phase 2: test complements when n > 2 (for n == 2, complements equal chunks).
            if len(chunks) > 2:
                for idx in range(len(chunks)):
                    complement = [
                        line
                        for c_idx, part in enumerate(chunks)
                        if c_idx != idx
                        for line in part
                    ]
                    if not complement or len(complement) >= len(subset):
                        continue
                    hit = _probe(complement)
                    if hit is None:
                        stop_reason = "timeout" if timed_out else "iteration_limit"
                        return _build_result(
                            original,
                            subset,
                            target_max_lines=self.target_max_lines,
                            iterations=iterations,
                            start_time=start,
                            reproduced_original=True,
                            timed_out=timed_out,
                            iteration_limit_hit=iteration_limit_hit,
                            stop_reason=stop_reason,
                        )
                    if hit:
                        subset = complement
                        n = max(len(chunks) - 1, 2)
                        reduced = True
                        break

            if reduced:
                continue

            if len(chunks) >= len(subset):
                stop_reason = "minimal_reached"
                break
            n = min(len(subset), n * 2)

        return _build_result(
            original,
            subset,
            target_max_lines=self.target_max_lines,
            iterations=iterations,
            start_time=start,
            reproduced_original=True,
            timed_out=timed_out,
            iteration_limit_hit=iteration_limit_hit,
            stop_reason=stop_reason,
        )


def reduce_lines(
    lines: Sequence[str],
    test_fn: Callable[[list[str]], bool],
    *,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    timeout_ms: float = DEFAULT_TIMEOUT_MS,
    target_max_lines: int = DEFAULT_TARGET_MAX_LINES,
    max_input_lines: int = DEFAULT_MAX_INPUT_LINES,
) -> ReductionResult:
    """Convenience wrapper running deterministic ``ddmin`` on a sequence of lines."""
    debugger = DeltaDebugger(
        max_iterations=max_iterations,
        timeout_ms=timeout_ms,
        target_max_lines=target_max_lines,
        max_input_lines=max_input_lines,
    )
    return debugger.reduce(lines, test_fn)


def reduce_text(
    text: str,
    test_text_fn: Callable[[str], bool],
    *,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    timeout_ms: float = DEFAULT_TIMEOUT_MS,
    target_max_lines: int = DEFAULT_TARGET_MAX_LINES,
    max_input_lines: int = DEFAULT_MAX_INPUT_LINES,
) -> ReductionResult:
    """Run deterministic ``ddmin`` over a newline-delimited payload string."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not callable(test_text_fn):
        raise TypeError("test_text_fn must be callable")
    lines = text.splitlines()
    return reduce_lines(
        lines,
        lambda candidate: bool(test_text_fn("\n".join(candidate))),
        max_iterations=max_iterations,
        timeout_ms=timeout_ms,
        target_max_lines=target_max_lines,
        max_input_lines=max_input_lines,
    )
