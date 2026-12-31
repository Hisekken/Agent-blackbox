"""Deadlock-free subprocess runner for AI agents (pure Python stdlib).

Prevents classic OS pipe-buffer deadlocks (e.g. ``ffmpeg`` or noisy CLIs
filling the 4 KB Windows / 64 KB Linux ``stderr`` buffer while the caller
streams ``stdin``) by draining ``stdout`` and ``stderr`` concurrently in
bounded-memory threads and enforcing strict wall-clock timeouts.
"""

from __future__ import annotations

import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO

__all__ = [
    "PipeGuardResult",
    "run_guarded_subprocess",
]


@dataclass(frozen=True, slots=True)
class PipeGuardResult:
    """Structured outcome of a deadlock-guarded subprocess execution."""

    returncode: int
    stdout: bytes
    stderr: bytes
    timed_out: bool
    elapsed_ms: float
    bytes_drained: int
    truncated: bool


def _drain_stream(
    stream: IO[bytes] | None,
    max_bytes: int,
    out_buf: bytearray,
    stats: list[int],
) -> None:
    """Continuously drain ``stream`` to EOF so OS pipe buffers never block."""
    if stream is None:
        return
    try:
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break
            stats[0] += len(chunk)
            remaining = max_bytes - len(out_buf)
            if remaining > 0:
                out_buf.extend(chunk[:remaining])
            if len(chunk) > remaining:
                stats[1] = 1
    finally:
        stream.close()


def _feed_stdin(stream: IO[bytes] | None, payload: bytes) -> None:
    if stream is None:
        return
    try:
        if payload:
            stream.write(payload)
            stream.flush()
    except BrokenPipeError:
        pass
    finally:
        stream.close()


def run_guarded_subprocess(
    cmd: Sequence[str],
    *,
    stdin_data: bytes | None = None,
    timeout_s: float = 30.0,
    max_capture_bytes: int = 262_144,
    cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> PipeGuardResult:
    """Run ``cmd`` (list args only, never ``shell=True``) without pipe deadlocks."""
    if isinstance(cmd, (str, bytes)) or not cmd:
        raise ValueError("cmd must be a non-empty sequence of string arguments.")
    argv = [str(part) for part in cmd]
    cap = max(1024, int(max_capture_bytes))
    t0 = time.perf_counter()

    stdout_buf = bytearray()
    stderr_buf = bytearray()
    stdout_stats = [0, 0]  # [total_bytes, truncated_flag]
    stderr_stats = [0, 0]
    timed_out = False

    with subprocess.Popen(
        argv,
        stdin=subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(cwd) if cwd is not None else None,
        env=dict(env) if env is not None else None,
    ) as proc:
        t_out = threading.Thread(
            target=_drain_stream,
            args=(proc.stdout, cap, stdout_buf, stdout_stats),
            daemon=True,
        )
        t_err = threading.Thread(
            target=_drain_stream,
            args=(proc.stderr, cap, stderr_buf, stderr_stats),
            daemon=True,
        )
        t_out.start()
        t_err.start()

        t_in: threading.Thread | None = None
        if stdin_data is not None:
            t_in = threading.Thread(
                target=_feed_stdin,
                args=(proc.stdin, stdin_data),
                daemon=True,
            )
            t_in.start()

        try:
            rc = proc.wait(timeout=max(0.05, float(timeout_s)))
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.kill()
            rc = proc.wait()

        if t_in is not None:
            t_in.join(timeout=2.0)
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return PipeGuardResult(
        returncode=rc,
        stdout=bytes(stdout_buf),
        stderr=bytes(stderr_buf),
        timed_out=timed_out,
        elapsed_ms=elapsed_ms,
        bytes_drained=stdout_stats[0] + stderr_stats[0],
        truncated=bool(stdout_stats[1] or stderr_stats[1]),
    )
