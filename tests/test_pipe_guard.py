"""Unit tests for agent_blackbox.pipe_guard (deadlock-free subprocess runner)."""

from __future__ import annotations

import sys
import unittest

from agent_blackbox.pipe_guard import run_guarded_subprocess


class TestPipeGuard(unittest.TestCase):
    def test_heavy_stderr_and_stdin_never_deadlocks(self) -> None:
        # Child writes 128 KB to stderr (far exceeding 4 KB Windows pipe buffer)
        # while reading 64 KB from stdin.
        script = (
            "import sys; "
            "sys.stderr.buffer.write(b'E' * 131072); sys.stderr.buffer.flush(); "
            "data = sys.stdin.buffer.read(); "
            "sys.stdout.buffer.write(f'OK:{len(data)}'.encode())"
        )
        res = run_guarded_subprocess(
            [sys.executable, "-c", script],
            stdin_data=b"X" * 65536,
            timeout_s=10.0,
            max_capture_bytes=4096,
        )
        self.assertFalse(res.timed_out)
        self.assertEqual(res.returncode, 0)
        self.assertEqual(res.stdout, b"OK:65536")
        self.assertEqual(len(res.stderr), 4096)
        self.assertTrue(res.truncated)
        self.assertGreaterEqual(res.bytes_drained, 131072)

    def test_timeout_kills_hung_process_cleanly(self) -> None:
        res = run_guarded_subprocess(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            timeout_s=0.2,
        )
        self.assertTrue(res.timed_out)
        self.assertNotEqual(res.returncode, 0)

    def test_rejects_string_command(self) -> None:
        with self.assertRaises(ValueError):
            run_guarded_subprocess("echo hi")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
