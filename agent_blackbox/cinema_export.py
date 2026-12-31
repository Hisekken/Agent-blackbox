"""Modular CPU cinema exporter turning blackbox JSONL replays into 1080x1080 MP4.

Designed with zero third-party Python dependencies so it can be extracted as a
standalone CPU cinema engine:

1. ``build_cinema_timeline(events)`` extracts tension curves, key intercepts,
   savings totals, and the 0.50 s surgical silence cut before the final drop.
2. ``synthesize_cinema_audio(timeline, wav_path)`` renders 48 kHz stereo PCM
   audio strictly with Python stdlib (``array``, ``math``, ``wave``).
3. ``render_cinema_mp4(jsonl_path, out_mp4_path)`` streams RGB24 frames into
   ``ffmpeg`` (argument list only, never ``shell=True``) with crisp TrueType
   ``drawtext`` overlays and an embedded bitmap fallback when no OS font exists.
"""

from __future__ import annotations

import array
import math
import os
import shutil
import subprocess
import tempfile
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .firewall import redact_value
from .recorder import _safe_nonneg_int, _safe_usd, load_events_from_jsonl

__all__ = [
    "DEFAULT_CINEMA_DURATION_S",
    "DEFAULT_CINEMA_FPS",
    "DEFAULT_CINEMA_SIZE",
    "DEFAULT_SILENCE_DURATION_S",
    "CinemaEventPoint",
    "CinemaTimeline",
    "build_cinema_timeline",
    "render_cinema_mp4",
    "synthesize_cinema_audio",
]

DEFAULT_CINEMA_DURATION_S = 10.0
DEFAULT_CINEMA_FPS = 24
DEFAULT_CINEMA_SIZE = 1080
DEFAULT_SILENCE_DURATION_S = 0.50
DEFAULT_SAMPLE_RATE = 48_000

# Obsidian / Amber / Red / Emerald palette matching dashboard.html
_RGB_BG = (9, 9, 11)
_RGB_BG_SILENCE = (5, 5, 7)
_RGB_GRID = (22, 22, 28)
_RGB_PANEL = (17, 17, 20)
_RGB_PANEL_ALT = (24, 24, 28)
_RGB_BORDER = (44, 44, 52)
_RGB_AMBER = (245, 158, 11)
_RGB_AMBER_DIM = (84, 56, 12)
_RGB_RED = (239, 68, 68)
_RGB_RED_DIM = (82, 24, 24)
_RGB_GREEN = (16, 185, 129)
_RGB_GREEN_DIM = (14, 62, 46)
_RGB_TEXT = (250, 250, 250)
_RGB_MUTED = (161, 161, 170)

# Compact 5x7 uppercase bitmap font fallback (used only when no OS TrueType font exists).
_FONT_5X7: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01111", "10000", "10000", "10000", "10000", "10000", "01111"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01111", "10000", "10000", "10111", "10001", "10001", "01111"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("11111", "00100", "00100", "00100", "00100", "00100", "11111"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "10000", "11110", "00001", "00001", "11110"),
    "6": ("01110", "10000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ",": ("00000", "00000", "00000", "00000", "01100", "00100", "01000"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    "$": ("00100", "01111", "10100", "01110", "00101", "11110", "00100"),
    "%": ("11001", "11010", "00010", "00100", "01000", "01011", "10011"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    ">": ("10000", "01000", "00100", "00010", "00100", "01000", "10000"),
    "|": ("00100", "00100", "00100", "00100", "00100", "00100", "00100"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


@dataclass(frozen=True, slots=True)
class CinemaEventPoint:
    """Single session event mapped onto the cinema escalation timeline."""

    index: int
    seq: int
    time_s: float
    kind: str
    action: str
    target: str
    summary: str
    tension: float
    usd_spent: float
    usd_saved: float
    cum_usd_spent: float
    cum_usd_saved: float
    tokens_spent: int
    tokens_saved: int
    cum_tokens_spent: int
    cum_tokens_saved: int
    quota_turns_saved: int
    cum_quota_turns_saved: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize the timeline event point to a JSON-safe dictionary."""
        return {
            "index": self.index,
            "seq": self.seq,
            "time_s": self.time_s,
            "kind": self.kind,
            "action": self.action,
            "target": self.target,
            "summary": self.summary,
            "tension": self.tension,
            "usd_spent": self.usd_spent,
            "usd_saved": self.usd_saved,
            "cum_usd_spent": self.cum_usd_spent,
            "cum_usd_saved": self.cum_usd_saved,
            "tokens_spent": self.tokens_spent,
            "tokens_saved": self.tokens_saved,
            "cum_tokens_spent": self.cum_tokens_spent,
            "cum_tokens_saved": self.cum_tokens_saved,
            "quota_turns_saved": self.quota_turns_saved,
            "cum_quota_turns_saved": self.cum_quota_turns_saved,
        }


@dataclass(frozen=True, slots=True)
class CinemaTimeline:
    """Structured narrative timeline driving both audio synthesis and frame rendering."""

    duration_s: float
    fps: int
    total_frames: int
    intro_end_s: float
    escalation_end_s: float
    silence_start_s: float
    silence_end_s: float
    silence_duration_s: float
    events: tuple[CinemaEventPoint, ...]
    tension_curve: tuple[tuple[float, float], ...]
    usd_saved: float
    usd_spent: float
    tokens_saved: int
    tokens_spent: int
    quota_turns_saved: int
    blocked_count: int
    repaired_count: int
    loops_killed: int
    budget_exceeded_count: int
    memory_blocked_count: int
    ddmin_label: str
    canary_label: str
    session_id: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize the cinema timeline metadata to a JSON-safe dictionary."""
        return {
            "duration_s": self.duration_s,
            "fps": self.fps,
            "total_frames": self.total_frames,
            "intro_end_s": self.intro_end_s,
            "escalation_end_s": self.escalation_end_s,
            "silence_start_s": self.silence_start_s,
            "silence_end_s": self.silence_end_s,
            "silence_duration_s": self.silence_duration_s,
            "events": [ev.to_dict() for ev in self.events],
            "tension_curve": [[t, v] for t, v in self.tension_curve],
            "usd_saved": self.usd_saved,
            "usd_spent": self.usd_spent,
            "tokens_saved": self.tokens_saved,
            "tokens_spent": self.tokens_spent,
            "quota_turns_saved": self.quota_turns_saved,
            "blocked_count": self.blocked_count,
            "repaired_count": self.repaired_count,
            "loops_killed": self.loops_killed,
            "budget_exceeded_count": self.budget_exceeded_count,
            "memory_blocked_count": self.memory_blocked_count,
            "ddmin_label": self.ddmin_label,
            "canary_label": self.canary_label,
            "session_id": self.session_id,
        }


def _select_latest_session(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not events:
        return []
    last_sid = str(events[-1].get("session_id") or "")
    if not last_sid:
        return events
    filtered = [ev for ev in events if str(ev.get("session_id") or "") == last_sid]
    return filtered or events


def _base_tension_for_event(kind: str, action: str) -> float:
    if action == "blocked":
        return 0.96 if kind == "memory_guard" else 0.94
    if action == "loop_killed":
        return 0.90
    if action == "budget_exceeded":
        return 0.86
    if action == "failed":
        return 0.78
    if action == "repaired":
        return 0.68 if kind == "ddmin_reduction" else 0.56
    if kind == "canary_check":
        return 0.34
    return 0.18


def _short_text(value: Any, max_len: int = 58) -> str:
    clean = str(redact_value(str(value or ""), max_str_len=0))
    clean = " ".join(clean.replace("\r", " ").replace("\n", " ").split())
    if len(clean) > max_len:
        return clean[: max_len - 3] + "..."
    return clean


def build_cinema_timeline(
    events: list[dict[str, Any]],
    *,
    duration_s: float = DEFAULT_CINEMA_DURATION_S,
    fps: int = DEFAULT_CINEMA_FPS,
    silence_duration_s: float = DEFAULT_SILENCE_DURATION_S,
    latest_session_only: bool = True,
) -> CinemaTimeline:
    """Build a synchronized narrative timeline with a 0.50 s surgical silence cut."""
    if isinstance(duration_s, bool) or not isinstance(duration_s, (int, float)) or not math.isfinite(duration_s) or duration_s < 2.0:
        raise ValueError("duration_s must be a finite number >= 2.0")
    if isinstance(fps, bool) or not isinstance(fps, int) or fps < 1 or fps > 120:
        raise ValueError("fps must be an integer between 1 and 120")
    if (
        isinstance(silence_duration_s, bool)
        or not isinstance(silence_duration_s, (int, float))
        or not math.isfinite(silence_duration_s)
        or silence_duration_s <= 0.0
        or silence_duration_s >= duration_s * 0.4
    ):
        raise ValueError("silence_duration_s must be > 0 and < 40% of duration_s")

    dur = float(duration_s)
    sil = float(silence_duration_s)
    total_frames = max(1, round(dur * fps))

    intro_end = round(dur * 0.16, 4)
    silence_start = round(dur * 0.67, 4)
    silence_end = round(silence_start + sil, 4)
    if silence_end >= dur - 0.8:
        silence_end = round(dur - 0.8, 4)
        silence_start = round(silence_end - sil, 4)
    escalation_end = silence_start

    source_events = _select_latest_session(list(events)) if latest_session_only else list(events)
    session_id = str(source_events[-1].get("session_id") or "session") if source_events else "empty"

    points: list[CinemaEventPoint] = []
    curve: list[tuple[float, float]] = [(0.0, 0.06), (intro_end, 0.14)]

    cum_spent = 0.0
    cum_saved = 0.0
    cum_tok_spent = 0
    cum_tok_saved = 0
    cum_turns_saved = 0
    blocked_count = 0
    repaired_count = 0
    loops_killed = 0
    budget_exceeded_count = 0
    memory_blocked_count = 0
    ddmin_label = ""
    canary_label = ""
    prev_tension = 0.14

    span = max(0.25, escalation_end - intro_end - 0.18)
    count = len(source_events)

    for idx, ev in enumerate(source_events):
        kind = str(ev.get("kind") or "event")
        action = str(ev.get("action") or "allowed")
        target = _short_text(ev.get("target") or kind, 28)
        summary = _short_text(ev.get("summary") or f"{action} on {target}", 64)
        seq = _safe_nonneg_int(ev.get("seq")) or (idx + 1)

        usd_spent = _safe_usd(float(ev.get("usd_spent") or 0.0))
        usd_saved = _safe_usd(float(ev.get("usd_saved") or 0.0))
        tok_spent = _safe_nonneg_int(ev.get("tokens_spent") or 0)
        tok_saved = _safe_nonneg_int(ev.get("tokens_saved") or 0)
        turns_saved = _safe_nonneg_int(ev.get("quota_turns_saved") or 0)

        cum_spent = round(cum_spent + usd_spent, 6)
        cum_saved = round(cum_saved + usd_saved, 6)
        cum_tok_spent += tok_spent
        cum_tok_saved += tok_saved
        cum_turns_saved += turns_saved

        if action == "blocked":
            blocked_count += 1
            if kind == "memory_guard":
                memory_blocked_count += 1
        elif action == "repaired":
            repaired_count += 1
        elif action == "loop_killed":
            loops_killed += 1
        elif action == "budget_exceeded":
            budget_exceeded_count += 1

        preview = ev.get("payload_preview")
        if kind == "ddmin_reduction" and isinstance(preview, dict):
            orig = preview.get("original_count")
            red = preview.get("reduced_count")
            ratio = preview.get("token_savings_ratio")
            if isinstance(orig, int) and isinstance(red, int):
                pct = f"{float(ratio) * 100:.1f}%" if isinstance(ratio, (int, float)) else ""
                ddmin_label = f"DDMIN {orig}->{red} LINES {pct}".strip()
        elif kind == "canary_check" and isinstance(preview, dict):
            passed = preview.get("probes_passed")
            total_c = preview.get("total")
            guards_ok = preview.get("guards_passed")
            if isinstance(passed, int) and isinstance(guards_ok, int) and isinstance(total_c, int):
                canary_label = f"CANARIES {passed + guards_ok}/{total_c} PASS"

        progress = (idx / max(1, count - 1)) if count > 1 else 0.5
        t_ev = round(intro_end + 0.08 + progress * span, 4)
        base_t = _base_tension_for_event(kind, action)
        smoothed = round(min(1.0, max(0.12, base_t * 0.78 + prev_tension * 0.22)), 4)
        prev_tension = smoothed * 0.85

        points.append(
            CinemaEventPoint(
                index=idx,
                seq=seq,
                time_s=t_ev,
                kind=kind,
                action=action,
                target=target,
                summary=summary,
                tension=smoothed,
                usd_spent=usd_spent,
                usd_saved=usd_saved,
                cum_usd_spent=cum_spent,
                cum_usd_saved=cum_saved,
                tokens_spent=tok_spent,
                tokens_saved=tok_saved,
                cum_tokens_spent=cum_tok_spent,
                cum_tokens_saved=cum_tok_saved,
                quota_turns_saved=turns_saved,
                cum_quota_turns_saved=cum_turns_saved,
            )
        )
        curve.append((t_ev, smoothed))

    if not points:
        curve.append((round(intro_end + span * 0.5, 4), 0.25))
    curve.append((silence_start, 0.92 if (blocked_count or loops_killed) else 0.45))
    curve.append((silence_end, 0.0))
    curve.append((round(min(dur, silence_end + 0.12), 4), 1.0))
    curve.append((dur, 0.72))

    return CinemaTimeline(
        duration_s=round(dur, 4),
        fps=fps,
        total_frames=total_frames,
        intro_end_s=intro_end,
        escalation_end_s=escalation_end,
        silence_start_s=silence_start,
        silence_end_s=silence_end,
        silence_duration_s=round(silence_end - silence_start, 4),
        events=tuple(points),
        tension_curve=tuple(curve),
        usd_saved=round(cum_saved, 6),
        usd_spent=round(cum_spent, 6),
        tokens_saved=cum_tok_saved,
        tokens_spent=cum_tok_spent,
        quota_turns_saved=cum_turns_saved,
        blocked_count=blocked_count,
        repaired_count=repaired_count,
        loops_killed=loops_killed,
        budget_exceeded_count=budget_exceeded_count,
        memory_blocked_count=memory_blocked_count,
        ddmin_label=ddmin_label,
        canary_label=canary_label,
        session_id=session_id,
    )


def synthesize_cinema_audio(
    timeline: CinemaTimeline,
    wav_path: str | Path,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> Path:
    """Synthesize 48 kHz stereo PCM soundtrack with exact 0.50 s surgical silence."""
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate < 8_000:
        raise ValueError("sample_rate must be an integer >= 8000")

    dest = Path(wav_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    total_samples = max(1, round(timeline.duration_s * sample_rate))
    sil_start_idx = max(0, min(total_samples, round(timeline.silence_start_s * sample_rate)))
    sil_end_idx = max(sil_start_idx, min(total_samples, round(timeline.silence_end_s * sample_rate)))
    pre_fade_samples = min(sil_start_idx, max(1, round(0.025 * sample_rate)))
    intro_fade_samples = min(total_samples, max(1, round(0.18 * sample_rate)))
    outro_fade_samples = min(total_samples, max(1, round(0.22 * sample_rate)))

    left = array.array("f", [0.0]) * total_samples
    right = array.array("f", [0.0]) * total_samples
    two_pi = 2.0 * math.pi
    inv_sr = 1.0 / float(sample_rate)

    # 1. Pre-silence Act I + Act II: tense sub-drone, rising pulse, and event stingers.
    esc_span = max(0.25, timeline.silence_start_s - timeline.intro_end_s)
    pulse_phase = 0.0
    sub_phase_a = 0.0
    sub_phase_b = 0.0
    for i in range(sil_start_idx):
        t = i * inv_sr
        if t < timeline.intro_end_s:
            progress = 0.0
            drone_amp = 0.16
        else:
            progress = min(1.0, (t - timeline.intro_end_s) / esc_span)
            drone_amp = 0.18 + 0.14 * progress

        # Subtle rising drone (D1 = 36.71 Hz, A1 = 55.00 Hz)
        freq_a = 36.71 + 4.0 * progress * progress
        freq_b = 55.00 + 8.0 * progress
        sub_phase_a += two_pi * freq_a * inv_sr
        sub_phase_b += two_pi * freq_b * inv_sr
        sample = drone_amp * (0.65 * math.sin(sub_phase_a) + 0.35 * math.sin(sub_phase_b))

        # Accelerating heartbeat / clock pulse during escalation
        if t >= timeline.intro_end_s:
            pulse_hz = 1.55 + 1.15 * progress
            pulse_phase += pulse_hz * inv_sr
            frac = pulse_phase - math.floor(pulse_phase)
            beat_env = math.exp(-frac * 15.0)
            beat_freq = 92.0 - 44.0 * min(1.0, frac * 6.0)
            sample += (0.20 + 0.14 * progress) * beat_env * math.sin(two_pi * beat_freq * frac / pulse_hz)

        # Gentle riser during final second before the surgical silence cut
        if t > timeline.silence_start_s - 1.1:
            r = max(0.0, (t - (timeline.silence_start_s - 1.1)) / 1.1)
            riser_f = 180.0 + 460.0 * (r * r)
            sample += 0.08 * r * math.sin(two_pi * riser_f * t)

        # Clean fade-in at start and crisp fade-out right before silence window
        if i < intro_fade_samples:
            sample *= i / float(intro_fade_samples)
        if i >= sil_start_idx - pre_fade_samples:
            sample *= (sil_start_idx - i) / float(pre_fade_samples)

        pan = 0.08 * math.sin(two_pi * 0.45 * t)
        left[i] = sample * (1.0 - pan)
        right[i] = sample * (1.0 + pan)

    # Layer crisp synchronized stingers on key events (strictly clamped before sil_start_idx)
    for ev in timeline.events:
        if ev.action not in ("blocked", "loop_killed", "budget_exceeded", "repaired"):
            continue
        start_idx = max(0, round(ev.time_s * sample_rate))
        if start_idx >= sil_start_idx:
            continue
        if ev.action == "repaired":
            st_len = min(int(0.11 * sample_rate), sil_start_idx - start_idx)
            f0, f1, amp, pan_bias = 587.33, 880.0, 0.14, 0.22
        elif ev.action == "loop_killed":
            st_len = min(int(0.16 * sample_rate), sil_start_idx - start_idx)
            f0, f1, amp, pan_bias = 148.0, 48.0, 0.30, -0.18
        else:
            st_len = min(int(0.14 * sample_rate), sil_start_idx - start_idx)
            f0, f1, amp, pan_bias = 190.0, 56.0, 0.26, 0.16

        phase = 0.0
        for k in range(st_len):
            local_t = k * inv_sr
            env = math.exp(-local_t * (28.0 if ev.action == "repaired" else 21.0))
            if k >= st_len - 120:
                env *= (st_len - k) / 120.0
            ratio = k / max(1, st_len)
            freq = f0 + (f1 - f0) * ratio
            phase += two_pi * freq * inv_sr
            sig = amp * env * (0.78 * math.sin(phase) + 0.22 * math.sin(phase * 2.0))
            pos = start_idx + k
            left[pos] += sig * (1.0 - pan_bias)
            right[pos] += sig * (1.0 + pan_bias)

    # 2. Surgical silence window [sil_start_idx, sil_end_idx) stays EXACTLY 0.0.

    # 3. Post-silence Act III: deep sub-bass drop + warm resolved chord tail.
    drop_len = max(1, total_samples - sil_end_idx)
    drop_phase = 0.0
    for j in range(drop_len):
        pos = sil_end_idx + j
        local_t = j * inv_sr

        # Exponential sub-bass drop sweeping 120 Hz -> 34 Hz
        sub_freq = 34.0 + 86.0 * math.exp(-local_t * 10.5)
        drop_phase += two_pi * sub_freq * inv_sr
        sub_env = math.exp(-local_t * 1.15)
        punch_env = math.exp(-local_t * 32.0)
        sub_sig = 0.62 * sub_env * math.sin(drop_phase) + 0.24 * punch_env * math.sin(two_pi * 92.0 * local_t)

        # Warm stereo chord resolve (D2 + A2 + F#3)
        chord_env = min(1.0, local_t / 0.08) * math.exp(-local_t * 0.72)
        c_left = chord_env * (
            0.11 * math.sin(two_pi * 73.42 * local_t)
            + 0.08 * math.sin(two_pi * 110.00 * local_t)
            + 0.06 * math.sin(two_pi * 185.00 * local_t)
        )
        c_right = chord_env * (
            0.11 * math.sin(two_pi * 73.42 * local_t + 0.04)
            + 0.08 * math.sin(two_pi * 110.00 * local_t + 0.12)
            + 0.06 * math.sin(two_pi * 185.00 * local_t - 0.10)
        )

        val_l = sub_sig + c_left
        val_r = sub_sig + c_right
        if j >= drop_len - outro_fade_samples:
            fade = (drop_len - j) / float(outro_fade_samples)
            val_l *= fade
            val_r *= fade

        left[pos] = val_l
        right[pos] = val_r

    # Soft limiter and conversion to interleaved 16-bit PCM while preserving exact zeros in silence.
    peak = 0.0
    for i in range(total_samples):
        peak = max(peak, abs(left[i]), abs(right[i]))
    scale = (0.84 / peak) if peak > 1e-6 else 1.0

    pcm = array.array("h", [0]) * (total_samples * 2)
    for i in range(total_samples):
        if sil_start_idx <= i < sil_end_idx:
            pcm[i * 2] = 0
            pcm[i * 2 + 1] = 0
            continue
        sl = math.tanh(left[i] * scale * 1.08) * 0.90
        sr = math.tanh(right[i] * scale * 1.08) * 0.90
        pcm[i * 2] = max(-32767, min(32767, int(sl * 32767.0)))
        pcm[i * 2 + 1] = max(-32767, min(32767, int(sr * 32767.0)))

    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())

    return dest


def _find_system_font(*, bold: bool = True) -> Path | None:
    if bold:
        candidates = (
            Path("C:/Windows/Fonts/consolab.ttf"),
            Path("C:/Windows/Fonts/segoeuib.ttf"),
            Path("C:/Windows/Fonts/arialbd.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
            Path("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            Path("/System/Library/Fonts/Menlo.ttc"),
            Path("/System/Library/Fonts/Supplemental/Courier New Bold.ttf"),
        )
    else:
        candidates = (
            Path("C:/Windows/Fonts/consola.ttf"),
            Path("C:/Windows/Fonts/segoeui.ttf"),
            Path("C:/Windows/Fonts/arial.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
            Path("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/System/Library/Fonts/Menlo.ttc"),
            Path("/System/Library/Fonts/Supplemental/Courier New.ttf"),
        )
    for path in candidates:
        if path.is_file():
            return path
    return None


def _escape_ff_path(path: Path) -> str:
    text = str(path.resolve()).replace("\\", "/")
    text = text.replace(":", "\\:").replace("'", "\\'")
    return text


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"0x{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _blend(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    u = max(0.0, min(1.0, t))
    return (
        int(c1[0] + (c2[0] - c1[0]) * u),
        int(c1[1] + (c2[1] - c1[1]) * u),
        int(c1[2] + (c2[2] - c1[2]) * u),
    )


def _fill_rect(
    buf: bytearray,
    width: int,
    height: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
) -> None:
    cx0 = max(0, min(width, x0))
    cx1 = max(0, min(width, x1))
    cy0 = max(0, min(height, y0))
    cy1 = max(0, min(height, y1))
    if cx1 <= cx0 or cy1 <= cy0:
        return
    span = cx1 - cx0
    row_bytes = bytes(color) * span
    stride = width * 3
    start_x = cx0 * 3
    end_x = cx1 * 3
    for y in range(cy0, cy1):
        base = y * stride
        buf[base + start_x : base + end_x] = row_bytes


def _stroke_rect(
    buf: bytearray,
    width: int,
    height: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    t = max(1, thickness)
    _fill_rect(buf, width, height, x0, y0, x1, y0 + t, color)
    _fill_rect(buf, width, height, x0, y1 - t, x1, y1, color)
    _fill_rect(buf, width, height, x0, y0, x0 + t, y1, color)
    _fill_rect(buf, width, height, x1 - t, y0, x1, y1, color)


def _draw_bitmap_text(
    buf: bytearray,
    width: int,
    height: int,
    x: int,
    y: int,
    text: str,
    color: tuple[int, int, int],
    scale: int = 3,
) -> None:
    cursor_x = x
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for row_idx, row in enumerate(glyph):
            for col_idx, bit in enumerate(row):
                if bit == "1":
                    _fill_rect(
                        buf,
                        width,
                        height,
                        cursor_x + col_idx * scale,
                        y + row_idx * scale,
                        cursor_x + (col_idx + 1) * scale,
                        y + (row_idx + 1) * scale,
                        color,
                    )
        cursor_x += 6 * scale


def _action_color(action: str) -> tuple[int, int, int]:
    if action in ("blocked", "loop_killed", "budget_exceeded", "failed"):
        return _RGB_RED
    if action == "repaired":
        return _RGB_AMBER
    return _RGB_GREEN


def _interpolate_tension(timeline: CinemaTimeline, t: float) -> float:
    curve = timeline.tension_curve
    if not curve:
        return 0.0
    if t <= curve[0][0]:
        return curve[0][1]
    for idx in range(1, len(curve)):
        t0, v0 = curve[idx - 1]
        t1, v1 = curve[idx]
        if t <= t1:
            if t1 <= t0:
                return v1
            u = (t - t0) / (t1 - t0)
            return v0 + (v1 - v0) * u
    return curve[-1][1]


def _build_base_canvas(size: int) -> bytes:
    buf = bytearray(size * size * 3)
    _fill_rect(buf, size, size, 0, 0, size, size, _RGB_BG)
    # Subtle engineering grid
    step = max(24, size // 18)
    for gx in range(step, size, step):
        _fill_rect(buf, size, size, gx, 0, gx + 1, size, _RGB_GRID)
    for gy in range(step, size, step):
        _fill_rect(buf, size, size, 0, gy, size, gy + 1, _RGB_GRID)
    # Outer obsidian bezel
    _stroke_rect(buf, size, size, 24, 24, size - 24, size - 24, _RGB_BORDER, thickness=2)
    return bytes(buf)


def _render_frame_rgb24(
    timeline: CinemaTimeline,
    base_canvas: bytes,
    t: float,
    size: int,
    *,
    draw_fallback_text: bool,
    title: str,
) -> bytes:
    def sx(px: float) -> int:
        return round(px * size / 1080.0)

    # Surgical silence frame: stark minimalist blackout with razor-thin amber bar.
    if timeline.silence_start_s <= t < timeline.silence_end_s:
        buf = bytearray(size * size * 3)
        _fill_rect(buf, size, size, 0, 0, size, size, _RGB_BG_SILENCE)
        _fill_rect(buf, size, size, sx(180), sx(538), sx(900), sx(542), _RGB_AMBER)
        _fill_rect(buf, size, size, sx(52), sx(52), sx(66), sx(66), _RGB_RED)
        if draw_fallback_text:
            _draw_bitmap_text(
                buf, size, size, sx(300), sx(490), f"{timeline.silence_duration_s:.2f}S SILENCE", _RGB_MUTED, scale=max(1, sx(4))
            )
        return bytes(buf)

    buf = bytearray(base_canvas)

    # Header chrome
    _fill_rect(buf, size, size, sx(64), sx(76), sx(82), sx(94), _RGB_AMBER)
    _fill_rect(buf, size, size, sx(64), sx(122), sx(1016), sx(124), _RGB_BORDER)
    if draw_fallback_text:
        _draw_bitmap_text(buf, size, size, sx(98), sx(72), title[:18], _RGB_TEXT, scale=max(1, sx(3)))

    # Act I: Boot hook
    if t < timeline.intro_end_s:
        p = t / max(0.01, timeline.intro_end_s)
        _fill_rect(buf, size, size, sx(64), sx(178), sx(1016), sx(900), _RGB_PANEL)
        _stroke_rect(buf, size, size, sx(64), sx(178), sx(1016), sx(900), _RGB_BORDER, thickness=max(1, sx(2)))
        scan_x = sx(140 + 800 * p)
        _fill_rect(buf, size, size, sx(140), sx(608), sx(940), sx(616), _RGB_PANEL_ALT)
        _fill_rect(buf, size, size, sx(140), sx(608), scan_x, sx(616), _RGB_AMBER)
        _fill_rect(buf, size, size, scan_x - sx(4), sx(588), scan_x + sx(4), sx(636), _RGB_TEXT)
        # Decorative pulsing corner brackets
        glow = _blend(_RGB_AMBER_DIM, _RGB_AMBER, 0.5 + 0.5 * math.sin(t * 9.0))
        _fill_rect(buf, size, size, sx(64), sx(178), sx(140), sx(184), glow)
        _fill_rect(buf, size, size, sx(940), sx(894), sx(1016), sx(900), glow)
        if draw_fallback_text:
            _draw_bitmap_text(buf, size, size, sx(215), sx(390), title[:16], _RGB_TEXT, scale=max(1, sx(7)))
            _draw_bitmap_text(buf, size, size, sx(240), sx(480), "RUNTIME GUARD", _RGB_AMBER, scale=max(1, sx(4)))

    # Act II: Escalation curve + real-time savings + active event card
    elif t < timeline.silence_start_s:
        visible = [ev for ev in timeline.events if ev.time_s <= t]
        active = visible[-1] if visible else None
        usd_saved = active.cum_usd_saved if active else 0.0
        tok_saved = active.cum_tokens_saved if active else 0
        cur_tension = _interpolate_tension(timeline, t)

        # Edge alert pulse right after block/loop kill events
        if active and active.action in ("blocked", "loop_killed", "budget_exceeded"):
            dt_ev = t - active.time_s
            if 0.0 <= dt_ev < 0.22:
                flash_c = _blend(_RGB_RED, _RGB_BG, dt_ev / 0.22)
                _fill_rect(buf, size, size, 0, 0, sx(10), size, flash_c)
                _fill_rect(buf, size, size, size - sx(10), 0, size, size, flash_c)

        # Top scoreboard cards
        _fill_rect(buf, size, size, sx(64), sx(158), sx(524), sx(312), _RGB_PANEL)
        _stroke_rect(buf, size, size, sx(64), sx(158), sx(524), sx(312), _RGB_BORDER, thickness=max(1, sx(2)))
        _fill_rect(buf, size, size, sx(64), sx(158), sx(524), sx(164), _RGB_AMBER)

        _fill_rect(buf, size, size, sx(556), sx(158), sx(1016), sx(312), _RGB_PANEL)
        _stroke_rect(buf, size, size, sx(556), sx(158), sx(1016), sx(312), _RGB_BORDER, thickness=max(1, sx(2)))
        _fill_rect(buf, size, size, sx(556), sx(158), sx(1016), sx(164), _RGB_GREEN)

        # Central tension chart panel
        gx0, gy0, gx1, gy1 = sx(64), sx(342), sx(1016), sx(724)
        _fill_rect(buf, size, size, gx0, gy0, gx1, gy1, _RGB_PANEL)
        _stroke_rect(buf, size, size, gx0, gy0, gx1, gy1, _RGB_BORDER, thickness=max(1, sx(2)))

        px0, px1 = sx(96), sx(984)
        py0, py1 = sx(404), sx(684)
        chart_w = max(1, px1 - px0)
        chart_h = max(1, py1 - py0)
        for frac in (0.25, 0.5, 0.75):
            ry = py1 - int(chart_h * frac)
            _fill_rect(buf, size, size, px0, ry, px1, ry + 1, _RGB_GRID)

        # Plot tension curve columns from intro_end_s up to current t
        esc_span = max(0.01, timeline.silence_start_s - timeline.intro_end_s)
        cur_x = px0 + int(chart_w * min(1.0, max(0.0, (t - timeline.intro_end_s) / esc_span)))
        col_step = max(1, sx(2))
        for cx in range(px0, cur_x, col_step):
            ct = timeline.intro_end_s + ((cx - px0) / float(chart_w)) * esc_span
            val = _interpolate_tension(timeline, ct)
            top_y = py1 - int(val * chart_h)
            fill_c = _RGB_RED_DIM if val >= 0.72 else _RGB_AMBER_DIM
            line_c = _RGB_RED if val >= 0.72 else _RGB_AMBER
            _fill_rect(buf, size, size, cx, top_y, min(cur_x, cx + col_step), py1, fill_c)
            _fill_rect(buf, size, size, cx, top_y, min(cur_x, cx + col_step), top_y + max(2, sx(4)), line_c)

        # Event impulse ticks along chart baseline
        for ev in visible:
            ex = px0 + int(chart_w * min(1.0, max(0.0, (ev.time_s - timeline.intro_end_s) / esc_span)))
            ec = _action_color(ev.action)
            _fill_rect(buf, size, size, ex - sx(2), py1 - sx(24), ex + sx(2), py1, ec)

        # Live playhead cursor
        head_y = py1 - int(cur_tension * chart_h)
        _fill_rect(buf, size, size, cur_x - 1, py0, cur_x + 1, py1, _RGB_MUTED)
        _fill_rect(buf, size, size, cur_x - sx(6), head_y - sx(6), cur_x + sx(6), head_y + sx(6), _RGB_TEXT)

        # Active event lower card
        _fill_rect(buf, size, size, sx(64), sx(754), sx(1016), sx(936), _RGB_PANEL)
        _stroke_rect(buf, size, size, sx(64), sx(754), sx(1016), sx(936), _RGB_BORDER, thickness=max(1, sx(2)))
        accent = _action_color(active.action) if active else _RGB_GREEN
        _fill_rect(buf, size, size, sx(64), sx(754), sx(74), sx(936), accent)

        if draw_fallback_text:
            _draw_bitmap_text(buf, size, size, sx(94), sx(214), f"${usd_saved:.2f}", _RGB_AMBER, scale=max(1, sx(6)))
            _draw_bitmap_text(buf, size, size, sx(586), sx(214), f"{tok_saved:,}", _RGB_GREEN, scale=max(1, sx(6)))
            if active:
                _draw_bitmap_text(buf, size, size, sx(104), sx(792), active.action.replace("_", " "), accent, scale=max(1, sx(4)))
                _draw_bitmap_text(buf, size, size, sx(104), sx(850), active.target[:24], _RGB_TEXT, scale=max(1, sx(3)))

    # Act III: Final impact scoreboard
    else:
        dt_drop = max(0.0, t - timeline.silence_end_s)
        if dt_drop < 0.25:
            glow_k = 1.0 - (dt_drop / 0.25)
            flash = _blend(_RGB_BG, _RGB_AMBER, glow_k * 0.28)
            _fill_rect(buf, size, size, 0, 0, size, size, flash)
            _stroke_rect(buf, size, size, 24, 24, size - 24, size - 24, _RGB_AMBER, thickness=max(2, sx(6)))

        # Hero USD & Tokens cards
        _fill_rect(buf, size, size, sx(64), sx(294), sx(524), sx(538), _RGB_PANEL)
        _stroke_rect(buf, size, size, sx(64), sx(294), sx(524), sx(538), _RGB_AMBER, thickness=max(1, sx(3)))
        _fill_rect(buf, size, size, sx(64), sx(294), sx(524), sx(304), _RGB_AMBER)

        _fill_rect(buf, size, size, sx(556), sx(294), sx(1016), sx(538), _RGB_PANEL)
        _stroke_rect(buf, size, size, sx(556), sx(294), sx(1016), sx(538), _RGB_GREEN, thickness=max(1, sx(3)))
        _fill_rect(buf, size, size, sx(556), sx(294), sx(1016), sx(304), _RGB_GREEN)

        # 3 counter cards
        card_specs = (
            (64, 360, _RGB_RED),
            (392, 688, _RGB_AMBER),
            (720, 1016, _RGB_RED),
        )
        for cx0, cx1, cc in card_specs:
            _fill_rect(buf, size, size, sx(cx0), sx(574), sx(cx1), sx(728), _RGB_PANEL_ALT)
            _stroke_rect(buf, size, size, sx(cx0), sx(574), sx(cx1), sx(728), _RGB_BORDER, thickness=max(1, sx(2)))
            _fill_rect(buf, size, size, sx(cx0), sx(574), sx(cx1), sx(582), cc)

        # Bottom summary strip with compact full-session sparkline
        _fill_rect(buf, size, size, sx(64), sx(764), sx(1016), sx(886), _RGB_PANEL)
        _stroke_rect(buf, size, size, sx(64), sx(764), sx(1016), sx(886), _RGB_BORDER, thickness=max(1, sx(2)))
        sp_x0, sp_x1 = sx(94), sx(412)
        sp_y0, sp_y1 = sx(792), sx(862)
        sp_w = max(1, sp_x1 - sp_x0)
        sp_h = max(1, sp_y1 - sp_y0)
        sp_step = max(1, sx(2))
        for cx in range(sp_x0, sp_x1, sp_step):
            ct = ((cx - sp_x0) / float(sp_w)) * timeline.silence_start_s
            val = _interpolate_tension(timeline, ct)
            top_y = sp_y1 - int(val * sp_h)
            col = _RGB_RED if val >= 0.72 else _RGB_AMBER
            _fill_rect(buf, size, size, cx, top_y, min(sp_x1, cx + sp_step), sp_y1, _blend(_RGB_BG, col, 0.35))
            _fill_rect(buf, size, size, cx, top_y, min(sp_x1, cx + sp_step), top_y + max(2, sx(3)), col)

        if draw_fallback_text:
            _draw_bitmap_text(buf, size, size, sx(190), sx(190), "SESSION PROTECTED", _RGB_TEXT, scale=max(1, sx(6)))
            _draw_bitmap_text(buf, size, size, sx(96), sx(390), f"${timeline.usd_saved:.2f}", _RGB_AMBER, scale=max(1, sx(7)))
            _draw_bitmap_text(buf, size, size, sx(588), sx(390), f"{timeline.tokens_saved:,}", _RGB_GREEN, scale=max(1, sx(6)))

    # Footer progress bar with surgical silence tick
    bar_x0, bar_x1 = sx(64), sx(1016)
    bar_y0, bar_y1 = sx(992), sx(1004)
    bar_w = max(1, bar_x1 - bar_x0)
    progress = min(1.0, max(0.0, t / max(0.01, timeline.duration_s)))
    sil_x0 = bar_x0 + int(bar_w * (timeline.silence_start_s / max(0.01, timeline.duration_s)))
    sil_x1 = bar_x0 + int(bar_w * (timeline.silence_end_s / max(0.01, timeline.duration_s)))
    _fill_rect(buf, size, size, bar_x0, bar_y0, bar_x1, bar_y1, _RGB_PANEL_ALT)
    _fill_rect(buf, size, size, bar_x0, bar_y0, bar_x0 + int(bar_w * progress), bar_y1, _RGB_AMBER)
    _fill_rect(buf, size, size, sil_x0, bar_y0 - sx(4), max(sil_x0 + 2, sil_x1), bar_y1 + sx(4), _RGB_RED)

    return bytes(buf)


def _select_display_events(events: tuple[CinemaEventPoint, ...], max_count: int = 18) -> tuple[CinemaEventPoint, ...]:
    """Cap rolling text overlay count so ffmpeg filtergraphs stay well below CLI limits."""
    if len(events) <= max_count:
        return events
    priority = [
        ev
        for ev in events
        if ev.action in ("blocked", "loop_killed", "budget_exceeded", "repaired")
        or ev.kind in ("ddmin_reduction", "canary_check", "memory_guard")
    ]
    chosen_ids = {ev.index for ev in priority[:max_count]}
    if len(chosen_ids) < max_count:
        for ev in events:
            if ev.index not in chosen_ids:
                chosen_ids.add(ev.index)
                if len(chosen_ids) >= max_count:
                    break
    return tuple(ev for ev in events if ev.index in chosen_ids)


def _build_drawtext_filter(
    timeline: CinemaTimeline,
    text_dir: Path,
    font_bold: Path,
    font_reg: Path,
    size: int,
    title: str,
) -> str:
    """Construct a safe ffmpeg drawtext filtergraph using UTF-8 textfiles and expansion=none."""
    fb = _escape_ff_path(font_bold)
    fr = _escape_ff_path(font_reg)
    scale = size / 1080.0

    def fs(px: int) -> int:
        return max(10, round(px * scale))

    def sp(px: int) -> int:
        return round(px * scale)

    filters: list[str] = []
    counter = 0

    def add_text(
        content: str,
        x: str | int,
        y: str | int,
        fontsize: int,
        color: tuple[int, int, int],
        *,
        bold: bool = True,
        t_start: float | None = None,
        t_end: float | None = None,
    ) -> None:
        nonlocal counter
        counter += 1
        tf_name = f"t{counter:03d}.txt"
        tf = text_dir / tf_name
        tf.write_text(content, encoding="utf-8", newline="")
        font = fb if bold else fr
        x_expr = str(x) if isinstance(x, str) else str(sp(x))
        y_expr = str(y) if isinstance(y, str) else str(sp(y))
        parts = [
            f"fontfile='{font}'",
            f"textfile='{tf_name}'",
            "expansion=none",
            f"fontsize={fs(fontsize)}",
            f"fontcolor={_rgb_to_hex(color)}",
            f"x={x_expr}",
            f"y={y_expr}",
        ]
        if t_start is not None and t_end is not None:
            parts.append(f"enable='between(t,{t_start:.4f},{t_end:.4f})'")
        filters.append("drawtext=" + ":".join(parts))

    # Persistent chrome (hidden during silence blackout)
    pre_sil = max(0.0, timeline.silence_start_s - 0.001)
    add_text(title, 100, 68, 30, _RGB_TEXT, bold=True, t_start=0.0, t_end=pre_sil)
    add_text(title, 100, 68, 30, _RGB_TEXT, bold=True, t_start=timeline.silence_end_s, t_end=timeline.duration_s + 1.0)
    add_text(f"SESSION {timeline.session_id.upper()}", 680, 74, 20, _RGB_MUTED, bold=False, t_start=0.0, t_end=timeline.intro_end_s - 0.001)
    add_text("LIVE INTERCEPT", 804, 74, 20, _RGB_AMBER, bold=True, t_start=timeline.intro_end_s, t_end=pre_sil)
    add_text("FINAL REPORT", 826, 74, 20, _RGB_GREEN, bold=True, t_start=timeline.silence_end_s, t_end=timeline.duration_s + 1.0)

    # Act I: Intro hook
    i_end = max(0.01, timeline.intro_end_s - 0.001)
    add_text(title, "(w-text_w)/2", 340, 74, _RGB_TEXT, bold=True, t_start=0.0, t_end=i_end)
    add_text("DETERMINISTIC AI AGENT GUARD", "(w-text_w)/2", 446, 30, _RGB_AMBER, bold=True, t_start=0.0, t_end=i_end)
    add_text(
        f"{len(timeline.events)} RECORDED EVENTS   |   0 EXTRA TOKENS   |   192 B DUAL-BLOOM",
        "(w-text_w)/2",
        696,
        22,
        _RGB_MUTED,
        bold=False,
        t_start=0.0,
        t_end=i_end,
    )

    # Act II: Escalation labels + rolling event segments
    add_text("USD SAVED", 96, 182, 20, _RGB_MUTED, bold=False, t_start=timeline.intro_end_s, t_end=pre_sil)
    add_text("TOKENS SAVED", 588, 182, 20, _RGB_MUTED, bold=False, t_start=timeline.intro_end_s, t_end=pre_sil)
    add_text("TENSION & INTERCEPT CURVE", 96, 360, 22, _RGB_MUTED, bold=True, t_start=timeline.intro_end_s, t_end=pre_sil)
    add_text("100%", 934, 392, 16, _RGB_MUTED, bold=False, t_start=timeline.intro_end_s, t_end=pre_sil)
    add_text("0%", 950, 672, 16, _RGB_MUTED, bold=False, t_start=timeline.intro_end_s, t_end=pre_sil)

    display_events = _select_display_events(timeline.events, max_count=18)
    if display_events:
        for idx, ev in enumerate(display_events):
            seg_start = ev.time_s
            seg_end = (
                display_events[idx + 1].time_s - 0.001
                if idx + 1 < len(display_events)
                else pre_sil
            )
            if seg_end <= seg_start:
                continue
            ev_color = _action_color(ev.action)
            add_text(f"${ev.cum_usd_saved:.2f}", 96, 218, 56, _RGB_AMBER, bold=True, t_start=seg_start, t_end=seg_end)
            add_text(
                f"SPENT ${ev.cum_usd_spent:.2f}",
                96,
                278,
                18,
                _RGB_MUTED,
                bold=False,
                t_start=seg_start,
                t_end=seg_end,
            )
            add_text(
                f"{ev.cum_tokens_saved:,} tok",
                588,
                218,
                50,
                _RGB_GREEN,
                bold=True,
                t_start=seg_start,
                t_end=seg_end,
            )
            add_text(
                f"QUOTA TURNS SAVED: {ev.cum_quota_turns_saved}",
                588,
                278,
                18,
                _RGB_MUTED,
                bold=False,
                t_start=seg_start,
                t_end=seg_end,
            )
            badge_text = ev.action.replace("_", " ").upper()
            add_text(
                f"{badge_text}  |  #{ev.seq}  {ev.target}",
                104,
                782,
                28,
                ev_color,
                bold=True,
                t_start=seg_start,
                t_end=seg_end,
            )
            add_text(
                _short_text(ev.summary, 58),
                104,
                832,
                21,
                _RGB_TEXT,
                bold=False,
                t_start=seg_start,
                t_end=seg_end,
            )
            add_text(
                f"KIND: {ev.kind}   |   SAVED ${ev.usd_saved:.2f}   |   +{ev.tokens_saved:,} tok",
                104,
                884,
                18,
                _RGB_MUTED,
                bold=False,
                t_start=seg_start,
                t_end=seg_end,
            )
    else:
        add_text("$0.00", 96, 218, 56, _RGB_AMBER, bold=True, t_start=timeline.intro_end_s, t_end=pre_sil)
        add_text("0 tok", 588, 218, 50, _RGB_GREEN, bold=True, t_start=timeline.intro_end_s, t_end=pre_sil)
        add_text("NO EVENTS RECORDED", 104, 816, 30, _RGB_MUTED, bold=True, t_start=timeline.intro_end_s, t_end=pre_sil)

    # Surgical silence caption
    add_text(
        f"{timeline.silence_duration_s:.2f}s SILENCE  |  FINAL LEDGER LOCK",
        "(w-text_w)/2",
        572,
        24,
        _RGB_MUTED,
        bold=True,
        t_start=timeline.silence_start_s,
        t_end=max(timeline.silence_start_s + 0.01, timeline.silence_end_s - 0.001),
    )

    # Act III: Final impact scoreboard
    d_start = timeline.silence_end_s
    d_end = timeline.duration_s + 1.0
    total_usd = timeline.usd_saved + timeline.usd_spent
    avoided_pct = (timeline.usd_saved / total_usd * 100.0) if total_usd > 0 else 0.0

    add_text("SESSION PROTECTED", "(w-text_w)/2", 164, 62, _RGB_TEXT, bold=True, t_start=d_start, t_end=d_end)
    add_text(
        "DETERMINISTIC ENFORCEMENT  |  ZERO EXTRA LLM TOKENS",
        "(w-text_w)/2",
        238,
        22,
        _RGB_AMBER,
        bold=True,
        t_start=d_start,
        t_end=d_end,
    )

    add_text("USD SAVED", 96, 330, 22, _RGB_MUTED, bold=True, t_start=d_start, t_end=d_end)
    add_text(f"${timeline.usd_saved:.2f}", 96, 378, 76, _RGB_AMBER, bold=True, t_start=d_start, t_end=d_end)
    add_text(
        f"SPENT ${timeline.usd_spent:.2f}  |  {avoided_pct:.1f}% AVOIDED",
        96,
        482,
        20,
        _RGB_MUTED,
        bold=False,
        t_start=d_start,
        t_end=d_end,
    )

    add_text("TOKENS SAVED", 588, 330, 22, _RGB_MUTED, bold=True, t_start=d_start, t_end=d_end)
    add_text(f"{timeline.tokens_saved:,}", 588, 386, 68, _RGB_GREEN, bold=True, t_start=d_start, t_end=d_end)
    add_text(
        f"{timeline.quota_turns_saved} QUOTA TURNS SAVED",
        588,
        482,
        20,
        _RGB_MUTED,
        bold=False,
        t_start=d_start,
        t_end=d_end,
    )

    # 3 mini-counter cards
    add_text("BLOCKED", 104, 606, 20, _RGB_MUTED, bold=True, t_start=d_start, t_end=d_end)
    add_text(str(timeline.blocked_count), 104, 646, 56, _RGB_RED, bold=True, t_start=d_start, t_end=d_end)
    add_text("REPAIRED", 432, 606, 20, _RGB_MUTED, bold=True, t_start=d_start, t_end=d_end)
    add_text(str(timeline.repaired_count), 432, 646, 56, _RGB_AMBER, bold=True, t_start=d_start, t_end=d_end)
    add_text("LOOPS KILLED", 756, 606, 20, _RGB_MUTED, bold=True, t_start=d_start, t_end=d_end)
    add_text(str(timeline.loops_killed), 756, 646, 56, _RGB_RED, bold=True, t_start=d_start, t_end=d_end)

    # Bottom technical highlights
    line_a = timeline.ddmin_label or f"MEMORY SHIELD: {timeline.memory_blocked_count} BLOCKED"
    line_b = timeline.canary_label or f"EVENTS USED: {len(timeline.events)}"
    line_c = "192 B DUAL-BLOOM  |  48 KHZ STEREO  |  OFFLINE CPU"
    add_text(line_a, 444, 782, 24, _RGB_TEXT, bold=True, t_start=d_start, t_end=d_end)
    add_text(line_b, 444, 818, 22, _RGB_GREEN, bold=True, t_start=d_start, t_end=d_end)
    add_text(line_c, 444, 850, 17, _RGB_MUTED, bold=False, t_start=d_start, t_end=d_end)

    add_text(
        "AGENT BLACKBOX v0.4.0  |  ZERO TELEMETRY  |  OFFLINE REPLAY",
        "(w-text_w)/2",
        926,
        20,
        _RGB_MUTED,
        bold=False,
        t_start=d_start,
        t_end=d_end,
    )

    return "[0:v]" + ",".join(filters) + "[vout]"


def render_cinema_mp4(
    jsonl_path: str | Path,
    out_mp4_path: str | Path,
    *,
    duration_s: float = DEFAULT_CINEMA_DURATION_S,
    fps: int = DEFAULT_CINEMA_FPS,
    size: int = DEFAULT_CINEMA_SIZE,
    silence_duration_s: float = DEFAULT_SILENCE_DURATION_S,
    title: str = "AGENT BLACKBOX",
    latest_session_only: bool = True,
) -> dict[str, Any]:
    """Render a 1080x1080 24 fps H.264/AAC MP4 cinema replay from a blackbox JSONL file.

    Uses ``ffmpeg`` via a safe argument list (never ``shell=True``).
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found in PATH; install ffmpeg to use --cinema")
    if isinstance(size, bool) or not isinstance(size, int) or size < 240 or size % 2 != 0:
        raise ValueError("size must be an even integer >= 240")

    src = Path(jsonl_path)
    if not src.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {src}")

    events = load_events_from_jsonl(src)
    timeline = build_cinema_timeline(
        events,
        duration_s=duration_s,
        fps=fps,
        silence_duration_s=silence_duration_s,
        latest_session_only=latest_session_only,
    )

    out_path = Path(out_mp4_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_path.with_name(f".{out_path.stem}.tmp.{os.getpid()}.mp4")

    font_bold = _find_system_font(bold=True)
    font_reg = _find_system_font(bold=False) or font_bold
    use_drawtext = font_bold is not None and font_reg is not None

    with tempfile.TemporaryDirectory(prefix="bb_cinema_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str).resolve()
        wav_path = tmp_dir / "cinema_audio.wav"
        synthesize_cinema_audio(timeline, wav_path, sample_rate=DEFAULT_SAMPLE_RATE)

        cmd: list[str] = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{size}x{size}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-i",
            str(wav_path),
        ]

        if use_drawtext and font_bold is not None and font_reg is not None:
            graph = _build_drawtext_filter(
                timeline,
                tmp_dir,
                font_bold,
                font_reg,
                size,
                title,
            )
            if len(graph) > 12_000:
                script_path = tmp_dir / "graph.ffscript"
                script_path.write_text(graph, encoding="utf-8", newline="")
                cmd.extend(["-/filter_complex", script_path.name, "-map", "[vout]", "-map", "1:a:0"])
            else:
                cmd.extend(["-filter_complex", graph, "-map", "[vout]", "-map", "1:a:0"])
        else:
            cmd.extend(["-map", "0:v:0", "-map", "1:a:0"])

        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(fps),
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                str(DEFAULT_SAMPLE_RATE),
                "-movflags",
                "+faststart",
                "-t",
                f"{timeline.duration_s:.3f}",
                str(tmp_mp4),
            ]
        )

        base_canvas = _build_base_canvas(size)
        stderr_chunks: list[bytes] = []
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            cwd=str(tmp_dir),
            shell=False,
        )

        def _drain_stderr() -> None:
            if proc.stderr is not None:
                stderr_chunks.append(proc.stderr.read())

        reader = threading.Thread(target=_drain_stderr, daemon=True)
        reader.start()

        try:
            assert proc.stdin is not None
            for frame_idx in range(timeline.total_frames):
                t = frame_idx / float(fps)
                rgb = _render_frame_rgb24(
                    timeline,
                    base_canvas,
                    t,
                    size,
                    draw_fallback_text=(not use_drawtext),
                    title=title,
                )
                proc.stdin.write(rgb)
            proc.stdin.close()
        except BrokenPipeError:
            pass
        finally:
            try:
                ret = proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
                tmp_mp4.unlink(missing_ok=True)
                raise RuntimeError("ffmpeg encoding timed out after 120s") from None
            finally:
                reader.join(timeout=5)
                if proc.stderr is not None:
                    proc.stderr.close()

        if ret != 0 or not tmp_mp4.is_file():
            err_text = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
            tmp_mp4.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg failed (exit {ret}): {err_text or 'unknown error'}")

        os.replace(tmp_mp4, out_path)

    return {
        "output_path": str(out_path.resolve()),
        "duration_s": timeline.duration_s,
        "fps": fps,
        "frames": timeline.total_frames,
        "width": size,
        "height": size,
        "size_bytes": out_path.stat().st_size,
        "events_used": len(timeline.events),
        "silence_start_s": timeline.silence_start_s,
        "silence_duration_s": timeline.silence_duration_s,
        "usd_saved": timeline.usd_saved,
        "tokens_saved": timeline.tokens_saved,
        "audio_sample_rate": DEFAULT_SAMPLE_RATE,
        "text_renderer": "ffmpeg_drawtext" if use_drawtext else "embedded_bitmap_5x7",
    }
