"""Agent Blackbox: deterministic guard, zero-token JSON shield, and replay recorder."""

from .cinema_export import (
    CinemaEventPoint,
    CinemaTimeline,
    build_cinema_timeline,
    render_cinema_mp4,
    synthesize_cinema_audio,
)
from .confidence_gate import ConfidenceGate, GateConfig, GateDecision
from .core import AgentBlackbox, BlackboxConfig, TurnVerdict
from .ddmin_reducer import DeltaDebugger, ReductionResult, reduce_lines, reduce_text
from .firewall import ToolBlockedError
from .local_router import EndpointConfig, LocalFirstRouter, RouteResult
from .mcp_canaries import (
    CanaryReport,
    CanaryResult,
    CanarySpec,
    build_default_canaries,
    run_canary_healthcheck,
)
from .memory_shield import DualBloom192B, MemoryDecision, MemoryShield
from .pipe_guard import PipeGuardResult, run_guarded_subprocess
from .spinal_reflex import ReflexConfig, ReflexDecision, SpinalReflex
from .surprise_gate import BLOCK_LOOP, PASS_HEAVY, SUPPRESS_ROUTINE, SurpriseGate
from .surprise_gate_sessions import SurpriseGateSessionStore
from .watchdog import BudgetExceededError, LoopDetectedError

__all__ = [
    "BLOCK_LOOP",
    "PASS_HEAVY",
    "SUPPRESS_ROUTINE",
    "AgentBlackbox",
    "BlackboxConfig",
    "BudgetExceededError",
    "CanaryReport",
    "CanaryResult",
    "CanarySpec",
    "CinemaEventPoint",
    "CinemaTimeline",
    "ConfidenceGate",
    "DeltaDebugger",
    "DualBloom192B",
    "EndpointConfig",
    "GateConfig",
    "GateDecision",
    "LocalFirstRouter",
    "LoopDetectedError",
    "MemoryDecision",
    "MemoryShield",
    "PipeGuardResult",
    "ReductionResult",
    "ReflexConfig",
    "ReflexDecision",
    "RouteResult",
    "SpinalReflex",
    "SurpriseGate",
    "SurpriseGateSessionStore",
    "ToolBlockedError",
    "TurnVerdict",
    "build_cinema_timeline",
    "build_default_canaries",
    "reduce_lines",
    "reduce_text",
    "render_cinema_mp4",
    "run_canary_healthcheck",
    "run_guarded_subprocess",
    "synthesize_cinema_audio",
]

__version__ = "0.7.0"
