"""Agent Blackbox: deterministic guard, zero-token JSON shield, and replay recorder."""

from .cinema_export import (
    CinemaEventPoint,
    CinemaTimeline,
    build_cinema_timeline,
    render_cinema_mp4,
    synthesize_cinema_audio,
)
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
from .spinal_reflex import ReflexConfig, ReflexDecision, SpinalReflex
from .watchdog import BudgetExceededError, LoopDetectedError

__all__ = [
    "AgentBlackbox",
    "BlackboxConfig",
    "BudgetExceededError",
    "CanaryReport",
    "CanaryResult",
    "CanarySpec",
    "CinemaEventPoint",
    "CinemaTimeline",
    "DeltaDebugger",
    "DualBloom192B",
    "EndpointConfig",
    "LocalFirstRouter",
    "LoopDetectedError",
    "MemoryDecision",
    "MemoryShield",
    "ReductionResult",
    "ReflexConfig",
    "ReflexDecision",
    "RouteResult",
    "SpinalReflex",
    "ToolBlockedError",
    "TurnVerdict",
    "build_cinema_timeline",
    "build_default_canaries",
    "reduce_lines",
    "reduce_text",
    "render_cinema_mp4",
    "run_canary_healthcheck",
    "synthesize_cinema_audio",
]

__version__ = "0.5.0"
