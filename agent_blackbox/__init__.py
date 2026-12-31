"""Agent Blackbox: deterministic guard, zero-token JSON shield, and replay recorder."""

from .core import AgentBlackbox, BlackboxConfig, TurnVerdict
from .ddmin_reducer import DeltaDebugger, ReductionResult, reduce_lines, reduce_text
from .firewall import ToolBlockedError
from .mcp_canaries import (
    CanaryReport,
    CanaryResult,
    CanarySpec,
    build_default_canaries,
    run_canary_healthcheck,
)
from .spinal_reflex import ReflexConfig, ReflexDecision, SpinalReflex
from .watchdog import BudgetExceededError, LoopDetectedError

__all__ = [
    "AgentBlackbox",
    "BlackboxConfig",
    "BudgetExceededError",
    "CanaryReport",
    "CanaryResult",
    "CanarySpec",
    "DeltaDebugger",
    "LoopDetectedError",
    "ReductionResult",
    "ReflexConfig",
    "ReflexDecision",
    "SpinalReflex",
    "ToolBlockedError",
    "TurnVerdict",
    "build_default_canaries",
    "reduce_lines",
    "reduce_text",
    "run_canary_healthcheck",
]

__version__ = "0.3.0"
