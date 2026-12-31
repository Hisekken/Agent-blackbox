"""Agent Blackbox: deterministic guard, zero-token JSON shield, and replay recorder."""

from .core import AgentBlackbox, BlackboxConfig, TurnVerdict
from .firewall import ToolBlockedError
from .watchdog import BudgetExceededError, LoopDetectedError

__all__ = [
    "AgentBlackbox",
    "BlackboxConfig",
    "BudgetExceededError",
    "LoopDetectedError",
    "ToolBlockedError",
    "TurnVerdict",
]

__version__ = "0.2.0"
