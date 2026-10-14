"""Agent Module for ThaiTax Assistant.

Provides Vanilla Agent Loop, Tool Parser, and Deterministic Legal/Tax Tools.
"""

from src.agent.loop import AGENT_SYSTEM_PROMPT, AgentLoop, parse_tool_call
from src.agent.tools import TaxTools, calculate_tax

__all__ = [
    "AGENT_SYSTEM_PROMPT",
    "AgentLoop",
    "TaxTools",
    "calculate_tax",
    "parse_tool_call",
]
