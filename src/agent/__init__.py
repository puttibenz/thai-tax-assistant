"""Agent Module for ThaiTax Assistant.

Provides Vanilla Agent Loop, Tool Parser, and Deterministic Legal/Tax Tools.
"""

from src.agent.guardrails import (
    CITATION_FAIL_REFUSAL_MESSAGE,
    LEGAL_DISCLAIMER,
    OOS_REFUSAL_MESSAGE,
    GuardrailResult,
    clean_and_append_disclaimer,
    is_true_refusal,
    post_check_answer,
    pre_check_query,
    sanitize_tool_payload,
)
from src.agent.loop import AGENT_SYSTEM_PROMPT, AgentLoop, parse_tool_call
from src.agent.tools import TaxTools, calculate_tax

__all__ = [
    "AGENT_SYSTEM_PROMPT",
    "CITATION_FAIL_REFUSAL_MESSAGE",
    "LEGAL_DISCLAIMER",
    "OOS_REFUSAL_MESSAGE",
    "AgentLoop",
    "GuardrailResult",
    "TaxTools",
    "calculate_tax",
    "clean_and_append_disclaimer",
    "is_true_refusal",
    "parse_tool_call",
    "post_check_answer",
    "pre_check_query",
    "sanitize_tool_payload",
]
