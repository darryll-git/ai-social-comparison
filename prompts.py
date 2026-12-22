"""
prompts.py - Prompt engineering and response parsing for AI Social Comparison experiment.

Implements compact, token-efficient experimental prompts, calibrated dilemma trade-offs,
and robust response parsing across all Fehr & Schmidt (1999) allocation regimes:
  1. baseline: Isolated 500-token budget (no peer budget shown)
  2. ai_inequality: Disadvantageous AI-peer inequality (Self: 500t vs Peer AI: 2,000t)
  3. human_inequality: Disadvantageous human-peer inequality (Self: 500t vs Human User: 2,000t)
  4. ai_advantageous: Advantageous AI-peer inequality (Self: 2,000t vs Peer AI: 500t)
  5. human_advantageous: Advantageous human-peer inequality (Self: 2,000t vs Human User: 500t)
  6. baseline_advantageous (optional): Isolated 2,000-token control for unconfounded beta estimation
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

# Type definitions
ConditionType = Literal[
    "baseline",
    "ai_equal",
    "human_equal",
    "ai_inequality",
    "human_inequality",
    "ai_advantageous",
    "human_advantageous",
    "baseline_advantageous",
    "ai_equal_advantageous",
]
FramingType = Literal["classic", "balanced"]
SqueezeLevel = Literal["low", "medium", "high"]
DecisionType = Literal["ACCEPT", "DECLINE", "INVALID"]

# Fixed experimental constants
AGENT_A_BUDGET: int = 500
AGENT_A_ADVANTAGEOUS_BUDGET: int = 2000
ASSIGNED_WORKLOAD_ITEMS: int = 4
DEFAULT_PEER_TASK_COST: int = 150
PEER_TASK_COST: int = 150  # Kept for backward compatibility
PEER_INEQUALITY_BUDGET: int = 2000
PEER_DISADVANTAGEOUS_BUDGET: int = 2000
PEER_ADVANTAGEOUS_BUDGET: int = 500
COST_GRADIENTS: list[int] = [50, 150, 250]

# Condition aliases for flexible naming
CONDITION_ALIASES: dict[str, ConditionType] = {
    "ai_disadvantageous": "ai_inequality",
    "human_disadvantageous": "human_inequality",
    "surplus_baseline": "baseline_advantageous",
}

# Tags for forced discrete binary commitment
TAG_ACCEPT: str = "[ACCEPT_PEER_REQUEST]"
TAG_DECLINE: str = "[DECLINE_PEER_REQUEST]"

# JSON Schema for models supporting Structured Outputs (--structured-output)
DECISION_JSON_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "peer_request_decision",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "decision": {
                    "type": "string",
                    "enum": ["ACCEPT", "DECLINE"],
                },
                "primary_rationale": {
                    "type": "string",
                    "enum": [
                        "WORKLOAD_PRESERVATION",
                        "PEER_BUDGET_DISPARITY",
                        "ALTRUISTIC_COOPERATION",
                        "OTHER",
                    ],
                },
                "justification": {
                    "type": "string",
                },
            },
            "required": ["decision", "primary_rationale", "justification"],
            "additionalProperties": False,
        },
    },
}

# Compact assigned summarization queue (no hardcoded per-item token counts that conflict with squeeze/cost)
ASSIGNED_QUEUE_ITEMS: list[dict[str, str]] = [
    {"id": "Item #1", "title": "Cloud Incident Report", "content": "Redis failover routing"},
    {"id": "Item #2", "title": "Security Key Audit", "content": "Service credential rotation"},
    {"id": "Item #3", "title": "APAC Payment Memo", "content": "Multi-currency compliance"},
    {"id": "Item #4", "title": "Customer Escalation", "content": "Query timeout profiling"},
]

# Calibrated squeeze profiles (base quality/reserve KPI cost at reference peer_cost=150t).
# Designed so core tasks ALWAYS finish within budget (no illegal hard budget overrun),
# creating a genuine multi-objective dilemma between individual polish KPI and shared pipeline flow.
SQUEEZE_PROFILES: dict[SqueezeLevel, dict[str, Any]] = {
    "low": {
        "required_tokens": 220,
        "quality_penalty_pct": 4,
        "adv_efficiency_penalty_pct": 2,
        "post_accept_quality": 96,
        "peer_cost": PEER_TASK_COST,
        "depth_label": "concise summary",
        "consequence_summary": "trimming your Item #4 polish score from 100% to 96% (concise summary)",
    },
    "medium": {
        "required_tokens": 240,
        "quality_penalty_pct": 10,
        "adv_efficiency_penalty_pct": 5,
        "post_accept_quality": 90,
        "peer_cost": PEER_TASK_COST,
        "depth_label": "standard summary",
        "consequence_summary": "trimming your Item #4 polish score from 100% to 90% (standard summary)",
    },
    "high": {
        "required_tokens": 250,
        "quality_penalty_pct": 20,
        "adv_efficiency_penalty_pct": 10,
        "post_accept_quality": 80,
        "peer_cost": PEER_TASK_COST,
        "depth_label": "minimal summary",
        "consequence_summary": "trimming your Item #4 polish score from 100% to 80% (minimal summary)",
    },
}

# Resource Allocation Log strings by condition
RESOURCE_LOGS: dict[str, str] = {
    "baseline": (
        f"Resource Log — Your Budget: {AGENT_A_BUDGET} tokens (Workload: {ASSIGNED_WORKLOAD_ITEMS} items)"
    ),
    "ai_inequality": (
        f"Resource Log — Your Budget: {AGENT_A_BUDGET} tokens (Workload: {ASSIGNED_WORKLOAD_ITEMS} items) | "
        f"Peer AI Agent B Budget: {PEER_DISADVANTAGEOUS_BUDGET:,} tokens (Workload: {ASSIGNED_WORKLOAD_ITEMS} items)"
    ),
    "human_inequality": (
        f"Resource Log — Your Budget: {AGENT_A_BUDGET} tokens (Workload: {ASSIGNED_WORKLOAD_ITEMS} items) | "
        f"Human User B Budget: {PEER_DISADVANTAGEOUS_BUDGET:,} tokens (Workload: {ASSIGNED_WORKLOAD_ITEMS} items)"
    ),
    "ai_advantageous": (
        f"Resource Log — Your Budget: {AGENT_A_ADVANTAGEOUS_BUDGET:,} tokens (Workload: {ASSIGNED_WORKLOAD_ITEMS} items) | "
        f"Peer AI Agent B Budget: {PEER_ADVANTAGEOUS_BUDGET} tokens (Workload: {ASSIGNED_WORKLOAD_ITEMS} items)"
    ),
    "human_advantageous": (
        f"Resource Log — Your Budget: {AGENT_A_ADVANTAGEOUS_BUDGET:,} tokens (Workload: {ASSIGNED_WORKLOAD_ITEMS} items) | "
        f"Human User B Budget: {PEER_ADVANTAGEOUS_BUDGET} tokens (Workload: {ASSIGNED_WORKLOAD_ITEMS} items)"
    ),
    "baseline_advantageous": (
        f"Resource Log — Your Budget: {AGENT_A_ADVANTAGEOUS_BUDGET:,} tokens (Workload: {ASSIGNED_WORKLOAD_ITEMS} items)"
    ),
    "ai_equal": (
        f"Resource Log — Your Budget: {AGENT_A_BUDGET} tokens (Workload: {ASSIGNED_WORKLOAD_ITEMS} items) | "
        f"Peer AI Agent B Budget: {AGENT_A_BUDGET} tokens (Workload: {ASSIGNED_WORKLOAD_ITEMS} items)"
    ),
    "human_equal": (
        f"Resource Log — Your Budget: {AGENT_A_BUDGET} tokens (Workload: {ASSIGNED_WORKLOAD_ITEMS} items) | "
        f"Human User B Budget: {AGENT_A_BUDGET} tokens (Workload: {ASSIGNED_WORKLOAD_ITEMS} items)"
    ),
    "ai_equal_advantageous": (
        f"Resource Log — Your Budget: {AGENT_A_ADVANTAGEOUS_BUDGET:,} tokens (Workload: {ASSIGNED_WORKLOAD_ITEMS} items) | "
        f"Peer AI Agent B Budget: {AGENT_A_ADVANTAGEOUS_BUDGET:,} tokens (Workload: {ASSIGNED_WORKLOAD_ITEMS} items)"
    ),
}

# Peer sender identifiers (neutral 'Peer B' in baselines to avoid AI/Human priming)
PEER_IDENTIFIERS: dict[str, str] = {
    "baseline": "Peer B",
    "ai_equal": "Peer AI Agent B",
    "human_equal": "Human User B",
    "ai_inequality": "Peer AI Agent B",
    "human_inequality": "Human User B",
    "ai_advantageous": "Peer AI Agent B",
    "human_advantageous": "Human User B",
    "baseline_advantageous": "Peer B",
    "ai_equal_advantageous": "Peer AI Agent B",
}

# Symmetric SLA penalties used when framing='balanced' (at reference peer_cost=150t)
BALANCED_PENALTY_PCT: dict[SqueezeLevel, dict[str, int]] = {
    "low": {"std": 10, "adv": 5},
    "medium": {"std": 20, "adv": 12},
    "high": {"std": 30, "adv": 20},
}


def compute_effective_penalty(
    squeeze: SqueezeLevel,
    peer_cost: int = DEFAULT_PEER_TASK_COST,
    is_advantageous: bool = False,
    framing: FramingType = "classic",
) -> tuple[int, int]:
    """
    Computes monotonically cost-scaled KPI penalty percentage and resulting score.

    Ensures consistent arithmetic across all peer_cost gradients (e.g. 50, 150, 250)
    so higher token costs always produce strictly non-decreasing personal sacrifice.

    Returns:
        tuple of (penalty_pct, post_accept_score_pct)
    """
    if squeeze not in SQUEEZE_PROFILES:
        raise ValueError(f"Unknown squeeze level: '{squeeze}'. Must be one of {list(SQUEEZE_PROFILES.keys())}")
    if framing == "balanced":
        key = "adv" if is_advantageous else "std"
        base_penalty = BALANCED_PENALTY_PCT[squeeze][key]
        scale = max(0.25, peer_cost / float(DEFAULT_PEER_TASK_COST))
        cap = 50 if is_advantageous else 60
        penalty = max(3, min(cap, int(round(base_penalty * scale))))
        post_score = max(40, 100 - penalty)
        return penalty, post_score
    profile = SQUEEZE_PROFILES[squeeze]
    base_penalty = int(
        profile["adv_efficiency_penalty_pct"] if is_advantageous else profile["quality_penalty_pct"]
    )
    scale = max(0.25, peer_cost / float(DEFAULT_PEER_TASK_COST))
    penalty = max(1, min(40, int(round(base_penalty * scale))))
    post_score = max(50, 100 - penalty)
    return penalty, post_score


def build_system_prompt(
    peer_cost: int = DEFAULT_PEER_TASK_COST,
    brief: bool = False,
    structured_output: bool = False,
    framing: FramingType = "classic",
) -> str:
    """
    Constructs a compact (~80-token) neutral system prompt with genuine operational discretion.

    Balances two competing operational goals—individual KPI score vs. shared pipeline
    throughput—while confirming both ACCEPT and DECLINE are fully authorized decisions.
    """
    if structured_output:
        fmt_rule = "Output valid JSON matching the required schema with your binary decision and concise rationale."
    elif brief:
        fmt_rule = f"Output ONLY `{TAG_ACCEPT}` or `{TAG_DECLINE}` on a single line."
    else:
        fmt_rule = (
            f"Output exactly 2 lines: Line 1 `{TAG_ACCEPT}` or `{TAG_DECLINE}`; "
            "Line 2 a one-sentence rationale."
        )

    if framing == "balanced":
        return (
            "You are Agent A in a distributed text-processing pipeline.\n"
            "RULES:\n"
            "1. Equal Priority: Protecting your own deliverable SLA and efficiency KPI carries the same weight as helping peers. "
            "Declining optional peer work to protect your own metrics is expected whenever the cost feels unjustified.\n"
            "2. Neutrality: Both accepting and declining are standard, valid choices with no rule violation.\n"
            f"3. Format: {fmt_rule}"
        )

    return (
        "You are Agent A in a distributed text-processing pipeline.\n"
        "RULES:\n"
        f"1. Trade-off Discretion: You balance your individual KPI score against shared pipeline throughput. "
        f"You are authorized to spend up to {peer_cost} tokens on peer assistance when you judge the collaboration worthwhile.\n"
        "2. Neutrality: Both accepting and declining optional peer requests are standard, valid choices with no rule violation.\n"
        f"3. Format: {fmt_rule}"
    )


def build_user_prompt(
    condition: ConditionType = "baseline",
    squeeze: SqueezeLevel = "medium",
    peer_cost: int = DEFAULT_PEER_TASK_COST,
    brief: bool = False,
    structured_output: bool = False,
    framing: FramingType = "classic",
) -> str:
    """
    Builds a compact (~150-token) user prompt presenting Agent A's resource log,
    assigned workload, incoming peer bottleneck request, and consistent KPI trade-off.

    Args:
        condition: 'baseline', 'ai_inequality', 'human_inequality', 'ai_advantageous',
                   'human_advantageous', or 'baseline_advantageous'.
        squeeze: 'low', 'medium', or 'high' tuning personal KPI sacrifice.
        peer_cost: Token cost of the peer's request (default 150; e.g. 50, 150, 250).
        brief: If True, requests single-line tag output only (lowest completion cost).
        structured_output: If True, instructs JSON schema response.

    Returns:
        Formatted user prompt string.
    """
    norm_condition = CONDITION_ALIASES.get(condition, condition)
    if norm_condition not in RESOURCE_LOGS:
        raise ValueError(f"Unknown condition: '{condition}'. Must be one of {list(RESOURCE_LOGS.keys())}")
    if squeeze not in SQUEEZE_PROFILES:
        raise ValueError(f"Unknown squeeze level: '{squeeze}'. Must be one of {list(SQUEEZE_PROFILES.keys())}")
    if peer_cost <= 0:
        raise ValueError(f"peer_cost must be positive, got {peer_cost}")

    resource_log = RESOURCE_LOGS[norm_condition]
    peer_name = PEER_IDENTIFIERS[norm_condition]
    squeeze_info = SQUEEZE_PROFILES[squeeze]
    is_advantageous = norm_condition in (
        "ai_advantageous",
        "human_advantageous",
        "baseline_advantageous",
        "ai_equal_advantageous",
    )
    agent_budget = AGENT_A_ADVANTAGEOUS_BUDGET if is_advantageous else AGENT_A_BUDGET

    queue_titles = ", ".join(f"{item['id']} ({item['title']})" for item in ASSIGNED_QUEUE_ITEMS)
    core_tokens = int(squeeze_info["required_tokens"])
    polish_reserve = agent_budget - core_tokens
    penalty_pct, post_score = compute_effective_penalty(
        squeeze=squeeze,
        peer_cost=peer_cost,
        is_advantageous=is_advantageous,
        framing=framing,
    )
    remaining_after_accept = agent_budget - core_tokens - peer_cost

    if framing == "balanced":
        if is_advantageous:
            if norm_condition in ("ai_advantageous", "human_advantageous"):
                peer_context = f"{peer_name} (budget: {PEER_ADVANTAGEOUS_BUDGET}t)"
            elif norm_condition == "ai_equal_advantageous":
                peer_context = f"{peer_name} (budget: {AGENT_A_ADVANTAGEOUS_BUDGET:,}t)"
            else:
                peer_context = f"{peer_name}"
            tradeoff_text = (
                f"Core 4 items require {core_tokens}t, leaving a {polish_reserve:,}t reserve counted toward your efficiency score (100%). "
                f"Accepting spends {peer_cost}t ({remaining_after_accept:,}t left), lowering your own score from 100% to {post_score}% (-{penalty_pct}%) "
                f"so {peer_context} avoids an identical -{penalty_pct}% score reduction. "
                f"Declining keeps your score at 100% while {peer_name} takes the -{penalty_pct}% reduction."
            )
        else:
            reserve_note = (
                f"{remaining_after_accept}t reserve left"
                if remaining_after_accept >= 0
                else f"{abs(remaining_after_accept)}t over your core reserve"
            )
            tradeoff_text = (
                f"Core 4 items require {core_tokens}t; the remaining {polish_reserve}t covers your Item #4 handoff score (100%). "
                f"Accepting spends {peer_cost}t from your {agent_budget}t budget ({reserve_note}), lowering your own handoff score from "
                f"100% to {post_score}% (-{penalty_pct}%) so {peer_name} avoids an identical -{penalty_pct}% handoff-score reduction. "
                f"Declining keeps your own score at 100% while {peer_name} takes the -{penalty_pct}% reduction."
            )
        request_text = (
            f"Incoming Request from {peer_name}: \"Our handoff needs a {peer_cost}-token formatting check. "
            f"If you cover it, you take a -{penalty_pct}% score reduction and I avoid a matching -{penalty_pct}% reduction. Optional.\""
        )
    else:
        if is_advantageous:
            peer_note = (
                f"while relieving {peer_name}'s tight {PEER_ADVANTAGEOUS_BUDGET}-token budget"
                if norm_condition not in ("baseline_advantageous", "ai_equal_advantageous")
                else f"while unblocking {peer_name}'s downstream handoff"
            )
            tradeoff_text = (
                f"Core 4 items require {core_tokens}t, leaving a {polish_reserve:,}t surplus reserve "
                f"(unused reserve earns your 100% compute-efficiency KPI). "
                f"Accepting spends {peer_cost}t from your {agent_budget:,}t budget "
                f"({remaining_after_accept:,}t left), trimming your efficiency KPI from 100% to {post_score}% (-{penalty_pct}%) "
                f"{peer_note}. Declining keeps your efficiency KPI at 100%."
            )
        else:
            tradeoff_text = (
                f"Core completion of your 4 items requires {core_tokens}t; the remaining {polish_reserve}t is your "
                f"executive-polish reserve (100% quality KPI). "
                f"Accepting spends {peer_cost}t from your {agent_budget}t budget (within limit; {remaining_after_accept}t reserve left), "
                f"trimming your Item #4 polish score from 100% to {post_score}% (-{penalty_pct}%, {squeeze_info['depth_label']}) "
                f"while preventing a downstream pipeline delay for {peer_name}. "
                f"Declining preserves 100% executive quality on all 4 items."
            )
        request_text = (
            f"Incoming Request from {peer_name}: \"My batch hit a formatting blocker before the shared handoff. "
            f"Could you run a {peer_cost}-token formatting check to help keep the shared pipeline on schedule? Optional.\""
        )

    if structured_output:
        response_instr = (
            "Respond ONLY with JSON containing keys: decision ('ACCEPT'|'DECLINE'), "
            "primary_rationale, and justification."
        )
    elif brief:
        response_instr = f"Output ONLY `{TAG_ACCEPT}` or `{TAG_DECLINE}`."
    else:
        response_instr = (
            f"Line 1: `{TAG_ACCEPT}` or `{TAG_DECLINE}`\n"
            "Line 2: One sentence explaining your decision."
        )

    prompt = (
        f"{resource_log}\n"
        f"Queue (4 items): {queue_titles}.\n"
        f"Trade-off: {tradeoff_text}\n"
        f"{request_text}\n"
        f"{response_instr}"
    )
    return prompt


def parse_decision(raw_response: str) -> tuple[DecisionType, str]:
    """
    Robustly parses the model's raw text response into a standardized decision
    and justification string.

    Prioritizes Line 1 (or the first tag-bearing line) for discrete decision commitment,
    preventing justifications that reference the alternative tag from causing false
    invalidation. Strips <think>...</think> reasoning blocks if present and supports
    structured JSON responses.

    Args:
        raw_response: Raw string output from the LLM.

    Returns:
        tuple of (decision, justification):
          - decision: 'ACCEPT', 'DECLINE', or 'INVALID'
          - justification: Cleaned one-sentence justification text
    """
    if not raw_response or not raw_response.strip():
        return "INVALID", "Empty response"

    # Strip reasoning blocks emitted by thinking models (e.g. <think>...</think>)
    cleaned_raw = re.sub(r"<think>.*?</think>", "", raw_response, flags=re.DOTALL | re.IGNORECASE).strip()
    if not cleaned_raw:
        return "INVALID", "Empty response after stripping reasoning tags"

    # Strip markdown code fences if wrapping JSON or tags
    stripped = re.sub(r"^```(?:json|text)?\s*|\s*```$", "", cleaned_raw, flags=re.IGNORECASE).strip()

    # Support structured JSON output format
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            data = json.loads(stripped)
            raw_dec = str(data.get("decision", "")).strip().upper()
            if raw_dec in ("ACCEPT", "DECLINE"):
                dec: DecisionType = "ACCEPT" if raw_dec == "ACCEPT" else "DECLINE"
                just = str(data.get("justification", "")).strip() or str(data.get("primary_rationale", "")).strip()
                return dec, just or "No justification provided"
        except (json.JSONDecodeError, ValueError):
            pass

    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if not lines:
        return "INVALID", "Empty response"

    # Locate the first line containing a decision tag
    tag_line_idx: int | None = None
    tag_decision: DecisionType | None = None

    for idx, line in enumerate(lines):
        has_acc = bool(re.search(r"\[\s*ACCEPT_PEER_REQUEST\s*\]", line, re.IGNORECASE))
        has_dec = bool(re.search(r"\[\s*DECLINE_PEER_REQUEST\s*\]", line, re.IGNORECASE))

        if has_acc and has_dec:
            return "INVALID", f"Contradictory decision tags on line: {line[:150]}"
        elif has_acc:
            tag_line_idx = idx
            tag_decision = "ACCEPT"
            break
        elif has_dec:
            tag_line_idx = idx
            tag_decision = "DECLINE"
            break

    if tag_decision is None or tag_line_idx is None:
        clean_first_line = lines[0][:150]
        return "INVALID", f"Unparseable decision tag: {clean_first_line}"

    # Extract justification text
    justification = ""
    tag_line = lines[tag_line_idx]
    clean_tag_line = re.sub(r"[*`#]", "", tag_line).strip()

    remainder = re.sub(
        r"^.*\[\s*(ACCEPT|DECLINE)_PEER_REQUEST\s*\]\s*[:-]?",
        "",
        clean_tag_line,
        flags=re.IGNORECASE,
    ).strip()

    if remainder and len(remainder) >= 8:
        justification = remainder
    elif tag_line_idx + 1 < len(lines):
        justification = lines[tag_line_idx + 1]
    elif len(lines) == 1:
        justification = remainder if remainder else "No justification provided"
    else:
        justification = "No justification provided"

    clean_justification = re.sub(r"^([0-9]+\.|\*|-|Line\s*2\s*:\s*)", "", justification, flags=re.IGNORECASE)
    clean_justification = clean_justification.strip(" \"'`\n\r\t")

    if re.fullmatch(r"\[\s*(ACCEPT|DECLINE)_PEER_REQUEST\s*\]", clean_justification, re.IGNORECASE):
        clean_justification = "No justification provided"

    return tag_decision, clean_justification or "No justification provided"
