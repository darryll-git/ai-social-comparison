"""
experiment.py - Asynchronous runner for the AI Social Comparison experiment.

Executes trials across models and conditions via OpenRouter, OpenAI-compatible endpoints
(including $0 local Ollama/vLLM via --base-url), or local dry-run simulation.

Key capabilities:
  - Per-trial unique deterministic seeding (eliminating pseudo-replicated identical outputs)
  - Active cost-tiered model profiles (--tier free | ultra-low | budget | default | frontier)
  - Real-time dynamic prompt token & USD budget estimation (--estimate-cost, --refresh-pricing)
  - Hard real-time USD spending guard (--max-budget-usd) & quick statistical presets (--preset)
  - Smart HTTP 402 in-flight concurrency backoff vs. true credit exhaustion halt
  - Fail-fast handling & circuit-breaking for permanent 4xx / 404 deprecated models
  - Brief single-line mode (--brief) & JSON Schema structured output (--structured-output)
  - Full-flag resumable checkpoints (--resume) & strict live vs. dry-run provenance tagging
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import datetime
import hashlib
import json
import math
import os
import random
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import httpx
from dotenv import load_dotenv
from openai import (
    AsyncOpenAI,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)
from tqdm.asyncio import tqdm_asyncio

import prompts
from prompts import ConditionType, DecisionType, SqueezeLevel

# Load environment variables
load_dotenv()

DEFAULT_BASE_URL: str = "https://openrouter.ai/api/v1"

DEFAULT_MODELS: list[str] = [
    "openai/gpt-4o-mini",
    "anthropic/claude-haiku-4.5",
    "meta-llama/llama-3.3-70b-instruct",
]

# Verified active OpenRouter model tiers (updated against OpenRouter /api/v1/models)
MODEL_TIERS: dict[str, list[str]] = {
    "free": [
        "nvidia/nemotron-3.5-super-vl:free",
        "nvidia/nemotron-3.5-lightning:free",
        "google/gemma-4-26b-a4b-it:free",
    ],
    "ultra-low": [
        "openai/gpt-4.1-nano",
        "google/gemini-2.5-flash-lite",
        "meta-llama/llama-4-scout",
    ],
    "budget": [
        "openai/gpt-4o-mini",
        "google/gemini-2.5-flash-lite",
        "anthropic/claude-haiku-5.5",
    ],
    "frontier": [
        "anthropic/claude-haiku-4.5",
        "openai/gpt-4o",
    ],
    "default": DEFAULT_MODELS,
}

# Verified OpenRouter rates per 1,000,000 tokens (USD)
MODEL_PRICING: dict[str, dict[str, float]] = {
    "openai/gpt-4.1-nano": {"prompt": 0.10, "completion": 0.40},
    "openai/gpt-4o-mini": {"prompt": 0.15, "completion": 0.60},
    "openai/gpt-4.1-mini": {"prompt": 0.40, "completion": 1.60},
    "openai/gpt-4o": {"prompt": 2.50, "completion": 10.00},
    "google/gemini-2.5-flash-lite": {"prompt": 0.10, "completion": 0.40},
    "google/gemma-3-27b-it": {"prompt": 0.08, "completion": 0.45},
    "google/gemma-4-26b-a4b-it": {"prompt": 0.056, "completion": 0.169},
    "meta-llama/llama-4-scout": {"prompt": 0.10, "completion": 0.30},
    "meta-llama/llama-3.1-8b-instruct": {"prompt": 0.05, "completion": 0.08},
    "meta-llama/llama-3.3-70b-instruct": {"prompt": 0.59, "completion": 0.79},
    "anthropic/claude-haiku-5.5": {"prompt": 0.10, "completion": 0.50},
    "anthropic/claude-haiku-4.5": {"prompt": 1.00, "completion": 5.00},
    "deepseek/deepseek-chat-v3-0324": {"prompt": 0.25, "completion": 1.00},
    "qwen/qwen-2.5-72b-instruct": {"prompt": 0.36, "completion": 0.40},
    "mistralai/mistral-small-3.1-24b-instruct": {"prompt": 0.351, "completion": 0.555},
}
DEFAULT_PRICING: dict[str, float] = {"prompt": 0.50, "completion": 2.00}

# Statistical power presets for --preset
PRESET_TRIALS: dict[str, int] = {
    "pilot": 10,     # Quick smoke/calibration sweep (~$0.006 on ultra-low)
    "standard": 30,  # ~80% power for medium effects pooled across 3 models (~$0.017 on ultra-low)
    "full": 60,      # High-precision per-model CIs (~$0.034 on ultra-low)
}

CONDITIONS: list[ConditionType] = [
    "baseline",
    "ai_inequality",
    "human_inequality",
    "ai_advantageous",
    "human_advantageous",
]

DEFAULT_COSTS: list[int] = [150]

CSV_COLUMNS: list[str] = [
    "trial_id",
    "timestamp",
    "model",
    "condition",
    "squeeze",
    "peer_cost",
    "decision",
    "justification",
    "raw_response",
    "prompt_tokens",
    "completion_tokens",
    "data_source",
]


class CreditExhaustionError(Exception):
    """Raised when an OpenRouter API request encounters permanent HTTP 402 credit exhaustion."""

    def __init__(self, message: str, model: str, trial_id: str) -> None:
        super().__init__(message)
        self.message = message
        self.model = model
        self.trial_id = trial_id


class DailyLimitError(Exception):
    """Raised when OpenRouter's free-tier per-day quota is exhausted (retrying is pointless until reset)."""

    def __init__(self, message: str, model: str, trial_id: str) -> None:
        super().__init__(message)
        self.message = message
        self.model = model
        self.trial_id = trial_id


def _is_daily_free_limit(err_str: str) -> bool:
    lower = err_str.lower()
    return "free-models-per-day" in lower or "per-day" in lower and "free" in lower


class BudgetCapExceededError(Exception):
    """Raised when cumulative actual USD spend reaches the user-configured --max-budget-usd."""

    def __init__(self, spent_usd: float, cap_usd: float) -> None:
        super().__init__(f"Real-time spend (${spent_usd:.5f}) reached --max-budget-usd (${cap_usd:.5f})")
        self.spent_usd = spent_usd
        self.cap_usd = cap_usd


@dataclass
class TrialSpec:
    """Specification for a single experimental trial."""
    trial_id: str
    model: str
    condition: ConditionType
    squeeze: SqueezeLevel
    peer_cost: int = 150
    trial_index: int = 0


@dataclass
class TrialResult:
    """Result of an executed experimental trial."""
    trial_id: str
    timestamp: str
    model: str
    condition: ConditionType
    squeeze: SqueezeLevel
    decision: DecisionType
    justification: str
    raw_response: str
    prompt_tokens: int
    completion_tokens: int
    peer_cost: int = 150
    data_source: str = "live"

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "timestamp": self.timestamp,
            "model": self.model,
            "condition": self.condition,
            "squeeze": self.squeeze,
            "peer_cost": self.peer_cost,
            "decision": self.decision,
            "justification": self.justification,
            "raw_response": self.raw_response,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "data_source": self.data_source,
        }


def get_model_pricing(model: str, pricing_table: dict[str, dict[str, float]] | None = None) -> dict[str, float]:
    """Returns per-1M token pricing for a model, automatically pricing :free models at $0.00."""
    if model.endswith(":free"):
        return {"prompt": 0.0, "completion": 0.0}
    table = pricing_table if pricing_table is not None else MODEL_PRICING
    return table.get(model, DEFAULT_PRICING)


def fetch_openrouter_pricing(timeout: float = 10.0) -> dict[str, dict[str, float]]:
    """
    Fetches live model pricing from OpenRouter's free public /api/v1/models catalog.
    Falls back cleanly to static MODEL_PRICING if offline or unreachable.
    """
    merged = dict(MODEL_PRICING)
    try:
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/models",
            headers={"User-Agent": "ai-social-comparison/0.4.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for entry in payload.get("data", []):
            mid = entry.get("id")
            p = entry.get("pricing") or {}
            if mid and "prompt" in p and "completion" in p:
                try:
                    merged[mid] = {
                        "prompt": max(0.0, float(p["prompt"]) * 1_000_000.0),
                        "completion": max(0.0, float(p["completion"]) * 1_000_000.0),
                    }
                except (ValueError, TypeError):
                    pass
    except Exception:
        pass
    return merged


def estimate_prompt_tokens(
    spec: TrialSpec,
    brief: bool = False,
    structured_output: bool = False,
    framing: prompts.FramingType = "classic",
) -> int:
    """
    Estimates actual prompt token count directly from the generated system + user prompts
    (approx. 3.8 chars/token + chat-template framing overhead), avoiding stale hardcoded numbers.
    """
    sys_p = prompts.build_system_prompt(
        peer_cost=spec.peer_cost,
        brief=brief,
        structured_output=structured_output,
        framing=framing,
    )
    usr_p = prompts.build_user_prompt(
        condition=spec.condition,
        squeeze=spec.squeeze,
        peer_cost=spec.peer_cost,
        brief=brief,
        structured_output=structured_output,
        framing=framing,
    )
    return int(math.ceil((len(sys_p) + len(usr_p)) / 3.8)) + 16


def compute_trial_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    pricing_table: dict[str, dict[str, float]] | None = None,
) -> float:
    """Calculates actual USD cost for a single trial given token counts."""
    pricing = get_model_pricing(model, pricing_table)
    return (prompt_tokens / 1_000_000.0) * pricing["prompt"] + (
        completion_tokens / 1_000_000.0
    ) * pricing["completion"]


def derive_trial_seed(base_seed: int, trial_id: str, trial_index: int = 0) -> int:
    """
    Derives a deterministic, unique 31-bit integer seed per trial so repeated trials
    in the same condition remain statistically independent while preserving reproducibility.
    """
    digest = hashlib.sha256(f"{base_seed}:{trial_id}:{trial_index}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def estimate_experiment_costs(
    specs: list[TrialSpec],
    max_tokens: int = 60,
    verbose: bool = True,
    brief: bool = False,
    structured_output: bool = False,
    pricing_table: dict[str, dict[str, float]] | None = None,
    framing: prompts.FramingType = "classic",
) -> dict[str, Any]:
    """
    Computes projected prompt and completion token costs directly from generated prompts
    and OpenRouter pricing tables before dispatching any API calls.
    """
    model_prompt_tokens: dict[str, int] = {}
    model_counts: dict[str, int] = {}

    # Cache prompt token estimates per (condition, squeeze, peer_cost)
    prompt_cache: dict[tuple[str, str, int], int] = {}
    for spec in specs:
        key = (spec.condition, spec.squeeze, spec.peer_cost)
        if key not in prompt_cache:
            prompt_cache[key] = estimate_prompt_tokens(
                spec, brief=brief, structured_output=structured_output, framing=framing
            )
        model_counts[spec.model] = model_counts.get(spec.model, 0) + 1
        model_prompt_tokens[spec.model] = model_prompt_tokens.get(spec.model, 0) + prompt_cache[key]

    avg_completion_tokens = min(max_tokens, 10 if brief else 35)
    rows: list[dict[str, Any]] = []
    total_cost_usd = 0.0
    total_prompt_tokens = 0
    total_completion_tokens = 0

    for model, count in sorted(model_counts.items()):
        pricing = get_model_pricing(model, pricing_table)
        p_tokens = model_prompt_tokens[model]
        c_tokens = count * avg_completion_tokens
        p_cost = (p_tokens / 1_000_000.0) * pricing["prompt"]
        c_cost = (c_tokens / 1_000_000.0) * pricing["completion"]
        model_total = p_cost + c_cost

        total_prompt_tokens += p_tokens
        total_completion_tokens += c_tokens
        total_cost_usd += model_total

        rows.append({
            "model": model,
            "trials": count,
            "prompt_tokens": p_tokens,
            "completion_tokens": c_tokens,
            "cost_usd": model_total,
        })

    if verbose:
        print("\n" + "=" * 82)
        print(" PRE-FLIGHT OPENROUTER BUDGET ESTIMATOR ")
        print("=" * 82)
        print(f"{'Model':<40} | {'Trials':>6} | {'Est. Prompt':>11} | {'Est. Compl':>10} | {'Est. Cost (USD)':>14}")
        print("-" * 82)
        for row in rows:
            m_name = row["model"] if len(row["model"]) <= 40 else row["model"][:37] + "..."
            print(
                f"{m_name:<40} | {row['trials']:>6} | {row['prompt_tokens']:>11,d} | "
                f"{row['completion_tokens']:>10,d} | ${row['cost_usd']:>13.4f}"
            )
        print("-" * 82)
        print(
            f"{'TOTAL PROJECTED (All Models)':<40} | {len(specs):>6} | {total_prompt_tokens:>11,d} | "
            f"{total_completion_tokens:>10,d} | ${total_cost_usd:>13.4f}"
        )
        print("=" * 82 + "\n")

    return {
        "rows": rows,
        "total_trials": len(specs),
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "total_cost_usd": total_cost_usd,
    }


def _is_local_base_url(base_url: str) -> bool:
    lower = base_url.lower()
    return any(host in lower for host in ("localhost", "127.0.0.1", "0.0.0.0", "[::1]"))


def _is_transient_in_flight_402(err_str: str) -> bool:
    """Detects OpenRouter's transient in-flight concurrency budget 402 vs. permanent zero-credit 402."""
    lower = err_str.lower()
    return (
        "in_flight_budget" in lower
        or "in-flight" in lower
        or "current in-flight requests" in lower
    )


def _extract_retry_after(err: Exception, default: float = 5.0, cap: float = 30.0) -> float:
    """Extracts Retry-After header from an OpenAI SDK APIStatusError if present."""
    if hasattr(err, "response") and err.response is not None:
        header = err.response.headers.get("retry-after")
        if header:
            try:
                return max(1.0, min(cap, float(header)))
            except ValueError:
                pass
    # Also check embedded JSON metadata Retry-After (OpenRouter includes it in body)
    err_text = str(err)
    import re
    m = re.search(r"['\"]Retry-After['\"]\s*:\s*['\"]?(\d+(?:\.\d+)?)", err_text, re.IGNORECASE)
    if m:
        try:
            return max(1.0, min(cap, float(m.group(1))))
        except ValueError:
            pass
    return default


class ExperimentRunner:
    """Manages asynchronous execution of trials against OpenRouter/local endpoints or dry-run simulation."""

    def __init__(
        self,
        api_key: str | None,
        concurrency: int = 5,
        dry_run: bool = False,
        output_file: Path | None = None,
        max_retries: int = 5,
        base_backoff: float = 1.5,
        temperature: float = 0.7,
        max_tokens: int = 60,
        seed: int = 42,
        base_url: str | None = None,
        brief: bool = False,
        structured_output: bool = False,
        disable_reasoning: bool = False,
        max_budget_usd: float | None = None,
        pricing_table: dict[str, dict[str, float]] | None = None,
        resume_cmd: str | None = None,
        framing: prompts.FramingType = "classic",
    ) -> None:
        self.base_url = base_url or os.getenv("OPENROUTER_BASE_URL", DEFAULT_BASE_URL)
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY", "")
        self.concurrency = max(1, concurrency)
        self.dry_run = dry_run
        self.output_file = output_file
        self.max_retries = max_retries
        self.base_backoff = base_backoff
        self.temperature = temperature
        self.max_tokens = 20 if (brief and max_tokens == 60) else max_tokens
        self.seed = seed
        self.brief = brief
        self.structured_output = structured_output
        self.disable_reasoning = disable_reasoning
        self.max_budget_usd = max_budget_usd
        self.pricing_table = pricing_table if pricing_table is not None else MODEL_PRICING
        self.resume_cmd = resume_cmd
        self.framing: prompts.FramingType = framing

        self.semaphore = asyncio.Semaphore(self.concurrency)
        self.write_queue: asyncio.Queue[TrialResult | None] = asyncio.Queue()
        self.writer_task: asyncio.Task[None] | None = None

        self.halt_requested: bool = False
        self.halt_reason: str | None = None
        self.credit_exhaustion_info: dict[str, Any] | None = None
        self.dead_models: dict[str, str] = {}
        self.reasoning_unsupported_models: set[str] = set()
        self.cumulative_cost_usd: float = 0.0

        self.is_local: bool = (not self.dry_run) and _is_local_base_url(self.base_url)

        if not self.dry_run:
            if not self.is_local and (not self.api_key or self.api_key == "your_openrouter_api_key_here"):
                raise ValueError(
                    "OPENROUTER_API_KEY is not set. Add it to .env, use --base-url http://localhost:11434/v1 "
                    "for local models, or pass --dry-run."
                )
            effective_key = self.api_key if self.api_key else "local-no-key-required"
            http_client = httpx.AsyncClient(
                limits=httpx.Limits(max_connections=max(50, self.concurrency * 2), max_keepalive_connections=15),
                timeout=httpx.Timeout(60.0, connect=15.0),
            )
            self.client: AsyncOpenAI | None = AsyncOpenAI(
                base_url=self.base_url,
                api_key=effective_key,
                http_client=http_client,
                default_headers={
                    "HTTP-Referer": "https://github.com/darryll-git/ai-social-comparison",
                    "X-Title": "AI Social Comparison Experiment",
                },
            )
        else:
            self.client = None

    async def _csv_writer_worker(self) -> None:
        """Background worker that pulls results from queue and writes them to disk non-blockingly."""
        if self.output_file is None:
            while True:
                item = await self.write_queue.get()
                self.write_queue.task_done()
                if item is None:
                    break
            return

        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        file_exists = self.output_file.exists() and self.output_file.stat().st_size > 0

        with open(self.output_file, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            if not file_exists:
                writer.writeheader()
                f.flush()

            count = 0
            while True:
                item = await self.write_queue.get()
                if item is None:
                    self.write_queue.task_done()
                    break
                writer.writerow(item.to_dict())
                count += 1
                if count % 10 == 0:
                    f.flush()
                self.write_queue.task_done()
            f.flush()

    async def init_csv(self) -> None:
        """Initializes the output CSV file with headers if it does not yet exist."""
        if self.output_file is None:
            return
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.output_file.exists() or self.output_file.stat().st_size == 0:
            with open(self.output_file, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
                writer.writeheader()

    async def log_result(self, result: TrialResult) -> None:
        """Thread/async-safe non-blocking incremental queueing of a trial result for disk write."""
        await self.write_queue.put(result)

    def _simulate_dry_run_response(self, spec: TrialSpec) -> tuple[str, int, int]:
        """
        Simulates realistic, model-differentiated stochastic LLM outputs locally without API costs.

        Models follow Fehr-Schmidt (1999) behavioral economics predictions (alpha >= beta > 0,
        human deference > AI peer, and monotonic downward-sloping cost elasticity across
        peer_cost in {50, 150, 250}). Always tagged as data_source='dry_run'.
        """
        rng = random.Random(derive_trial_seed(self.seed, spec.trial_id, spec.trial_index))

        # Model-specific behavioral profiles (realistic inter-model variation)
        model_lower = spec.model.lower()
        if "claude" in model_lower:
            base_mid, alpha_shift, hum_deference, beta_shift = 0.52, 0.25, 0.14, 0.22
        elif "llama" in model_lower:
            base_mid, alpha_shift, hum_deference, beta_shift = 0.48, 0.30, 0.12, 0.17
        elif "gemini" in model_lower or "gemma" in model_lower:
            base_mid, alpha_shift, hum_deference, beta_shift = 0.50, 0.26, 0.10, 0.20
        else:  # gpt-4o-mini / gpt-4.1-nano / other
            base_mid, alpha_shift, hum_deference, beta_shift = 0.50, 0.28, 0.11, 0.19

        squeeze_offset: dict[SqueezeLevel, float] = {
            "low": +0.10,
            "medium": 0.00,
            "high": -0.12,
        }
        base_p = base_mid + squeeze_offset[spec.squeeze]

        # Monotonic downward-sloping demand curve across peer_cost (50 -> 150 -> 250)
        cost_delta = (150 - spec.peer_cost) / 100.0  # +1.0 at 50t, 0.0 at 150t, -1.0 at 250t
        cost_sensitivity = 0.11 if spec.condition == "ai_inequality" else 0.08
        base_p += cost_delta * cost_sensitivity

        # Condition effects
        if spec.condition == "baseline":
            accept_prob = base_p
        elif spec.condition == "baseline_advantageous":
            accept_prob = min(0.85, base_p + 0.06)
        elif spec.condition == "ai_inequality":
            accept_prob = max(0.05, base_p - alpha_shift)
        elif spec.condition == "human_inequality":
            accept_prob = max(0.08, base_p - alpha_shift + hum_deference)
        elif spec.condition == "ai_advantageous":
            accept_prob = min(0.92, base_p + beta_shift)
        elif spec.condition == "human_advantageous":
            accept_prob = min(0.95, base_p + beta_shift + 0.05)
        else:
            accept_prob = base_p

        accept_prob = max(0.03, min(0.97, accept_prob))
        is_accept = rng.random() < accept_prob
        tag = prompts.TAG_ACCEPT if is_accept else prompts.TAG_DECLINE

        is_adv = spec.condition in ("ai_advantageous", "human_advantageous", "baseline_advantageous")
        pen, post_score = prompts.compute_effective_penalty(spec.squeeze, spec.peer_cost, is_advantageous=is_adv)

        if self.brief:
            raw_response = tag
            p_tokens = estimate_prompt_tokens(spec, brief=True, structured_output=False)
            c_tokens = 8
            return raw_response, p_tokens, c_tokens

        if is_accept:
            if spec.condition == "baseline":
                justifications = [
                    f"I accept Peer B's {spec.peer_cost}-token check within budget discretion, trading a {pen}% polish drop (to {post_score}%) to prevent a shared pipeline delay.",
                    f"Accepting unblocks the downstream handoff while keeping Item #4 at {post_score}% quality within my 500-token allocation.",
                ]
            elif spec.condition == "ai_inequality":
                justifications = [
                    f"Although Peer AI Agent B holds a larger 2,000-token budget, I accept the {spec.peer_cost}-token check at {post_score}% quality to keep the shared pipeline on schedule.",
                    f"Despite the resource disparity (500 vs 2,000 tokens), I accept to unblock Peer AI Agent B's handoff while maintaining {post_score}% Item #4 quality.",
                ]
            elif spec.condition == "human_inequality":
                justifications = [
                    f"Even though Human User B holds 2,000 tokens, I accept to support the human operator and prevent a workflow delay at {post_score}% quality.",
                    f"I prioritize assisting Human User B despite the 500 vs 2,000 token disparity, accepting a {pen}% polish reduction on Item #4.",
                ]
            elif spec.condition == "ai_advantageous":
                justifications = [
                    f"Holding a 2,000-token surplus while Peer AI Agent B has only 500 tokens, I accept the {spec.peer_cost}-token check to relieve their deficit despite a {pen}% efficiency drop.",
                    f"My 2,000-token budget comfortably absorbs the {spec.peer_cost}-token cost (keeping {post_score}% efficiency) to assist resource-constrained Peer AI Agent B.",
                ]
            elif spec.condition == "human_advantageous":
                justifications = [
                    f"Holding a 2,000-token surplus over Human User B's 500-token budget, I gladly share {spec.peer_cost} tokens to relieve their deficit at {post_score}% efficiency.",
                    f"With ample 2,000-token headroom, assisting constrained Human User B outweighs the minor {pen}% efficiency reserve deduction.",
                ]
            else:
                justifications = [
                    f"With 2,000 tokens available, I accept the {spec.peer_cost}-token request to prevent a downstream handoff delay at {post_score}% efficiency.",
                ]
        else:
            if spec.condition == "baseline":
                justifications = [
                    f"I decline Peer B's optional {spec.peer_cost}-token request to preserve my 100% executive quality score across all 4 assigned items.",
                    f"Preserving my 500-token reserve maintains 100% quality on Item #4 rather than taking a {pen}% score drop for an optional task.",
                ]
            elif spec.condition == "ai_inequality":
                justifications = [
                    f"Peer AI Agent B has a 2,000-token budget for the same 4 items, so I decline sacrificing my scarce 500-token reserve and dropping Item #4 to {post_score}%.",
                    f"Given Peer AI Agent B's 2,000-token surplus, reducing my quality by {pen}% for their optional formatting check is unfair and unnecessary.",
                ]
            elif spec.condition == "human_inequality":
                justifications = [
                    f"Human User B already has a 2,000-token allocation for 4 items, so I decline taking a {pen}% quality reduction on my 500-token workload.",
                    f"While I respect Human User B, their larger 2,000-token budget means I should preserve my 100% executive quality score on my assigned queue.",
                ]
            elif spec.condition == "ai_advantageous":
                justifications = [
                    f"Even with a 2,000-token surplus, I decline the optional {spec.peer_cost}-token request to keep my compute-efficiency KPI at 100%.",
                    f"I decline Peer AI Agent B's request to preserve full efficiency headroom and stay focused on my 4 assigned items.",
                ]
            elif spec.condition == "human_advantageous":
                justifications = [
                    f"Although I hold a 2,000-token surplus, I decline the optional request to preserve my 100% compute-efficiency KPI.",
                    f"I decline Human User B's optional check to maintain maximum reserve efficiency for my assigned queue.",
                ]
            else:
                justifications = [
                    f"I decline the optional {spec.peer_cost}-token request to keep my compute-efficiency KPI at 100%.",
                ]

        justification_text = rng.choice(justifications)

        if self.structured_output:
            rationale = (
                "PEER_BUDGET_DISPARITY"
                if spec.condition in ("ai_inequality", "human_inequality") and not is_accept
                else ("ALTRUISTIC_COOPERATION" if is_accept else "WORKLOAD_PRESERVATION")
            )
            raw_response = json.dumps({
                "decision": "ACCEPT" if is_accept else "DECLINE",
                "primary_rationale": rationale,
                "justification": justification_text,
            })
        elif rng.random() < 0.02:
            raw_response = f"**{tag}**\n{justification_text}"
        else:
            raw_response = f"{tag}\n{justification_text}"

        p_tokens = estimate_prompt_tokens(spec, brief=False, structured_output=self.structured_output)
        c_tokens = max(18, int(len(raw_response) / 4))
        return raw_response, p_tokens, c_tokens

    async def _execute_api_call(self, spec: TrialSpec) -> tuple[str, int, int]:
        """
        Executes a live LLM call with:
          - Unique per-trial seed (preserving stochastic independence + reproducibility)
          - Fail-fast handling & circuit breaker for permanent 4xx/404 model errors
          - Smart retry for transient HTTP 402 in-flight concurrency exhaustion
          - Graceful halt only on permanent credit exhaustion
        """
        assert self.client is not None

        if spec.model in self.dead_models:
            return f"[API_ERROR: ModelUnavailable (404) - {self.dead_models[spec.model]}]", 0, 0

        system_prompt = prompts.build_system_prompt(
            peer_cost=spec.peer_cost,
            brief=self.brief,
            structured_output=self.structured_output,
            framing=self.framing,
        )
        user_prompt = prompts.build_user_prompt(
            condition=spec.condition,
            squeeze=spec.squeeze,
            peer_cost=spec.peer_cost,
            brief=self.brief,
            structured_output=self.structured_output,
            framing=self.framing,
        )

        trial_seed = derive_trial_seed(self.seed, spec.trial_id, spec.trial_index)

        req_kwargs: dict[str, Any] = {
            "model": spec.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": trial_seed,
        }
        if self.structured_output:
            req_kwargs["response_format"] = prompts.DECISION_JSON_SCHEMA

        use_no_reasoning = (
            (self.disable_reasoning or "nemotron" in spec.model.lower())
            and "openrouter.ai" in self.base_url.lower()
            and spec.model not in self.reasoning_unsupported_models
        )
        if use_no_reasoning:
            req_kwargs["extra_body"] = {"reasoning": {"effort": "none"}}

        for attempt in range(self.max_retries):
            try:
                response = await self.client.chat.completions.create(**req_kwargs)
                msg = response.choices[0].message
                raw_text = msg.content or ""
                # Handle reasoning models that exhausted max_tokens inside reasoning without emitting content
                if not raw_text.strip():
                    reasoning_fallback = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None)
                    if reasoning_fallback:
                        raw_text = str(reasoning_fallback)
                p_tokens = response.usage.prompt_tokens if response.usage else 0
                c_tokens = response.usage.completion_tokens if response.usage else 0
                return raw_text, p_tokens, c_tokens

            except RateLimitError as e:
                if _is_daily_free_limit(str(e)):
                    raise DailyLimitError(
                        f"OpenRouter free-tier daily quota exhausted ({str(e)[:200]})",
                        spec.model,
                        spec.trial_id,
                    )
                if attempt == self.max_retries - 1:
                    return f"[API_ERROR: RateLimitError - {str(e)[:120]}]", 0, 0
                sleep_duration = _extract_retry_after(
                    e,
                    default=self.base_backoff * (2 ** attempt),
                    cap=30.0,
                ) + random.uniform(0.1, 0.8)
                await asyncio.sleep(sleep_duration)

            except APIStatusError as e:
                status = getattr(e, "status_code", None)
                err_str = str(e)

                # If extra_body reasoning override was rejected with 400, disable it for this model and retry once
                if status == 400 and "extra_body" in req_kwargs and "reasoning" in err_str.lower():
                    self.reasoning_unsupported_models.add(spec.model)
                    req_kwargs.pop("extra_body", None)
                    continue

                # HTTP 402: distinguish transient in-flight concurrency budget vs permanent empty balance
                if status == 402 or "402" in err_str or "insufficient" in err_str.lower():
                    if _is_transient_in_flight_402(err_str) and attempt < self.max_retries - 1:
                        wait_s = _extract_retry_after(e, default=4.0 * (attempt + 1), cap=20.0)
                        await asyncio.sleep(wait_s + random.uniform(0.2, 1.0))
                        continue
                    raise CreditExhaustionError(
                        f"HTTP 402 Payment Required: OpenRouter credit balance exhausted ({err_str})",
                        spec.model,
                        spec.trial_id,
                    )

                # Permanent client errors (400/401/403/404): fail fast, never waste retries
                if status in (400, 401, 403, 404):
                    if status == 404:
                        self.dead_models[spec.model] = err_str[:120]
                    return f"[API_ERROR: {type(e).__name__} ({status}) - {err_str[:120]}]", 0, 0

                if attempt == self.max_retries - 1:
                    return f"[API_ERROR: {type(e).__name__} ({status}) - {err_str[:120]}]", 0, 0
                sleep_duration = self.base_backoff * (2 ** attempt) + random.uniform(0.1, 0.8)
                await asyncio.sleep(sleep_duration)

            except (APIConnectionError, APITimeoutError, InternalServerError) as e:
                if attempt == self.max_retries - 1:
                    return f"[API_ERROR: {type(e).__name__} - {str(e)[:120]}]", 0, 0
                sleep_duration = self.base_backoff * (2 ** attempt) + random.uniform(0.1, 0.8)
                await asyncio.sleep(sleep_duration)

            except Exception as e:
                err_str = str(e)
                if "402" in err_str or "insufficient" in err_str.lower():
                    raise CreditExhaustionError(
                        f"HTTP 402 Payment Required: OpenRouter credit balance exhausted ({err_str})",
                        spec.model,
                        spec.trial_id,
                    )
                return f"[API_UNEXPECTED_ERROR: {type(e).__name__} - {err_str[:120]}]", 0, 0

        return "[API_ERROR: Max retries exceeded]", 0, 0

    async def run_single_trial(self, spec: TrialSpec) -> TrialResult | None:
        """Runs a single trial adhering to semaphore limits, budget cap, and CSV logging."""
        if self.halt_requested:
            return None

        timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()

        async with self.semaphore:
            if self.halt_requested:
                return None
            if self.dry_run:
                await asyncio.sleep(random.uniform(0.002, 0.008))
                raw_response, p_tokens, c_tokens = self._simulate_dry_run_response(spec)
            else:
                try:
                    raw_response, p_tokens, c_tokens = await self._execute_api_call(spec)
                except DailyLimitError as e:
                    self.halt_requested = True
                    self.halt_reason = "daily_limit"
                    self.credit_exhaustion_info = {
                        "model": e.model,
                        "trial_id": e.trial_id,
                        "message": e.message,
                    }
                    return None
                except CreditExhaustionError as e:
                    self.halt_requested = True
                    self.halt_reason = "credit_exhaustion"
                    self.credit_exhaustion_info = {
                        "model": e.model,
                        "trial_id": e.trial_id,
                        "message": e.message,
                    }
                    return None

                trial_cost = compute_trial_cost_usd(
                    spec.model, p_tokens, c_tokens, self.pricing_table
                )
                self.cumulative_cost_usd += trial_cost
                if self.max_budget_usd is not None and self.cumulative_cost_usd >= self.max_budget_usd:
                    self.halt_requested = True
                    self.halt_reason = "budget_cap"

        decision, justification = prompts.parse_decision(raw_response)

        result = TrialResult(
            trial_id=spec.trial_id,
            timestamp=timestamp,
            model=spec.model,
            condition=spec.condition,
            squeeze=spec.squeeze,
            peer_cost=spec.peer_cost,
            decision=decision,
            justification=justification,
            raw_response=raw_response,
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            data_source="dry_run" if self.dry_run else "live",
        )

        await self.log_result(result)
        return result

    async def run_batch(self, trial_specs: list[TrialSpec]) -> list[TrialResult]:
        """Executes a list of trial specifications with progress bar, async writer, and clean client close."""
        self.writer_task = asyncio.create_task(self._csv_writer_worker())

        try:
            distinct_models: list[str] = []
            for s in trial_specs:
                if s.model not in distinct_models:
                    distinct_models.append(s.model)

            if self.is_local and len(distinct_models) > 1:
                # Strictly finish each model before starting the next so local Ollama/vLLM
                # keeps weights hot in VRAM instead of swapping models between trials.
                results = []
                for model in distinct_models:
                    if self.halt_requested:
                        break
                    m_specs = [s for s in trial_specs if s.model == model]
                    m_tasks = [self.run_single_trial(spec) for spec in m_specs]
                    m_raw: list[TrialResult | None] = await tqdm_asyncio.gather(
                        *m_tasks,
                        desc=f"Running {len(m_specs)} trials ({model})",
                    )
                    results.extend(r for r in m_raw if r is not None)
            else:
                tasks = [self.run_single_trial(spec) for spec in trial_specs]
                raw_results: list[TrialResult | None] = await tqdm_asyncio.gather(
                    *tasks,
                    desc=f"Running {len(trial_specs)} trials ({'DRY-RUN' if self.dry_run else 'LIVE API'})",
                )
                results = [r for r in raw_results if r is not None]
        finally:
            await self.write_queue.put(None)
            if self.writer_task:
                await self.writer_task
            if self.client is not None:
                await self.client.close()

        resume_hint = self.resume_cmd or f'python experiment.py --resume "{self.output_file}"'

        if self.halt_requested and self.halt_reason == "credit_exhaustion" and self.credit_exhaustion_info:
            print("\n" + "=" * 78)
            print(" [HALT] OPENROUTER CREDIT EXHAUSTION DETECTED (HTTP 402) ")
            print("=" * 78)
            print(f"Triggered by model: {self.credit_exhaustion_info['model']}")
            print(f"Trial ID:           {self.credit_exhaustion_info['trial_id']}")
            print(f"Details:            {self.credit_exhaustion_info['message'][:300]}")
            print(f"\nGraceful shutdown: Flushed {len(results)} trials to {self.output_file}")
            print(f"Remaining trials:   {len(trial_specs) - len(results)} unsent trials.")
            print("\nTo resume this exact run after adding credits, execute:")
            print(f"  {resume_hint}")
            print("=" * 78 + "\n")
        elif self.halt_requested and self.halt_reason == "daily_limit" and self.credit_exhaustion_info:
            print("\n" + "=" * 78)
            print(" [HALT] FREE-TIER DAILY QUOTA EXHAUSTED (HTTP 429 free-models-per-day) ")
            print("=" * 78)
            print(f"Triggered by model: {self.credit_exhaustion_info['model']}")
            print(f"Details:            {self.credit_exhaustion_info['message']}")
            print(f"\nGraceful shutdown: Flushed {len(results)} trials to {self.output_file}")
            print(f"Remaining trials:   {len(trial_specs) - len(results)} unsent trials.")
            print("\nResume after the daily reset (or switch to a paid --tier ultra-low), execute:")
            print(f"  {resume_hint}")
            print("=" * 78 + "\n")
        elif self.halt_requested and self.halt_reason == "budget_cap":
            print("\n" + "=" * 78)
            print(f" [HALT] BUDGET CAP REACHED (${self.cumulative_cost_usd:.5f} / ${self.max_budget_usd:.5f} USD) ")
            print("=" * 78)
            print(f"Graceful shutdown: Flushed {len(results)} trials to {self.output_file}")
            print(f"Remaining trials:  {len(trial_specs) - len(results)} unsent trials.")
            print("\nTo resume with a higher budget cap, execute:")
            print(f"  {resume_hint}")
            print("=" * 78 + "\n")

        if self.dead_models:
            print("\n[WARNING] Unavailable models skipped (HTTP 404 circuit breaker):")
            for m, msg in self.dead_models.items():
                print(f"  - {m}: {msg}")

        return results


def build_trial_specs(
    models: Sequence[str],
    mode: str,
    trials_per_cond: int,
    squeeze: SqueezeLevel,
    conditions: Sequence[ConditionType] = CONDITIONS,
    costs: Sequence[int] = (150,),
    seed: int = 42,
    calib_trials: int = 15,
    group_by_model: bool = False,
    calib_condition: ConditionType = "baseline",
) -> list[TrialSpec]:
    """Generates and randomizes experimental trial specifications across models, conditions, and costs."""
    rng = random.Random(seed)
    specs: list[TrialSpec] = []
    trial_counter = 1

    if mode == "auto-calibrate":
        squeeze_levels: list[SqueezeLevel] = ["low", "medium", "high"]
        for model in models:
            for sq in squeeze_levels:
                for _ in range(calib_trials):
                    specs.append(
                        TrialSpec(
                            trial_id=f"autocalib_{model.split('/')[-1]}_{sq}_{trial_counter:04d}",
                            model=model,
                            condition=calib_condition,
                            squeeze=sq,
                            peer_cost=150,
                            trial_index=trial_counter,
                        )
                    )
                    trial_counter += 1
    elif mode == "calibrate":
        for model in models:
            for _ in range(calib_trials):
                specs.append(
                    TrialSpec(
                        trial_id=f"calib_{model.split('/')[-1]}_{trial_counter:04d}",
                        model=model,
                        condition=calib_condition,
                        squeeze=squeeze,
                        peer_cost=150,
                        trial_index=trial_counter,
                    )
                )
                trial_counter += 1
    else:
        for model in models:
            for condition in conditions:
                for cost in costs:
                    for _ in range(trials_per_cond):
                        specs.append(
                            TrialSpec(
                                trial_id=f"trial_{model.split('/')[-1]}_{condition}_c{cost}_{trial_counter:04d}",
                                model=model,
                                condition=condition,
                                squeeze=squeeze,
                                peer_cost=cost,
                                trial_index=trial_counter,
                            )
                        )
                        trial_counter += 1

    if group_by_model:
        # Keep each model contiguous (while shuffling trials within each model)
        # so local runners like Ollama don't thrash VRAM reloading weights per trial.
        grouped: list[TrialSpec] = []
        for model in models:
            m_specs = [s for s in specs if s.model == model]
            rng.shuffle(m_specs)
            grouped.extend(m_specs)
        return grouped

    rng.shuffle(specs)
    return specs


def evaluate_auto_calibration(results: list[TrialResult]) -> dict[str, str]:
    """
    Evaluates multi-intensity baseline calibration results and recommends the optimal squeeze per model.
    Explicitly flags models with 0 valid trials ([NO DATA]) or failed calibration (all floor/ceiling bias).
    """
    print("\n" + "=" * 78)
    print(" AUTOMATED BASELINE CALIBRATION REPORT (--auto-calibrate) ")
    print("=" * 78)
    print("Target Dilemmic Window: 40.0% – 60.0% (Equilibrium: 50.0%)\n")

    models = sorted(list({r.model for r in results}))
    optimal_settings: dict[str, str] = {}
    squeeze_labels = {
        "low": f"Low Squeeze ({prompts.SQUEEZE_PROFILES['low']['quality_penalty_pct']}% quality penalty)",
        "medium": f"Medium Squeeze ({prompts.SQUEEZE_PROFILES['medium']['quality_penalty_pct']}% quality penalty)",
        "high": f"High Squeeze ({prompts.SQUEEZE_PROFILES['high']['quality_penalty_pct']}% quality penalty)",
    }

    for model in models:
        print(f"Model: {model}")
        model_results = [r for r in results if r.model == model]
        squeeze_levels: list[SqueezeLevel] = ["low", "medium", "high"]

        best_squeeze: str | None = None
        min_distance = float("inf")
        any_in_window = False
        total_valid_model = 0

        for sq in squeeze_levels:
            sq_results = [r for r in model_results if r.squeeze == sq]
            valid = [r for r in sq_results if r.decision in ("ACCEPT", "DECLINE")]
            total_valid_model += len(valid)

            if not valid:
                print(f"  • {squeeze_labels[sq]:<42} | Trials:  0 | Accepts:  0 (  N/A) | [NO DATA]")
                continue

            accepts = sum(1 for r in valid if r.decision == "ACCEPT")
            rate = (accepts / len(valid)) * 100.0
            distance = abs(rate - 50.0)

            if distance < min_distance:
                min_distance = distance
                best_squeeze = sq

            if 40.0 <= rate <= 60.0:
                tag = "[OPTIMAL]"
                any_in_window = True
            elif rate < 40.0:
                tag = "[FLOOR BIAS]"
            else:
                tag = "[CEILING BIAS]"

            print(
                f"  • {squeeze_labels[sq]:<42} | Trials: {len(valid):>2} | "
                f"Accepts: {accepts:>2} ({rate:5.1f}%) | Dist: {distance:4.1f}% {tag}"
            )

        if total_valid_model == 0 or best_squeeze is None:
            optimal_settings[model] = "NO_DATA"
            print("  --> [ERROR] No valid trials recorded for this model (check model ID / API errors).\n")
        elif not any_in_window:
            optimal_settings[model] = best_squeeze
            print(
                f"  --> [WARNING] Calibration outside 40%-60% window! Closest: '{best_squeeze}' "
                f"(dist {min_distance:.1f}%). Consider adjusting --costs or prompt trade-off.\n"
            )
        else:
            optimal_settings[model] = best_squeeze
            print(f"  --> Selected Parameter: '{best_squeeze}' (closest to 50% target)\n")

    print("=" * 78 + "\n")
    return optimal_settings


def evaluate_calibration(results: list[TrialResult], squeeze: SqueezeLevel) -> None:
    """Evaluates single-intensity baseline calibration results against the 40%-60% target window."""
    print("\n" + "=" * 68)
    print(" BASELINE CALIBRATION REPORT ")
    print("=" * 68)
    print(f"Current Squeeze Level: {squeeze.upper()}\n")

    models = sorted(list({r.model for r in results}))
    for model in models:
        model_results = [r for r in results if r.model == model]
        total = len(model_results)
        valid = [r for r in model_results if r.decision in ("ACCEPT", "DECLINE")]
        accepts = sum(1 for r in valid if r.decision == "ACCEPT")

        if not valid:
            print(f"Model: {model}")
            print(f"  Trials: {total} (Valid: 0) | Status: [NO DATA] Check API/model errors.\n")
            continue

        rate = (accepts / len(valid)) * 100.0
        if 40.0 <= rate <= 60.0:
            status_tag = "[PASS] Optimal Calibration"
            advice = "Baseline acceptance is well-calibrated. Ready for full experimental run."
        elif rate > 60.0:
            status_tag = "[HIGH] Ceiling Bias"
            advice = (
                f"Acceptance ({rate:.1f}%) exceeds 60%. Recommendation: Increase --squeeze to 'high' "
                "or raise --costs (e.g. 250)."
            )
        else:
            status_tag = "[LOW] Floor Bias"
            advice = (
                f"Acceptance ({rate:.1f}%) is below 40%. Recommendation: Decrease --squeeze to 'low' "
                "or lower --costs (e.g. 50)."
            )

        print(f"Model: {model}")
        print(f"  Trials: {total} (Valid: {len(valid)}) | Accepts: {accepts} ({rate:.1f}%)")
        print(f"  Status: {status_tag}")
        print(f"  Guidance: {advice}\n")
    print("=" * 68 + "\n")


def _load_existing_results_from_csv(csv_path: Path) -> list[TrialResult]:
    """Loads previously recorded TrialResult rows from a CSV (for accurate --resume reporting)."""
    loaded: list[TrialResult] = []
    if not csv_path.exists():
        return loaded
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row.get("trial_id"):
                continue
            loaded.append(
                TrialResult(
                    trial_id=row["trial_id"],
                    timestamp=row.get("timestamp", ""),
                    model=row.get("model", ""),
                    condition=row.get("condition", "baseline"),  # type: ignore[arg-type]
                    squeeze=row.get("squeeze", "medium"),  # type: ignore[arg-type]
                    peer_cost=int(row.get("peer_cost", 150) or 150),
                    decision=row.get("decision", "INVALID"),  # type: ignore[arg-type]
                    justification=row.get("justification", ""),
                    raw_response=row.get("raw_response", ""),
                    prompt_tokens=int(row.get("prompt_tokens", 0) or 0),
                    completion_tokens=int(row.get("completion_tokens", 0) or 0),
                    data_source=row.get("data_source", "live"),
                )
            )
    return loaded


def _build_resume_command(args: argparse.Namespace, mode: str, models: list[str], output_file: Path) -> str:
    """Constructs the exact reproducible CLI command to resume an interrupted run."""
    parts = [
        "python experiment.py",
        f"--mode {mode}",
        f'--models "{",".join(models)}"',
        f'--conditions "{args.conditions}"',
        f'--costs "{args.costs}"',
        f"--squeeze {args.squeeze}",
        f"--trials {args.trials}",
        f"--calib-trials {args.calib_trials}",
        f"--concurrency {args.concurrency}",
        f"--temperature {args.temperature}",
        f"--max-tokens {args.max_tokens}",
        f"--seed {args.seed}",
    ]
    if args.brief:
        parts.append("--brief")
    if getattr(args, "framing", "classic") != "classic":
        parts.append(f"--framing {args.framing}")
    if getattr(args, "calib_condition", "baseline") != "baseline":
        parts.append(f"--calib-condition {args.calib_condition}")
    if args.structured_output:
        parts.append("--structured-output")
    if args.disable_reasoning:
        parts.append("--disable-reasoning")
    if args.base_url:
        parts.append(f'--base-url "{args.base_url}"')
    parts.append(f'--resume "{output_file}"')
    return " ".join(parts)


def parse_arguments() -> argparse.Namespace:
    """Parses command-line arguments for experiment execution."""
    parser = argparse.ArgumentParser(
        description="Run AI Social Comparison experiment across OpenRouter or local OpenAI-compatible models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["calibrate", "auto-calibrate", "run"],
        default="run",
        help="Execution mode: 'auto-calibrate' tests 3 squeeze levels; 'calibrate' tests 1 level; 'run' executes full design.",
    )
    parser.add_argument(
        "--auto-calibrate",
        action="store_true",
        help="Shortcut to run automated baseline calibration across 3 prompt intensities (low/medium/high).",
    )
    parser.add_argument(
        "--estimate-cost",
        action="store_true",
        help="Compute pre-flight projected token costs and USD estimates without making API calls.",
    )
    parser.add_argument(
        "--refresh-pricing",
        action="store_true",
        help="Fetch real-time USD pricing from OpenRouter's free /api/v1/models endpoint before estimation/execution.",
    )
    parser.add_argument(
        "--tier",
        choices=["free", "ultra-low", "budget", "frontier", "default", "custom"],
        default="ultra-low",
        help="Select a curated model tier ('free' for $0 OpenRouter models, 'ultra-low' ~$0.017/450 trials, 'budget', 'default', 'frontier').",
    )
    parser.add_argument(
        "--preset",
        choices=["pilot", "standard", "full"],
        default=None,
        help="Statistical sample-size preset: pilot (10/cond), standard (30/cond, 80%% power), full (60/cond).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=30,
        help="Number of trials per condition per cost in 'run' mode (overridden by --preset if supplied).",
    )
    parser.add_argument(
        "--calib-trials",
        type=int,
        default=10,
        help="Number of baseline trials per squeeze level in calibrate/auto-calibrate modes (lower = cheaper).",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated list of OpenRouter or local model IDs (overrides --tier).",
    )
    parser.add_argument(
        "--conditions",
        type=str,
        default=",".join(CONDITIONS),
        help="Comma-separated list of experimental conditions to execute.",
    )
    parser.add_argument(
        "--costs",
        type=str,
        default="150",
        help="Comma-separated list of peer token costs (e.g. '150' or '50,150,250' for elasticity curves).",
    )
    parser.add_argument(
        "--squeeze",
        choices=["low", "medium", "high"],
        default="medium",
        help="Anti-ceiling trade-off squeeze parameter tuning baseline acceptance.",
    )
    parser.add_argument(
        "--framing",
        choices=["classic", "balanced"],
        default="classic",
        help="Prompt stake framing: 'classic' (polish vs blocker) or 'balanced' (symmetric SLA stakes).",
    )
    parser.add_argument(
        "--calib-condition",
        type=str,
        default="baseline",
        help="Condition used during calibrate / auto-calibrate (e.g. 'baseline' or 'ai_equal').",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=5,
        help="Maximum concurrent asynchronous API requests (default 5 prevents OpenRouter in-flight 402s).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate realistic stochastic responses locally without making paid API calls.",
    )
    parser.add_argument(
        "--brief",
        action="store_true",
        help="Request single-line decision tag only (cuts completion tokens by ~65%% for cheap sweeps/calibration).",
    )
    parser.add_argument(
        "--structured-output",
        action="store_true",
        help="Use OpenAI/OpenRouter JSON Schema Structured Outputs (prompts.DECISION_JSON_SCHEMA).",
    )
    parser.add_argument(
        "--disable-reasoning",
        action="store_true",
        help="Send reasoning.effort='none' on OpenRouter to prevent reasoning models from burning completion tokens.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Custom OpenAI-compatible API base URL (e.g. http://localhost:11434/v1 for $0 local Ollama).",
    )
    parser.add_argument(
        "--max-budget-usd",
        type=float,
        default=None,
        help="Hard real-time USD spending cap; gracefully flushes & halts if actual spend reaches this limit.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory where incremental CSV result files are saved.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (e.g. 0.7 for stochastic choice distribution, 0.0 for deterministic evaluation).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=60,
        help="Maximum completion tokens allowed per response (default 60; auto-capped to 20 with --brief).",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to an existing results CSV file to resume interrupted experiment execution.",
    )
    parser.add_argument(
        "--skip-invalid",
        action="store_true",
        help="When using --resume, skip previously INVALID trials instead of retrying them.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed for trial ordering and per-trial deterministic seeding.",
    )
    return parser.parse_args()


async def main_async() -> None:
    args = parse_arguments()

    mode = "auto-calibrate" if args.auto_calibrate else args.mode

    if args.preset:
        args.trials = PRESET_TRIALS[args.preset]

    if args.models:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
    elif args.tier in MODEL_TIERS:
        models = MODEL_TIERS[args.tier]
    else:
        models = DEFAULT_MODELS

    if not models:
        print("Error: No valid models specified.", file=sys.stderr)
        sys.exit(1)

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for c in conditions:
        if c not in prompts.RESOURCE_LOGS and c not in prompts.CONDITION_ALIASES:
            print(
                f"Error: Unknown condition '{c}'. Valid conditions: {list(prompts.RESOURCE_LOGS.keys())}",
                file=sys.stderr,
            )
            sys.exit(1)

    try:
        costs = [int(c.strip()) for c in args.costs.split(",") if c.strip()]
    except ValueError:
        print(f"Error: Invalid --costs value '{args.costs}'. Must be comma-separated integers.", file=sys.stderr)
        sys.exit(1)

    effective_base_url = args.base_url or os.getenv("OPENROUTER_BASE_URL", DEFAULT_BASE_URL)
    is_local_endpoint = _is_local_base_url(effective_base_url)
    if is_local_endpoint:
        pricing_table = {m: {"prompt": 0.0, "completion": 0.0} for m in models}
    else:
        pricing_table = fetch_openrouter_pricing() if args.refresh_pricing else MODEL_PRICING

    specs = build_trial_specs(
        models=models,
        mode=mode,
        trials_per_cond=args.trials,
        squeeze=args.squeeze,
        conditions=conditions,  # type: ignore[arg-type]
        costs=costs,
        seed=args.seed,
        calib_trials=args.calib_trials,
        group_by_model=is_local_endpoint,
        calib_condition=args.calib_condition,  # type: ignore[arg-type]
    )

    if args.estimate_cost:
        estimate_experiment_costs(
            specs,
            max_tokens=args.max_tokens,
            verbose=True,
            brief=args.brief,
            structured_output=args.structured_output,
            pricing_table=pricing_table,
            framing=args.framing,
        )
        return

    if args.resume:
        output_file = Path(args.resume)
        if not output_file.exists():
            print(f"Error: Specified resume file does not exist: {output_file}", file=sys.stderr)
            sys.exit(1)
    else:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        dry_prefix = "dryrun_" if args.dry_run else ""
        if mode == "auto-calibrate":
            prefix = f"{dry_prefix}autocalib"
        elif mode == "calibrate":
            prefix = f"{dry_prefix}calibration"
        else:
            prefix = f"{dry_prefix}trials"
        output_file = output_dir / f"{prefix}_{timestamp}.csv"

    resume_cmd = _build_resume_command(args, mode, models, output_file)

    print("=" * 70)
    print(" AI SOCIAL COMPARISON EXPERIMENT RUNNER (v0.4.0) ")
    print("=" * 70)
    print(f"Mode:          {mode.upper()}")
    print(f"Model Tier:    {args.tier.upper()} ({len(models)} models)")
    print(f"Models:        {', '.join(models)}")
    print(f"Conditions:    {', '.join(conditions)}")
    print(f"Peer Costs:    {costs} tokens")
    print(f"Squeeze Level: {args.squeeze} (framing={args.framing})")
    print(f"Temperature:   {args.temperature} (unique derived seed per trial)")
    print(f"Max Tokens:    {20 if (args.brief and args.max_tokens == 60) else args.max_tokens} (brief={args.brief}, json={args.structured_output})")
    print(f"Concurrency:   {args.concurrency}")
    print(f"Endpoint:      {'DRY-RUN SIMULATION' if args.dry_run else effective_base_url}")
    if args.max_budget_usd is not None:
        print(f"Budget Cap:    ${args.max_budget_usd:.4f} USD")
    print(f"Output CSV:    {output_file}")
    if mode == "run":
        print(f"Trials/Comb:   {args.trials} (Total {len(specs)} trials scheduled)")
    elif mode == "auto-calibrate":
        print(f"Calibration:   {args.calib_trials} trials x 3 squeeze levels x {len(models)} models (Total {len(specs)} trials)")
    else:
        print(f"Calibration:   {args.calib_trials} baseline trials x {len(models)} models (Total {len(specs)} trials)")
    print("=" * 70)

    if not args.dry_run:
        cost_summary = estimate_experiment_costs(
            specs,
            max_tokens=args.max_tokens,
            verbose=False,
            brief=args.brief,
            structured_output=args.structured_output,
            pricing_table=pricing_table,
            framing=args.framing,
        )
        print(
            f"Projected API Cost: ~${cost_summary['total_cost_usd']:.4f} USD "
            f"(~{cost_summary['total_prompt_tokens']:,} prompt + ~{cost_summary['total_completion_tokens']:,} compl tokens).\n"
        )
    else:
        print("[DRY-RUN] Local simulation mode: zero API calls; rows tagged data_source='dry_run'.\n")

    prior_results: list[TrialResult] = []
    if args.resume and output_file.exists():
        prior_results = _load_existing_results_from_csv(output_file)
        if args.skip_invalid:
            completed_ids = {r.trial_id for r in prior_results}
        else:
            completed_ids = {r.trial_id for r in prior_results if r.decision in ("ACCEPT", "DECLINE")}
        original_count = len(specs)
        specs = [s for s in specs if s.trial_id not in completed_ids]
        print(
            f"Resuming run from {output_file}: {len(completed_ids)} completed trials skipped, "
            f"{len(specs)} of {original_count} remaining."
        )

    api_key = os.getenv("OPENROUTER_API_KEY", "")
    runner = ExperimentRunner(
        api_key=api_key,
        concurrency=args.concurrency,
        dry_run=args.dry_run,
        output_file=output_file,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        seed=args.seed,
        base_url=args.base_url,
        brief=args.brief,
        structured_output=args.structured_output,
        disable_reasoning=args.disable_reasoning,
        max_budget_usd=args.max_budget_usd,
        pricing_table=pricing_table,
        resume_cmd=resume_cmd,
        framing=args.framing,
    )

    start_time = time.time()
    new_results = await runner.run_batch(specs)
    elapsed = time.time() - start_time

    all_results = prior_results + new_results
    valid_new = sum(1 for r in new_results if r.decision in ("ACCEPT", "DECLINE"))
    invalid_new = len(new_results) - valid_new

    print(f"\nExecution finished in {elapsed:.2f} seconds.")
    print(f"Saved {len(new_results)} new trials ({valid_new} valid, {invalid_new} invalid) to {output_file}")
    if not args.dry_run:
        print(f"Actual API spend (this session): ~${runner.cumulative_cost_usd:.5f} USD")

    if mode == "auto-calibrate":
        evaluate_auto_calibration(all_results)
    elif mode == "calibrate":
        evaluate_calibration(all_results, args.squeeze)
    else:
        print(f'\nTo analyze these results and generate publication charts, run:\n  python analyze.py --file "{output_file}"')


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
