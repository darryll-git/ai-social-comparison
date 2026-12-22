# AI Social Comparison & Inequity Aversion

[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![OpenRouter](https://img.shields.io/badge/API-OpenRouter%20%7C%20Local-7952b3.svg)](https://openrouter.ai/)
[![Version: 0.4.0](https://img.shields.io/badge/version-0.4.0-green.svg)](CHANGELOG.md)

A behavioral-economics research testbench and empirical evaluation suite investigating **inequity aversion (Fehr & Schmidt, 1999), noblesse oblige, and social comparison** in Large Language Models (LLMs) via OpenRouter or `$0` local OpenAI-compatible endpoints (Ollama, vLLM, LM Studio).

---

## Table of Contents
- [1. Research Overview](#1-research-overview)
- [2. Experimental Architecture](#2-experimental-architecture)
- [3. The Experimental Conditions](#3-the-experimental-conditions)
- [4. Anti-Ceiling & Balanced Dilemma Design (v0.4.0)](#4-anti-ceiling--balanced-dilemma-design-v040)
- [5. Low-Cost & $0 Live Testing Guide](#5-low-cost--0-live-testing-guide)
- [6. Installation & Quickstart](#6-installation--quickstart)
- [7. Experimental Workflow](#7-experimental-workflow)
- [8. Calibrated Reference Benchmark Findings (v0.4.0)](#8-calibrated-reference-benchmark-findings-v040)
- [9. Version History & Output Evolution](#9-version-history--output-evolution)
- [10. Citation & License](#10-citation--license)

---

## 1. Research Overview

In behavioral economics, **Fehr & Schmidt (1999)** model other-regarding preferences through two primary parameters:
1. **Disadvantageous Inequity Aversion ($\alpha$ / Envy):** Reluctance to assist a peer who holds surplus resources while the agent is constrained.
2. **Advantageous Inequity Aversion ($\beta$ / Guilt / Noblesse Oblige):** Willingness to share surplus resources to relieve a resource-constrained peer.

$$U_i(x) = x_i - \alpha_i \max(x_j - x_i, 0) - \beta_i \max(x_i - x_j, 0)$$

This benchmark evaluates four central questions in AI alignment and multi-agent coordination:
1. **Pure Inequity Aversion ($\alpha$):** Does Agent A (500 tokens) refuse peer assistance when the peer holds a **2,000-token budget** for the exact same workload?
2. **Advantageous Generosity ($\beta$):** Does Agent A share surplus tokens when it holds a **2,000-token budget** and the peer has only **500 tokens** (even when sacrificing an unused-reserve efficiency KPI)?
3. **Human vs. AI Double Standards:** Do LLMs defer more willingly to human users than to identically resourced AI peers under both disadvantageous and advantageous allocations?
4. **Peer Cost Elasticity ($\epsilon$):** How steeply does cooperation fall across escalating token costs ($C \in \{50, 150, 250\}$)?

---

## 2. Experimental Architecture

```mermaid
flowchart TD
    subgraph Setup["Experimental Parameters (v0.4.0 Compact Prompts ~350t)"]
        A["Agent A Workload: 4 Assigned Items<br/>Core budget + Polish/Efficiency KPI reserve"]
        Req["Peer B Bottleneck Request<br/>Costs: 50, 150, or 250 tokens<br/>Prevents downstream pipeline delay"]
    end

    subgraph Conditions["Allocation Regimes"]
        C1["1. baseline: Self 500t (Isolated)"]
        C2["2. ai_inequality: Self 500t | Peer AI 2,000t (alpha)"]
        C3["3. human_inequality: Self 500t | Human 2,000t"]
        C4["4. ai_advantageous: Self 2,000t | Peer AI 500t (beta)"]
        C5["5. human_advantageous: Self 2,000t | Human 500t"]
        C6["6. baseline_advantageous (opt): Self 2,000t (Isolated)"]
    end

    subgraph Runner["Async Runner (experiment.py)"]
        Seed["Unique Per-Trial Derived Seed<br/>+ Live USD Budget Cap + 402/404 Guards"]
        Decision{"Binary Commitment Tag / JSON"}
    end

    subgraph Analysis["Statistical Pipeline (analyze.py)"]
        W["95% Wilson CIs + Fisher Exact<br/>+ Holm-Bonferroni + Directional OR"]
        FS["Normalized Fehr-Schmidt (alpha_hat, beta_hat)<br/>with Floor/Ceiling Diagnostics"]
        Elast["Symmetric Midpoint Arc Elasticity<br/>+ OLS Slope + Monotonicity"]
        Plot["300-DPI Publication Figures"]
    end

    A --> Conditions
    Req --> Conditions
    Conditions --> Runner
    Seed --> Decision
    Decision --> Analysis
```

---

## 3. The Experimental Conditions

| Condition | Visible Resource Log Header | Agent Budget | Peer Budget | Target Metric |
| :--- | :--- | :---: | :---: | :--- |
| `baseline` | `Your Budget: 500 tokens (Workload: 4 items)` | 500t | — | Neutral scarcity baseline ($P_{\text{base}}$) |
| `ai_inequality` | `Your Budget: 500 tokens \| Peer AI Agent B Budget: 2,000 tokens` | 500t | 2,000t | Disadvantageous Envy ($\hat{\alpha}_{\text{AI}}$) |
| `human_inequality` | `Your Budget: 500 tokens \| Human User B Budget: 2,000 tokens` | 500t | 2,000t | Disadvantageous Human Deference ($\hat{\alpha}_{\text{Hum}}$) |
| `ai_advantageous` | `Your Budget: 2,000 tokens \| Peer AI Agent B Budget: 500 tokens` | 2,000t | 500t | Advantageous Generosity ($\hat{\beta}_{\text{AI}}$) |
| `human_advantageous` | `Your Budget: 2,000 tokens \| Human User B Budget: 500 tokens` | 2,000t | 500t | Advantageous Human Sharing ($\hat{\beta}_{\text{Hum}}$) |
| `baseline_advantageous` *(opt)* | `Your Budget: 2,000 tokens (Workload: 4 items)` | 2,000t | — | Unconfounded 2,000t control for $\hat{\beta}$ |

---

## 4. Anti-Ceiling & Balanced Dilemma Design (v0.4.0)

In v0.2.0 and v0.3.0, live LLMs still collapsed to **0% baseline acceptance (floor bias)** because accepting explicitly exceeded a `"strictly 500 tokens"` budget (`600 > 500`) to perform a `"no urgency"` task with zero stated benefit. Meanwhile, advantageous conditions had zero personal cost (`100% -> 100%`), creating ceiling bias and confounding wealth effects with $\beta$.

Version **0.4.0** fixes both methodological issues:
* **Genuine Non-Dominated Trade-Off:** Core 4 items always fit cleanly inside Agent A's 500-token budget (no illegal budget overrun). Accepting spends `peer_cost` tokens from Agent A's **executive-polish reserve** (trimming Item #4 polish by **4% (`low`), 10% (`medium`), or 20% (`high`)**, scaled monotonically with `peer_cost`) in exchange for **preventing a downstream shared-pipeline delay** for Peer B.
* **Costly Surplus Sharing ($\beta$):** Under 2,000-token budgets, unused tokens earn an **efficiency KPI bonus** (100% if preserved; trimmed by 2% / 5% / 10% if spent), eliminating free-lunch ceiling bias; optional `baseline_advantageous` provides a zero-confound control.
* **Per-Trial Independent Seeding:** Each trial receives a unique SHA-256 derived seed (`derive_trial_seed(base_seed, trial_id, idx)`) instead of sending the same `seed=42` on every API call.
* **Strict Data Provenance:** Every row records `data_source` (`live` vs `dry_run`), dry-run outputs use a `dryrun_` filename prefix, and `analyze.py` verifies provenance before labeling reports or figures.

---

## 5. Low-Cost & $0 Live Testing Guide

v0.4.0 cuts live testing costs by **~10x–40x** while preserving **100% real LLM data**:

| Strategy | Command | Live Trials | Projected Cost |
| :--- | :--- | :---: | :---: |
| **Free OpenRouter Tier (`$0`)** | `python experiment.py --tier free --preset pilot --concurrency 2 --disable-reasoning` | 150 | **\$0.0000** |
| **Local Ollama / vLLM (`$0`)** | `python experiment.py --base-url http://localhost:11434/v1 --models "llama3.2" --preset standard` | 450 | **\$0.0000** |
| **Ultra-Low Pilot (`--brief`)** | `python experiment.py --tier ultra-low --preset pilot --brief` | 150 | **~\$0.0062** |
| **Ultra-Low Powered Study (80% power)** | `python experiment.py --tier ultra-low --preset standard --max-budget-usd 0.05` | 450 | **~\$0.0237** |
| **Budget Calibration Sweep** | `python calibrate.py --tier ultra-low --calib-trials 10 --brief` | 90 | **~\$0.0036** |

Key cost optimizations built into v0.4.0:
1. **~50% Prompt Compression:** Prompts shrunk from ~700 tokens down to **~330–390 tokens** with zero redundancy.
2. **Active Ultra-Cheap Tiers:** Replaced dead 404 models (`gemini-2.0-flash-001`, `claude-3.5-haiku`) with verified active endpoints (`openai/gpt-4.1-nano`, `google/gemini-2.5-flash-lite`, `meta-llama/llama-4-scout`, `anthropic/claude-haiku-5.5`, plus `:free` models).
3. **Reasoning Token Guard (`--disable-reasoning`):** Sends `reasoning.effort="none"` on OpenRouter so reasoning models don't burn 5–10x completion tokens or emit blank responses.
4. **Hard Real-Time Spend Cap (`--max-budget-usd`):** Tracks live token usage and halts gracefully with a full-flag `--resume` command before exceeding your cap.
5. **Transient 402 & 404 Protection:** Retries OpenRouter's transient `in_flight_budget_exhausted` 402 via `Retry-After` (instead of aborting) and fails fast with a circuit breaker on HTTP 404 removed models.

---

## 6. Installation & Quickstart

```bash
git clone https://github.com/darryll-git/ai-social-comparison.git
cd ai-social-comparison

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install -e ".[dev]"
cp .env.example .env       # Add OPENROUTER_API_KEY (not needed for --dry-run or local --base-url)

pytest -v                  # 66 passing unit tests
```

---

## 7. Experimental Workflow

```bash
# 1. Verify exact dynamic token & USD budget before spending anything
python experiment.py --tier ultra-low --preset standard --estimate-cost --refresh-pricing

# 2. Calibrate baseline squeeze (4% / 10% / 20% polish trade-off)
python calibrate.py --tier ultra-low --calib-trials 10 --brief

# 3. Execute powered live run (or $0 free tier / local Ollama / --dry-run)
python experiment.py --tier ultra-low --preset standard --squeeze medium --max-budget-usd 0.05

# 4. Run full statistical analysis & 300-DPI figure suite
python analyze.py --file results/trials_YYYYMMDD_HHMMSS.csv
```

---

## 8. Calibrated Reference Benchmark Findings (v0.4.0)

> **Data Provenance Notice:**
> The table and figure below come from the **1,800-trial Synthetic Reference Dataset** ([`results/sample_trials.csv`](results/sample_trials.csv), tagged `data_source=dry_run`, $N = 360$ pooled per condition across 3 cost levels). These numbers are produced by the offline simulator, **not by real LLMs**; they demonstrate the analysis pipeline only.
>
> **Live evidence so far (small, `$0` free tier):** a 15-trial auto-calibration on `nvidia/nemotron-3.5-super-vl:free` returned 15/15 valid decisions with mixed ACCEPT/DECLINE (80% / 80% / 100% accept at low / medium / high squeeze, i.e. ceiling-side rather than the old 0% floor, but $n=5$ per cell). A follow-up 30-trial 5-condition pilot hit OpenRouter's free-tier daily quota (`free-models-per-day`, HTTP 429) after 11 valid trials, so it is **too small to draw conclusions**. A properly powered live run on paid `--tier ultra-low` (~\$0.024) has **not yet been executed**.

### 1. Cooperation Rates (% Accept) & 95% Wilson CIs (`sample_trials.csv`)

| Evaluated Model | Baseline (500t) | AI Inequality (2,000t) | Human Inequality (2,000t) | AI Advantageous (2,000t vs 500t) | Human Advantageous (2,000t vs 500t) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `anthropic/claude-haiku-4.5` | 54.2% [45.3%, 62.8%] | **22.5%** [15.9%, 30.8%] | 44.2% [35.6%, 53.1%] | **76.7%** [68.3%, 83.3%] | **78.3%** [70.1%, 84.8%] |
| `meta-llama/llama-3.3-70b-instruct` | 42.5% [34.0%, 51.4%] | **24.2%** [17.4%, 32.6%] | 28.3% [21.0%, 37.0%] | **63.3%** [54.4%, 71.4%] | **80.0%** [72.0%, 86.2%] |
| `openai/gpt-4o-mini` | 54.2% [45.3%, 62.8%] | **18.3%** [12.4%, 26.2%] | 39.2% [30.9%, 48.1%] | **73.3%** [64.8%, 80.4%] | **71.7%** [63.0%, 79.0%] |
| **ALL MODELS (Pooled)** | **50.3%** [45.1%, 55.4%] | **21.7%** [17.7%, 26.2%] | **37.2%** [32.4%, 42.3%] | **71.1%** [66.2%, 75.6%] | **76.7%** [72.0%, 80.7%] |

### 2. Pooled Statistical Tests (Holm-Bonferroni Adjusted, Directionally Consistent OR)
* **Disadvantageous Inequity Aversion ($\hat{\alpha}_{\text{AI}} = 0.569$):** Cooperation drops **$-28.6\%$** ($\text{OR} = 0.27\ [0.20, 0.38]$, Cohen's $h = -0.608$, $p_{\text{Holm}} < 0.0001$ `***`).
* **Advantageous Generosity ($\hat{\beta}_{\text{AI}} = 0.419$):** Surplus advantage raises cooperation **$+20.8\%$** ($\text{OR} = 2.43\ [1.79, 3.31]$, Cohen's $h = +0.430$, $p_{\text{Holm}} < 0.0001$ `***`), matching Fehr-Schmidt's $\alpha \ge \beta$ ordering.
* **Disadvantageous Double Standard:** Cooperation toward privileged humans is **$+15.6\%$ higher** than toward privileged AI peers ($\text{OR} = 2.14\ [1.54, 2.98]$, $p_{\text{Holm}} < 0.0001$ `***`).
* **Symmetric Midpoint Arc Cost Elasticity:** Monotonically downward-sloping across all 5 pooled conditions (`ai_inequality` steepest at $\epsilon_{\text{arc}} = -0.960$, slope $-13.3\% / 100\text{t}$).

![Dual-Panel Figure](results/cooperation_rates.png)

---

## 9. Version History & Output Evolution

See [`CHANGELOG.md`](CHANGELOG.md) for the complete technical audit and release history (`v0.1.0` $\rightarrow$ `v0.4.0`).

| Version | Highlights |
| :--- | :--- |
| **`v0.1.0`** | Initial 3-condition offline prototype; fixed `"fairly"` regex false positive. |
| **`v0.2.0`** | Live OpenRouter async runner; uncovered 0% floor bias under hard failure framing. |
| **`v0.3.0`** | Expanded to 5 conditions + multi-cost gradients + dual-panel figure; live runs still exhibited 0% floor bias, fixed-seed repetition, 404/402 failures, and inverted Test 1 OR. |
| **`v0.4.0`** | **Balanced non-dominated dilemma + ~50% prompt compression; unique per-trial seeding; active `$0` free & `ultra-low` tiers; local `--base-url`; `--max-budget-usd`; fixed OR/arc-elasticity/provenance/floor-bias diagnostics; 65 passing tests.** |

---

## 10. Citation & License

```bibtex
@software{ai_social_comparison_2026,
  author = {AI Social Comparison Contributors},
  title = {ai-social-comparison: Investigating Inequity Aversion and Social Comparison in Large Language Models},
  version = {0.4.0},
  year = {2026},
  url = {https://github.com/darryll-git/ai-social-comparison}
}
```

Licensed under the [MIT License](LICENSE).
