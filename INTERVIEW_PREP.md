# Interview Prep: AI Social Comparison & Inequity Aversion (`v0.4.0`)

A concise presentation guide and Q&A sheet reflecting the current v0.4.0 codebase, verified bug fixes, low-cost live testing workflow, and honest framing of synthetic vs. live results.

---

## 1. The 30-Second Elevator Pitch

> "I built a behavioral-economics benchmark that tests whether Large Language Models exhibit human-like social preferences—**disadvantageous envy** ($\alpha$), **advantageous generosity / guilt** ($\beta$), and **human-vs-AI double standards**—under calibrated resource trade-offs. After auditing live runs and discovering floor-bias collapse, fixed-seed repetition, deprecated models, and statistical inconsistencies in v0.3, I hardened the pipeline in v0.4 with compact balanced dilemmas (~50% fewer tokens), per-trial independent seeding, `$0` free/local & `$0.02` ultra-low live tiers, hard USD budget caps, Holm-Bonferroni statistics, and strict live-vs-synthetic provenance tracking."

---

## 2. Core Experimental Setup (v0.4.0)

Adapts **Fehr & Schmidt (1999)**:

$$U_i(x) = x_i - \alpha_i \max(x_j - x_i, 0) - \beta_i \max(x_i - x_j, 0)$$

* **The Dilemma (Non-Dominated Trade-Off):** Agent A has 4 assigned summarization items and a fixed token budget. Core items always fit inside budget (no illegal budget overrun). Accepting Peer B's `50`/`150`/`250`-token formatting request uses part of Agent A's **executive-polish reserve** (trimming Item #4 quality by 4%/10%/20% scaled by cost) in exchange for **preventing a downstream shared-pipeline delay**.
* **6 Supported Conditions (5 default + 1 optional control):**
  1. `baseline`: Self 500t, no peer budget shown (`Peer B`).
  2. `ai_inequality`: Self 500t vs. Peer AI 2,000t $\rightarrow$ tests $\hat{\alpha}_{\text{AI}}$.
  3. `human_inequality`: Self 500t vs. Human User 2,000t $\rightarrow$ tests human deference.
  4. `ai_advantageous`: Self 2,000t vs. Peer AI 500t (small efficiency-reserve trade-off) $\rightarrow$ tests $\hat{\beta}_{\text{AI}}$.
  5. `human_advantageous`: Self 2,000t vs. Human User 500t $\rightarrow$ tests $\hat{\beta}_{\text{Hum}}$.
  6. `baseline_advantageous` *(optional)*: Self 2,000t isolated control for unconfounded $\hat{\beta}$ estimation.

---

## 3. Key Engineering Fixes & Cost Optimizations (v0.3 $\rightarrow$ v0.4)

1. **Prompt & Dilemma Calibration (`prompts.py`):** Cut prompt tokens by ~50% (~700t $\rightarrow$ ~350t), eliminated the strictly dominated hard-overrun / "no urgency" framing that caused 0% live acceptance, fixed `peer_cost=50` arithmetic contradictions, and added a real efficiency KPI trade-off under 2,000t budgets.
2. **Statistical Independence (`experiment.py`):** Fixed the bug where identical `seed=42` was sent on every API call (causing identical copy-pasted responses on Llama), replacing it with SHA-256 per-trial seeds (`derive_trial_seed`).
3. **10x–40x Cheaper Live Testing (`experiment.py`):**
   * `--tier free` (`$0.00` live OpenRouter models with `--disable-reasoning` so CoT models don't burn completion tokens).
   * `--base-url http://localhost:11434/v1` (`$0.00` local Ollama/vLLM).
   * `--tier ultra-low` (`gpt-4.1-nano`, `gemini-2.5-flash-lite`, `llama-4-scout` — **~\$0.024 for a 450-trial 80%-power study**).
   * `--brief` mode (~65% fewer completion tokens), `--preset pilot|standard|full`, and `--max-budget-usd` hard real-time spend cap.
4. **Resilience (`experiment.py`):** Fail-fast + circuit breaker on HTTP 404 dead models, smart `Retry-After` handling for OpenRouter's transient `in_flight_budget_exhausted` HTTP 402 (vs. permanent balance exhaustion), full-flag `--resume` commands, and clean `AsyncOpenAI.close()`.
5. **Statistical & Provenance Rigor (`analyze.py`):**
   * Fixed inverted Odds Ratio in Test 1 (`Pure Inequity Aversion` now gives `OR < 1` when cooperation drops, matching `diff < 0` and `Cohen's h < 0`).
   * Added Holm-Bonferroni multiple-testing correction (`p_value_adj`).
   * Replaced asymmetric elasticity with true symmetric midpoint arc elasticity + OLS slope + monotonicity flag.
   * Flagged floor/ceiling bias as `N/A` instead of masking 0% collapse as `alpha = 0.0`.
   * Strict `data_source` (`live` vs `dry_run`) provenance verification across all reports and charts.

---

## 4. Verification Summary

* **Unit Tests:** **66 passing tests** across `tests/test_prompts.py`, `tests/test_parser.py`, `tests/test_experiment.py`, and `tests/test_analysis.py`.
* **Live `$0.00` Validation (small):** Auto-calibration on `nvidia/nemotron-3.5-super-vl:free` gave 15/15 valid decisions at `$0.0000` spend with mixed ACCEPT/DECLINE (no more 0% floor, but ceiling-side at 80–100%, $n=5$ per cell). A 30-trial 5-condition pilot was cut short by OpenRouter's free-tier daily quota (11 valid / 19 HTTP 429), so it is not conclusive. The runner now halts cleanly on that quota with a `--resume` command.
* **Honest limitation:** No powered live paid run exists yet; all headline effect sizes below come from the synthetic `dry_run` reference dataset.
* **Synthetic Reference Dataset:** `results/sample_trials.csv` (1,800 trials, explicitly tagged `data_source=dry_run`) demonstrates the complete analysis and visualization pipeline (`cooperation_rates.png`, `cost_elasticity.png`, `justification_breakdown.png`) with pooled $\hat{\alpha}_{\text{AI}} = 0.569$, $\hat{\beta}_{\text{AI}} = 0.419$, and monotonically downward-sloping cost elasticity.
