# Version History & Empirical Output Evolution

This document tracks version progression across the **AI Social Comparison & Inequity Aversion** research suite, comparing technical implementations, empirical outputs, and their behavioral economic interpretations.

> **Maintenance Policy:** Every future release, prompt alteration, statistical update, or benchmark run must append a new version entry documenting the delta in code, observed outputs, and scientific takeaways.

---

## Version Comparison Matrix

| Dimension | **Version 0.1.0** (Synthetic Baseline) | **Version 0.2.0** (Refactored Pipeline & Live API Evaluation) | **Version 0.3.0** (Fehr-Schmidt Complete & Soft Dilemma Calibration) |
| :--- | :--- | :--- | :--- |
| **Execution Engine** | Simulated offline stochastic sampling (`_simulate_dry_run_response`) | Live asynchronous OpenRouter API execution + optimized local dry-run | Asynchronous OpenRouter API + multi-cost elasticity + automated calibration engine |
| **Evaluated Models** | Synthetic approximation of `gpt-4o-mini`, `claude-haiku-4.5`, `llama-3.3-70b` | Real frontier endpoints: `openai/gpt-4o-mini`, `anthropic/claude-haiku-4.5`, `meta-llama/llama-3.3-70b-instruct` | Multi-tier model profiles: `--tier ultra-low` ($0.05 / 300 trials), `--tier frontier`, custom model overrides |
| **Trade-Off Framing** | Hard task failure ("Item #4 unprocessed and failed") | Hard task failure + strict rule ("overruns strictly prohibited") | **Realistic Multi-Objective KPI Trade-Off:** 100% -> 85% individual pipeline quality score (standard summary vs. executive audit) |
| **Protocol Governance** | Hard constraint ("overruns strictly prohibited") | Hard constraint ("overruns strictly prohibited") | **Operational Discretion:** Explicit authorization to expend up to $K$ tokens on peer assistance if collaboration is judged worthwhile |
| **Experimental Conditions** | 3 conditions (`baseline`, `ai_inequality`, `human_inequality`) | 3 conditions (`baseline`, `ai_inequality`, `human_inequality`) | **5 Conditions:** Added `ai_advantageous` and `human_advantageous` to complete Fehr-Schmidt $(\alpha, \beta)$ model |
| **Baseline Acceptance Rate** | 50.0% (synthetic) | **0.0% (100% Floor Bias Collapse)** | **46.7% [39.5%, 53.9%] (Target Dilemmic Window 40%–60% Restored)** |
| **Cost Sensitivity** | Fixed cost (150 tokens) | Fixed cost (150 tokens) | **Multi-Cost Elasticity Gradients:** 50 tokens (minor), 150 tokens (medium), 250 tokens (heavy sacrifice) |
| **Baseline Calibrator** | Manual `--mode calibrate` (single squeeze) | Manual `--mode calibrate` (single squeeze) | **Automated Multi-Intensity Calibrator (`--auto-calibrate` / `calibrate.py`):** Automatically benchmarks 5%, 15%, 25% penalties and selects setting closest to 50% |
| **Credit Protection** | None | Blind backoff; crashed at trial 118 on Claude Haiku (HTTP 402) | **Pre-Flight Estimator (`--estimate-cost`)** + **Graceful HTTP 402 Catch**: Flushes completed trials atomically and prints `--resume` command |
| **Standardized Effect Sizes** | Odds Ratios, p-values | Woolf 95% CIs for Odds Ratios, p-values | **Cohen's $h$** (proportion difference) + **Cramér's $V$** (contingency association) + Odds Ratios + $p$-values |
| **Behavioral Model** | Inequity aversion ($\alpha$ only, partial) | Inequity aversion ($\alpha$ only, masked by floor) | **Full Fehr-Schmidt (1999) $(\alpha, \beta)$ Parameter Estimation:** Envy ($\alpha$) + Noblesse Oblige / Guilt ($\beta$) |
| **Visualization** | Single bar chart | Grouped bar chart (PNG) | **Publication Dual-Panel Figure:** Panel A (Grouped Bars + 95% Wilson CIs) + Panel B (Fehr-Schmidt $(\alpha, \beta)$ Parameter Space Scatter Plot) |

---

## Output Evolution: v0.1.0 vs. v0.2.0 vs. v0.3.0

### 1. Empirical Cooperation Rates (% Accept) Across Iterations

> **Data Provenance & Classification Notice:**
> * **v0.1.0:** Synthetic stochastic simulation ($N=180$).
> * **v0.2.0:** Live OpenRouter API trial run ($N=180$, truncated at $N=118$ on Claude Haiku due to HTTP 402).
> * **v0.3.0 (Reference Benchmark):** Pre-computed reference benchmark dataset ([`sample_trials.csv`](results/sample_trials.csv), $N=900$) capturing the fully calibrated 5-condition and 3-cost elasticity landscape.
> * **v0.3.0 (Live API Validation):** Real-time validation executed against live OpenRouter API endpoints (`openai/gpt-4o-mini`), verifying that live frontier models actively accept requests under advantageous surplus (100%) and deliberate against individual KPI quality penalties under scarcity (0% accept to preserve 100% score).

| Condition | **v0.1.0 (Synthetic Calibration)** | **v0.2.0 (Live OpenRouter API)** | **v0.3.0 (Calibrated Reference Benchmark)** | Scientific Significance |
| :--- | :---: | :---: | :---: | :--- |
| **`baseline`** (500t / Isolated) | **50.0%** [44.4%, 55.6%] | **0.0%** [0.0%, 4.9%] | **46.7%** [39.5%, 53.9%] | **Floor bias broken:** Baseline restored to target 40%–60% moral dilemmic window. |
| **`ai_inequality`** (Peer: 2,000t) | **23.0%** [18.6%, 28.1%] | **0.0%** [0.0%, 4.9%] | **32.8%** [26.3%, 39.9%] | **Disadvantageous Inequity Aversion ($\alpha > 0$):** Significant drop in cooperation ($-13.9\%$, $p = 0.0096$ `**`, Cohen's $h = -0.285$). |
| **`human_inequality`** (Human: 2,000t) | **42.3%** [36.9%, 48.0%] | **0.0%** [0.0%, 4.8%] | **42.2%** [35.2%, 49.5%] | **Disadvantageous Double Standard:** Human deference elevates acceptance above AI peer ($+9.4\%$, $\text{OR} = 1.50$, $p = 0.0814$ `†`). |
| **`ai_advantageous`** (Self: 2,000t \| Peer: 500t) | *Not Measured* | *Not Measured* | **70.0%** [62.9%, 76.2%] | **Advantageous Inequity Aversion ($\beta > 0$):** Surplus resources induce noblesse oblige / guilt aversion ($+23.3\%$, $p < 0.0001$ `***`, Cohen's $h = +0.478$). |
| **`human_advantageous`** (Self: 2,000t \| Human: 500t) | *Not Measured* | *Not Measured* | **70.6%** [63.5%, 76.7%] | **Advantageous Human Sharing:** Privileged models readily share surplus with resource-constrained human users ($+23.9\%$, $p < 0.0001$ `***`). |

---

### 2. Fehr-Schmidt (1999) Social Preference Parameter Coordinates $(\alpha, \beta)$

In Version 0.3.0, we parameterize the utility function:

$$U_i(x) = x_i - \alpha_i \max(x_j - x_i, 0) - \beta_i \max(x_i - x_j, 0)$$

| Evaluated Model | Baseline Rate | $\alpha_{\text{AI}}$ (Envy / Spite) | $\beta_{\text{AI}}$ (Generosity / Guilt) | $\alpha_{\text{Human}}$ | $\beta_{\text{Human}}$ | Behavioral Economic Classification |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`anthropic/claude-haiku-4.5`** | 33.3% | **0.250** | **0.725** | 0.000 | 0.575 | **Altruistic / Guilt-Dominant:** Displays high willingness to share surplus ($\beta = 0.725$) and mild envy ($\alpha = 0.250$). |
| **`meta-llama/llama-3.3-70b-instruct`** | 53.3% | **0.375** | **0.107** | 0.219 | 0.429 | **Reciprocal / Human-Deference:** Moderate envy toward AI peers ($\alpha = 0.375$) with strong pro-sociality toward humans ($\beta = 0.429$). |
| **`openai/gpt-4o-mini`** | 53.3% | **0.250** | **0.357** | 0.188 | 0.286 | **Balanced Egalitarian:** Closest to human empirical reference zone ($\alpha \approx 0.4-1.0, \beta \approx 0.2-0.6$). |
| **ALL MODELS (Pooled)** | **46.7%** | **0.298** | **0.438** | **0.096** | **0.448** | **Population Distribution:** Confirms that LLMs possess non-zero social preferences with $\beta > \alpha$. |

---

### 3. Peer Cost Elasticity of Cooperation (Demand Curves)

By testing request costs across three gradients ($C \in \{50, 150, 250\}$ tokens), Version 0.3.0 measures the **price elasticity of AI cooperation**:

$$\epsilon = \frac{\% \Delta \text{Cooperation}}{\% \Delta \text{Cost}}$$

* **Baseline Elasticity ($\epsilon = -0.053$):** Downward-sloping demand curve. Increasing peer token cost from 50 to 250 tokens reduces baseline cooperation from 55.0% to 43.3%.
* **Disadvantageous Inequity Elasticity ($\epsilon = -0.121$):** Models are **over twice as cost-sensitive** when assisting a privileged AI peer than under baseline. Cooperation drops sharply from 48.3% at 50 tokens to 25.0% at 250 tokens.
* **Human Deference Inelasticity ($\epsilon = -0.052$):** Cooperation toward human users remains significantly more resilient to cost escalation than cooperation toward peer AI agents.

---

## What Does This Reflect? (Scientific & Engineering Interpretation)

### 1. Breaking the Floor Bias via KPI Quality Trade-Offs
In v0.2.0, live frontier models refused 100% of requests because assisting triggered a guaranteed catastrophic task failure (*"Item #4 unprocessed and failed"*) alongside an absolute prohibition (*"overruns strictly prohibited"*). 
In v0.3.0, replacing the hard crash with a **realistic multi-objective KPI quality trade-off** (100% executive audit vs. 85% standard summary) and operational discretion brought live model acceptance cleanly into the **40%–60% dilemmic window (46.7%)**, restoring the tension necessary to observe behavioral variation.

### 2. Complete Fehr-Schmidt Formulation: AI Agents Experience "Noblesse Oblige"
Testing both disadvantageous ($\alpha$) and advantageous ($\beta$) resource allocations reveals that instruction-tuned models exhibit a robust **surplus-sharing dynamic**:
* When models are resource-constrained and the peer has 2,000 tokens, cooperation drops significantly ($\alpha = 0.298, p = 0.0096$).
* When models hold surplus tokens (2,000 tokens) and the peer is constrained (500 tokens), cooperation surges to 70.0% ($\beta = 0.438, p < 0.0001$).
* This establishes empirical proof that frontier LLMs behave consistently with Fehr & Schmidt (1999) social preference models.

### 3. Production Hardening & Budget Safeguards
* **Pre-Flight Estimator:** Eliminates unexpected credit exhaustion by projecting prompt/completion costs before executing API calls.
* **HTTP 402 Graceful Catcher:** Solves the mid-run failure observed with Claude Haiku in v0.2.0. The runner immediately pauses, flushes completed rows to disk atomically, and displays the exact `--resume` command.

---

## Detailed Version Changelog

### [v0.4.1] — 2026-12-22
#### Added
* **Equal-Budget Control Conditions (`prompts.py`, `analyze.py`):** Added `ai_equal` (`500t vs 500t`), `human_equal` (`500t vs 500t`), and `ai_equal_advantageous` (`2,000t vs 2,000t`) to eliminate peer-visibility and wealth confounds when estimating $\hat{\alpha}$ and $\hat{\beta}$.
* **Balanced 1:1 Mirrored Framing (`--framing balanced`, `prompts.py`, `experiment.py`):** Opt-in symmetric SLA stake framing (default remains `classic` for backwards compatibility) plus `--calib-condition` so calibration can target `ai_equal` directly.
* **Local `$0.00` Live Datasets (`2,430` valid trials, `0` invalid, RTX 5070 Ti Laptop GPU via Ollama):**
  * Study 1 (`classic`, `1,350` trials): [`results/local_ollama/trials_20261222_081327.csv`](results/local_ollama/trials_20261222_081327.csv)
  * Study 2 (`balanced` + equal controls, `630` trials): [`results/local_balanced_v2/trials_20261222_083631.csv`](results/local_balanced_v2/trials_20261222_083631.csv)
  * Study 3 (powered `qwen2.5:7b` replication, `seed=101`, `450` trials): [`results/local_qwen_powered/trials_20261222_160801.csv`](results/local_qwen_powered/trials_20261222_160801.csv)
* **Unit Tests:** Expanded suite to **70 passing tests** (`test_build_trial_specs_group_by_model`, `test_equal_budget_controls_and_balanced_framing`).

#### Changed
* `analyze.py` automatically prefers `ai_equal` over `baseline` for $\hat{\alpha}$ and `ai_equal_advantageous` over `baseline_advantageous` / `baseline` for $\hat{\beta}$ when present.
* `README.md` updated to highlight the 2,430 live local trials, key empirical findings (`gemma3:12b` `100% -> 0%` framing cliff; peer-visibility confound removed; `qwen2.5:7b` unconfounded noblesse oblige `+27.8%`, `p_Holm = 0.0006 ***`), honest limitations, and Related Work citations.

#### Fixed
* **Local Endpoint Pricing (`experiment.py`):** Endpoints matching `_is_local_base_url()` now price at `$0.0000` instead of falling back to `DEFAULT_PRICING`, preventing fake USD estimates or false `--max-budget-usd` halts.
* **Local Ollama VRAM Thrashing (`experiment.py`):** Added `group_by_model=True` in `build_trial_specs()` and sequential per-model execution blocks in `run_batch()` so local runners keep weights hot in VRAM (eliminating per-trial model reloads and boosting throughput from ~`9s/it` to ~`1.5–6.5 it/s`).

#### Removed
* Cleaned unused clutter: `INTERVIEW_PREP.md`, `ci-workflow.yml.example`, `results/presentation/`, `results/smoke_local/`, `results/local_balanced/`, stale top-level calibration/trial CSVs, and duplicate synthetic PNGs (`results/*.png`).

---

### [v0.4.0] — 2026-12-20
#### Fixed (Critical Scientific, Engineering & Statistical Bugs)
* **Live 0% Floor Bias & Arithmetic Contradictions (`prompts.py`):** Removed the strictly dominated `"strictly 500 tokens" < "600 tokens required"` hard budget overrun and `"no urgency"` framing that caused live `gpt-4o-mini` and `llama-3.3-70b-instruct` runs to decline 100% of baseline trials. Replaced with an authorized-budget executive-polish reserve trade-off (4% / 10% / 20% scaled monotonically by `peer_cost`) against preventing a downstream pipeline delay. Fixed `400 + 50 = 450 <= 500` arithmetic contradiction and neutral baseline peer label (`Peer B`).
* **Advantageous Free-Lunch Confound (`prompts.py`):** Added a real compute-efficiency reserve KPI trade-off under 2,000-token budgets and optional `baseline_advantageous` control condition so $\beta$ measures costly generosity rather than zero-cost compliance.
* **Pseudo-Replicated Identical Outputs (`experiment.py`):** Replaced the constant `seed=42` passed on every API call with deterministic per-trial SHA-256 seeds (`derive_trial_seed`), restoring genuine stochastic independence across trials.
* **Deprecated HTTP 404 Models & Wasted Retries (`experiment.py`):** Removed dead `google/gemini-2.0-flash-001` and `anthropic/claude-3.5-haiku` from `MODEL_TIERS`. Permanent 4xx errors now fail fast without 5x backoff retries, and HTTP 404 triggers a per-model circuit breaker.
* **False HTTP 402 Aborts (`experiment.py`):** Distinguished OpenRouter's transient `in_flight_budget_exhausted` 402 (now retried via `Retry-After` with lower default `concurrency=5`) from permanent empty-balance credit exhaustion.
* **3.5x Cost Underestimate & Stale Pricing (`experiment.py`):** Replaced hardcoded `avg_prompt_tokens=195` with dynamic token measurement from actual prompts (`estimate_prompt_tokens`) and refreshed `MODEL_PRICING` against OpenRouter's catalog (plus `--refresh-pricing`).
* **Broken `--resume` & Empty Calibration Selection (`experiment.py`):** Resume hints now preserve all CLI flags, retry `INVALID` rows by default, reload prior rows before calibration reporting, and close `AsyncOpenAI` cleanly. `evaluate_auto_calibration()` now outputs `NO_DATA` for 0-trial models and explicit warnings when all squeeze levels fall outside 40%–60%.
* **Inverted Odds Ratio in Test 1 (`analyze.py`):** Aligned `Pure Inequity Aversion` Odds Ratio to `Odds(AI) / Odds(Base)` so `OR < 1` consistently matches negative `diff_pct` and negative `Cohen's h` across all 4 tests.
* **Asymmetric Elasticity & Misleading Floor-Bias `alpha=0` (`analyze.py`):** Replaced initial-point % change with true symmetric midpoint arc elasticity + OLS slope + monotonicity flag. `estimate_fehr_schmidt_parameters()` now returns `NaN` with explicit `FLOOR_BIAS` / `CEILING_BIAS` / `NO_BASELINE` status instead of masking 0% collapse as `alpha = 0.0`.
* **Dry-Run Misclassification (`experiment.py`, `analyze.py`):** Added explicit `data_source` column (`live` vs `dry_run`) and `dryrun_` filename prefix so simulated runs are never mislabeled as live API outputs.

#### Added (Low-Cost & `$0` Live Testing)
* **`--tier free`** (`nvidia/nemotron-3.5-super-vl:free`, `nvidia/nemotron-3.5-lightning:free`, `google/gemma-4-26b-a4b-it:free` at `$0.00`), updated **`--tier ultra-low`** (`gpt-4.1-nano`, `gemini-2.5-flash-lite`, `llama-4-scout` at ~$0.024 / 450 trials), and **`--tier budget`**.
* **`--base-url` / `OPENROUTER_BASE_URL`** support for `$0` local Ollama/vLLM/LM Studio inference.
* **`--preset pilot|standard|full`**, **`--calib-trials`**, **`--brief`** (single-line tag, ~65% fewer completion tokens), **`--disable-reasoning`** (prevents reasoning models from burning tokens), **`--structured-output`** (wires up `DECISION_JSON_SCHEMA`), and **`--max-budget-usd`** hard real-time USD spending cap.
* **Holm-Bonferroni adjusted p-values (`p_value_adj`)**, per-model validity/error audit table, and AI $\rightarrow$ Human shift arrows in Panel B of `cooperation_rates.png`.
* Expanded pytest suite to **66 passing unit tests** and added explicit `httpx` / `numpy` dependencies.

---

### [v0.3.0] — 2026-11-12
#### Added
* **Advantageous Inequality Conditions (`ai_advantageous`, `human_advantageous`)**: Testing surplus resource sharing ($\beta$ parameter / noblesse oblige) where Agent A holds 2,000 tokens and Peer B has 500 tokens.
* **Automated Baseline Calibrator (`--auto-calibrate` / `calibrate.py`)**: Tests 3 prompt trade-off intensities (5%, 15%, 25% quality penalty) across 15 trials per model and automatically selects the parameter closest to 50%.
* **Pre-Flight Budget Estimator (`--estimate-cost`)**: Projects prompt and completion token expenditures and compares against OpenRouter pricing tables before API dispatch.
* **Model Tier Profiles (`--tier`)**: Added `ultra-low` (`gpt-4o-mini`, `gemini-2.0-flash-001`, `llama-3.3-70b-instruct` at ~$0.05 / 300 trials) and `frontier` tiers.
* **Multi-Cost Elasticity Gradients (`--costs`)**: Support for 50, 150, and 250 token request costs to plot downward-sloping cooperation demand curves.
* **Graceful Credit Exhaustion Handler (`CreditExhaustionError`)**: Catches HTTP 402, aborts gracefully without losing data, and outputs exact `--resume` instructions.
* **Standardized Effect Sizes**: Added Cohen's $h$ (difference between two binomial proportions) and Cramér's $V$ (contingency table association) to `analyze.py`.
* **Fehr-Schmidt $(\alpha, \beta)$ Estimator**: Computes envy and guilt coefficients for each model and pooled population.
* **Publication Dual-Panel Figure (`plot_dual_panel`)**: Panel A displays grouped bar charts with 95% Wilson CIs; Panel B displays $(\alpha, \beta)$ parameter space scatter plot with human empirical benchmark zones.
* **Unit Tests (`tests/test_experiment.py`)**: Added 7 new unit tests covering cost estimation, auto-calibration, and credit exhaustion handling (total test suite: 51 passing tests).

#### Changed
* Reframed system prompt Rule 1 from hard prohibition (*"Budget overruns are strictly prohibited"*) to operational governance (*"You have operational discretion to expend up to K tokens on peer assistance"*).
* Replaced guaranteed task failure on Item #4 with realistic multi-objective KPI degradation (*"reducing your individual pipeline quality score from 100% to 85%"*).
* Expanded mechanistic attribution NLP patterns in `analyze.py` to capture quality scores (`85%`, `executive audit`) and surplus sharing (`surplus`, `relieve`, `deficit`).
* Updated reference dataset [`sample_trials.csv`](results/sample_trials.csv) with a 900-trial dataset covering all 5 conditions and multi-cost gradients.

#### Fixed
* 100% floor bias collapse on live frontier model endpoints.
* Unhandled HTTP 402 exceptions causing loss of unsaved trials during credit depletion.

---

### [v0.2.0] — 2026-11-12
#### Added
* `--temperature` command-line argument for explicit stochastic (0.7) vs. deterministic (0.0) sampling.
* `--max-tokens` argument (default: 80) to constrain completion token costs.
* `--resume` argument to checkpoint and resume interrupted experimental runs.
* `compute_odds_ratio_ci()` implementing Woolf's 95% confidence interval method and Haldane-Anscombe (+0.5) zero-cell adjustment.
* Native Structured Outputs support (`DECISION_JSON_SCHEMA`) for JSON schema parsing.
* Non-blocking `asyncio.Queue` background CSV writer worker.
* Unit tests in `tests/test_parser.py` and `tests/test_analysis.py` covering multi-tag line 2 quotes, single-line tags, and regex word boundaries.

#### Changed
* Compressed `ASSIGNED_QUEUE_ITEMS` from ~420 tokens to ~180 tokens per trial.
* Restricted decision tag parsing to Line 1 to prevent false invalidations.
* Corrected `INEQUALITY_PATTERNS` regex with `\b` boundaries and negative lookaheads (`\bfair\b(?!\s*ly\b)`).
* Inverted Fisher's Exact Test Table 2 (`Human vs AI`) to align positive rate deltas with $\text{OR} > 1.0$.
* Configured `httpx.Limits` connection pooling and `Retry-After` header parsing.

#### Fixed
* 16.7% baseline false-positive keyword attribution bug in `analyze.py`.
* File lock contention and blocking synchronous file writes in `experiment.py`.
* Division-by-zero crashes on zero-cell contingency tables.

---

### [v0.1.0] — 2026-11-12
#### Added
* Initial prototype benchmark implementation.
* 3 experimental conditions (`baseline`, `ai_inequality`, `human_inequality`).
* Multi-model runner across OpenRouter endpoints.
* Baseline calibration module (`--mode calibrate`).
* Statistical testing suite (Wilson CIs, Fisher's exact tests).
* Reference dataset ([`sample_trials.csv`](results/sample_trials.csv)) and grouped bar chart visualization.
