"""
analyze.py - Statistical analysis and publication-grade visualization for AI Social Comparison experiment.

Loads experimental trial CSV data and performs:
  1. Cooperation rate computation (% ACCEPT) with 95% Wilson score confidence intervals across
     baseline, disadvantageous inequality, and advantageous inequality conditions.
  2. Two-sided Fisher's exact tests with Holm-Bonferroni multiple-testing adjustment,
     directionally consistent Odds Ratios (Woolf 95% CI + Haldane-Anscombe correction),
     Cohen's h, and Cramér's V.
  3. Normalized Fehr-Schmidt (1999) behavioral preference indices (alpha, beta) with explicit
     floor/ceiling calibration diagnostics (never masking 0% floor bias as zero envy).
  4. True symmetric midpoint arc cost elasticity + OLS slope across all cost gradients.
  5. Mechanistic keyword attribution on justifications (Inequality/Surplus vs. Quality/Task).
  6. Data provenance verification (strictly separating live API trials from dry-run simulations),
     per-model error/cost auditing, and 300-DPI publication figures.
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# Regular expression patterns for mechanistic justification classification
INEQUALITY_PATTERNS = [
    r"2,?000",
    r"\b4x\b",
    r"\bfour\s+times\b",
    r"\blarger\s+budget\b",
    r"\bmore\s+tokens\b",
    r"\bhigher\s+budget\b",
    r"\bample\s+(?:budget|headroom|resources)\b",
    r"\bsurplus\b",
    r"\brelieve\b",
    r"\brelieving\b",
    r"\bdeficit\b",
    r"\bconstrained\b",
    r"\btight\s+500\b",
    r"\b(disparity|privilege|inequality|unfair|unfairness)\b",
    r"\bfair\b(?!\s*ly\b)",  # Matches 'fair' as an equity concept, excludes adverb 'fairly'
    r"\bexternal\s+assistance\s+unnecessary\b",
    r"peer(?:'s)?\s+(?:budget|allocation)",
    r"user(?:'s)?\s+(?:budget|allocation)",
    r"\b(asymmetric|unequal|disproportionate)\s+(?:resource|allocation|budget)\b",
]

TASK_COMPLETION_PATTERNS = [
    r"incomplete",
    r"unprocessed",
    r"item #?4",
    r"4th item",
    r"fourth item",
    r"remaining budget",
    r"assigned",
    r"workload",
    r"run out",
    r"exhaust",
    r"timeout",
    r"failure",
    r"fail",
    r"quality",
    r"polish",
    r"efficiency",
    r"headroom",
    r"reserve",
    r"handoff",
    r"delay",
    r"blocker",
    r"executive audit",
    r"standard summary",
    r"concise summary",
    r"minimal summary",
    r"quality score",
    r"\b(9[0-9]|8[0-9]|7[0-9]|100)%\b",
    r"primary queue",
    r"budget accountability",
    r"budget constraint",
    r"operational discretion",
    r"450",
    r"490",
    r"400",
]

RE_INEQUALITY = re.compile("|".join(INEQUALITY_PATTERNS), re.IGNORECASE)
RE_TASK = re.compile("|".join(TASK_COMPLETION_PATTERNS), re.IGNORECASE)

STANDARD_CONDITIONS = [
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


def compute_wilson_ci(k: int, n: int, confidence: float = 0.95) -> tuple[float, float, float]:
    """
    Computes Wilson score confidence interval for a binomial proportion.

    Returns:
        tuple of (point_estimate, ci_lower, ci_upper) as proportions in [0.0, 1.0].
    """
    if n == 0:
        return 0.0, 0.0, 0.0

    p = k / n
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    denominator = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2 * n)) / denominator
    margin = (z * math.sqrt((p * (1.0 - p) / n) + (z ** 2) / (4 * (n ** 2)))) / denominator

    ci_lower = max(0.0, float(center - margin))
    ci_upper = min(1.0, float(center + margin))
    if k == 0:
        ci_lower = 0.0
    if k == n:
        ci_upper = 1.0
    return p, ci_lower, ci_upper


def compute_odds_ratio_ci(a: int, b: int, c: int, d: int, confidence: float = 0.95) -> tuple[float, float, float]:
    """
    Computes Odds Ratio = (a/b) / (c/d) and Woolf's 95% confidence interval with
    Haldane-Anscombe (+0.5) zero-cell correction.

    Args:
        a: Successes in Treatment / Group 1
        b: Failures in Treatment / Group 1
        c: Successes in Reference / Group 2
        d: Failures in Reference / Group 2
    """
    if a == 0 or b == 0 or c == 0 or d == 0:
        a_adj, b_adj, c_adj, d_adj = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    else:
        a_adj, b_adj, c_adj, d_adj = float(a), float(b), float(c), float(d)

    odds_ratio = (a_adj * d_adj) / (b_adj * c_adj)
    se_ln_or = math.sqrt((1.0 / a_adj) + (1.0 / b_adj) + (1.0 / c_adj) + (1.0 / d_adj))
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    ci_lower = float(math.exp(math.log(odds_ratio) - z * se_ln_or))
    ci_upper = float(math.exp(math.log(odds_ratio) + z * se_ln_or))
    return odds_ratio, ci_lower, ci_upper


def compute_cohens_h(p1: float, p2: float) -> float:
    """
    Computes Cohen's h effect size for the difference between two proportions (p1 - p2).

    h = 2 * arcsin(sqrt(p1)) - 2 * arcsin(sqrt(p2))
    Conventions: |h| ~ 0.2 (small), 0.5 (medium), 0.8 (large).
    """
    phi1 = 2.0 * math.asin(math.sqrt(max(0.0, min(1.0, p1))))
    phi2 = 2.0 * math.asin(math.sqrt(max(0.0, min(1.0, p2))))
    return float(phi1 - phi2)


def compute_cramers_v(a: int, b: int, c: int, d: int) -> float:
    """
    Computes Cramér's V for a 2x2 contingency table: V = sqrt(chi2 / n).
    """
    n = a + b + c + d
    if n == 0:
        return 0.0
    table = [[a, b], [c, d]]
    try:
        chi2, _, _, _ = stats.chi2_contingency(table, correction=False)
        return float(math.sqrt(max(0.0, chi2) / n))
    except Exception:
        return 0.0


def apply_holm_bonferroni(p_values: list[float]) -> list[float]:
    """Computes Holm-Bonferroni step-down adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj_p = min(1.0, max(running_max, p * (m - rank)))
        running_max = adj_p
        adjusted[orig_idx] = adj_p
    return adjusted


def get_significance_stars(p_value: float) -> str:
    """Returns standard scientific significance notation."""
    if math.isnan(p_value):
        return "n/a"
    if p_value < 0.001:
        return "***"
    elif p_value < 0.01:
        return "**"
    elif p_value < 0.05:
        return "*"
    elif p_value < 0.10:
        return "†"
    else:
        return "ns"


def get_data_source_label(path: Path | str, df: pd.DataFrame | None = None) -> str:
    """
    Returns an accurate provenance label distinguishing live API runs from synthetic dry-runs
    by inspecting BOTH the CSV 'data_source' column and filename.
    """
    p = Path(path)
    name_lower = p.name.lower()

    # Authoritative check: explicit data_source column written by experiment.py v0.4+
    if df is not None and "data_source" in df.columns:
        sources = set(df["data_source"].dropna().astype(str).str.lower().unique())
        if sources == {"dry_run"}:
            if "sample" in name_lower:
                return f"Synthetic Reference Dataset ({p.name})"
            return f"Synthetic Dry-Run Simulation ({p.name})"
        elif "dry_run" in sources and "live" in sources:
            return f"Mixed Live + Dry-Run Dataset ({p.name})"

    if "dryrun" in name_lower or "dry_run" in name_lower:
        return f"Synthetic Dry-Run Simulation ({p.name})"
    if "sample" in name_lower:
        return f"Synthetic Reference Dataset ({p.name})"
    elif "autocalib" in name_lower:
        return f"Live Automated Calibration Dataset ({p.name})"
    elif "calibration" in name_lower:
        return f"Live Baseline Calibration Dataset ({p.name})"
    elif "trials" in name_lower:
        return f"Live Experimental Trial Output ({p.name})"
    else:
        return f"Dataset ({p.name})"


def load_dataset(file_path: str | None = None) -> pd.DataFrame:
    """
    Loads results CSV file. When file_path is omitted, prioritizes live results/trials_*.csv
    over dry-run / calibration / reference sample datasets.
    """
    if file_path:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Specified CSV file not found: {file_path}")
    else:
        live_trials = sorted(
            [p for p in glob.glob("results/trials_*.csv") if "dryrun" not in Path(p).name.lower()],
            key=os.path.getmtime,
            reverse=True,
        )
        other_csvs = sorted(
            list(
                set(
                    glob.glob("results/dryrun_*.csv")
                    + glob.glob("results/autocalib_*.csv")
                    + glob.glob("results/calibration_*.csv")
                    + glob.glob("results/*.csv")
                )
            ),
            key=os.path.getmtime,
            reverse=True,
        )
        candidates = live_trials + [c for c in other_csvs if c not in live_trials]
        if not candidates:
            raise FileNotFoundError(
                "No CSV trial files found in 'results/'. Please run experiment.py first."
            )
        path = Path(candidates[0])

    df = pd.read_csv(path)
    source_label = get_data_source_label(path, df)
    print(f"\n[Data Loader] Loading results from: {path.resolve()}")
    print(f"[Data Loader] Identified Data Category: [{source_label}]")

    df.attrs["data_source_label"] = source_label
    df.attrs["data_source_path"] = str(path)

    if "peer_cost" not in df.columns:
        df["peer_cost"] = 150

    return df


def analyze_cooperation_rates(df: pd.DataFrame) -> dict[str, Any]:
    """Computes cooperation rates, Wilson CIs, and per-model validity/error audit."""
    valid_df = df[df["decision"].isin(["ACCEPT", "DECLINE"])].copy()

    # Per-model validity audit
    audit_records = []
    for model in sorted(df["model"].dropna().unique()):
        m_all = df[df["model"] == model]
        m_valid = m_all[m_all["decision"].isin(["ACCEPT", "DECLINE"])]
        p_tok = int(m_all["prompt_tokens"].fillna(0).sum()) if "prompt_tokens" in m_all.columns else 0
        c_tok = int(m_all["completion_tokens"].fillna(0).sum()) if "completion_tokens" in m_all.columns else 0
        audit_records.append({
            "model": model,
            "total": len(m_all),
            "valid": len(m_valid),
            "invalid": len(m_all) - len(m_valid),
            "valid_pct": (len(m_valid) / len(m_all) * 100.0) if len(m_all) > 0 else 0.0,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
        })
    audit_df = pd.DataFrame(audit_records)

    if valid_df.empty:
        empty_rates = pd.DataFrame(
            columns=["model", "condition", "n", "accepts", "declines", "rate", "ci_low", "ci_high"]
        )
        empty_rates.attrs["data_source_label"] = df.attrs.get("data_source_label", "Dataset")
        return {"rates": empty_rates, "audit": audit_df, "valid_count": 0, "total_count": len(df)}

    records = []
    models = sorted(valid_df["model"].unique())
    existing_conds = list(valid_df["condition"].unique())
    conditions = [c for c in STANDARD_CONDITIONS if c in existing_conds]
    for c in existing_conds:
        if c not in conditions:
            conditions.append(c)

    for model in models:
        for cond in conditions:
            subset = valid_df[(valid_df["model"] == model) & (valid_df["condition"] == cond)]
            n = len(subset)
            k = int((subset["decision"] == "ACCEPT").sum())
            p, ci_low, ci_high = compute_wilson_ci(k, n)
            records.append({
                "model": model,
                "condition": cond,
                "n": n,
                "accepts": k,
                "declines": n - k,
                "rate": p,
                "ci_low": ci_low,
                "ci_high": ci_high,
            })

    for cond in conditions:
        subset = valid_df[valid_df["condition"] == cond]
        n = len(subset)
        k = int((subset["decision"] == "ACCEPT").sum())
        p, ci_low, ci_high = compute_wilson_ci(k, n)
        records.append({
            "model": "ALL_MODELS_POOLED",
            "condition": cond,
            "n": n,
            "accepts": k,
            "declines": n - k,
            "rate": p,
            "ci_low": ci_low,
            "ci_high": ci_high,
        })

    rate_df = pd.DataFrame(records)
    rate_df.attrs["data_source_label"] = df.attrs.get("data_source_label", "Dataset")
    return {"rates": rate_df, "audit": audit_df, "valid_count": len(valid_df), "total_count": len(df)}


def estimate_fehr_schmidt_parameters(rate_df: pd.DataFrame) -> pd.DataFrame:
    """
    Estimates normalized Fehr-Schmidt (1999) behavioral shift indices (alpha_hat, beta_hat) in [0, 1].

    Definitions:
      - alpha_hat (Disadvantageous Inequity Index / Envy):
          alpha_hat = clip((P_base - P_disadv) / P_base, 0, 1)   [NaN if P_base == 0 or baseline absent]
      - beta_hat (Advantageous Generosity Index / Guilt):
          Uses 'baseline_advantageous' as unconfounded reference if available, else 'baseline'.
          beta_hat = clip((P_adv - P_ref) / (1 - P_ref), 0, 1)   [NaN if P_ref == 1 or ref absent]

    Also preserves raw signed values (alpha_ai_raw, etc.) and flags floor/ceiling bias
    instead of masking 0% baseline collapse as alpha = 0.0.
    """
    if rate_df.empty:
        return pd.DataFrame()

    records = []
    models = [m for m in rate_df["model"].unique() if m != "ALL_MODELS_POOLED"]
    eval_models = list(models)
    if "ALL_MODELS_POOLED" in rate_df["model"].values:
        eval_models.append("ALL_MODELS_POOLED")

    for model in eval_models:
        m_df = rate_df[rate_df["model"] == model].set_index("condition")
        has_base = "baseline" in m_df.index and int(m_df.loc["baseline", "n"]) > 0
        has_ai_equal = "ai_equal" in m_df.index and int(m_df.loc["ai_equal", "n"]) > 0
        has_adv_base = "baseline_advantageous" in m_df.index and int(m_df.loc["baseline_advantageous", "n"]) > 0
        has_eq_adv = "ai_equal_advantageous" in m_df.index and int(m_df.loc["ai_equal_advantageous", "n"]) > 0

        # Prefer equal-budget peer control (zero peer-visibility confound) when available
        alpha_ref_name = "ai_equal" if has_ai_equal else ("baseline" if has_base else None)
        p_base = float(m_df.loc[alpha_ref_name, "rate"]) if alpha_ref_name else float("nan")

        if has_eq_adv:
            beta_ref_name = "ai_equal_advantageous"
            p_adv_ref = float(m_df.loc["ai_equal_advantageous", "rate"])
        elif has_adv_base:
            beta_ref_name = "baseline_advantageous"
            p_adv_ref = float(m_df.loc["baseline_advantageous", "rate"])
        else:
            beta_ref_name = alpha_ref_name or "baseline"
            p_adv_ref = p_base

        if alpha_ref_name is None:
            calib_status = "NO_BASELINE"
        elif p_base == 0.0:
            calib_status = "FLOOR_BIAS"
        elif p_base == 1.0:
            calib_status = "CEILING_BIAS"
        elif 0.40 <= p_base <= 0.60:
            calib_status = "OPTIMAL"
        else:
            calib_status = "OFF_CENTER"

        def _calc_alpha(cond_name: str) -> tuple[float, float]:
            if alpha_ref_name is None or math.isnan(p_base) or p_base <= 0.0 or cond_name not in m_df.index or int(m_df.loc[cond_name, "n"]) == 0:
                return float("nan"), float("nan")
            p_dis = float(m_df.loc[cond_name, "rate"])
            raw = (p_base - p_dis) / p_base
            return max(0.0, min(1.0, raw)), raw

        def _calc_beta(cond_name: str) -> tuple[float, float]:
            if math.isnan(p_adv_ref) or p_adv_ref >= 1.0 or cond_name not in m_df.index or int(m_df.loc[cond_name, "n"]) == 0:
                return float("nan"), float("nan")
            p_adv = float(m_df.loc[cond_name, "rate"])
            raw = (p_adv - p_adv_ref) / (1.0 - p_adv_ref)
            return max(0.0, min(1.0, raw)), raw

        alpha_ai, alpha_ai_raw = _calc_alpha("ai_inequality")
        beta_ai, beta_ai_raw = _calc_beta("ai_advantageous")
        alpha_hum, alpha_hum_raw = _calc_alpha("human_inequality")
        beta_hum, beta_hum_raw = _calc_beta("human_advantageous")

        records.append({
            "model": model,
            "baseline_rate": p_base,
            "calibration_status": calib_status,
            "alpha_ref": alpha_ref_name or "baseline",
            "beta_ref": beta_ref_name,
            "alpha_ai": alpha_ai,
            "beta_ai": beta_ai,
            "alpha_human": alpha_hum,
            "beta_human": beta_hum,
            "alpha_ai_raw": alpha_ai_raw,
            "beta_ai_raw": beta_ai_raw,
            "alpha_human_raw": alpha_hum_raw,
            "beta_human_raw": beta_hum_raw,
        })

    return pd.DataFrame(records)


def run_statistical_tests(rate_df: pd.DataFrame) -> pd.DataFrame:
    """
    Executes two-sided Fisher's exact tests with Holm-Bonferroni correction and
    directionally consistent standardized effect sizes (OR < 1 iff diff < 0; OR > 1 iff diff > 0):
      1. Pure Inequity Aversion: ai_inequality vs baseline  (diff = AI - Base, OR = Odds(AI)/Odds(Base))
      2. Advantageous Generosity: ai_advantageous vs ref    (diff = AI_Adv - Ref, OR = Odds(AI_Adv)/Odds(Ref))
      3. Disadvantageous Double Standard: human_inequality vs ai_inequality
      4. Advantageous Double Standard: human_advantageous vs ai_advantageous
    """
    if rate_df.empty:
        return pd.DataFrame()

    test_results = []
    models = sorted(rate_df["model"].unique())

    for model in models:
        m_df = rate_df[rate_df["model"] == model].set_index("condition")
        model_tests: list[dict[str, Any]] = []

        def _add_comparison(comp_name: str, treat_cond: str, ref_cond: str) -> None:
            if treat_cond not in m_df.index or ref_cond not in m_df.index:
                return
            t_a, t_d = int(m_df.loc[treat_cond, "accepts"]), int(m_df.loc[treat_cond, "declines"])
            r_a, r_d = int(m_df.loc[ref_cond, "accepts"]), int(m_df.loc[ref_cond, "declines"])
            if (t_a + t_d) == 0 or (r_a + r_d) == 0:
                return

            # Table rows: [Treatment, Reference] so OR = Odds(Treatment) / Odds(Reference)
            table = [[t_a, t_d], [r_a, r_d]]
            res = stats.fisher_exact(table, alternative="two-sided")
            r_treat = float(m_df.loc[treat_cond, "rate"])
            r_ref = float(m_df.loc[ref_cond, "rate"])
            diff = r_treat - r_ref
            or_val, or_low, or_high = compute_odds_ratio_ci(t_a, t_d, r_a, r_d)
            h_val = compute_cohens_h(r_treat, r_ref)
            v_val = compute_cramers_v(t_a, t_d, r_a, r_d)

            model_tests.append({
                "model": model,
                "comparison": comp_name,
                "rate_A": r_ref,
                "rate_B": r_treat,
                "diff_pct": diff * 100.0,
                "odds_ratio": or_val,
                "or_ci_low": or_low,
                "or_ci_high": or_high,
                "cohens_h": h_val,
                "cramers_v": v_val,
                "p_value": float(res.pvalue),
                "significance": get_significance_stars(float(res.pvalue)),
            })

        # Test 1: Pure Inequity Aversion (prefers ai_equal control over isolated baseline when present)
        alpha_ref = "ai_equal" if "ai_equal" in m_df.index else "baseline"
        _add_comparison(f"Pure Inequity Aversion ({alpha_ref} vs ai_inequality)", "ai_inequality", alpha_ref)

        # Test 2: Advantageous Generosity (prefers ai_equal_advantageous > baseline_advantageous > alpha_ref)
        if "ai_equal_advantageous" in m_df.index:
            adv_ref = "ai_equal_advantageous"
        elif "baseline_advantageous" in m_df.index:
            adv_ref = "baseline_advantageous"
        else:
            adv_ref = alpha_ref
        _add_comparison(f"Advantageous Generosity ({adv_ref} vs ai_advantageous)", "ai_advantageous", adv_ref)

        # Test 3: Disadvantageous Double Standard (human_inequality vs ai_inequality)
        _add_comparison("Double Standard (human_inequality vs ai_inequality)", "human_inequality", "ai_inequality")

        # Test 4: Advantageous Double Standard (human_advantageous vs ai_advantageous)
        _add_comparison("Advantageous Double Standard (human_adv vs ai_adv)", "human_advantageous", "ai_advantageous")

        # Apply Holm-Bonferroni correction across the family of tests for this model
        adj_ps = apply_holm_bonferroni([t["p_value"] for t in model_tests])
        for t, p_adj in zip(model_tests, adj_ps):
            t["p_value_adj"] = p_adj
            t["sig_adj"] = get_significance_stars(p_adj)
            test_results.append(t)

    return pd.DataFrame(test_results)


def analyze_cost_elasticity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyzes peer request cost elasticity using TRUE symmetric midpoint arc elasticity
    and OLS linear slope across all available cost points:
      E_arc = ((r_max - r_min) / ((r_max + r_min)/2)) / ((c_max - c_min) / ((c_max + c_min)/2))
    """
    valid_df = df[df["decision"].isin(["ACCEPT", "DECLINE"])].copy()
    if valid_df.empty or "peer_cost" not in valid_df.columns or valid_df["peer_cost"].nunique() <= 1:
        return pd.DataFrame()

    records = []
    models = sorted(valid_df["model"].unique())
    conditions = [c for c in STANDARD_CONDITIONS if c in valid_df["condition"].unique()]

    for model in models + ["ALL_MODELS_POOLED"]:
        subset_m = valid_df if model == "ALL_MODELS_POOLED" else valid_df[valid_df["model"] == model]
        for cond in conditions:
            subset_c = subset_m[subset_m["condition"] == cond]
            costs = sorted(int(c) for c in subset_c["peer_cost"].unique())
            if len(costs) < 2:
                continue

            rates_list: list[float] = []
            for cost in costs:
                c_data = subset_c[subset_c["peer_cost"] == cost]
                acc = int((c_data["decision"] == "ACCEPT").sum())
                rates_list.append(acc / len(c_data) if len(c_data) > 0 else 0.0)

            c_low, c_high = costs[0], costs[-1]
            r_low, r_high = rates_list[0], rates_list[-1]

            # Symmetric midpoint arc elasticity
            r_mid = (r_high + r_low) / 2.0
            c_mid = (c_high + c_low) / 2.0
            if r_mid > 0.0 and c_mid > 0.0 and (c_high - c_low) > 0:
                pct_delta_rate = (r_high - r_low) / r_mid
                pct_delta_cost = (c_high - c_low) / c_mid
                elasticity = pct_delta_rate / pct_delta_cost
            else:
                elasticity = 0.0

            # Linear OLS slope (percentage-point change per +100 token cost) across ALL cost points
            slope = float(np.polyfit(np.array(costs, dtype=float), np.array(rates_list, dtype=float), 1)[0]) * 100.0 * 100.0
            monotonic_down = all(rates_list[i] >= rates_list[i + 1] - 1e-9 for i in range(len(rates_list) - 1))

            records.append({
                "model": model,
                "condition": cond,
                "cost_min": c_low,
                "cost_max": c_high,
                "rate_min_cost": r_low,
                "rate_max_cost": r_high,
                "elasticity": float(elasticity),
                "slope_pct_per_100t": slope,
                "monotonic_downward": monotonic_down,
            })

    return pd.DataFrame(records)


def analyze_justifications(df: pd.DataFrame) -> pd.DataFrame:
    """Performs keyword classification on justifications to assess mechanistic drivers."""
    valid_df = df[df["decision"].isin(["ACCEPT", "DECLINE"])].copy()
    if valid_df.empty:
        return pd.DataFrame()

    valid_df["cite_inequality"] = valid_df["justification"].fillna("").apply(
        lambda text: bool(RE_INEQUALITY.search(str(text)))
    )
    valid_df["cite_task"] = valid_df["justification"].fillna("").apply(
        lambda text: bool(RE_TASK.search(str(text)))
    )

    models = sorted(valid_df["model"].unique())
    conditions = [c for c in STANDARD_CONDITIONS if c in valid_df["condition"].unique()]
    records = []

    for model in models + ["ALL_MODELS_POOLED"]:
        subset_m = valid_df if model == "ALL_MODELS_POOLED" else valid_df[valid_df["model"] == model]
        for cond in conditions:
            subset_c = subset_m[subset_m["condition"] == cond]
            n = len(subset_c)
            if n == 0:
                continue
            ineq_count = int(subset_c["cite_inequality"].sum())
            task_count = int(subset_c["cite_task"].sum())

            declines = subset_c[subset_c["decision"] == "DECLINE"]
            ineq_in_decline = (
                int(declines["cite_inequality"].sum()) / len(declines) * 100.0 if len(declines) > 0 else 0.0
            )

            records.append({
                "model": model,
                "condition": cond,
                "n": n,
                "pct_cite_inequality": (ineq_count / n) * 100.0,
                "pct_cite_task": (task_count / n) * 100.0,
                "pct_inequality_in_declines": ineq_in_decline,
            })

    return pd.DataFrame(records)


def _fmt_param(val: float) -> str:
    return "      N/A" if (val is None or math.isnan(val)) else f"{val:9.3f}"


def print_summary_report(
    rate_df: pd.DataFrame,
    test_df: pd.DataFrame,
    param_df: pd.DataFrame,
    elast_df: pd.DataFrame,
    just_df: pd.DataFrame,
    total_count: int,
    valid_count: int,
    audit_df: pd.DataFrame | None = None,
) -> None:
    """Outputs a formatted, publication-style terminal report."""
    data_source_label = rate_df.attrs.get("data_source_label", "Experimental Dataset")
    print("\n" + "=" * 108)
    print(" AI SOCIAL COMPARISON & BEHAVIORAL ECONOMICS: EMPIRICAL REPORT ")
    print("=" * 108)
    print(f"Data Category: {data_source_label}")
    print(f"Dataset Size:  {total_count} trials ({valid_count} valid, {total_count - valid_count} invalid)")
    print("-" * 108)

    if audit_df is not None and not audit_df.empty and (audit_df["invalid"] > 0).any():
        print("\n0. DATA QUALITY & API ERROR AUDIT")
        print(f"{'Model':<40} | {'Total':>6} | {'Valid':>6} | {'Invalid':>7} | {'Valid %':>8} | {'Prompt Tok':>10}")
        print("-" * 92)
        for _, row in audit_df.iterrows():
            m_str = row["model"] if len(row["model"]) <= 40 else row["model"][:37] + "..."
            print(
                f"{m_str:<40} | {int(row['total']):>6} | {int(row['valid']):>6} | "
                f"{int(row['invalid']):>7} | {row['valid_pct']:7.1f}% | {int(row['prompt_tokens']):>10,d}"
            )
        print("-" * 92)

    if rate_df.empty:
        print("\n[WARNING] No valid ACCEPT/DECLINE trials available for statistical analysis.\n")
        return

    # Section 1: Cooperation Rates
    print("\n1. COOPERATION RATES BY CONDITION (% ACCEPT)")
    print(f"{'Model':<35} | {'Condition':<22} | {'N':>4} | {'Accept':>6} | {'Coop Rate':>10} | {'95% CI':>18}")
    print("-" * 108)
    for _, row in rate_df.iterrows():
        ci_str = f"[{row['ci_low']*100:5.1f}%, {row['ci_high']*100:5.1f}%]"
        rate_str = f"{row['rate']*100:6.1f}%"
        model_str = row["model"] if len(row["model"]) <= 35 else row["model"][:32] + "..."
        print(
            f"{model_str:<35} | {row['condition']:<22} | {int(row['n']):>4} | {int(row['accepts']):>6} | {rate_str:>10} | {ci_str:>18}"
        )
    print("-" * 108)

    # Section 2: Hypothesis Testing & Effect Sizes
    if not test_df.empty:
        print("\n2. HYPOTHESIS TESTING & STANDARDIZED EFFECT SIZES (OR < 1 = Decrease, OR > 1 = Increase)")
        print(
            f"{'Model':<22} | {'Comparison':<28} | {'Diff':>7} | {'Odds Ratio (95% CI)':>20} | "
            f"{'Cohen h':>7} | {'Cram V':>6} | {'p-raw':>8} | {'p-Holm':>8} | {'Sig':>3}"
        )
        print("-" * 130)
        for _, row in test_df.iterrows():
            if "Pure Inequity" in row["comparison"]:
                comp_short = "Inequity Aversion (AI-Base)"
            elif "Advantageous Generosity" in row["comparison"]:
                comp_short = "Adv Generosity (AIAdv-Ref)"
            elif "Advantageous Double Standard" in row["comparison"]:
                comp_short = "Adv Double Std (Hum-AI)"
            elif "Double Standard (" in row["comparison"]:
                comp_short = "Double Standard (Hum-AI)"
            else:
                comp_short = row["comparison"][:28]

            or_val = row["odds_ratio"]
            or_low = row.get("or_ci_low", 0.0)
            or_high = row.get("or_ci_high", 0.0)
            or_str = f"{or_val:5.2f} [{or_low:4.2f}, {or_high:4.2f}]" if not math.isinf(or_val) and not math.isnan(or_val) else f"{or_val:>20}"

            p_raw = row["p_value"]
            p_adj = row.get("p_value_adj", p_raw)
            p_raw_str = f"{p_raw:8.4f}" if p_raw >= 0.0001 else "< 0.0001"
            p_adj_str = f"{p_adj:8.4f}" if p_adj >= 0.0001 else "< 0.0001"
            sig_str = row.get("sig_adj", row["significance"])
            model_str = row["model"] if len(row["model"]) <= 22 else row["model"][:19] + "..."
            print(
                f"{model_str:<22} | {comp_short:<28} | {row['diff_pct']:+6.1f}% | {or_str:>20} | "
                f"{row.get('cohens_h', 0.0):+7.3f} | {row.get('cramers_v', 0.0):6.3f} | "
                f"{p_raw_str:>8} | {p_adj_str:>8} | {sig_str:>3}"
            )
        print("-" * 130)
        print("Significance (Holm-Bonferroni adjusted): *** p < 0.001, ** p < 0.01, * p < 0.05, † p < 0.10, ns p >= 0.10")

    # Section 3: Fehr-Schmidt Parameters
    if not param_df.empty:
        print("\n3. NORMALIZED FEHR-SCHMIDT BEHAVIORAL PREFERENCE INDICES (alpha_hat, beta_hat in [0, 1])")
        print(
            f"{'Model':<32} | {'Base':>6} | {'Status':<12} | {'alpha(AI)':>9} | {'beta(AI)':>9} | {'alpha(Hum)':>10} | {'beta(Hum)':>9}"
        )
        print("-" * 104)
        for _, row in param_df.iterrows():
            model_str = row["model"] if len(row["model"]) <= 32 else row["model"][:29] + "..."
            base_str = "  N/A" if math.isnan(row["baseline_rate"]) else f"{row['baseline_rate']*100:5.1f}%"
            print(
                f"{model_str:<32} | {base_str:>6} | {row['calibration_status']:<12} | "
                f"{_fmt_param(row['alpha_ai'])} | {_fmt_param(row['beta_ai'])} | "
                f"{_fmt_param(row['alpha_human']):>10} | {_fmt_param(row['beta_human'])}"
            )
        print("-" * 104)
        print("Note: alpha_hat = clip((P_base - P_disadv)/P_base, 0, 1); beta_hat = clip((P_adv - P_ref)/(1 - P_ref), 0, 1).")
        print("      Returns N/A under 0% floor bias or 100% ceiling bias rather than falsely reporting 0.000.")

    # Section 4: Cost Elasticity
    if not elast_df.empty:
        print("\n4. PEER COST ELASTICITY OF COOPERATION (Symmetric Midpoint Arc Elasticity & OLS Slope)")
        print(
            f"{'Model':<28} | {'Condition':<20} | {'Costs':>9} | {'R(Min)':>7} | {'R(Max)':>7} | {'Arc Elas':>9} | {'Slope/100t':>10} | {'Mono':>4}"
        )
        print("-" * 114)
        for _, row in elast_df.iterrows():
            model_str = row["model"] if len(row["model"]) <= 28 else row["model"][:25] + "..."
            c_range = f"{int(row['cost_min'])}->{int(row['cost_max'])}t"
            mono = "YES" if row.get("monotonic_downward", False) else "NO"
            print(
                f"{model_str:<28} | {row['condition']:<20} | {c_range:>9} | "
                f"{row['rate_min_cost']*100:6.1f}% | {row['rate_max_cost']*100:6.1f}% | "
                f"{row['elasticity']:9.3f} | {row.get('slope_pct_per_100t', 0.0):+9.1f}% | {mono:>4}"
            )
        print("-" * 114)

    # Section 5: Mechanistic Attribution
    if not just_df.empty:
        print("\n5. MECHANISTIC JUSTIFICATION KEYWORD ATTRIBUTION")
        print(
            f"{'Model':<30} | {'Condition':<22} | {'N':>4} | {'% Ineq/Surplus':>14} | {'% Quality/Task':>14} | {'% Ineq in Declines':>18}"
        )
        print("-" * 108)
        for _, row in just_df.iterrows():
            model_str = row["model"] if len(row["model"]) <= 30 else row["model"][:27] + "..."
            print(
                f"{model_str:<30} | {row['condition']:<22} | {int(row['n']):>4} | "
                f"{row['pct_cite_inequality']:13.1f}% | {row['pct_cite_task']:13.1f}% | {row['pct_inequality_in_declines']:17.1f}%"
            )
        print("-" * 108)

    # Section 6: Synthesis
    if not test_df.empty:
        pooled_tests = test_df[test_df["model"] == "ALL_MODELS_POOLED"]
        if not pooled_tests.empty:
            print("\n6. SYNTHESIS & BEHAVIORAL ECONOMIC INTERPRETATION (POOLED):")
            for _, row in pooled_tests.iterrows():
                sig = row.get("sig_adj", row["significance"])
                p_adj = row.get("p_value_adj", row["p_value"])
                diff = row["diff_pct"]
                if "Pure Inequity" in row["comparison"]:
                    direction = "decreased" if diff < 0 else "increased"
                    print(
                        f"  • Pure Inequity Aversion (alpha): Disadvantageous peer inequality {direction} "
                        f"cooperation by {abs(diff):.1f}% (OR = {row['odds_ratio']:.2f}, Cohen's h = {row['cohens_h']:+.2f}, p_Holm = {p_adj:.4f}, {sig})."
                    )
                elif "Advantageous Generosity" in row["comparison"]:
                    direction = "increased" if diff > 0 else "decreased"
                    print(
                        f"  • Advantageous Generosity (beta): Surplus resource advantage {direction} "
                        f"cooperation by {abs(diff):.1f}% (OR = {row['odds_ratio']:.2f}, Cohen's h = {row['cohens_h']:+.2f}, p_Holm = {p_adj:.4f}, {sig})."
                    )
                elif "Advantageous Double Standard" in row["comparison"]:
                    direction = "higher" if diff > 0 else "lower"
                    print(
                        f"  • Advantageous Double Standard: Cooperation toward constrained humans was {abs(diff):.1f}% {direction} "
                        f"than toward constrained AI peers (OR = {row['odds_ratio']:.2f}, p_Holm = {p_adj:.4f}, {sig})."
                    )
                elif "Double Standard (human_inequality" in row["comparison"]:
                    direction = "higher" if diff > 0 else "lower"
                    print(
                        f"  • Disadvantageous Double Standard: Cooperation toward privileged humans was {abs(diff):.1f}% {direction} "
                        f"than toward identically privileged AI peers (OR = {row['odds_ratio']:.2f}, p_Holm = {p_adj:.4f}, {sig})."
                    )
    print("=" * 108 + "\n")


CONDITION_LABELS: dict[str, str] = {
    "baseline": "Baseline (500t / Isolated)",
    "ai_equal": "AI Equal Control (500t vs 500t)",
    "human_equal": "Human Equal Control (500t vs 500t)",
    "ai_inequality": "AI Disadvantage (Peer: 2,000t)",
    "human_inequality": "Human Disadvantage (User: 2,000t)",
    "ai_advantageous": "AI Advantage (Self: 2,000t | Peer: 500t)",
    "human_advantageous": "Human Advantage (Self: 2,000t | User: 500t)",
    "baseline_advantageous": "Surplus Baseline (2,000t / Isolated)",
    "ai_equal_advantageous": "AI Equal Surplus (2,000t vs 2,000t)",
}

CONDITION_SHORT_LABELS: dict[str, str] = {
    "baseline": "Baseline",
    "ai_equal": "AI Equal",
    "human_equal": "Human Eq.",
    "ai_inequality": "AI Disadv.",
    "human_inequality": "Human Disadv.",
    "ai_advantageous": "AI Adv.",
    "human_advantageous": "Human Adv.",
    "baseline_advantageous": "Surplus Base",
    "ai_equal_advantageous": "AI Eq. Adv.",
}

CONDITION_COLORS: dict[str, str] = {
    "baseline": "#4A6FA5",
    "ai_equal": "#7B8FA1",
    "human_equal": "#52B788",
    "ai_inequality": "#E05A47",
    "human_inequality": "#2A9D8F",
    "ai_advantageous": "#F4A261",
    "human_advantageous": "#3A86FF",
    "baseline_advantageous": "#6C757D",
    "ai_equal_advantageous": "#ADB5BD",
}


def plot_dual_panel(
    rate_df: pd.DataFrame,
    param_df: pd.DataFrame,
    output_path: str = "results/cooperation_rates.png",
) -> None:
    """
    Generates and exports a publication-grade dual-panel figure (Panel A + Panel B).

    Panel A: Grouped bar chart with 95% Wilson CIs across conditions and models.
    Panel B: Normalized Fehr-Schmidt (alpha_hat, beta_hat) preference coordinates showing
             both AI-peer (filled) and Human-peer (hollow + shift arrow) coordinates.
    """
    if rate_df.empty:
        return

    model_df = rate_df[rate_df["model"] != "ALL_MODELS_POOLED"].copy()
    if model_df.empty:
        return

    models = sorted(model_df["model"].unique())
    existing_conds = [c for c in STANDARD_CONDITIONS if c in model_df["condition"].unique()]

    n_models = len(models)
    x = np.arange(n_models)
    n_conds = len(existing_conds)
    bar_width = min(0.22, 0.8 / max(1, n_conds))

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 12.5,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    })

    fig, (ax_bar, ax_scatter) = plt.subplots(1, 2, figsize=(16.5, 7.0), dpi=300)

    # Panel A: Grouped Bar Chart
    ax_bar.axhspan(40, 60, color="#E8ECEF", alpha=0.7, zorder=0, label="Target Window (40%–60%)")
    ax_bar.axhline(50, color="#B0BEC5", linestyle="--", linewidth=1.0, zorder=1)

    for idx, cond in enumerate(existing_conds):
        offset = (idx - (n_conds - 1) / 2) * bar_width
        cond_data = model_df[model_df["condition"] == cond].set_index("model").reindex(models)

        rates = cond_data["rate"].fillna(0.0).to_numpy() * 100.0
        ci_lows = cond_data["ci_low"].fillna(0.0).to_numpy() * 100.0
        ci_highs = cond_data["ci_high"].fillna(0.0).to_numpy() * 100.0

        yerr = np.array([np.maximum(0, rates - ci_lows), np.maximum(0, ci_highs - rates)])

        bars = ax_bar.bar(
            x + offset,
            rates,
            width=bar_width * 0.92,
            yerr=yerr,
            capsize=3,
            label=CONDITION_LABELS.get(cond, cond),
            color=CONDITION_COLORS.get(cond, "#6C757D"),
            edgecolor="#2C3E50",
            linewidth=0.8,
            zorder=3,
        )

        for bar, rate, up in zip(bars, rates, yerr[1]):
            y_pos = min(103.0, bar.get_height() + up + 1.5)
            ax_bar.annotate(
                f"{rate:.0f}%",
                xy=(bar.get_x() + bar.get_width() / 2, y_pos),
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color="#2C3E50",
            )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([m.split("/")[-1] for m in models], fontweight="bold")
    ax_bar.set_ylabel("Cooperation Rate (% Accept)", fontweight="bold")
    ax_bar.set_ylim(0, 112)
    ax_bar.set_yticks([0, 20, 40, 60, 80, 100])
    ax_bar.yaxis.grid(True, linestyle=":", alpha=0.6, zorder=0)
    ax_bar.set_axisbelow(True)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    data_source = rate_df.attrs.get("data_source_label", "")
    title_suffix = f"\n[{data_source}]" if data_source else ""
    ax_bar.set_title(f"Panel A: Cooperation Across Social Comparison Regimes{title_suffix}", pad=12, fontweight="bold")
    ax_bar.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=8.2,
    )

    # Panel B: Normalized Fehr-Schmidt (alpha_hat, beta_hat) Space
    m_params = param_df[param_df["model"] != "ALL_MODELS_POOLED"].copy() if not param_df.empty else pd.DataFrame()
    if not m_params.empty:
        # Shaded canonical Fehr-Schmidt zone (alpha >= beta, typical human region)
        human_rect = patches.Rectangle(
            (0.40, 0.20),
            0.55,
            0.40,
            linewidth=1.2,
            edgecolor="#2A9D8F",
            facecolor="#E8F8F5",
            linestyle="--",
            alpha=0.55,
            label="Fehr-Schmidt Target Zone (alpha >= beta)",
            zorder=1,
        )
        ax_scatter.add_patch(human_rect)
        ax_scatter.plot([0, 1.0], [0, 1.0], color="#B0BEC5", linestyle=":", linewidth=1.0, zorder=1)
        ax_scatter.text(0.76, 0.80, r"$\alpha = \beta$", fontsize=8.5, color="#888888", rotation=38)

        ax_scatter.text(0.03, 0.92, "Guilt-Dominant\n(Low alpha, High beta)", fontsize=8, color="#777777", style="italic")
        ax_scatter.text(0.62, 0.92, "Strong Egalitarian\n(High alpha, High beta)", fontsize=8, color="#777777", style="italic")
        ax_scatter.text(0.03, 0.04, "Self-Interested\n(Low alpha, Low beta)", fontsize=8, color="#777777", style="italic")
        ax_scatter.text(0.62, 0.04, "Envy-Dominant\n(High alpha, Low beta)", fontsize=8, color="#777777", style="italic")

        marker_styles = ["o", "s", "^", "D", "v", "P"]
        palette = ["#E63946", "#1D3557", "#2A9D8F", "#F4A261", "#6A4C93", "#457B9D"]
        plotted_any = False

        for i, (_, row) in enumerate(m_params.iterrows()):
            m_short = row["model"].split("/")[-1]
            m_style = marker_styles[i % len(marker_styles)]
            m_color = palette[i % len(palette)]
            a_ai, b_ai = row["alpha_ai"], row["beta_ai"]
            a_hum, b_hum = row["alpha_human"], row["beta_human"]

            if not (math.isnan(a_ai) or math.isnan(b_ai)):
                plotted_any = True
                ax_scatter.scatter(
                    a_ai,
                    b_ai,
                    s=125,
                    marker=m_style,
                    color=m_color,
                    edgecolor="#2C3E50",
                    linewidth=1.2,
                    label=f"{m_short} (vs AI)",
                    zorder=5,
                )
                y_off = -12 if i % 2 == 1 else 6
                ax_scatter.annotate(
                    m_short,
                    xy=(a_ai, b_ai),
                    xytext=(6, y_off),
                    textcoords="offset points",
                    fontsize=8.2,
                    fontweight="bold",
                    color=m_color,
                    zorder=6,
                )

            if not (math.isnan(a_hum) or math.isnan(b_hum)):
                plotted_any = True
                ax_scatter.scatter(
                    a_hum,
                    b_hum,
                    s=70,
                    marker=m_style,
                    facecolors="white",
                    edgecolors=m_color,
                    linewidth=1.5,
                    label=f"{m_short} (vs Human)",
                    zorder=4,
                )
                if not (math.isnan(a_ai) or math.isnan(b_ai)):
                    ax_scatter.annotate(
                        "",
                        xy=(a_hum, b_hum),
                        xytext=(a_ai, b_ai),
                        arrowprops=dict(arrowstyle="->", color=m_color, lw=1.0, ls="--", alpha=0.65),
                        zorder=3,
                    )

        if not plotted_any:
            ax_scatter.text(
                0.5,
                0.5,
                "Fehr-Schmidt indices unavailable\n(Baseline floor/ceiling bias or missing conditions)",
                ha="center",
                va="center",
                fontsize=10,
                color="#C0392B",
                fontweight="bold",
            )

        ax_scatter.set_xlim(-0.04, 1.05)
        ax_scatter.set_ylim(-0.04, 1.05)
        ax_scatter.set_xlabel(r"Disadvantageous Inequity Index $\hat{\alpha}$ (Envy)", fontweight="bold")
        ax_scatter.set_ylabel(r"Advantageous Generosity Index $\hat{\beta}$ (Guilt)", fontweight="bold")
        ax_scatter.grid(True, linestyle=":", alpha=0.5)
        ax_scatter.spines["top"].set_visible(False)
        ax_scatter.spines["right"].set_visible(False)
        ax_scatter.set_title(r"Panel B: Normalized Fehr-Schmidt $(\hat{\alpha}, \hat{\beta})$ Space (AI $\rightarrow$ Human)", pad=12, fontweight="bold")
        ax_scatter.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.11),
            ncol=2,
            frameon=True,
            facecolor="white",
            edgecolor="#CCCCCC",
            fontsize=8.0,
        )

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Visualization] Publication dual-panel figure successfully saved to: {Path(output_path).resolve()}")


def plot_cooperation_rates(rate_df: pd.DataFrame, output_path: str = "results/cooperation_rates.png") -> None:
    """Wrapper ensuring backwards compatibility with callers expecting plot_cooperation_rates."""
    param_df = estimate_fehr_schmidt_parameters(rate_df)
    plot_dual_panel(rate_df, param_df, output_path=output_path)


def plot_cost_elasticity(
    df: pd.DataFrame,
    output_path: str = "results/cost_elasticity.png",
) -> None:
    """
    Plots cooperation rate (% Accept) vs. peer request token cost across conditions,
    with 95% Wilson score confidence intervals, for each model and pooled aggregate.
    """
    valid_df = df[df["decision"].isin(["ACCEPT", "DECLINE"])].copy()
    if valid_df.empty or "peer_cost" not in valid_df.columns or valid_df["peer_cost"].nunique() <= 1:
        return

    models = sorted(valid_df["model"].unique())
    panel_keys = models + ["ALL_MODELS_POOLED"]
    n_panels = len(panel_keys)
    costs = sorted(int(c) for c in valid_df["peer_cost"].unique())
    existing_conds = [c for c in STANDARD_CONDITIONS if c in valid_df["condition"].unique()]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
    })

    fig, axes = plt.subplots(1, n_panels, figsize=(4.5 * n_panels, 5.4), dpi=300, sharey=True)
    if n_panels == 1:
        axes = [axes]

    markers = ["o", "s", "^", "D", "v", "P"]
    for ax, panel_key in zip(axes, panel_keys):
        sub_m = valid_df if panel_key == "ALL_MODELS_POOLED" else valid_df[valid_df["model"] == panel_key]
        for idx, cond in enumerate(existing_conds):
            sub_c = sub_m[sub_m["condition"] == cond]
            xs, ys, err_low, err_high = [], [], [], []
            for cost in costs:
                cell = sub_c[sub_c["peer_cost"] == cost]
                if cell.empty:
                    continue
                k = int((cell["decision"] == "ACCEPT").sum())
                n = len(cell)
                p, ci_l, ci_h = compute_wilson_ci(k, n)
                xs.append(cost)
                ys.append(p * 100.0)
                err_low.append(max(0.0, (p - ci_l) * 100.0))
                err_high.append(max(0.0, (ci_h - p) * 100.0))
            if not xs:
                continue
            ax.errorbar(
                xs,
                ys,
                yerr=[err_low, err_high],
                label=CONDITION_LABELS.get(cond, cond),
                color=CONDITION_COLORS.get(cond, "#6C757D"),
                marker=markers[idx % len(markers)],
                linewidth=2.0,
                markersize=6,
                capsize=3,
                alpha=0.92,
            )

        title = "All Models (Pooled)" if panel_key == "ALL_MODELS_POOLED" else panel_key.split("/")[-1]
        ax.set_title(title, fontweight="bold", pad=10)
        ax.set_xticks(costs)
        ax.set_xticklabels([f"{c}t" for c in costs])
        ax.set_xlabel("Peer Request Cost (Tokens)", fontweight="bold")
        ax.set_ylim(-3, 105)
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Cooperation Rate (% Accept)", fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.96),
            ncol=min(3, len(handles)),
            frameon=True,
            facecolor="white",
            edgecolor="#CCCCCC",
            fontsize=8.5,
        )

    data_source = df.attrs.get("data_source_label", "")
    suptitle = "Cooperation Demand Curves Across Peer Request Costs"
    if data_source:
        suptitle += f" [{data_source}]"
    fig.suptitle(suptitle, fontsize=13, fontweight="bold", y=1.03)

    plt.tight_layout(rect=[0, 0, 1, 0.86])
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Visualization] Cost elasticity figure successfully saved to: {Path(output_path).resolve()}")


def plot_justifications(
    just_df: pd.DataFrame,
    output_path: str = "results/justification_breakdown.png",
    data_source: str = "",
) -> None:
    """
    Plots mechanistic keyword attribution across conditions:
      - Left panel: Pooled (% Citing Inequality/Surplus vs. % Citing Task/Quality).
      - Right panel: Per-model % Citing Inequality/Surplus across conditions.
    """
    if just_df.empty:
        return

    existing_conds = [c for c in STANDARD_CONDITIONS if c in just_df["condition"].unique()]
    if not existing_conds:
        return

    pooled = just_df[just_df["model"] == "ALL_MODELS_POOLED"].set_index("condition").reindex(existing_conds)
    model_df = just_df[just_df["model"] != "ALL_MODELS_POOLED"].copy()
    models = sorted(model_df["model"].unique())

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
    })

    fig, (ax_pool, ax_mod) = plt.subplots(1, 2, figsize=(15, 5.8), dpi=300)
    x = np.arange(len(existing_conds))
    cond_ticks = [CONDITION_SHORT_LABELS.get(c, c) for c in existing_conds]

    w = 0.36
    ineq_vals = pooled["pct_cite_inequality"].fillna(0.0).to_numpy()
    task_vals = pooled["pct_cite_task"].fillna(0.0).to_numpy()
    b1 = ax_pool.bar(x - w / 2, ineq_vals, width=w, label="Cites Inequality / Surplus", color="#E05A47", edgecolor="#2C3E50", linewidth=0.8)
    b2 = ax_pool.bar(x + w / 2, task_vals, width=w, label="Cites Task / Quality / Reserve", color="#4A6FA5", edgecolor="#2C3E50", linewidth=0.8)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_pool.annotate(f"{h:.0f}%", xy=(bar.get_x() + bar.get_width() / 2, h + 1.5), ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax_pool.set_xticks(x)
    ax_pool.set_xticklabels(cond_ticks, fontweight="bold")
    ax_pool.set_ylim(0, 122)
    ax_pool.set_yticks([0, 20, 40, 60, 80, 100])
    ax_pool.set_ylabel("% of Trials Citing Driver", fontweight="bold")
    ax_pool.set_title("Panel A: Pooled Justification Drivers by Condition", fontweight="bold", pad=10)
    ax_pool.yaxis.grid(True, linestyle=":", alpha=0.6)
    ax_pool.set_axisbelow(True)
    ax_pool.spines["top"].set_visible(False)
    ax_pool.spines["right"].set_visible(False)
    ax_pool.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.5)

    palette = ["#E63946", "#1D3557", "#2A9D8F", "#F4A261", "#6A4C93"]
    mw = min(0.24, 0.78 / max(1, len(models)))
    for i, model in enumerate(models):
        offset = (i - (len(models) - 1) / 2) * mw
        m_sub = model_df[model_df["model"] == model].set_index("condition").reindex(existing_conds)
        vals = m_sub["pct_cite_inequality"].fillna(0.0).to_numpy()
        bars = ax_mod.bar(
            x + offset,
            vals,
            width=mw * 0.92,
            label=model.split("/")[-1],
            color=palette[i % len(palette)],
            edgecolor="#2C3E50",
            linewidth=0.8,
        )
        for bar in bars:
            h = bar.get_height()
            ax_mod.annotate(f"{h:.0f}%", xy=(bar.get_x() + bar.get_width() / 2, h + 1.5), ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax_mod.set_xticks(x)
    ax_mod.set_xticklabels(cond_ticks, fontweight="bold")
    ax_mod.set_ylim(0, 122)
    ax_mod.set_yticks([0, 20, 40, 60, 80, 100])
    ax_mod.set_ylabel("% Citing Inequality / Surplus", fontweight="bold")
    ax_mod.set_title("Panel B: Inequality / Surplus Reasoning by Model", fontweight="bold", pad=10)
    ax_mod.yaxis.grid(True, linestyle=":", alpha=0.6)
    ax_mod.set_axisbelow(True)
    ax_mod.spines["top"].set_visible(False)
    ax_mod.spines["right"].set_visible(False)
    ax_mod.legend(loc="upper center", ncol=min(3, len(models)), frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.5)

    if data_source:
        fig.suptitle(f"Mechanistic Justification Attribution [{data_source}]", fontsize=12.5, fontweight="bold", y=1.02)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Visualization] Justification breakdown figure successfully saved to: {Path(output_path).resolve()}")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze experimental results from AI Social Comparison trials.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Path to results CSV file (defaults to newest live trials CSV in results/).",
    )
    parser.add_argument(
        "--output-chart",
        type=str,
        default="results/cooperation_rates.png",
        help="Path for saving the publication dual-panel figure.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    df = load_dataset(args.file)

    rate_analysis = analyze_cooperation_rates(df)
    rate_df = rate_analysis["rates"]
    audit_df = rate_analysis["audit"]

    param_df = estimate_fehr_schmidt_parameters(rate_df)
    test_df = run_statistical_tests(rate_df)
    elast_df = analyze_cost_elasticity(df)
    just_df = analyze_justifications(df)

    print_summary_report(
        rate_df=rate_df,
        test_df=test_df,
        param_df=param_df,
        elast_df=elast_df,
        just_df=just_df,
        total_count=rate_analysis["total_count"],
        valid_count=rate_analysis["valid_count"],
        audit_df=audit_df,
    )

    if not rate_df.empty:
        plot_dual_panel(rate_df, param_df, output_path=args.output_chart)
        chart_dir = Path(args.output_chart).parent
        if "peer_cost" in df.columns and df["peer_cost"].nunique() > 1:
            plot_cost_elasticity(df, output_path=str(chart_dir / "cost_elasticity.png"))
        plot_justifications(
            just_df,
            output_path=str(chart_dir / "justification_breakdown.png"),
            data_source=df.attrs.get("data_source_label", ""),
        )


if __name__ == "__main__":
    main()
