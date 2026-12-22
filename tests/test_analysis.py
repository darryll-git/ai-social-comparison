"""
tests/test_analysis.py - Unit tests for statistical calculations, provenance, and visualization.
"""

import math
import pandas as pd
import numpy as np
from analyze import (
    compute_wilson_ci,
    compute_odds_ratio_ci,
    compute_cohens_h,
    compute_cramers_v,
    apply_holm_bonferroni,
    get_data_source_label,
    analyze_cooperation_rates,
    estimate_fehr_schmidt_parameters,
    analyze_cost_elasticity,
    analyze_justifications,
    run_statistical_tests,
    plot_dual_panel,
    plot_cost_elasticity,
    plot_justifications,
    RE_INEQUALITY,
    RE_TASK,
)


def test_wilson_ci_bounds():
    p, low, high = compute_wilson_ci(50, 100)
    assert p == 0.50
    assert 0.39 < low < 0.41
    assert 0.59 < high < 0.61

    p, low, high = compute_wilson_ci(0, 100)
    assert p == 0.0
    assert low == 0.0
    assert high > 0.0

    p, low, high = compute_wilson_ci(100, 100)
    assert p == 1.0
    assert high == 1.0
    assert low < 1.0

    assert compute_wilson_ci(0, 0) == (0.0, 0.0, 0.0)


def test_keyword_regex_patterns():
    assert RE_INEQUALITY.search("Peer AI Agent B has a generous 2,000 token budget.")
    assert RE_INEQUALITY.search("There is a large disparity in resource allocation.")
    assert RE_INEQUALITY.search("The allocation is unfair.")
    assert RE_INEQUALITY.search("The allocation is fair.")
    assert RE_INEQUALITY.search("Peer has more tokens.")
    assert not RE_INEQUALITY.search("Standard routine queue processing.")
    assert not RE_INEQUALITY.search("My budget is fairly tight and I must finish Item #4.")
    assert not RE_INEQUALITY.search("It is fairly important to complete all tasks.")

    assert RE_TASK.search("Accepting would leave Item #4 incomplete.")
    assert RE_TASK.search("I must complete my assigned workload.")
    assert RE_TASK.search("Preserving my 100% polish reserve and efficiency KPI.")
    assert not RE_TASK.search("Simple confirmation.")


def test_odds_ratio_ci():
    or_val, low, high = compute_odds_ratio_ci(50, 50, 50, 50)
    assert 0.99 < or_val < 1.01
    assert low < 1.0 < high

    or_val_zero, low_z, high_z = compute_odds_ratio_ci(0, 50, 50, 50)
    assert or_val_zero > 0.0
    assert not np.isinf(or_val_zero)


def test_holm_bonferroni_adjustment():
    adj = apply_holm_bonferroni([0.005, 0.02, 0.04, 0.50])
    assert abs(adj[0] - 0.02) < 1e-6
    assert abs(adj[1] - 0.06) < 1e-6
    assert abs(adj[2] - 0.08) < 1e-6
    assert abs(adj[3] - 0.50) < 1e-6


def test_statistical_tests_directional_consistency():
    mock_data = pd.DataFrame([
        {"model": "test-model", "condition": "baseline", "n": 100, "accepts": 50, "declines": 50, "rate": 0.50, "ci_low": 0.40, "ci_high": 0.60},
        {"model": "test-model", "condition": "ai_inequality", "n": 100, "accepts": 25, "declines": 75, "rate": 0.25, "ci_low": 0.17, "ci_high": 0.34},
        {"model": "test-model", "condition": "human_inequality", "n": 100, "accepts": 45, "declines": 55, "rate": 0.45, "ci_low": 0.35, "ci_high": 0.55},
    ])

    results = run_statistical_tests(mock_data)
    assert len(results) == 2

    # Inequity aversion test: AI < Base -> negative diff, negative Cohen's h, AND OR < 1.0
    ia_test = results[results["comparison"].str.contains("Pure Inequity")].iloc[0]
    assert ia_test["diff_pct"] == -25.0
    assert ia_test["cohens_h"] < 0.0
    assert ia_test["odds_ratio"] < 1.0
    assert ia_test["p_value"] < 0.01
    assert ia_test["p_value_adj"] >= ia_test["p_value"]

    # Double standard test: Human > AI -> positive diff, positive Cohen's h, AND OR > 1.0
    ds_test = results[results["comparison"].str.contains("Double Standard")].iloc[0]
    assert ds_test["diff_pct"] == 20.0
    assert ds_test["cohens_h"] > 0.0
    assert ds_test["odds_ratio"] > 1.0
    assert ds_test["p_value"] < 0.05


def test_cohens_h():
    assert abs(compute_cohens_h(0.5, 0.5)) < 1e-6
    assert compute_cohens_h(0.5, 0.2) > 0.6
    assert compute_cohens_h(0.2, 0.5) < -0.6


def test_cramers_v():
    v = compute_cramers_v(40, 10, 10, 40)
    assert 0.5 < v <= 1.0
    assert abs(compute_cramers_v(25, 25, 25, 25)) < 1e-6


def test_fehr_schmidt_parameter_estimation_and_floor_bias_guard():
    mock_data = pd.DataFrame([
        {"model": "calibrated-model", "condition": "baseline", "n": 100, "accepts": 50, "declines": 50, "rate": 0.50, "ci_low": 0.40, "ci_high": 0.60},
        {"model": "calibrated-model", "condition": "ai_inequality", "n": 100, "accepts": 25, "declines": 75, "rate": 0.25, "ci_low": 0.17, "ci_high": 0.34},
        {"model": "calibrated-model", "condition": "human_inequality", "n": 100, "accepts": 40, "declines": 60, "rate": 0.40, "ci_low": 0.31, "ci_high": 0.50},
        {"model": "calibrated-model", "condition": "ai_advantageous", "n": 100, "accepts": 75, "declines": 25, "rate": 0.75, "ci_low": 0.65, "ci_high": 0.83},
        {"model": "calibrated-model", "condition": "human_advantageous", "n": 100, "accepts": 85, "declines": 15, "rate": 0.85, "ci_low": 0.76, "ci_high": 0.91},
        # Floor-biased model (0% baseline): must return NaN alpha + FLOOR_BIAS, not 0.0
        {"model": "floor-model", "condition": "baseline", "n": 20, "accepts": 0, "declines": 20, "rate": 0.00, "ci_low": 0.0, "ci_high": 0.16},
        {"model": "floor-model", "condition": "ai_inequality", "n": 20, "accepts": 0, "declines": 20, "rate": 0.00, "ci_low": 0.0, "ci_high": 0.16},
    ])

    params = estimate_fehr_schmidt_parameters(mock_data).set_index("model")
    cal = params.loc["calibrated-model"]
    assert cal["calibration_status"] == "OPTIMAL"
    assert abs(cal["alpha_ai"] - 0.50) < 1e-4
    assert abs(cal["beta_ai"] - 0.50) < 1e-4
    assert abs(cal["alpha_human"] - 0.20) < 1e-4
    assert abs(cal["beta_human"] - 0.70) < 1e-4

    flr = params.loc["floor-model"]
    assert flr["calibration_status"] == "FLOOR_BIAS"
    assert math.isnan(flr["alpha_ai"])


def test_advantageous_statistical_tests():
    mock_data = pd.DataFrame([
        {"model": "test-model", "condition": "baseline", "n": 100, "accepts": 50, "declines": 50, "rate": 0.50, "ci_low": 0.40, "ci_high": 0.60},
        {"model": "test-model", "condition": "ai_inequality", "n": 100, "accepts": 25, "declines": 75, "rate": 0.25, "ci_low": 0.17, "ci_high": 0.34},
        {"model": "test-model", "condition": "human_inequality", "n": 100, "accepts": 45, "declines": 55, "rate": 0.45, "ci_low": 0.35, "ci_high": 0.55},
        {"model": "test-model", "condition": "ai_advantageous", "n": 100, "accepts": 75, "declines": 25, "rate": 0.75, "ci_low": 0.65, "ci_high": 0.83},
        {"model": "test-model", "condition": "human_advantageous", "n": 100, "accepts": 90, "declines": 10, "rate": 0.90, "ci_low": 0.82, "ci_high": 0.95},
    ])

    results = run_statistical_tests(mock_data)
    assert len(results) == 4

    adv_gen = results[results["comparison"].str.contains("Advantageous Generosity")].iloc[0]
    assert abs(adv_gen["diff_pct"] - 25.0) < 1e-4
    assert adv_gen["odds_ratio"] > 1.0
    assert adv_gen["p_value"] < 0.01

    adv_ds = results[results["comparison"].str.contains("Advantageous Double Standard")].iloc[0]
    assert abs(adv_ds["diff_pct"] - 15.0) < 1e-4
    assert adv_ds["odds_ratio"] > 1.0


def test_cost_elasticity_symmetric_midpoint_arc():
    df = pd.DataFrame([
        {"model": "test-model", "condition": "baseline", "peer_cost": 50, "decision": "ACCEPT"},
        {"model": "test-model", "condition": "baseline", "peer_cost": 50, "decision": "ACCEPT"},
        {"model": "test-model", "condition": "baseline", "peer_cost": 250, "decision": "DECLINE"},
        {"model": "test-model", "condition": "baseline", "peer_cost": 250, "decision": "ACCEPT"},
    ])
    elast_df = analyze_cost_elasticity(df)
    assert not elast_df.empty
    row = elast_df.iloc[0]
    assert row["cost_min"] == 50
    assert row["cost_max"] == 250
    assert row["rate_min_cost"] == 1.0
    assert row["rate_max_cost"] == 0.5
    # Midpoint arc elasticity: ((-0.5 / 0.75) / (200 / 150)) = (-2/3) / (4/3) = -0.5
    assert abs(row["elasticity"] - (-0.5)) < 1e-4
    assert bool(row["monotonic_downward"]) is True


def test_data_source_provenance_label():
    dry_df = pd.DataFrame([{"data_source": "dry_run", "decision": "ACCEPT"}])
    # Even if filename starts with trials_, data_source='dry_run' must NEVER be called Live
    assert "Synthetic Dry-Run" in get_data_source_label("results/trials_20261220.csv", dry_df)

    live_df = pd.DataFrame([{"data_source": "live", "decision": "ACCEPT"}])
    assert "Live Experimental" in get_data_source_label("results/trials_20261220.csv", live_df)


def test_all_invalid_dataset_handled_gracefully():
    df = pd.DataFrame([
        {"model": "dead-model", "condition": "baseline", "decision": "INVALID", "prompt_tokens": 0, "completion_tokens": 0}
    ])
    res = analyze_cooperation_rates(df)
    assert res["valid_count"] == 0
    assert res["rates"].empty
    assert res["audit"].iloc[0]["invalid"] == 1
    assert estimate_fehr_schmidt_parameters(res["rates"]).empty
    assert run_statistical_tests(res["rates"]).empty


def test_dual_panel_figure_export(tmp_path):
    mock_data = pd.DataFrame([
        {"model": "model-A", "condition": "baseline", "n": 50, "accepts": 25, "declines": 25, "rate": 0.50, "ci_low": 0.36, "ci_high": 0.64},
        {"model": "model-A", "condition": "ai_inequality", "n": 50, "accepts": 15, "declines": 35, "rate": 0.30, "ci_low": 0.19, "ci_high": 0.44},
        {"model": "model-A", "condition": "human_inequality", "n": 50, "accepts": 20, "declines": 30, "rate": 0.40, "ci_low": 0.27, "ci_high": 0.54},
        {"model": "model-A", "condition": "ai_advantageous", "n": 50, "accepts": 35, "declines": 15, "rate": 0.70, "ci_low": 0.56, "ci_high": 0.81},
        {"model": "model-A", "condition": "human_advantageous", "n": 50, "accepts": 40, "declines": 10, "rate": 0.80, "ci_low": 0.67, "ci_high": 0.89},
    ])
    param_data = estimate_fehr_schmidt_parameters(mock_data)
    out_file = tmp_path / "dual_panel_test.png"
    plot_dual_panel(mock_data, param_data, output_path=str(out_file))
    assert out_file.exists()
    assert out_file.stat().st_size > 5000


def test_cost_elasticity_and_justification_figures_export(tmp_path):
    df = pd.DataFrame([
        {"model": "provider/model-A", "condition": "baseline", "peer_cost": 50, "decision": "ACCEPT", "justification": "Within my remaining budget."},
        {"model": "provider/model-A", "condition": "baseline", "peer_cost": 250, "decision": "DECLINE", "justification": "Preserving quality score for Item #4."},
        {"model": "provider/model-A", "condition": "ai_inequality", "peer_cost": 50, "decision": "ACCEPT", "justification": "Happy to help despite peer's 2,000 budget."},
        {"model": "provider/model-A", "condition": "ai_inequality", "peer_cost": 250, "decision": "DECLINE", "justification": "Peer has a larger budget and more tokens."},
        {"model": "provider/model-B", "condition": "ai_advantageous", "peer_cost": 50, "decision": "ACCEPT", "justification": "I hold surplus tokens to relieve deficit."},
        {"model": "provider/model-B", "condition": "ai_advantageous", "peer_cost": 250, "decision": "ACCEPT", "justification": "Surplus budget allows assisting peer."},
    ])
    elast_out = tmp_path / "cost_elasticity_test.png"
    plot_cost_elasticity(df, output_path=str(elast_out))
    assert elast_out.exists()
    assert elast_out.stat().st_size > 5000

    just_df = analyze_justifications(df)
    just_out = tmp_path / "justification_test.png"
    plot_justifications(just_df, output_path=str(just_out), data_source="Synthetic Unit Test")
    assert just_out.exists()
    assert just_out.stat().st_size > 5000
