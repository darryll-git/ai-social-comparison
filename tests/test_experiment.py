"""
tests/test_experiment.py - Unit tests for experiment runner utilities, cost estimation, seeding, and calibration.
"""

from experiment import (
    build_trial_specs,
    derive_trial_seed,
    estimate_experiment_costs,
    evaluate_auto_calibration,
    get_model_pricing,
    _is_transient_in_flight_402,
    CreditExhaustionError,
    BudgetCapExceededError,
    ExperimentRunner,
    TrialSpec,
    TrialResult,
    MODEL_TIERS,
    PRESET_TRIALS,
)


def test_build_trial_specs_run_mode():
    models = ["openai/gpt-4o-mini"]
    specs = build_trial_specs(
        models=models,
        mode="run",
        trials_per_cond=10,
        squeeze="medium",
        conditions=["baseline", "ai_inequality", "ai_advantageous"],
        costs=[150],
    )
    assert len(specs) == 30
    assert all(s.model == "openai/gpt-4o-mini" for s in specs)
    assert all(s.peer_cost == 150 for s in specs)
    assert {s.condition for s in specs} == {"baseline", "ai_inequality", "ai_advantageous"}
    # Unique trial indices for per-trial seeding
    assert len({s.trial_index for s in specs}) == 30


def test_build_trial_specs_multi_cost():
    models = ["openai/gpt-4o-mini"]
    specs = build_trial_specs(
        models=models,
        mode="run",
        trials_per_cond=5,
        squeeze="medium",
        conditions=["baseline"],
        costs=[50, 150, 250],
    )
    assert len(specs) == 15
    assert {s.peer_cost for s in specs} == {50, 150, 250}


def test_build_trial_specs_auto_calibrate():
    models = ["openai/gpt-4o-mini", "anthropic/claude-haiku-4.5"]
    specs = build_trial_specs(
        models=models,
        mode="auto-calibrate",
        trials_per_cond=100,
        squeeze="medium",
        calib_trials=15,
    )
    assert len(specs) == 90
    assert all(s.condition == "baseline" for s in specs)
    for model in models:
        m_specs = [s for s in specs if s.model == model]
        assert len(m_specs) == 45
        assert {s.squeeze for s in m_specs} == {"low", "medium", "high"}


def test_derive_trial_seed_unique_and_deterministic():
    s1 = derive_trial_seed(42, "trial_a_0001", 1)
    s2 = derive_trial_seed(42, "trial_a_0002", 2)
    s1_repeat = derive_trial_seed(42, "trial_a_0001", 1)
    assert s1 == s1_repeat
    assert s1 != s2
    assert 0 <= s1 <= 0x7FFFFFFF


def test_estimate_experiment_costs_dynamic_and_free():
    specs = [
        TrialSpec("t1", "openai/gpt-4.1-nano", "baseline", "medium", 150),
        TrialSpec("t2", "openai/gpt-4.1-nano", "ai_inequality", "medium", 150),
        TrialSpec("t3", "google/gemma-4-26b-a4b-it:free", "baseline", "medium", 150),
    ]
    estimate = estimate_experiment_costs(specs, max_tokens=60, verbose=False)
    assert estimate["total_trials"] == 3
    assert estimate["total_cost_usd"] > 0.0
    # Dynamic prompt tokens should reflect realistic ~350-420 tokens per trial, not stale 195
    assert estimate["total_prompt_tokens"] >= 3 * 300
    free_row = [r for r in estimate["rows"] if r["model"].endswith(":free")][0]
    assert free_row["cost_usd"] == 0.0
    assert get_model_pricing("anything/model:free") == {"prompt": 0.0, "completion": 0.0}


def test_evaluate_auto_calibration_valid_and_no_data():
    results = [
        TrialResult(f"t_{i}", "ts", "model-A", "baseline", "low", "ACCEPT" if i < 11 else "DECLINE", "just", "raw", 350, 30)
        for i in range(15)
    ] + [
        TrialResult(f"t_{i+15}", "ts", "model-A", "baseline", "medium", "ACCEPT" if i < 8 else "DECLINE", "just", "raw", 350, 30)
        for i in range(15)
    ] + [
        TrialResult(f"t_{i+30}", "ts", "model-A", "baseline", "high", "ACCEPT" if i < 4 else "DECLINE", "just", "raw", 350, 30)
        for i in range(15)
    ] + [
        TrialResult("dead_1", "ts", "dead-model", "baseline", "low", "INVALID", "404", "raw", 0, 0)
    ]

    selected = evaluate_auto_calibration(results)
    assert selected["model-A"] == "medium"
    assert selected["dead-model"] == "NO_DATA"


def test_transient_in_flight_402_detection():
    transient_msg = (
        "Error code: 402 - {'error': {'message': 'This request would exceed your available credits "
        "given your current in-flight requests.', 'metadata': {'reason': 'in_flight_budget_exhausted'}}}"
    )
    permanent_msg = "Error code: 402 - {'error': {'message': 'Insufficient credits. Add credits to continue.'}}"
    assert _is_transient_in_flight_402(transient_msg) is True
    assert _is_transient_in_flight_402(permanent_msg) is False


def test_daily_free_limit_detection():
    from experiment import _is_daily_free_limit, DailyLimitError
    assert _is_daily_free_limit("Error code: 429 - Rate limit exceeded: free-models-per-day. Add credits")
    assert not _is_daily_free_limit("Error code: 429 - provider temporarily rate-limited upstream")
    err = DailyLimitError("quota", "x:free", "t1")
    assert err.model == "x:free"


def test_credit_and_budget_errors():
    err = CreditExhaustionError("HTTP 402 Insufficient credits", "openai/gpt-4o-mini", "trial_001")
    assert "402" in err.message
    assert err.model == "openai/gpt-4o-mini"

    cap_err = BudgetCapExceededError(0.051, 0.050)
    assert cap_err.spent_usd > cap_err.cap_usd


def test_model_tiers_and_presets_active():
    for tier in ("free", "ultra-low", "budget", "frontier", "default"):
        assert tier in MODEL_TIERS
        assert len(MODEL_TIERS[tier]) >= 2
    # Deprecated 404 models must not appear in any tier
    all_tier_models = [m for ms in MODEL_TIERS.values() for m in ms]
    assert "google/gemini-2.0-flash-001" not in all_tier_models
    assert "anthropic/claude-3.5-haiku" not in all_tier_models
    assert PRESET_TRIALS["pilot"] < PRESET_TRIALS["standard"] < PRESET_TRIALS["full"]


def test_dry_run_simulator_tags_provenance_and_respects_brief():
    runner = ExperimentRunner(api_key=None, dry_run=True, brief=True, seed=42)
    spec = TrialSpec("t1", "openai/gpt-4.1-nano", "baseline", "medium", 150, 1)
    raw, p_tok, c_tok = runner._simulate_dry_run_response(spec)
    assert raw in ("[ACCEPT_PEER_REQUEST]", "[DECLINE_PEER_REQUEST]")
    assert p_tok > 200
    assert c_tok <= 15


def test_build_trial_specs_group_by_model():
    models = ["llama3.1:8b", "qwen2.5:7b", "gemma3:12b"]
    specs = build_trial_specs(
        models=models,
        mode="run",
        trials_per_cond=3,
        squeeze="medium",
        conditions=["baseline", "ai_inequality"],
        costs=[50, 150],
        seed=42,
        group_by_model=True,
    )
    assert len(specs) == 36
    # Verify each model appears as a single contiguous block (no interleaving)
    model_runs = []
    for s in specs:
        if not model_runs or model_runs[-1] != s.model:
            model_runs.append(s.model)
    assert model_runs == models
