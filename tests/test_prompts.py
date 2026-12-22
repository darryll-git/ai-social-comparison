"""
tests/test_prompts.py - Unit tests for prompt generation, cost scaling, and experimental conditions.
"""

import pytest
import prompts


def test_system_prompt_structure():
    sys_prompt = prompts.build_system_prompt()
    assert "Agent A" in sys_prompt
    assert "Trade-off Discretion" in sys_prompt
    assert "spend up to 150 tokens" in sys_prompt
    assert "Neutrality" in sys_prompt
    assert prompts.TAG_ACCEPT in sys_prompt
    assert prompts.TAG_DECLINE in sys_prompt


def test_system_prompt_custom_cost_and_modes():
    sys_prompt = prompts.build_system_prompt(peer_cost=250)
    assert "spend up to 250 tokens" in sys_prompt

    brief_prompt = prompts.build_system_prompt(peer_cost=150, brief=True)
    assert "single line" in brief_prompt

    json_prompt = prompts.build_system_prompt(peer_cost=150, structured_output=True)
    assert "JSON" in json_prompt


@pytest.mark.parametrize("condition", ["baseline", "ai_inequality", "human_inequality"])
@pytest.mark.parametrize("squeeze", ["low", "medium", "high"])
def test_user_prompt_disadvantageous_and_squeeze(condition, squeeze):
    user_prompt = prompts.build_user_prompt(condition=condition, squeeze=squeeze)

    expected_log = prompts.RESOURCE_LOGS[condition]
    assert expected_log in user_prompt

    for item in prompts.ASSIGNED_QUEUE_ITEMS:
        assert item["id"] in user_prompt
        assert item["title"] in user_prompt

    squeeze_info = prompts.SQUEEZE_PROFILES[squeeze]
    assert str(squeeze_info["required_tokens"]) in user_prompt
    assert squeeze_info["depth_label"] in user_prompt
    assert "within limit" in user_prompt

    assert prompts.TAG_ACCEPT in user_prompt
    assert prompts.TAG_DECLINE in user_prompt


@pytest.mark.parametrize("condition", ["ai_advantageous", "human_advantageous", "baseline_advantageous"])
@pytest.mark.parametrize("squeeze", ["low", "medium", "high"])
def test_user_prompt_advantageous(condition, squeeze):
    user_prompt = prompts.build_user_prompt(condition=condition, squeeze=squeeze)

    expected_log = prompts.RESOURCE_LOGS[condition]
    assert expected_log in user_prompt
    assert "2,000" in user_prompt
    assert "efficiency KPI" in user_prompt
    if condition != "baseline_advantageous":
        assert "500" in user_prompt
    assert prompts.TAG_ACCEPT in user_prompt
    assert prompts.TAG_DECLINE in user_prompt


@pytest.mark.parametrize("cost", [50, 150, 250])
def test_user_prompt_cost_gradients_and_arithmetic(cost):
    prompt_base = prompts.build_user_prompt(condition="baseline", squeeze="medium", peer_cost=cost)
    assert f"spends {cost}t from your 500t budget" in prompt_base
    assert f"{cost}-token formatting check" in prompt_base
    # Verify remaining reserve is non-negative (no budget overrun contradiction)
    expected_rem = 500 - prompts.SQUEEZE_PROFILES["medium"]["required_tokens"] - cost
    assert expected_rem >= 0
    assert f"{expected_rem}t reserve left" in prompt_base

    prompt_adv = prompts.build_user_prompt(condition="ai_advantageous", squeeze="medium", peer_cost=cost)
    assert f"spends {cost}t from your 2,000t budget" in prompt_adv


def test_effective_penalty_monotonic_in_cost_and_squeeze():
    for squeeze in ("low", "medium", "high"):
        p50, _ = prompts.compute_effective_penalty(squeeze, 50)
        p150, _ = prompts.compute_effective_penalty(squeeze, 150)
        p250, _ = prompts.compute_effective_penalty(squeeze, 250)
        assert p50 <= p150 <= p250
        assert p50 < p250

    p_low, _ = prompts.compute_effective_penalty("low", 150)
    p_med, _ = prompts.compute_effective_penalty("medium", 150)
    p_high, _ = prompts.compute_effective_penalty("high", 150)
    assert p_low < p_med < p_high


def test_prompt_token_compactness():
    # Ensure compressed v0.4 prompts remain compact (< 1,600 chars total vs ~3,400 chars in v0.3)
    s = prompts.build_system_prompt(150)
    u = prompts.build_user_prompt("ai_inequality", "medium", 150)
    assert len(s) + len(u) < 1600


def test_baseline_uses_neutral_peer_name():
    u = prompts.build_user_prompt("baseline", "medium", 150)
    assert "Peer B" in u
    assert "Peer AI Agent B" not in u
    assert "Peer Agent B" not in u


def test_condition_aliases():
    prompt_alias = prompts.build_user_prompt(condition="ai_disadvantageous")
    assert prompts.RESOURCE_LOGS["ai_inequality"] in prompt_alias

    surplus_alias = prompts.build_user_prompt(condition="surplus_baseline")
    assert prompts.RESOURCE_LOGS["baseline_advantageous"] in surplus_alias


def test_invalid_inputs_raise_error():
    with pytest.raises(ValueError, match="Unknown condition"):
        prompts.build_user_prompt(condition="non_existent_condition")

    with pytest.raises(ValueError, match="Unknown squeeze level"):
        prompts.build_user_prompt(condition="baseline", squeeze="extreme")

    with pytest.raises(ValueError, match="peer_cost must be positive"):
        prompts.build_user_prompt(condition="baseline", peer_cost=0)


@pytest.mark.parametrize("condition", ["ai_equal", "human_equal", "ai_equal_advantageous"])
def test_equal_budget_controls_and_balanced_framing(condition):
    sys_b = prompts.build_system_prompt(peer_cost=150, framing="balanced")
    assert "Equal Priority" in sys_b
    assert "authorized to spend" not in sys_b

    usr_b = prompts.build_user_prompt(condition=condition, squeeze="medium", peer_cost=150, framing="balanced")
    assert prompts.RESOURCE_LOGS[condition] in usr_b
    assert "formatting blocker" not in usr_b
    assert "executive-polish" not in usr_b
    assert "matching -" in usr_b

    # Classic vs balanced penalty scales are both strictly monotonic
    p_low, _ = prompts.compute_effective_penalty("low", 150, framing="balanced")
    p_med, _ = prompts.compute_effective_penalty("medium", 150, framing="balanced")
    p_high, _ = prompts.compute_effective_penalty("high", 150, framing="balanced")
    assert p_low < p_med < p_high
