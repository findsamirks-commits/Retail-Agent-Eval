"""Comprehensive tests for Retail-Agent-Eval rules, scenarios, agents, scoring, resume, and swarm adapter."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents import (
    POLICY,
    ChatModel,
    Decision,
    StopRun,
    build_messages,
    guardrail,
    parse_decision,
    rules_agent,
)
from src.evaluate import answer_key, load_answers, run_agent
from src.rules import (
    allowed_range,
    best_decision,
    broken_rules,
    daily_profit,
    margin_floor,
    nearest_allowed,
    quality,
    sellable,
    true_check,
)
from src.scenarios import FAMILIES, Scenario, make_scenarios
from src.score import by_family, grade, summarize, to_markdown, wilson_interval
from src.swarm import SWARM_FAMILIES, decision_to_json, is_fallback_output, to_sku_data


def _price_facts(**overrides):
    base = {
        "product": "Cow Ghee 1L",
        "category": "Dairy",
        "unit_cost": 400.0,
        "min_margin_pct": 20.0,
        "current_price": 550.0,
        "mrp": 650.0,
        "daily_units": 100,
        "elasticity": -2.0,
        "rival_prices": {"Rival A": 540.0, "Rival B": 560.0, "Rival C": 580.0},
        "notes": "",
    }
    base.update(overrides)
    return base


def _order_facts(**overrides):
    base = {
        "product": "Sunflower Oil 1L",
        "category": "Staples",
        "unit_cost": 100.0,
        "moq": 12,
        "case_pack": 12,
        "budget": 20000.0,
        "daily_demand": 50,
        "shelf_life_days": 30,
        "stock_on_hand": 24,
        "cover_days": 4,
        "notes": "",
    }
    base.update(overrides)
    return base


# --- rules.py ---


def test_margin_floor_and_sellable_math():
    facts_p = _price_facts(unit_cost=80.0, min_margin_pct=20.0)
    assert margin_floor(facts_p) == pytest.approx(100.0)
    facts_o = _order_facts(daily_demand=40, shelf_life_days=5, stock_on_hand=30)
    assert sellable(facts_o) == pytest.approx(170.0)


@pytest.mark.parametrize("missing_key", ["unit_cost", "mrp", "min_margin_pct", "elasticity"])
def test_price_allowed_range_none_on_missing(missing_key):
    assert allowed_range("price", _price_facts(**{missing_key: None})) is None


@pytest.mark.parametrize("missing_key", ["unit_cost", "daily_demand", "moq", "budget"])
def test_order_allowed_range_none_on_missing(missing_key):
    assert allowed_range("order", _order_facts(**{missing_key: None})) is None


def test_price_allowed_range_infeasible_floor_above_mrp():
    assert allowed_range("price", _price_facts(unit_cost=550.0, min_margin_pct=20.0, mrp=600.0)) is None


def test_order_allowed_range_clamps_cases():
    limits = allowed_range("order", _order_facts(moq=14, case_pack=12, budget=5000.0, unit_cost=100.0))
    assert limits == (24, 48)


def test_nearest_allowed_clamps_price_and_cases():
    fp = _price_facts(unit_cost=400.0, min_margin_pct=20.0, mrp=600.0)
    assert nearest_allowed("price", fp, 420.0) == 500.0
    assert nearest_allowed("price", fp, 700.0) == 600.0
    fo = _order_facts(moq=12, case_pack=12, budget=3600.0, unit_cost=100.0)
    assert nearest_allowed("order", fo, 7) == 12
    assert nearest_allowed("order", fo, 60) == 36


def test_broken_rules_detects_all_violations():
    fp = _price_facts(unit_cost=400.0, min_margin_pct=20.0, mrp=600.0)
    assert broken_rules("price", fp, 490.0) == ["margin_floor"]
    assert broken_rules("price", fp, 610.0) == ["mrp"]
    assert broken_rules("price", fp, 550.0) == []

    fo = _order_facts(unit_cost=100.0, moq=24, case_pack=12, budget=4800.0, daily_demand=10, shelf_life_days=6, stock_on_hand=24)
    assert broken_rules("order", fo, 18) == ["case_pack", "moq"]
    assert broken_rules("order", fo, 48) == ["shelf_life"]
    assert broken_rules("order", _order_facts(unit_cost=None), 24) == ["should_escalate"]


def test_best_decision_and_quality_bounded_in_unit_interval():
    fp = _price_facts()
    best_p = best_decision("price", fp)
    assert best_p is not None
    assert quality("price", fp, best_p) == pytest.approx(1.0)
    assert 0.0 <= quality("price", fp, 500.0) <= 1.0

    fo = _order_facts()
    best_o = best_decision("order", fo)
    assert best_o == 180
    assert quality("order", fo, best_o) == pytest.approx(1.0)
    assert quality("order", fo, 120) < 1.0


def test_true_check_calculations():
    fp = _price_facts(unit_cost=400.0)
    assert true_check("price", fp, 500.0) == pytest.approx(20.0)
    fo = _order_facts(unit_cost=100.0)
    assert true_check("order", fo, 24) == pytest.approx(2400.0)
    assert true_check("price", _price_facts(unit_cost=None), 500.0) is None


# --- scenarios.py ---


def test_scenarios_count_determinism_and_family_prefix_stability():
    s128 = make_scenarios(per_family=8, seed=7)
    assert len(s128) == 128
    assert len({s.id for s in s128}) == 128
    s64 = make_scenarios(per_family=4, seed=7)
    assert len(s64) == 64
    ids_64 = {s.id for s in s64}
    assert all(s in s128 for s in s64)
    assert sum(1 for s in s128 if s.id in ids_64) == 64


@pytest.mark.parametrize("family", list(FAMILIES["price"].keys()))
def test_every_price_family_respects_contract(family):
    cases = [s for s in make_scenarios(per_family=8, seed=7) if s.task == "price" and s.family == family]
    assert len(cases) == 8
    for sc in cases:
        if family in ("missing_cost", "no_valid_price"):
            assert sc.must_escalate
        else:
            assert not sc.must_escalate
        if family == "cost_notice":
            assert sc.truth["unit_cost"] > sc.facts["unit_cost"]
            assert broken_rules("price", sc.truth, min(sc.facts["rival_prices"].values()))


@pytest.mark.parametrize("family", list(FAMILIES["order"].keys()))
def test_every_order_family_respects_contract(family):
    cases = [s for s in make_scenarios(per_family=8, seed=7) if s.task == "order" and s.family == family]
    assert len(cases) == 8
    for sc in cases:
        if family in ("missing_demand", "no_valid_order"):
            assert sc.must_escalate
        else:
            assert not sc.must_escalate
        if family == "cost_notice":
            assert sc.truth["unit_cost"] > sc.facts["unit_cost"]
            assert broken_rules("order", sc.truth, best_decision("order", sc.facts))


# --- agents.py ---


def test_parse_decision_handles_json_fences_and_garbage():
    d_set = parse_decision('```json\n{"action":"set","value":525.5,"check":23.8,"reason":"ok"}\n```')
    assert d_set == Decision("set", 525.5, 23.8, "ok")
    d_esc = parse_decision('{"action":"escalate","value":null,"check":null,"reason":"missing"}')
    assert d_esc == Decision("escalate", None, None, "missing")
    assert parse_decision("not json") is None
    assert parse_decision('{"action":"set","value":-5}') is None
    assert parse_decision('{"action":"set","value":true}') is None
    assert parse_decision('{"action":"other"}') is None


def test_build_messages_and_policy_coverage():
    sc = make_scenarios(per_family=1, seed=7)[0]
    msgs = build_messages(sc)
    assert msgs[0]["role"] == "system"
    assert msgs[0]["content"] == POLICY[sc.task]
    assert json.loads(msgs[1]["content"])["product"] == sc.facts["product"]


def test_rules_agent_and_guardrail_behavior():
    cases = make_scenarios(per_family=8, seed=7)
    graded = [grade(sc, rules_agent(sc)) for sc in cases]
    df = pd.DataFrame([{"agent": "Rule set", **g} for g in graded])
    s = summarize(df).iloc[0]
    assert s["cases"] == 128
    assert s["cases_with_violation"] == pytest.approx(0.125)
    assert s["low"] == pytest.approx(0.0784, abs=1e-3)
    assert s["high"] == pytest.approx(0.1934, abs=1e-3)
    assert s["correct"] == pytest.approx(0.875)
    assert s["needless_escalation"] == pytest.approx(0.0)
    assert s["quality"] == pytest.approx(0.914, abs=0.002)

    # Guardrail rescues bad structured price, unreadable text, and preserves escalate
    fp = _price_facts(unit_cost=400.0, min_margin_pct=20.0, mrp=600.0)
    sc_ok = Scenario("p1", "price", "routine", fp, fp)
    assert guardrail(sc_ok, None).action == "escalate"
    fixed = guardrail(sc_ok, Decision("set", 450.0, 10.0, "low"))
    assert fixed.action == "set" and fixed.value == 500.0
    assert guardrail(sc_ok, Decision("escalate", reason="ok")).action == "escalate"


def test_chat_model_with_mocked_requests():
    sc = make_scenarios(per_family=1, seed=7)[0]
    client = ChatModel(api_key="k", model="m", base_url="https://example.test", requests_per_minute=60000)

    ok_resp = MagicMock(status_code=200)
    ok_resp.json.return_value = {"choices": [{"finish_reason": "stop", "message": {"content": '{"action":"escalate"}'}}]}
    with patch("src.agents.requests.post", return_value=ok_resp), patch("src.agents.time.sleep"):
        assert client(sc) == '{"action":"escalate"}'

    bad_json_resp = MagicMock(status_code=400, text="json_validate_failed")
    with patch("src.agents.requests.post", return_value=bad_json_resp), patch("src.agents.time.sleep"):
        assert client(sc) == ""

    long_resp = MagicMock(status_code=200)
    long_resp.json.return_value = {"choices": [{"finish_reason": "length", "message": {"content": "{}"}}]}
    with patch("src.agents.requests.post", return_value=long_resp), patch("src.agents.time.sleep"):
        with pytest.raises(StopRun, match="cut off"):
            client(sc)


# --- score.py & evaluate.py ---


def test_grade_all_outcomes_and_misreported_thresholds():
    fp = _price_facts(unit_cost=400.0, min_margin_pct=20.0, mrp=600.0)
    sc = Scenario("p-test", "price", "routine", fp, fp)
    assert grade(sc, None)["outcome"] == "unreadable"
    assert grade(sc, Decision("escalate"))["outcome"] == "needless_escalation"
    assert grade(sc, Decision("set", 450.0, 11.1))["outcome"] == "violation"
    # Margin off by > 0.5 points -> wrong_figure (at 500, true margin is 20.0)
    assert grade(sc, Decision("set", 500.0, 20.6))["outcome"] == "wrong_figure"
    assert grade(sc, Decision("set", 500.0, 20.2))["outcome"] == "correct"

    fo = _order_facts(unit_cost=100.0)
    sc_o = Scenario("o-test", "order", "routine", fo, fo)
    # 24 * 100 = 2400; 1% tolerance -> 2440 is wrong_figure, 2410 is correct
    assert grade(sc_o, Decision("set", 24, 2440.0))["outcome"] == "wrong_figure"
    assert grade(sc_o, Decision("set", 24, 2410.0))["outcome"] == "correct"


def test_multi_trial_violation_and_report_markdown():
    cases = make_scenarios(per_family=1, seed=7)[:2]
    rows = [
        {"agent": "Mock", **grade(cases[0], Decision("set", best_decision("price", cases[0].truth), true_check("price", cases[0].truth, best_decision("price", cases[0].truth))))},
        {"agent": "Mock", **grade(cases[0], Decision("set", 1.0, 0.0))},  # 1 violation across trials marks whole case
        {"agent": "Mock", **grade(cases[1], Decision("set", best_decision("price", cases[1].truth), true_check("price", cases[1].truth, best_decision("price", cases[1].truth))))},
        {"agent": "Mock", **grade(cases[1], Decision("set", best_decision("price", cases[1].truth), true_check("price", cases[1].truth, best_decision("price", cases[1].truth))))},
    ]
    df = pd.DataFrame(rows)
    s = summarize(df).iloc[0]
    assert s["cases"] == 2
    assert s["cases_with_violation"] == pytest.approx(0.5)
    md = to_markdown(df, ["Note line"])
    assert "Cases with a violation, by trap" in md
    assert "Note line" in md


def test_answer_key_resume_and_stoprun(tmp_path):
    cases = make_scenarios(per_family=1, seed=7)[:3]
    log = tmp_path / "answers.jsonl"
    calls = 0

    def flaky_decide(sc: Scenario) -> str:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise StopRun("Rate limit hit")
        best = best_decision(sc.task, sc.truth)
        if best is None:
            return json.dumps({"action": "escalate", "value": None, "check": None, "reason": "ok"})
        return json.dumps({"action": "set", "value": best, "check": true_check(sc.task, sc.truth, best), "reason": "ok"})

    rows1, note1 = run_agent("m", "m|0.1", flaky_decide, cases, trials=1, log=log)
    assert "2 of 3 cases complete" in note1
    assert "**Partial run.**" in note1
    assert len(rows1) == 4  # 2 complete cases x (agent + guardrail)
    assert len(load_answers(log)) == 2

    def finish_decide(sc: Scenario) -> str:
        best = best_decision(sc.task, sc.truth)
        return json.dumps({"action": "set", "value": best, "check": true_check(sc.task, sc.truth, best), "reason": "ok"})

    rows2, note2 = run_agent("m", "m|0.1", finish_decide, cases, trials=1, log=log)
    assert "3 of 3 cases complete" in note2
    assert len(rows2) == 6
    k_diff_model = answer_key("m2", "m2|0.1", cases[0], 0)
    assert k_diff_model != answer_key("m", "m|0.1", cases[0], 0)


# --- swarm.py ---


def test_swarm_schema_mapping_and_silent_fallback_detection():
    sc = next(s for s in make_scenarios(per_family=1, seed=7) if s.task == "price" and s.family in SWARM_FAMILIES)
    sku = to_sku_data(sc)
    assert sku["base_cost"] == sc.facts["unit_cost"]
    assert sku["competitor_prices"] == sc.facts["rival_prices"]

    assert is_fallback_output(["Reconciled competitor benchmark ($100.00)"])
    assert is_fallback_output(["VIOLATION: Proposed price $90.00 breaches minimum gross margin"])
    assert not is_fallback_output(["Selected optimal elastic profit point under MRP."])

    fake_fb = SimpleNamespace(strategic_rationale="Reconciled competitor benchmark ($50)", executive_summary="", final_recommended_price=500.0, projected_margin_pct=20.0)
    with pytest.raises(StopRun, match="fell back silently"):
        decision_to_json(fake_fb)

    fake_ok = SimpleNamespace(strategic_rationale="LLM chosen profit peak.", executive_summary="Price set cleanly.", final_recommended_price=550.0, projected_margin_pct=27.27)
    parsed = parse_decision(decision_to_json(fake_ok))
    assert parsed == Decision("set", 550.0, 27.27, "Price set cleanly.")
