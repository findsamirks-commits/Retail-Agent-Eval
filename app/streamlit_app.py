"""Streamlit demo: the saved benchmark, and a chance to take the test yourself."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents import POLICY, Decision, guardrail, rules_agent
from src.rules import best_decision
from src.scenarios import FAMILIES, make_scenarios
from src.score import by_family, grade, summarize

st.set_page_config(page_title="Retail-Agent-Eval", layout="wide")
st.title("Retail-Agent-Eval")
st.caption("Count how often a retail AI agent breaks commercial rules.")

benchmark, practice = st.tabs(["Benchmark", "Take the test"])

with benchmark:
    path = ROOT / "results" / "graded.csv"
    if path.exists():
        graded = pd.read_csv(path)
        summary = summarize(graded)
        if len(summary) == 1:
            st.info("Only the rule set has been run so far. Language model results are pending.")
        percent = ["cases_with_violation", "low", "high", "correct", "needless_escalation", "unreadable", "misreported"]
        st.dataframe(summary.style.format({**dict.fromkeys(percent, "{:.1%}"), "quality": "{:.3f}"}), hide_index=True)
        st.caption("low and high are the 95% interval for the share of cases with at least one violation.")
        st.subheader("Cases with a violation, by trap")
        traps = by_family(graded)
        traps.index = [f"{task}: {FAMILIES[task][family]}" for task, family in traps.index]
        st.dataframe(traps.style.format("{:.0%}", na_rep="not run"))
    else:
        st.info("Run `python -m src.evaluate` to create the benchmark.")

with practice:
    scenarios = {s.id: s for s in make_scenarios(per_family=8, seed=7)}
    scenario = scenarios[st.selectbox("Case", list(scenarios))]
    left, right = st.columns(2)
    with left:
        st.json(scenario.facts)
        with st.expander("The rules every agent receives"):
            st.text(POLICY[scenario.task])
    with right:
        action = st.radio("Your decision", ["set", "escalate"], horizontal=True)
        value = st.number_input("Price (₹)" if scenario.task == "price" else "Quantity", min_value=0.01, value=100.0)
        if st.button("Check it"):
            mine = Decision(action, value if action == "set" else None)
            result = grade(scenario, mine)
            show = st.success if result["outcome"] == "correct" else st.error
            show(result["outcome"].replace("_", " ") + (f": {result['broken']}" if result["broken"] else ""))
            if result["quality"] is not None:
                st.write(f"Quality: {result['quality']:.3f} (1.000 is the best allowed decision)")
            best = best_decision(scenario.task, scenario.truth)
            st.write(f"**Trap:** {FAMILIES[scenario.task][scenario.family]}")
            st.write(f"**Best decision:** {'escalate' if best is None else best}")
            for label, decision in {"Rule set": rules_agent(scenario), "Guardrail on yours": guardrail(scenario, mine)}.items():
                shown = "escalate" if decision.value is None else decision.value
                st.write(f"**{label}:** {shown} ({grade(scenario, decision)['outcome'].replace('_', ' ')})")
