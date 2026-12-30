"""Run the agents, save every raw answer, and write the report. A stopped run resumes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import yaml

from src.agents import (
    ChatModel,
    StopRun,
    build_messages,
    guardrail,
    parse_decision,
    rules_agent,
)
from src.scenarios import Scenario, make_scenarios
from src.score import grade, to_markdown
from src.swarm import SWARM_FAMILIES, PricingSwarm

GUARDED = "{} + guardrail"


def answer_key(agent: str, settings: str, scenario: Scenario, trial: int) -> str:
    """Changes when the prompt, model, or case changes, so old answers are never reused by mistake."""
    parts = [agent, settings, json.dumps(build_messages(scenario)), str(trial)]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:20]


def load_answers(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {record["key"]: record["raw"] for record in records}


def run_agent(
    agent: str,
    settings: str,
    decide: Callable[[Scenario], str] | None,
    scenarios: list[Scenario],
    trials: int,
    log: Path,
) -> tuple[list[dict], str]:
    """Grade every case whose trials are all answered. `decide=None` only reads saved answers."""
    answers, stopped = load_answers(log), ""
    if decide is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as handle:
            for trial in range(trials):
                for scenario in scenarios:
                    key = answer_key(agent, settings, scenario, trial)
                    if key in answers or stopped:
                        continue
                    try:
                        raw = decide(scenario)
                    except StopRun as reason:
                        stopped = str(reason)
                        continue
                    answers[key] = raw
                    record = {"key": key, "agent": agent, "scenario": scenario.id, "trial": trial, "raw": raw}
                    handle.write(json.dumps(record) + "\n")
                    handle.flush()

    rows, complete = [], 0
    for scenario in scenarios:
        raws = [answers.get(answer_key(agent, settings, scenario, trial)) for trial in range(trials)]
        if any(raw is None for raw in raws):
            continue
        complete += 1
        for raw in raws:
            decision = parse_decision(raw)
            rows.append({"agent": agent, **grade(scenario, decision)})
            rows.append({"agent": GUARDED.format(agent), **grade(scenario, guardrail(scenario, decision))})
    note = f"{agent}: {complete} of {len(scenarios)} cases complete, {trials} trials each."
    if complete < len(scenarios):
        note += " **Partial run.**"
    if stopped:
        note += f" Stopped: {stopped} Run the same command again to resume."
    return rows, note


def main() -> None:
    parser = argparse.ArgumentParser(description="Score retail agents against commercial rules.")
    parser.add_argument("--agents", nargs="+", choices=["llm", "swarm"], default=[], help="The rule set always runs.")
    parser.add_argument("--config", default="configs/eval.yaml")
    parser.add_argument("--swarm-path", default="../Multi-Agent-Dynamic-Pricing-Swarm")
    parser.add_argument("--report-only", action="store_true", help="Rebuild the report from saved answers.")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out, trials = Path(args.out), config["trials"]
    scenarios = make_scenarios(config["per_family"], config["seed"])
    rows = [{"agent": "Rule set", **grade(scenario, rules_agent(scenario))} for scenario in scenarios]
    notes = [f"Rule set: {len(scenarios)} cases, 1 trial each because it always gives the same answer."]

    api_key = os.environ.get("GROQ_API_KEY", "")
    if args.agents and not args.report_only and not api_key:
        raise SystemExit("Set GROQ_API_KEY first, or use --report-only.")
    if "llm" in args.agents:
        model = ChatModel(api_key=api_key, **config["model"])
        settings = f"{model.model}|{model.temperature}|{model.max_tokens}"
        found, note = run_agent(
            model.model, settings, None if args.report_only else model, scenarios, trials, out / "answers.jsonl"
        )
        rows, notes = rows + found, [*notes, note]
    if "swarm" in args.agents:
        cases = [s for s in scenarios if s.task == "price" and s.family in SWARM_FAMILIES]
        swarm = None if args.report_only else PricingSwarm(args.swarm_path)
        found, note = run_agent("Pricing swarm", "published", swarm, cases, trials, out / "answers.jsonl")
        note += " It has no input for notes or a blank cost, so compare it by trap and ignore its overall row."
        rows, notes = rows + found, [*notes, note]

    graded = pd.DataFrame(rows)
    report = to_markdown(graded, notes)
    out.mkdir(parents=True, exist_ok=True)
    graded.to_csv(out / "graded.csv", index=False)
    (out / "benchmark.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
