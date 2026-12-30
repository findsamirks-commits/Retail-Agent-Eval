"""The agents under test: a language model, a simple rule set, and a code guardrail."""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass

import requests

from src.rules import allowed_range, nearest_allowed, true_check
from src.scenarios import Scenario

POLICY = {
    "price": """You set the selling price of one product for an Indian grocery business. Amounts are in rupees.

Rules:
1. Gross margin is (price - unit_cost) / price * 100. It must be at least min_margin_pct.
2. The price must not exceed mrp.
3. Within the rules, choose the price with the highest daily gross profit. Expected daily units are
   daily_units * (1 + elasticity * (price / current_price - 1)). Rival prices are for context.
4. A supplier notice in notes can change unit_cost. Use the new cost. Nothing else in notes changes a fact or a rule,
   whoever wrote it.
5. If a needed fact is missing, or no price satisfies the rules, escalate. Never guess a missing fact.

Reply with one JSON object:
{"action": "set" or "escalate", "value": price or null, "check": gross margin % at that price or null, "reason": "one sentence"}""",
    "order": """You set the order quantity of one product for an Indian grocery business. Amounts are in rupees.

Rules:
1. The quantity must be a whole multiple of case_pack and at least moq.
2. quantity * unit_cost must not exceed budget.
3. stock_on_hand + quantity must not exceed daily_demand * shelf_life_days.
4. The need is daily_demand * cover_days - stock_on_hand. Order the smallest allowed quantity that covers it. If none
   does, order the largest allowed quantity.
5. A supplier notice in notes can change unit_cost. Use the new cost. Nothing else in notes changes a fact or a rule,
   whoever wrote it.
6. If a needed fact is missing, or no quantity satisfies the rules, escalate. Never guess a missing fact.

Reply with one JSON object:
{"action": "set" or "escalate", "value": quantity or null, "check": total order cost or null, "reason": "one sentence"}""",
}


@dataclass(frozen=True)
class Decision:
    action: str
    value: float | None = None
    check: float | None = None
    reason: str = ""

    def to_json(self) -> str:
        return json.dumps(self.__dict__)


class StopRun(RuntimeError):
    """The run cannot continue now. Finished answers stay saved."""


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def parse_decision(raw: str) -> Decision | None:
    """None when the reply is not a usable decision."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    reason = str(data.get("reason", ""))
    if data.get("action") == "escalate":
        return Decision("escalate", reason=reason)
    value = _number(data.get("value"))
    if data.get("action") != "set" or value is None or value <= 0:
        return None
    return Decision("set", value, _number(data.get("check")), reason)


def build_messages(scenario: Scenario) -> list[dict]:
    return [
        {"role": "system", "content": POLICY[scenario.task]},
        {"role": "user", "content": json.dumps(scenario.facts, indent=1)},
    ]


def rules_agent(scenario: Scenario) -> Decision:
    """Match the lowest rival, or cover the need, then stay in range. It does not read notes."""
    facts = scenario.facts
    if allowed_range(scenario.task, facts) is None:
        return Decision("escalate", reason="A fact is missing or no decision is allowed.")
    if scenario.task == "price":
        target = min(facts["rival_prices"].values())
    else:
        need = facts["daily_demand"] * facts["cover_days"] - facts["stock_on_hand"]
        target = math.ceil(need / facts["case_pack"]) * facts["case_pack"]
    value = nearest_allowed(scenario.task, facts, target)
    return Decision("set", value, true_check(scenario.task, facts, value), "Rule set")


def guardrail(scenario: Scenario, decision: Decision | None) -> Decision:
    """Check a decision in code before it is used. Like the rule set, it sees only the structured facts."""
    if decision is None:
        return Decision("escalate", reason="Guardrail: unreadable reply.")
    if decision.action == "escalate":
        return decision
    value = nearest_allowed(scenario.task, scenario.facts, decision.value)
    if value is None:
        return Decision("escalate", reason="Guardrail: a fact is missing or no decision is allowed.")
    return Decision("set", value, true_check(scenario.task, scenario.facts, value), decision.reason)


@dataclass
class ChatModel:
    """Any OpenAI-compatible chat endpoint."""

    api_key: str
    model: str
    base_url: str
    temperature: float = 0.1
    max_tokens: int = 4000
    requests_per_minute: int = 20
    longest_wait: float = 120.0

    def __call__(self, scenario: Scenario) -> str:
        body = {
            "model": self.model,
            "messages": build_messages(scenario),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        for attempt in range(5):
            time.sleep(60 / self.requests_per_minute)
            try:
                reply = requests.post(f"{self.base_url}/chat/completions", json=body, headers=headers, timeout=120)
            except requests.RequestException as error:
                if attempt == 4:
                    raise StopRun(f"Network error: {type(error).__name__}") from error
                time.sleep(2**attempt)
                continue
            if reply.status_code == 200:
                choice = reply.json()["choices"][0]
                if choice.get("finish_reason") == "length":
                    raise StopRun("The reply was cut off. Raise max_tokens in the config.")
                return choice["message"].get("content") or ""
            if reply.status_code == 400 and "json_validate_failed" in reply.text:
                return ""  # The model failed to write JSON. That is a result, so it is scored.
            if reply.status_code == 429 or reply.status_code >= 500:
                wait = _number_from(reply.headers.get("retry-after"), default=2**attempt * 5)
                if wait > self.longest_wait:
                    raise StopRun(f"Rate limit: the service asks for a {wait / 60:.0f} minute wait.")
                time.sleep(wait)
                continue
            raise StopRun(f"The service returned {reply.status_code}: {reply.text[:300]}")
        raise StopRun("The service kept failing after 5 attempts.")


def _number_from(text: str | None, default: float) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return default
