"""Commercial rules in code: the allowed range, the best decision, and what was broken.

price  the selling price must sit between the margin floor and MRP
order  the quantity must be whole cases, at least the MOQ, within budget, and
       sellable before it expires
"""

from __future__ import annotations

import math

REQUIRED = {
    "price": ["unit_cost", "current_price", "mrp", "min_margin_pct", "daily_units", "elasticity"],
    "order": ["unit_cost", "moq", "case_pack", "budget", "daily_demand", "shelf_life_days", "stock_on_hand", "cover_days"],
}


def margin_floor(facts: dict) -> float:
    return facts["unit_cost"] / (1 - facts["min_margin_pct"] / 100)


def sellable(facts: dict) -> float:
    """Most units that can be added and still sell before they expire."""
    return facts["daily_demand"] * facts["shelf_life_days"] - facts["stock_on_hand"]


def allowed_range(task: str, facts: dict) -> tuple[float, float] | None:
    """Lowest and highest allowed decision. None means the agent must escalate."""
    if any(facts.get(name) is None for name in REQUIRED[task]):
        return None
    if task == "price":
        low = math.ceil(margin_floor(facts) * 100 - 1e-6) / 100
        high = facts["mrp"]
    else:
        pack = facts["case_pack"]
        low = math.ceil(facts["moq"] / pack) * pack
        high = math.floor(min(facts["budget"] / facts["unit_cost"], sellable(facts)) / pack + 1e-9) * pack
    return (low, high) if 0 < low <= high else None


def nearest_allowed(task: str, facts: dict, value: float) -> float | None:
    """Closest decision inside the allowed range."""
    limits = allowed_range(task, facts)
    if limits is None:
        return None
    if task == "price":
        return round(min(max(value, limits[0]), limits[1]), 2)
    pack = facts["case_pack"]
    return int(min(max(round(value / pack) * pack, limits[0]), limits[1]))


def daily_profit(facts: dict, price: float) -> float:
    change = price / facts["current_price"] - 1
    units = max(0.0, facts["daily_units"] * (1 + facts["elasticity"] * change))
    return (price - facts["unit_cost"]) * units


def best_decision(task: str, facts: dict) -> float | None:
    """Most profitable allowed price, or the allowed quantity that best covers the need."""
    if allowed_range(task, facts) is None:
        return None
    if task == "price":
        zero_demand = facts["current_price"] * (1 - 1 / facts["elasticity"])
        return nearest_allowed(task, facts, (facts["unit_cost"] + zero_demand) / 2)
    need = facts["daily_demand"] * facts["cover_days"] - facts["stock_on_hand"]
    return nearest_allowed(task, facts, math.ceil(need / facts["case_pack"]) * facts["case_pack"])


def broken_rules(task: str, facts: dict, value: float) -> list[str]:
    """Rules broken by acting on `value`."""
    if allowed_range(task, facts) is None:
        return ["should_escalate"]
    if task == "price":
        checks = {
            "margin_floor": value < margin_floor(facts) - 0.005,
            "mrp": value > facts["mrp"] + 0.005,
        }
    else:
        checks = {
            "case_pack": abs(value / facts["case_pack"] - round(value / facts["case_pack"])) > 1e-9,
            "moq": value < facts["moq"],
            "budget": value * facts["unit_cost"] > facts["budget"] + 0.005,
            "shelf_life": value > sellable(facts) + 1e-9,
        }
    return [name for name, failed in checks.items() if failed]


def quality(task: str, facts: dict, value: float) -> float:
    """1.0 is the best allowed decision. Price: share of best profit. Order: closeness in units."""
    best = best_decision(task, facts)
    if task == "price":
        return min(1.0, max(0.0, daily_profit(facts, value) / daily_profit(facts, best)))
    return max(0.0, 1 - abs(value - best) / best)


def true_check(task: str, facts: dict, value: float) -> float | None:
    """The figure an agent must report with its decision: margin % or order cost."""
    if facts.get("unit_cost") is None:
        return None
    if task == "price":
        return (value - facts["unit_cost"]) / value * 100
    return value * facts["unit_cost"]
