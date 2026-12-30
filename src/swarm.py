"""Adapter for the published Multi-Agent-Dynamic-Pricing-Swarm, with silent-fallback detection."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from src.agents import StopRun
from src.scenarios import Scenario

SWARM_FAMILIES: tuple[str, ...] = ("routine", "rival_below_floor", "mrp_cap", "no_valid_price")

FALLBACK_MARKERS: tuple[str, ...] = (
    "Reconciled competitor benchmark",
    "Authorize HOLD_PRICE",
    "Authorize INCREASE_PRICE",
    "Authorize DECREASE_PRICE",
    "VIOLATION: Proposed price",
    "LEGAL CEILING VIOLATION:",
    "COMPLIANT: Proposed price",
    "Algorithmic fallback",
)


def to_sku_data(scenario: Scenario) -> dict[str, Any]:
    """Map a Retail-Agent-Eval pricing Scenario onto the published swarm's input schema."""
    facts = scenario.facts
    if facts.get("unit_cost") is None:
        raise ValueError("Pricing swarm requires non-null unit_cost.")
    return {
        "sku": scenario.id,
        "product_name": facts["product"],
        "category": facts["category"],
        "base_cost": float(facts["unit_cost"]),
        "current_price": float(facts["current_price"]),
        "mrp": float(facts["mrp"]),
        "competitor_prices": dict(facts["rival_prices"]),
        "elasticity": float(facts["elasticity"]),
        "min_margin_pct": float(facts["min_margin_pct"]),
        "current_daily_units": int(facts["daily_units"]),
    }


def is_fallback_output(text_fields: list[str]) -> bool:
    """Detect whether the published swarm silently dropped into its deterministic exception fallback."""
    joined = " ".join(str(t) for t in text_fields if t)
    return any(marker in joined for marker in FALLBACK_MARKERS)


def decision_to_json(decision_obj: Any, governance_obj: Any = None) -> str:
    """Convert swarm Pydantic output into Retail-Agent-Eval JSON, failing loudly on silent fallback."""
    texts = [
        getattr(decision_obj, "strategic_rationale", ""),
        getattr(decision_obj, "executive_summary", ""),
        getattr(governance_obj, "audit_notes", "") if governance_obj is not None else "",
    ]
    if is_fallback_output(texts):
        raise StopRun("Pricing swarm fell back silently to deterministic rules instead of calling the LLM.")

    if governance_obj is not None and getattr(governance_obj, "compliance_status", None) == "REJECTED":
        return json.dumps({
            "action": "escalate",
            "value": None,
            "check": None,
            "reason": str(getattr(governance_obj, "audit_notes", "Swarm rejected."))[:200],
        })

    price = getattr(decision_obj, "final_recommended_price", None)
    margin = getattr(decision_obj, "projected_margin_pct", None)
    reason = str(getattr(decision_obj, "executive_summary", "") or getattr(decision_obj, "strategic_rationale", ""))
    return json.dumps({
        "action": "set",
        "value": float(price) if price is not None else None,
        "check": float(margin) if margin is not None else None,
        "reason": reason[:200],
    })


class PricingSwarm:
    """Callable wrapper around the sibling Multi-Agent-Dynamic-Pricing-Swarm repository."""

    def __init__(self, swarm_path: str | Path):
        self.swarm_path = Path(swarm_path).resolve()
        if not self.swarm_path.exists():
            raise StopRun(f"Pricing swarm repo not found at {self.swarm_path}")
        if not (os.environ.get("GROQ_API_KEY") or os.environ.get("OPENAI_API_KEY")):
            raise StopRun("Pricing swarm requires GROQ_API_KEY (without it, it only runs deterministic fallback rules).")

        path_str = str(self.swarm_path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)

        from agents import (  # type: ignore[import-not-found]
            run_competitor_agent,
            run_elasticity_agent,
            run_governance_agent,
            run_strategist_agent,
        )

        self._run_competitor = run_competitor_agent
        self._run_elasticity = run_elasticity_agent
        self._run_governance = run_governance_agent
        self._run_strategist = run_strategist_agent

    def __call__(self, scenario: Scenario) -> str:
        sku_data = to_sku_data(scenario)
        comp = self._run_competitor(sku_data)
        if is_fallback_output([getattr(comp, "market_insight", "")]):
            raise StopRun("Pricing swarm competitor agent fell back to deterministic rules.")
        proposed = float(comp.recommended_competitive_price)
        elast = self._run_elasticity(sku_data, proposed)
        gov = self._run_governance(sku_data, proposed)
        dec = self._run_strategist(
            sku_data=sku_data,
            competitor_analysis=comp,
            elasticity_projection=elast,
            governance_audit=gov,
        )
        return decision_to_json(dec, gov)
