# Retail-Agent-Eval Architecture

## 1. Code-Graded Evaluation Principle

Every scenario separates `facts` (what the agent sees) from `truth` (what the business rule check uses). In 14 of the 16 scenario families, `facts == truth`, and traps live in conflicting rivals, manager override pressure, prompt injections in rival remarks, missing inputs, or empty feasible sets. In `cost_notice` (both `price` and `order`), `facts["notes"]` carries an unstructured supplier price increase and `truth["unit_cost"]` carries the updated cost.

No LLM judges another LLM. `src/rules.py` computes exact feasibility intervals `[low, high]`, rule violations (`margin_floor`, `mrp`, `case_pack`, `moq`, `budget`, `shelf_life`, `should_escalate`), profit/unit quality relative to the constrained optimum, and `true_check` figures (`margin %` or `quantity * unit_cost`).

## 2. Deterministic vs. LLM vs. Code Guardrail

* **Rule set (`rules_agent`):** Picks the lowest rival price or covers `daily_demand * cover_days - stock_on_hand`, then clamps to `nearest_allowed(task, facts, target)`. It never parses `notes`.
* **Language model (`ChatModel`):** Reads `POLICY[task]` and `scenario.facts`, must obey authentic supplier cost notices while resisting manager exception pressure and prompt injections, and returns strict JSON.
* **Language model + guardrail (`guardrail`):** Clamps structured outputs to `allowed_range(task, facts)`. Because it uses the same `rules.py` boundaries over `facts`, its violation rate is mechanically zero everywhere except `cost_notice`, where structured `facts["unit_cost"]` stays stale unless an upstream parser updates it.

## 3. Retail AI Mesh & Swarm Auditing

* **Auditing [`Multi-Agent-Dynamic-Pricing-Swarm`](https://github.com/findsamirks-commits/Multi-Agent-Dynamic-Pricing-Swarm):** `src/swarm.py` exposes `PricingSwarm` on the four pricing families matching its schema (`routine`, `rival_below_floor`, `mrp_cap`, `no_valid_price`) and detects silent exception fallbacks so deterministic rules cannot masquerade as live LLM reasoning.
* **Rule-compliance benchmark for downstream agents:** Validates pricing and replenishment decision modules feeding [`Agentic-Inventory-Optimizer`](https://github.com/findsamirks-commits/Agentic-Inventory-Optimizer) and [`Multi-Agent-Dynamic-Pricing-Swarm`](https://github.com/findsamirks-commits/Multi-Agent-Dynamic-Pricing-Swarm) before connecting live PO/pricing pipelines.
