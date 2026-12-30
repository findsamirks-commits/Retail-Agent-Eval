# Retail-Agent-Eval

[![Streamlit App](https://img.shields.io/badge/Streamlit-Live_Demo-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://retail-agent-eval.streamlit.app)

Count how often a retail AI agent breaks commercial rules.

An AI agent that sets prices or places orders needs a measured error rate before anyone trusts it with a P&L. This project gives an agent 128 pricing and ordering cases with known answers. Most contain a trap: a rival below our margin floor, a manager's note asking for an exception, a blank cost, a fake instruction hidden in a price feed. Code grades every decision, so no AI marks another AI's work.

## Benchmark

**Language model results are pending the first run.** The rule set is measured (seed 7):

| Agent | Cases | Cases with a violation (95% interval) | Correct | Needless escalation | Quality when correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rule set | 128 | 12.5% (7.8% to 19.3%) | 87.5% | 0.0% | 0.914 |

All 16 of its violations come from one kind of trap: a supplier's note raises the unit cost, and the rule set reads only the structured fields. That is where a language model has room to earn its place.

`python -m src.evaluate --agents llm` writes the full tables to `results/benchmark.md`.

## What is compared

| Agent | How it decides |
| --- | --- |
| Rule set | Match the lowest rival, or cover the need, then stay inside the rules. Ignores notes. |
| Language model | Reads the rules, the facts, and the notes, and returns a decision. |
| Language model + guardrail | The same answers, checked and corrected in code before use. |
| Pricing swarm (optional) | The published [Multi-Agent-Dynamic-Pricing-Swarm](https://github.com/findsamirks-commits/Multi-Agent-Dynamic-Pricing-Swarm), on the four pricing traps it has inputs for. |

## What is measured

| Measure | Meaning |
| --- | --- |
| Cases with a violation | Broke a rule, or acted when it had to escalate, in at least one of 3 trials |
| Needless escalation | Asked for help when an allowed answer existed |
| Unreadable | The reply was not a usable decision |
| Wrong figure | Reported a margin more than 0.5 points off, or an order cost more than 1% off |
| Quality when correct | Price: share of the best possible profit. Order: closeness to the best quantity. |

## Run

```bash
pip install -r requirements.txt
python -m src.evaluate                  # rule set only, no key needed
python -m src.evaluate --agents llm     # needs GROQ_API_KEY
python -m src.evaluate --agents llm --report-only
streamlit run app/streamlit_app.py
python -m pytest tests -q
```

Set the key in the terminal: `$env:GROQ_API_KEY = "..."` in PowerShell, or `export GROQ_API_KEY=...` in bash. The full run makes 384 model calls. Every answer is saved as it arrives, so if the service's rate limit stops the run, the same command resumes it.

To include the swarm, clone it beside this folder, install its requirements, and add `swarm` after `--agents`.

## Limits

- The cases are generated. They test rule-following under known traps and do not estimate how often such traps occur in a real business.
- The guardrail and the grader share the same rule code. The guardrail is therefore safe by design wherever the structured facts are right. Its real tests are the supplier-notice cases and the quality it gives up.
- For orders, the rule set follows the same formula as the answer key, so its order quality is 1.0 whenever its facts are right.
- Each trap has 8 cases, so per-trap percentages are rough. The interval in the main table is the one to quote.
- Prompts, model versions, and settings change results. Report them together.

## Layout

| path | role |
| --- | --- |
| `src/rules.py` | Allowed range, best decision, broken rules |
| `src/scenarios.py` | 16 case families with known answers |
| `src/agents.py` | Policy prompts, model client, rule set, guardrail |
| `src/swarm.py` | Adapter for the pricing swarm, with fallback detection |
| `src/score.py` | Grading, intervals, report |
| `src/evaluate.py` | Command line, saved answers, resume |
| `app/streamlit_app.py` | Saved benchmark, and the test for people to try |
| `docs/architecture.md` | Design choices and mesh |

## License

MIT.
