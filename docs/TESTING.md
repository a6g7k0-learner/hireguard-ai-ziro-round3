# Testing
Run `python -m pytest -q`. Suites: `test_data` (generation, reproducibility, FK/date consistency, label–behaviour correlation, validation: missing/duplicate/invalid dates/orphans/empty,
non-silent cleaning), `test_triggers` (negation, sentiment, radio silence, injection, empty history), `test_ml` (leakage guard, real metrics, missing model, auto-train, tiny data, thresholds,
candidate without interactions), `test_recommendations` (grounding, levels, messages × tones, simulator), `test_database` (persistence, FKs, approval workflow, agent cannot approve, cascade delete, SQL-injection safety),
`test_agent` (tools, trace, refusals, unknown ID, malformed/invented-number LLM output, no key fallback, prompt injection), `test_app_smoke` (boots the real Streamlit app, visits all 9 pages, runs an agent chat turn).
**Failure-safe case:** asking about a candidate with no interaction history returns “No risk score given” instead of a guess; unknown IDs return “couldn't find”; an LLM summary containing invented numbers is rejected.
