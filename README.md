# 🛡️ HireGuard AI – Candidate Flight-Risk Prediction & Retention Platform

> **Predict early. Understand why. Recommend intelligently. Retain proactively.**

Indian tech employers lose 30–40% of accepted offers during the 30–90-day notice period. HireGuard AI scores every accepted candidate's
dropout risk, explains it, detects early-warning signals in their messages, proposes retention actions, and **waits for a human to approve**.

⚠️ **All data is synthetic.** Model metrics on synthetic data do not establish real-world accuracy.

## What it does (end-to-end workflow)
`CSV ingestion → validation → feature engineering → ML prediction → explanation → trigger detection → agent decision → retention recommendation → human approval → action tracking → risk re-assessment`

| Capability | Where |
|---|---|
| Touchpoint tracking (response latency, missed syncs, counter-offer questions) | `ml/feature_engineering.py`, `core/trigger_detector.py` |
| Flight Risk (Low/Medium/High, configurable thresholds, refuses on thin data) | `core/risk_engine.py`, `ml/` |
| Triggers: competing offer, salary concern, radio silence, negative sentiment, missed meeting, uncertainty, counter-offer, positive engagement (negation-aware) | `core/trigger_detector.py` |
| Prescriptive actions: peer call, manager welcome, HR compensation review… | `core/recommendation_engine.py` |
| Tool-using agent (13 tools, execution trace, human-approval gate) | `core/agent.py` |
| Empathetic manager email + 6 other message types, 4 tones | `core/communication_generator.py` |
| Counter-offer simulator (**illustrative**, not calibrated) | `core/counteroffer_simulator.py` |
| Streamlit UI, 9 pages | `app.py`, `ui/` |
| SQLite persistence + audit log | `database/` |

## Run locally
```bash
git clone <YOUR-NEW-REPO-URL> hireguard-ai && cd hireguard-ai
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
First launch builds the SQLite DB from `datasets/`, trains the model (~10 s) if `models/hireguard_model.joblib` is absent, and back-fills risk history.

Regenerate data / retrain / test:
```bash
python data/generate_dataset.py          # datasets/*.csv (1,000 candidates, ~10k interactions, seed 42)
python -m ml.train_model                 # models/model_metadata.json (real, computed metrics)
python -m pytest -q                      # 71 tests
```

## Optional LLM (never required)
Without a key the app runs in an explicitly labelled **rule-based fallback**. To enable an LLM set env vars or Streamlit secrets:
```
LLM_PROVIDER = "openai"        # or "anthropic"; "openai" works with any OpenAI-compatible endpoint
LLM_MODEL    = "<model name>"
LLM_API_KEY  = "<key>"
LLM_BASE_URL = ""              # optional
```
The LLM only (a) classifies the question, (b) phrases a summary whose numbers are verified against the data, (c) polishes email drafts.
It never produces probabilities and never changes stored data. Candidate messages are treated as untrusted (injection-looking text is withheld).

## Deploy on Streamlit Community Cloud
1. Create a **new empty GitHub repo**, then push this folder (see below).
2. Go to https://share.streamlit.io → **New app** → choose the repo, branch `main`, main file `app.py`.
3. (Optional) *Advanced settings → Secrets*: paste the `LLM_*` values above in TOML.
4. Deploy and open the URL.

```bash
git remote add origin https://github.com/<you>/<new-repo>.git
git branch -M main && git push -u origin main
```
**Persistence note:** Streamlit Cloud's disk is ephemeral. The SQLite DB (approvals, drafts) resets when the app restarts/redeploys. Fine for a demo; use a hosted DB for production.
**Limits:** uploads capped at 50 MB (`.streamlit/config.toml`); free tier has ~1 GB RAM.

## Responsible AI
Human approval for every consequential action (the agent *cannot* approve – enforced in code and tested) · no demographic features · outcome columns excluded to prevent leakage ·
probability ≠ confidence · refuses predictions with < 3 interactions · deletion of candidate data supported and audit-logged · no secrets in the repo.

See `docs/` for architecture, methodology, testing and a demo script.
