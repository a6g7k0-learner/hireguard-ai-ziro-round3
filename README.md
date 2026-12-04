# HireGuard AI — Ziro FDE Round 3

**Candidate flight-risk prediction and retention-support platform.** Predict early, understand why, recommend intelligently, and retain proactively.

> **Demo-data notice:** All included candidate and interaction data is synthetic. Metrics measured on synthetic data do not establish real-world accuracy.

## Workflow

`CSV ingestion → validation → feature engineering → ML prediction → explanation → trigger detection → retention recommendation → human approval → action tracking`

## Main capabilities

- Candidate flight-risk scoring with Low / Medium / High bands
- Early-warning trigger detection from candidate interactions
- Explainable model factors and batch analytics
- Retention recommendations and recruiter/manager message drafts
- Human approval gate before consequential actions
- Counter-offer scenario simulator (illustrative, not calibrated)
- Streamlit dashboard with nine pages
- SQLite storage and audit history
- Optional LLM integration; rule-based fallback works without an API key

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

On first launch, the application initializes its database from the included synthetic datasets and trains a model if a compatible saved model is not available.

## Tests

```bash
python -m pytest -q
```

## Optional LLM configuration

Configure these as environment variables or Streamlit secrets. Never commit API keys.

```toml
LLM_PROVIDER = "anthropic" # or "openai"
LLM_MODEL = "your-model-id"
LLM_API_KEY = "your-key"
# LLM_BASE_URL = "" # optional
```

The LLM is used for language tasks only; it does not generate risk probabilities or independently approve actions.

## Deploy to Streamlit Community Cloud

1. Open https://share.streamlit.io and sign in with the GitHub account that owns this repository.
2. Choose **New app**, select this repository and branch `main`.
3. Set the main file path to `app.py`.
4. Add optional `LLM_*` values under **Advanced settings → Secrets**.
5. Deploy and verify the generated app URL.

**Persistence note:** Streamlit Community Cloud local storage is not durable across restarts/redeployments. The SQLite database is suitable for a demo, not production persistence; use a hosted database for production.

## Responsible-use notes

This is a decision-support demo, not an automated hiring or rejection system. Keep a human in the loop, validate on representative real-world data before operational use, and do not interpret model associations as causal explanations.

See `docs/` for architecture, methodology, demo script, and testing notes.