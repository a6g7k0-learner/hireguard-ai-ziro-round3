import json
import streamlit as st
import config
from ui.state import settings
from ui.theme import hero, note


def render(ctx):
    hero("Settings", "Thresholds, LLM, data and model configuration")
    s = settings()
    st.subheader("Risk thresholds")
    med, high = st.slider("Medium / High cut-offs (probability)", 0.05, 0.95, (float(s["medium"]), float(s["high"])), 0.05)
    s["medium"], s["high"] = med, high
    s["silence"] = st.number_input("Radio-silence trigger (days without candidate reply)", 2, 30, int(s["silence"]))
    st.caption(f"Low < {med:.0%} ≤ Medium < {high:.0%} ≤ High")
    st.subheader("LLM (optional)")
    note("Keys are read from environment variables / Streamlit secrets (<code>LLM_PROVIDER</code>, <code>LLM_MODEL</code>, <code>LLM_API_KEY</code>, <code>LLM_BASE_URL</code>). "
         "A key typed below lives only in this browser session and is never written to disk or logs.")
    l = s["llm"]
    l["provider"] = st.selectbox("Provider", ["none", "openai", "anthropic"], index=["none", "openai", "anthropic"].index(l.get("provider", "none") if l.get("provider", "none") in ("none", "openai", "anthropic") else "none"))
    l["model"] = st.text_input("Model name", l.get("model", ""))
    l["base_url"] = st.text_input("Base URL (OpenAI-compatible endpoints, optional)", l.get("base_url", ""))
    l["api_key"] = st.text_input("API key (session only)", l.get("api_key", ""), type="password")
    st.write("LLM status:", "✅ available" if ctx.llm.available else "⚪ not configured. Using deterministic fallback")
    st.subheader("Model & data")
    if config.METADATA_PATH.exists():
        m = json.loads(config.METADATA_PATH.read_text())
        st.write(f"Model **{m['model_version']}**, trained {m['trained_at']}, operating threshold {m['threshold']:.2f}")
    st.write(f"Database: `{config.DB_PATH.name}` (SQLite, ephemeral on Streamlit Cloud) · As-of date in demo data: {config.AS_OF_DATE} · Minimum interactions for a prediction: {config.MIN_INTERACTIONS}")
    st.subheader("Application")
    st.write(f"HireGuard AI v{config.APP_VERSION}. {config.SYNTHETIC_DISCLAIMER}")
    st.caption("Responsible-AI: no demographic attributes are used as model inputs; outcome fields are excluded to prevent leakage; AI never sends messages or makes employment decisions.")
