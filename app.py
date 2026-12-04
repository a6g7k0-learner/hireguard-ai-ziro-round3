import streamlit as st

st.set_page_config(page_title="HireGuard AI", page_icon="🛡️", layout="wide")
import config
from core.service import bootstrap
from ui import theme, state
from ui import dashboard, candidates, candidate_profile, agent_chat, retention, simulator, analytics, data_mgmt, settings

PAGES = {"Executive Dashboard": dashboard, "Candidate Management": candidates, "Candidate Profile": candidate_profile,
         "AI Retention Agent": agent_chat, "Retention Management": retention, "Counter-Offer Simulator": simulator,
         "Model Analytics": analytics, "Data Management": data_mgmt, "Settings": settings}


@st.cache_resource(show_spinner="Initialising HireGuard AI (data, database, model)…")
def get_services():
    return bootstrap()


def main():
    theme.setup()
    try:
        repo, predictor = get_services()
    except Exception as e:  # fail visibly and safely
        st.error(f"Startup failed: {type(e).__name__}: {e}")
        st.stop()
    with st.sidebar:
        st.markdown("## 🛡️ HireGuard AI")
        st.caption("Predict early. Understand why. Recommend intelligently. Retain proactively.")
        page = st.radio("Navigate", list(PAGES), key="nav", label_visibility="collapsed")
        st.divider()
        st.caption(f"v{config.APP_VERSION} · synthetic data demo")
    ctx = state.make_ctx(repo, predictor)
    PAGES[page].render(ctx)


main()
