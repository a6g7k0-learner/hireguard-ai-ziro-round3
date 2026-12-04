import plotly.express as px
import streamlit as st
from core.counteroffer_simulator import DEMAND, RETENTION, compare, simulate, DISCLAIMER
from ui.theme import hero, note


def render(ctx):
    hero("Counter-Offer Simulator", "What-if scenarios for market pull and current-employer counter-offers")
    note(DISCLAIMER)
    cands = ctx.repo.get_candidates_df()
    prefill = {}
    cid = st.selectbox("Pre-fill from a candidate (optional)", ["(manual)"] + list(cands.candidate_id))
    if cid != "(manual)":
        r = cands.set_index("candidate_id").loc[cid]
        prefill = dict(cur=float(r.current_ctc_lpa), off=float(r.offer_ctc_lpa), dem=r.role_demand, nd=int(r.notice_period_days))
    scen = {}
    cols = st.columns(3)
    for k, col in enumerate(cols):
        with col:
            st.markdown(f"**Scenario {'ABC'[k]}**")
            cur = st.number_input("Current CTC (LPA)", 1.0, 200.0, prefill.get("cur", 15.0), key=f"cur{k}")
            off = st.number_input("Offered CTC (LPA)", 1.0, 300.0, prefill.get("off", 18.0) * (1 + 0.1 * k), key=f"off{k}")
            dem = st.selectbox("Role demand", list(DEMAND), index=list(DEMAND).index(prefill.get("dem", "High")), key=f"dem{k}")
            nd = st.slider("Notice period (days)", 15, 120, prefill.get("nd", 60), key=f"nd{k}")
            comp = st.checkbox("Competing offer", key=f"comp{k}")
            sal = st.checkbox("Salary concern raised", key=f"sal{k}")
            ret = st.selectbox("Current-employer retention signals", list(RETENTION), key=f"ret{k}")
            scen[f"Scenario {'ABC'[k]}"] = dict(current_ctc=cur, offered_ctc=off, role_demand=dem, notice_days=nd, competing_offer=comp, salary_concern=sal, retention_indication=ret)
    cmp = compare(scen)
    f = px.bar(cmp, x="scenario", y="likelihood", color="band", text="likelihood", title="Illustrative counter-offer likelihood",
               color_discrete_map={"Low": "#2E8B57", "Medium": "#F0A202", "High": "#D64045"})
    f.update_yaxes(tickformat=".0%", range=[0, 1])
    st.plotly_chart(f, width="stretch")
    pick = st.radio("Explain scenario", list(scen), horizontal=True)
    r = simulate(**scen[pick])
    st.write(f"**{r['band']}** · {r['likelihood']:.0%} (illustrative) · hike {r['hike_pct']}%")
    st.dataframe(r["drivers"], hide_index=True, width="stretch")
    st.success("Suggested recruiter response: " + r["suggested_response"])
