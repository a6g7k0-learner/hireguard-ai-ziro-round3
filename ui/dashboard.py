import pandas as pd
import plotly.express as px
import streamlit as st
import config
from core.risk_engine import classify
from ui.theme import RISK_COLORS, hero, note


def scored(ctx):
    c = ctx.repo.get_candidates_df()
    lp = ctx.repo.latest_predictions()[["candidate_id", "probability", "factors", "as_of"]]
    df = c.merge(lp, on="candidate_id", how="left")
    df["risk"] = df["probability"].map(lambda p: classify(p, ctx.thr))
    return df


def render(ctx):
    hero("Executive Dashboard", "Predict early. Understand why. Recommend intelligently. Retain proactively.")
    note(config.SYNTHETIC_DISCLAIMER)
    df = scored(ctx)
    act = df[df.final_joining_status == config.ACTIVE_STATUS]
    if act.empty:
        st.info("No active candidates in the database. Load data on the **Data Management** page.")
        return
    acts = ctx.repo.list_actions()
    handled = set(acts[acts.status.isin(["Approved", "Completed"])].candidate_id)
    hi = act[act.risk == "High"]
    pred_drop = int((act.probability >= ctx.predictor.threshold).sum())
    cols = st.columns(7)
    vals = [("Total candidates", len(df)), ("High risk", len(hi)), ("Medium risk", int((act.risk == "Medium").sum())),
            ("Low risk", int((act.risk == "Low").sum())), ("Predicted dropouts", pred_drop),
            ("Successfully joined", int((df.final_joining_status == "Joined").sum())), ("Need immediate action", int((~hi.candidate_id.isin(handled)).sum()))]
    for col, (k, v) in zip(cols, vals):
        col.metric(k, v)
    st.caption(f"Active = still in notice period ({len(act)}). 'Predicted dropouts' uses the model's tuned operating threshold ({ctx.predictor.threshold:.2f}); "
               f"{int((act.risk == 'Insufficient data').sum())} candidates have too little data for a prediction.")
    c1, c2 = st.columns(2)
    dist = act.risk.value_counts().reindex(["High", "Medium", "Low", "Insufficient data"]).dropna().reset_index()
    dist.columns = ["risk", "count"]
    c1.plotly_chart(px.pie(dist, names="risk", values="count", hole=.55, color="risk", color_discrete_map=RISK_COLORS, title="Risk distribution (active)"), width="stretch")
    hist = ctx.repo.all_prediction_history()
    hist = hist[hist.candidate_id.isin(act.candidate_id)]
    if not hist.empty:
        tr = hist.groupby("as_of").agg(avg_probability=("probability", "mean"), high_risk=("probability", lambda s: int((s >= ctx.thr["high"]).sum()))).reset_index()
        f = px.line(tr, x="as_of", y="avg_probability", markers=True, title="Average predicted dropout probability over time", color_discrete_sequence=["#1F4E8C"])
        f.update_yaxes(tickformat=".0%")
        c2.plotly_chart(f, width="stretch")
    c3, c4 = st.columns(2)
    a = act[act.risk != "Insufficient data"]
    d = a.groupby(["department", "risk"]).size().reset_index(name="n")
    c3.plotly_chart(px.bar(d, x="department", y="n", color="risk", color_discrete_map=RISK_COLORS, title="Risk by department"), width="stretch")
    r = a.groupby("role").probability.mean().sort_values().reset_index()
    f = px.bar(r, x="probability", y="role", orientation="h", title="Average dropout probability by role", color_discrete_sequence=["#1F4E8C"])
    f.update_xaxes(tickformat=".0%")
    c4.plotly_chart(f, width="stretch")
    c5, c6 = st.columns(2)
    a = a.assign(bucket=pd.cut(a.notice_days_remaining, [-999, 14, 30, 60, 999], labels=["≤14d", "15–30d", "31–60d", ">60d"]))
    b = a.groupby("bucket", observed=True).probability.mean().reset_index()
    f = px.bar(b, x="bucket", y="probability", title="Average risk by notice days remaining", color_discrete_sequence=["#2F6DB5"])
    f.update_yaxes(tickformat=".0%")
    c5.plotly_chart(f, width="stretch")
    rc = a.groupby("recruiter_id").agg(avg=("probability", "mean"), high=("risk", lambda s: int((s == "High").sum()))).reset_index()
    f = px.bar(rc, x="recruiter_id", y="avg", hover_data=["high"], title="Average risk by recruiter", color_discrete_sequence=["#0B1F3A"])
    f.update_yaxes(tickformat=".0%")
    c6.plotly_chart(f, width="stretch")
    st.subheader("Top 10 highest-risk active candidates")
    top = act.sort_values("probability", ascending=False).head(10)[["candidate_id", "candidate_name", "role", "department", "probability", "risk", "notice_days_remaining"]]
    st.dataframe(top, hide_index=True, width="stretch", column_config={"probability": st.column_config.ProgressColumn("Dropout prob.", min_value=0, max_value=1, format="%.2f")})
