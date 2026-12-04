import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from core.communication_generator import KINDS, TONES, generate_message
from core.risk_engine import assess, classify
from core import trigger_detector as TD
from ui.theme import RISK_COLORS, SEV_COLORS, badge, hero, note


def render(ctx):
    hero("Candidate Profile", "Risk, evidence, recommendations and communication drafts")
    cands = ctx.repo.get_candidates_df()
    if cands.empty:
        st.info("No candidates loaded.")
        return
    ids = list(cands.sort_values("candidate_id").candidate_id)
    default = st.session_state.get("selected_candidate", ids[0])
    cid = st.selectbox("Candidate", ids, index=ids.index(default) if default in ids else 0,
                       format_func=lambda i: f"{i}: {cands.set_index('candidate_id').loc[i, 'candidate_name']}")
    st.session_state["selected_candidate"] = cid
    c = ctx.repo.get_candidate(cid)
    tools = ctx.tools()
    hist = ctx.repo.prediction_history(cid)
    left, mid, right = st.columns([1.2, 1, 1.4])
    with left:
        st.subheader(c["candidate_name"])
        st.write(f"**{c['role']}** · {c['department']}  \n{c['experience_years']:.0f} yrs · {c['current_company']} → {c['offer_company']}")
        st.write(f"CTC {c['current_ctc_lpa']} → {c['offer_ctc_lpa']} LPA (hike {c['salary_hike_percentage']}%) · Demand: {c['role_demand']}")
        st.write(f"Notice {c['notice_period_days']}d · joins {c['expected_joining_date']} · Recruiter {c['recruiter_id']}")
        st.caption(f"Status: {c['candidate_status']} · Outcome: {c['final_joining_status']} · {c['email']}")
    if st.button("🔄 Re-assess risk now", help="Recompute the ML prediction from current interactions"):
        assess(ctx.repo, ctx.predictor, [cid], thresholds=ctx.thr, persist=True)
        tools.detect_candidate_triggers(cid)
        hist = ctx.repo.prediction_history(cid)
        st.toast("Risk re-assessed and saved")
    latest = hist.iloc[-1] if len(hist) else None
    if latest is None:
        risk = assess(ctx.repo, ctx.predictor, [cid], thresholds=ctx.thr, persist=True)[0]
        p, cat, suff, ver, factors = risk["probability"], risk["risk_category"], risk["sufficiency"], risk["model_version"], risk["factors"]
    else:
        import json
        p = None if pd.isna(latest.probability) else float(latest.probability)
        cat, suff, ver, factors = classify(p, ctx.thr), latest.sufficiency, latest.model_version, json.loads(latest.factors_json or "[]")
    with mid:
        if p is None:
            st.warning(f"**{cat}.** {suff}")
        else:
            g = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%"}, title={"text": "Dropout probability"},
                                       gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#0B1F3A"},
                                               "steps": [{"range": [0, ctx.thr["medium"] * 100], "color": "#BFE3CF"},
                                                         {"range": [ctx.thr["medium"] * 100, ctx.thr["high"] * 100], "color": "#FBE3A6"},
                                                         {"range": [ctx.thr["high"] * 100, 100], "color": "#F2B8BA"}]}))
            g.update_layout(height=230, margin=dict(t=40, b=0, l=10, r=10))
            st.plotly_chart(g, width="stretch")
            st.markdown(badge(f"{cat} risk", RISK_COLORS[cat]), unsafe_allow_html=True)
        st.caption(f"Model {ver} · {suff} · Probability ≠ confidence.")
    with right:
        st.markdown("**Main risk factors**")
        if factors:
            for f in factors:
                st.write(f"{'🔺' if f['direction'] == 'raises risk' else '🔻'} {f['label']} = {f['value']} ({f['impact_pp']:+.1f} pp)")
            st.caption("Occlusion-based: how much the probability changes if the feature were typical. Association, not causation.")
        else:
            st.caption("No factors available.")
    t1, t2, t3, t4, t5 = st.tabs(["Risk history & sentiment", "Interactions", "Trigger alerts", "Recommendations", "Communication drafts"])
    inter = ctx.repo.get_interactions_df([cid])
    with t1:
        h = hist[hist.probability.notna()]
        if len(h) > 1:
            f = px.line(h, x="as_of", y="probability", markers=True, title="Risk history", color_discrete_sequence=["#1F4E8C"])
            f.update_yaxes(tickformat=".0%", range=[0, 1])
            st.plotly_chart(f, width="stretch")
        else:
            st.caption("Not enough prediction history yet.")
        cm = inter[inter.sender == "Candidate"].copy()
        if len(cm):
            cm["sentiment_now"] = cm.message.map(TD.sentiment_score)
            f = px.line(cm, x="timestamp", y="sentiment_now", markers=True, title="Candidate message sentiment (VADER)", color_discrete_sequence=["#2F6DB5"])
            f.update_yaxes(range=[-1, 1])
            st.plotly_chart(f, width="stretch")
    with t2:
        if inter.empty:
            st.info("No interactions on record for this candidate.")
        else:
            i2 = inter.assign(ts=pd.to_datetime(inter.timestamp))
            f = px.scatter(i2, x="ts", y="sender", color="interaction_type", hover_data=["message"], title="Interaction timeline")
            st.plotly_chart(f, width="stretch")
            st.dataframe(inter[["timestamp", "sender", "communication_channel", "interaction_type", "message", "response_time_hours", "missed_meeting"]].iloc[::-1],
                         hide_index=True, width="stretch", height=260)
        with st.expander("➕ Log a new interaction (triggers re-assessment)"):
            with st.form(f"newint_{cid}"):
                snd = st.selectbox("Sender", ["Candidate", "Recruiter", "Manager"])
                ch = st.selectbox("Channel", ["Email", "WhatsApp", "Phone Call", "Microsoft Teams"])
                msg = st.text_area("Message", max_chars=2000)
                miss = st.checkbox("Missed meeting")
                if st.form_submit_button("Add & re-assess"):
                    try:
                        ctx.repo.add_interaction(cid, snd, msg, ch, missed_meeting=miss, interaction_type="pre_onboarding_sync" if miss else None)
                        r = assess(ctx.repo, ctx.predictor, [cid], thresholds=ctx.thr, persist=True)[0]
                        tools.detect_candidate_triggers(cid)
                        st.success(f"Saved. New risk: {r['risk_category']} ({'n/a' if r['probability'] is None else format(r['probability'], '.0%')})")
                        st.rerun()
                    except ValueError as e:
                        st.error(str(e))
    trig = tools.detect_candidate_triggers(cid)
    with t3:
        if not trig:
            st.info("No triggers detected.")
        for t in trig:
            st.markdown(f"{badge(t['severity'], SEV_COLORS[t['severity']])} **{t['category']}** · {t['detected_on']}", unsafe_allow_html=True)
            st.caption(f"Evidence: {t['evidence']}  \n➡️ {t['recommended_action']}")
    with t4:
        recs = tools.recommend_retention_actions(cid, triggers=trig)
        if st.button("Submit all for approval", key=f"sub_{cid}", type="primary"):
            for r in recs:
                tools.save_recommendation(cid, r)
            st.success("Submitted as Pending Approval. Review them on the Retention Management page.")
        st.dataframe(pd.DataFrame(recs)[["priority", "recommendation", "trigger", "reason", "deadline", "purpose", "approval_status"]] if recs else pd.DataFrame(),
                     hide_index=True, width="stretch")
        st.markdown("**Existing actions**")
        st.dataframe(ctx.repo.list_actions(cid=cid)[["action_id", "recommendation", "priority", "status", "notes"]], hide_index=True, width="stretch")
    with t5:
        c1, c2 = st.columns(2)
        kind = c1.selectbox("Message type", list(KINDS), format_func=KINDS.get, key=f"k_{cid}")
        tone = c2.selectbox("Tone", list(TONES), index=2, key=f"t_{cid}")
        if st.button("Generate draft", key=f"g_{cid}"):
            d = generate_message(kind, tone, c, trig, llm=ctx.llm)
            st.session_state[f"draft_{cid}"] = d
        d = st.session_state.get(f"draft_{cid}")
        if d:
            st.caption(f"Mode: {d['mode']}. Never sent automatically.")
            subj = st.text_input("Subject", d["subject"], key=f"s_{cid}")
            body = st.text_area("Body (editable)", d["body"], height=280, key=f"b_{cid}")
            b1, b2, _ = st.columns([1, 1, 3])
            if b1.button("Save draft", key=f"sd_{cid}"):
                ctx.repo.save_message(cid, kind, tone, subj, body, d["mode"], "Draft"); st.success("Draft saved")
            if b2.button("Approve (human sign-off)", key=f"ap_{cid}"):
                mid = ctx.repo.save_message(cid, kind, tone, subj, body, d["mode"], "Approved"); st.success(f"Approved as message #{mid}. Send it yourself from your email client.")
        st.dataframe(ctx.repo.list_messages(cid)[["message_id", "kind", "tone", "subject", "status", "mode", "created_at"]], hide_index=True, width="stretch")
