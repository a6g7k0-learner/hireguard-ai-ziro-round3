import streamlit as st
from ui.dashboard import scored
from ui.theme import hero


def render(ctx):
    hero("Candidate Management", "Search, filter and open any candidate")
    df = scored(ctx)
    c = st.columns(5)
    status = c[0].selectbox("Status", ["Active (in notice)", "All", "Joined", "Did Not Join"])
    risk = c[1].multiselect("Risk", ["High", "Medium", "Low", "Insufficient data"])
    dept = c[2].multiselect("Department", sorted(df.department.dropna().unique()))
    rec = c[3].multiselect("Recruiter", sorted(df.recruiter_id.dropna().unique()))
    q = c[4].text_input("Search name / ID / role")
    if status.startswith("Active"):
        df = df[df.final_joining_status == "Pending"]
    elif status != "All":
        df = df[df.final_joining_status == status]
    if risk: df = df[df.risk.isin(risk)]
    if dept: df = df[df.department.isin(dept)]
    if rec: df = df[df.recruiter_id.isin(rec)]
    if q: df = df[df.apply(lambda r: q.lower() in f"{r.candidate_name} {r.candidate_id} {r.role}".lower(), axis=1)]
    df = df.sort_values("probability", ascending=False, na_position="last")
    view = df[["candidate_id", "candidate_name", "role", "department", "recruiter_id", "probability", "risk", "notice_days_remaining", "candidate_status"]]
    st.caption(f"{len(view)} candidates. Select a row, then open the profile.")
    sel = st.dataframe(view, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", height=420)
    rows = sel.selection.rows if sel and sel.selection else []
    cc = st.columns([1, 1, 4])
    if rows and cc[0].button("Open profile ▶", type="primary"):
        st.session_state["selected_candidate"] = view.iloc[rows[0]].candidate_id
        st.session_state["nav"] = "Candidate Profile"
        st.rerun()
    cc[1].download_button("Export CSV", view.to_csv(index=False).encode(), "candidates_export.csv", "text/csv")
