import streamlit as st
from database.repository import TRANSITIONS
from ui.theme import hero, note

TABS = ["Pending Approval", "Approved", "Rejected", "Completed", "Recommended"]


def render(ctx):
    hero("Retention Management", "Human-in-the-loop approval of recommended actions")
    note("The AI proposes; people decide. Approving here records the decision. HireGuard never sends messages or changes compensation.")
    tabs = st.tabs(TABS + ["Audit history"])
    for tab, status in zip(tabs, TABS):
        with tab:
            df = ctx.repo.list_actions(status)
            if df.empty:
                st.info(f"No actions with status '{status}'.")
                continue
            st.dataframe(df[["action_id", "candidate_id", "candidate_name", "priority", "recommendation", "trigger", "reason", "deadline", "notes"]],
                         hide_index=True, width="stretch", height=300)
            nxt = sorted(TRANSITIONS[status])
            if nxt:
                c = st.columns([1, 1, 3, 1])
                aid = c[0].selectbox("Action ID", list(df.action_id), key=f"aid_{status}")
                new = c[1].selectbox("Move to", nxt, key=f"new_{status}")
                note_txt = c[2].text_input("Note", key=f"note_{status}")
                if c[3].button("Apply", key=f"go_{status}", type="primary"):
                    try:
                        ctx.repo.update_action_status(int(aid), new, note_txt, actor="human")
                        st.success(f"Action {aid}: {status} → {new}")
                        st.rerun()
                    except (ValueError, PermissionError) as e:
                        st.error(str(e))
    with tabs[-1]:
        st.dataframe(ctx.repo.audit_log(), hide_index=True, width="stretch")
