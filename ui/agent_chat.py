import streamlit as st
from ui.theme import hero, note

QUICK = ["Which candidates need immediate attention?", "Show candidates who mentioned competing offers",
         "Recommend actions for all high-risk candidates", "Show Engineering candidates at risk"]


def render(ctx):
    hero("AI Retention Agent", "Tool-using agent: retrieves real data, runs the model, detects triggers, drafts actions for human approval")
    llm = ctx.llm
    note(("LLM configured: " + f"{llm.provider}/{llm.model} (used only to classify the question and phrase a verified summary)") if llm.available
         else "No LLM key configured: running in the <b>rule-based fallback</b> mode. All facts still come from the database and ML model.")
    sel = st.session_state.get("selected_candidate")
    st.session_state.setdefault("chat", [])
    cols = st.columns(len(QUICK))
    pick = None
    for c, q in zip(cols, QUICK):
        if c.button(q, width="stretch"):
            pick = q
    if sel:
        st.caption(f"Context candidate for 'this candidate' questions: **{sel}**")
    for m in st.session_state["chat"]:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("trace"):
                with st.expander(f"Execution trace ({len(m['trace'])} steps) · {m['mode']}"):
                    st.dataframe([{"step": t["step"], "tool": t["tool"], "why": t["why"], "result": t["result"]} for t in m["trace"]], hide_index=True, width="stretch")
                    for w in m.get("warnings", []):
                        st.warning(w)
    q = st.chat_input("Ask about candidates, risks, emails…") or pick
    if q:
        st.session_state["chat"].append({"role": "user", "content": q})
        with st.spinner("Agent working…"):
            out = ctx.agent().run(q, context_candidate_id=sel)
        st.session_state["chat"].append({"role": "assistant", "content": out["answer"], "trace": out["trace"], "mode": out["mode"], "warnings": out["warnings"]})
        st.rerun()
