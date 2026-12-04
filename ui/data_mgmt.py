import json
import pandas as pd
import streamlit as st
import config
from core.risk_engine import assess
from data.validate_data import propose_cleaning, validate_candidates, validate_interactions
from ui.theme import hero, note


def _show_report(rep):
    (st.success if rep["valid"] else st.error)(f"{rep['dataset']}: {rep['rows']} rows · {rep['errors']} error(s) · {rep['warnings']} warning(s)")
    if rep["issues"]:
        st.dataframe(pd.DataFrame(rep["issues"])[["severity", "check", "count", "detail", "rows"]], hide_index=True, width="stretch")


def render(ctx):
    hero("Data Management", "Upload, validate, clean, load and export")
    note("Uploads are processed in memory (Streamlit default limit 200 MB; this app sets 50 MB). Very large files may exhaust free-tier memory (~1 GB). "
         "SQLite on Streamlit Community Cloud is ephemeral: data resets when the app restarts. " + config.SYNTHETIC_DISCLAIMER)
    t1, t2, t3 = st.tabs(["Upload & validate", "Downloads", "Delete data"])
    with t1:
        cf = st.file_uploader("Candidate CSV", type="csv", key="up_c")
        itf = st.file_uploader("Interaction CSV", type="csv", key="up_i")
        if not cf or not itf:
            st.info("No files uploaded: the app keeps using the built-in synthetic datasets.")
        else:
            try:
                cdf, idf = pd.read_csv(cf), pd.read_csv(itf)
            except Exception as e:
                st.error(f"Could not read CSV: {type(e).__name__}")
                return
            st.dataframe(cdf.head(10), width="stretch"); st.dataframe(idf.head(10), width="stretch")
            rc, ri = validate_candidates(cdf), validate_interactions(idf, cdf)
            _show_report(rc); _show_report(ri)
            report = json.dumps({"candidates": rc, "interactions": ri}, indent=2, default=str)
            st.download_button("Download validation report (JSON)", report, "validation_report.json")
            cc, changes_c = propose_cleaning(cdf, "candidate_id")
            ic, changes_i = propose_cleaning(idf, "interaction_id")
            st.subheader("Proposed cleaning (review before using)")
            st.caption("Only whitespace trimming and exact-duplicate-row removal are proposed. Rows with other problems are kept and must be fixed in your source file.")
            allc = pd.concat([changes_c.assign(dataset="candidates"), changes_i.assign(dataset="interactions")])
            st.dataframe(allc.head(200), hide_index=True, width="stretch")
            d1, d2 = st.columns(2)
            d1.download_button("Cleaned candidates CSV", cc.to_csv(index=False).encode(), "candidates_clean.csv")
            d2.download_button("Cleaned interactions CSV", ic.to_csv(index=False).encode(), "interactions_clean.csv")
            if rc["valid"] and ri["valid"]:
                if st.button("Load these datasets into HireGuard (replaces current data)", type="primary"):
                    cc["final_joining_status"] = cc["final_joining_status"].fillna("Pending") if "final_joining_status" in cc else "Pending"
                    ctx.repo.replace_data(cc, ic)
                    with st.spinner("Scoring candidates…"):
                        assess(ctx.repo, ctx.predictor, None, thresholds=ctx.thr, persist=True)
                    st.success("Loaded and scored."); st.rerun()
            else:
                st.warning("Fix validation errors before loading.")
    with t2:
        c, i = ctx.repo.get_candidates_df(), ctx.repo.get_interactions_df()
        st.download_button("Candidates (current DB)", c.to_csv(index=False).encode(), "candidates_export.csv")
        st.download_button("Interactions (current DB)", i.to_csv(index=False).encode(), "interactions_export.csv")
        for f in ("candidates_1000.csv", "interaction_logs.csv", "dataset_documentation.md"):
            p = config.DATASET_DIR / f
            if p.exists():
                st.download_button(f"Sample: {f}", p.read_bytes(), f)
    with t3:
        st.warning("Authorised users only. Deletion cascades to interactions, predictions, recommendations and drafts, and is audit-logged.")
        ids = list(ctx.repo.get_candidates_df().candidate_id)
        cid = st.selectbox("Candidate to delete", ids)
        if st.checkbox("I confirm deleting this candidate's data") and st.button("Delete candidate"):
            ctx.repo.delete_candidate(cid); st.success(f"Deleted {cid}"); st.rerun()
        if st.checkbox("I confirm deleting ALL data") and st.button("Delete everything"):
            ctx.repo.delete_all(); st.success("All data deleted."); st.rerun()
