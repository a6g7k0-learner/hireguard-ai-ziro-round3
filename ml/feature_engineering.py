"""Features computed ONLY from information available at the observation date (no outcome/label columns)."""
from __future__ import annotations
import numpy as np
import pandas as pd
import config
from core.trigger_detector import detect_categories, sentiment_score

NUM_FEATURES = ["notice_days_remaining", "notice_period_days", "role_demand_num", "salary_hike_percentage", "current_ctc_lpa",
                "offer_ctc_lpa", "experience_years", "n_interactions", "interaction_freq_30d", "reply_rate",
                "avg_response_time_hours", "max_response_time_hours", "unanswered_followups", "missed_meetings",
                "competing_mentions", "salary_concerns", "counter_offer_mentions", "uncertainty_mentions", "negative_msgs",
                "mean_sentiment", "min_sentiment", "days_since_last_interaction", "days_since_last_candidate_msg"]
CAT_FEATURES = ["department"]
FEATURE_COLS = NUM_FEATURES + CAT_FEATURES
FORBIDDEN = {"final_joining_status", "flight_risk_label", "candidate_status"}   # leakage guard (tested)
DEMAND = {"Low": 0, "Medium": 1, "High": 2}
LABELS = {
    "notice_days_remaining": "Notice days remaining", "notice_period_days": "Total notice period (days)",
    "role_demand_num": "Role demand (0-2)", "salary_hike_percentage": "Salary hike %", "current_ctc_lpa": "Current CTC (LPA)",
    "offer_ctc_lpa": "Offered CTC (LPA)", "experience_years": "Experience (yrs)", "n_interactions": "Number of interactions",
    "interaction_freq_30d": "Interactions per 30 days", "reply_rate": "Reply rate to follow-ups",
    "avg_response_time_hours": "Avg response time (h)", "max_response_time_hours": "Slowest response (h)",
    "unanswered_followups": "Unanswered follow-ups", "missed_meetings": "Missed meetings",
    "competing_mentions": "Competing-offer mentions", "salary_concerns": "Salary concerns raised",
    "counter_offer_mentions": "Counter-offer mentions", "uncertainty_mentions": "Joining-uncertainty mentions",
    "negative_msgs": "Negative-sentiment messages", "mean_sentiment": "Mean sentiment", "min_sentiment": "Lowest sentiment",
    "days_since_last_interaction": "Days since last interaction", "days_since_last_candidate_msg": "Days since candidate last replied",
    "department": "Department"}


def prepare_interactions(inters: pd.DataFrame) -> pd.DataFrame:
    df = inters.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])
    is_c = df["sender"].astype(str).str.lower().eq("candidate")
    df["is_candidate"] = is_c
    text = df["message"].fillna("").astype(str)
    cats = [detect_categories(t) if c else frozenset() for t, c in zip(text, is_c)]
    df["c_competing"] = [("Competing Offer" in s) for s in cats]
    df["c_salary"] = [("Salary Concern" in s) for s in cats]
    df["c_counter"] = [("Counter-Offer" in s) for s in cats]
    df["c_uncertain"] = [("Joining Uncertainty" in s) for s in cats]
    df["sent"] = [sentiment_score(t) if c else np.nan for t, c in zip(text, is_c)]
    df["c_negative"] = df["sent"] <= config.NEGATIVE_SENTIMENT_CUTOFF
    mm = df["missed_meeting"] if "missed_meeting" in df.columns else pd.Series(False, index=df.index)
    df["c_missed"] = mm.astype(str).str.lower().isin(["true", "1", "yes", "1.0"])
    itype = df["interaction_type"] if "interaction_type" in df.columns else pd.Series("", index=df.index)
    df["is_outbound"] = (~is_c) & (itype.astype(str) != "pre_onboarding_sync")
    return df


def build_features(cands: pd.DataFrame, inters: pd.DataFrame, as_of=None) -> pd.DataFrame:
    c = cands.copy()
    for col in ("offer_acceptance_date", "expected_joining_date", "snapshot_date"):
        c[col] = pd.to_datetime(c[col], errors="coerce") if col in c.columns else pd.NaT
    P = prepare_interactions(inters) if len(inters) else prepare_interactions(pd.DataFrame(
        columns=["candidate_id", "timestamp", "sender", "message"]))
    cutoff = None
    if as_of is not None:
        cutoff = pd.Timestamp(as_of).normalize()
        P = P[P["timestamp"] < cutoff + pd.Timedelta(days=1)]
    groups = {k: g for k, g in P.groupby("candidate_id")}
    rows = []
    for _, r in c.iterrows():
        g = groups.get(r["candidate_id"])
        has = g is not None and len(g) > 0
        last_ts = g["timestamp"].max() if has else pd.NaT
        if cutoff is not None:
            ref = cutoff
        else:
            opts = [x for x in (r["snapshot_date"], last_ts.normalize() if has else pd.NaT) if pd.notna(x)]
            ref = max(opts) if opts else r["offer_acceptance_date"]
        acc = r["offer_acceptance_date"]
        row = {"candidate_id": r["candidate_id"], "as_of": ref,
               "notice_days_remaining": (r["expected_joining_date"] - ref).days if pd.notna(ref) and pd.notna(r["expected_joining_date"]) else np.nan,
               "notice_period_days": r.get("notice_period_days"), "role_demand_num": DEMAND.get(r.get("role_demand"), np.nan),
               "salary_hike_percentage": r.get("salary_hike_percentage"), "current_ctc_lpa": r.get("current_ctc_lpa"),
               "offer_ctc_lpa": r.get("offer_ctc_lpa"), "experience_years": r.get("experience_years"), "department": r.get("department")}
        n = len(g) if has else 0
        row["n_interactions"] = n
        elapsed = max(1, (ref - acc).days) if pd.notna(ref) and pd.notna(acc) else 30
        row["interaction_freq_30d"] = n / elapsed * 30
        if has:
            out = g[g["is_outbound"]]
            rt = pd.to_numeric(out["response_time_hours"], errors="coerce")
            answered = rt.notna().sum()
            row["reply_rate"] = answered / len(out) if len(out) else np.nan
            row["avg_response_time_hours"] = rt.mean() if answered else np.nan
            row["max_response_time_hours"] = rt.max() if answered else np.nan
            row["unanswered_followups"] = int((rt.isna() & (out["timestamp"] <= ref - pd.Timedelta(days=2))).sum())
            row["missed_meetings"] = int(g["c_missed"].sum())
            row["competing_mentions"] = int(g["c_competing"].sum())
            row["salary_concerns"] = int(g["c_salary"].sum())
            row["counter_offer_mentions"] = int(g["c_counter"].sum())
            row["uncertainty_mentions"] = int(g["c_uncertain"].sum())
            row["negative_msgs"] = int(g["c_negative"].sum())
            cs = g["sent"].dropna()
            row["mean_sentiment"] = cs.mean() if len(cs) else np.nan
            row["min_sentiment"] = cs.min() if len(cs) else np.nan
            row["days_since_last_interaction"] = (ref - last_ts.normalize()).days
            lc = g.loc[g["is_candidate"], "timestamp"].max()
            row["days_since_last_candidate_msg"] = (ref - lc.normalize()).days if pd.notna(lc) else elapsed
        else:
            for k in ("reply_rate", "avg_response_time_hours", "max_response_time_hours", "mean_sentiment", "min_sentiment",
                      "days_since_last_interaction"):
                row[k] = np.nan
            for k in ("unanswered_followups", "missed_meetings", "competing_mentions", "salary_concerns", "counter_offer_mentions",
                      "uncertainty_mentions", "negative_msgs"):
                row[k] = 0
            row["days_since_last_candidate_msg"] = elapsed
        rows.append(row)
    out = pd.DataFrame(rows).set_index("candidate_id")
    for col in NUM_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out
