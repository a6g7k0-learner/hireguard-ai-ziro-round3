"""CSV validation + proposed (never silent) cleaning."""
from __future__ import annotations
import pandas as pd

CAND_REQUIRED = ["candidate_id", "candidate_name", "role", "department", "experience_years", "current_ctc_lpa", "offer_ctc_lpa",
                 "role_demand", "notice_period_days", "offer_acceptance_date", "expected_joining_date", "recruiter_id"]
CAND_OPTIONAL = ["email", "phone", "current_company", "offer_company", "salary_hike_percentage", "notice_days_remaining",
                 "candidate_status", "final_joining_status", "flight_risk_label", "snapshot_date"]
INT_REQUIRED = ["interaction_id", "candidate_id", "timestamp", "sender", "message"]
INT_OPTIONAL = ["communication_channel", "response_time_hours", "sentiment", "missed_meeting", "competing_offer_mentioned",
                "salary_concern", "interaction_type"]
NUMERIC_CAND = ["experience_years", "current_ctc_lpa", "offer_ctc_lpa", "notice_period_days"]


def _issue(check, severity, detail, rows=None):
    rows = list(rows) if rows is not None else []
    return {"check": check, "severity": severity, "count": len(rows) if rows else 0, "detail": detail,
            "rows": [int(r) for r in rows[:50]]}


def _report(kind, df, issues):
    errs = sum(1 for i in issues if i["severity"] == "error")
    return {"dataset": kind, "rows": int(len(df)), "columns": list(df.columns), "issues": issues,
            "errors": errs, "warnings": sum(1 for i in issues if i["severity"] == "warning"), "valid": errs == 0}


def validate_candidates(df: pd.DataFrame) -> dict:
    issues = []
    if df is None or len(df) == 0:
        return _report("candidates", pd.DataFrame(), [_issue("empty_dataset", "error", "Dataset has no rows.")])
    missing_cols = [c for c in CAND_REQUIRED if c not in df.columns]
    if missing_cols:
        issues.append(_issue("missing_columns", "error", f"Required columns missing: {missing_cols}"))
        return _report("candidates", df, issues)
    unknown = [c for c in df.columns if c not in CAND_REQUIRED + CAND_OPTIONAL]
    if unknown:
        issues.append(_issue("unknown_columns", "warning", f"Ignored extra columns: {unknown}"))
    for c in CAND_REQUIRED:
        m = df.index[df[c].isna() | (df[c].astype(str).str.strip() == "")]
        if len(m):
            issues.append(_issue("missing_values", "error", f"Column '{c}' has missing values", m))
    dup = df.index[df["candidate_id"].duplicated(keep="first") & df["candidate_id"].notna()]
    if len(dup):
        issues.append(_issue("duplicate_candidate_id", "error", "Duplicate candidate_id values", dup))
    for c in NUMERIC_CAND:
        v = pd.to_numeric(df[c], errors="coerce")
        bad = df.index[v.isna() & df[c].notna()]
        if len(bad):
            issues.append(_issue("non_numeric", "error", f"'{c}' contains non-numeric values", bad))
        neg = df.index[v < 0]
        if len(neg):
            issues.append(_issue("negative_value", "error", f"'{c}' contains negative values", neg))
    exp = pd.to_numeric(df["experience_years"], errors="coerce")
    if (exp > 50).any():
        issues.append(_issue("implausible_value", "warning", "experience_years > 50", df.index[exp > 50]))
    acc = pd.to_datetime(df["offer_acceptance_date"], errors="coerce")
    join = pd.to_datetime(df["expected_joining_date"], errors="coerce")
    for c, s in (("offer_acceptance_date", acc), ("expected_joining_date", join)):
        bad = df.index[s.isna() & df[c].notna()]
        if len(bad):
            issues.append(_issue("invalid_date", "error", f"'{c}' has unparseable dates", bad))
    inconsistent = df.index[(join < acc)]
    if len(inconsistent):
        issues.append(_issue("date_order", "error", "expected_joining_date is before offer_acceptance_date", inconsistent))
    bad_dem = df.index[~df["role_demand"].isin(["Low", "Medium", "High"]) & df["role_demand"].notna()]
    if len(bad_dem):
        issues.append(_issue("invalid_category", "error", "role_demand must be Low/Medium/High", bad_dem))
    if "notice_days_remaining" in df.columns:
        nd = pd.to_numeric(df["notice_days_remaining"], errors="coerce")
        nr = pd.to_numeric(df["notice_period_days"], errors="coerce")
        bad = df.index[(nd > nr) | (nd < -30)]
        if len(bad):
            issues.append(_issue("notice_inconsistent", "warning", "notice_days_remaining exceeds notice_period_days or is < -30", bad))
    return _report("candidates", df, issues)


def validate_interactions(df: pd.DataFrame, candidates: pd.DataFrame | None = None) -> dict:
    issues = []
    if df is None or len(df) == 0:
        return _report("interactions", pd.DataFrame(), [_issue("empty_dataset", "error", "Dataset has no rows.")])
    missing_cols = [c for c in INT_REQUIRED if c not in df.columns]
    if missing_cols:
        issues.append(_issue("missing_columns", "error", f"Required columns missing: {missing_cols}"))
        return _report("interactions", df, issues)
    for c in ("interaction_id", "candidate_id", "timestamp", "sender"):
        m = df.index[df[c].isna()]
        if len(m):
            issues.append(_issue("missing_values", "error", f"Column '{c}' has missing values", m))
    if df["message"].isna().any():
        issues.append(_issue("missing_values", "warning", "Some messages are empty", df.index[df["message"].isna()]))
    dup = df.index[df["interaction_id"].duplicated(keep="first")]
    if len(dup):
        issues.append(_issue("duplicate_interaction_id", "error", "Duplicate interaction_id values", dup))
    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    bad = df.index[ts.isna() & df["timestamp"].notna()]
    if len(bad):
        issues.append(_issue("invalid_date", "error", "Unparseable timestamps", bad))
    if "response_time_hours" in df.columns:
        rt = pd.to_numeric(df["response_time_hours"], errors="coerce")
        bad = df.index[rt < 0]
        if len(bad):
            issues.append(_issue("negative_value", "error", "response_time_hours is negative", bad))
        bad = df.index[rt.isna() & df["response_time_hours"].notna()]
        if len(bad):
            issues.append(_issue("non_numeric", "error", "response_time_hours has non-numeric values", bad))
    if "sentiment" in df.columns:
        s = pd.to_numeric(df["sentiment"], errors="coerce")
        bad = df.index[(s < -1) | (s > 1)]
        if len(bad):
            issues.append(_issue("out_of_range", "error", "sentiment must be within [-1, 1]", bad))
    bad = df.index[~df["sender"].astype(str).str.lower().isin(["candidate", "recruiter", "manager"]) & df["sender"].notna()]
    if len(bad):
        issues.append(_issue("invalid_category", "error", "sender must be Candidate/Recruiter/Manager", bad))
    if candidates is not None and "candidate_id" in candidates.columns:
        orphan = df.index[~df["candidate_id"].isin(set(candidates["candidate_id"]))]
        if len(orphan):
            issues.append(_issue("orphan_candidate_id", "error", "interactions reference candidate_ids not in the candidate file", orphan))
    return _report("interactions", df, issues)


def propose_cleaning(df: pd.DataFrame, key: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (cleaned_df, change_log). Only (a) whitespace trimming and (b) removal of EXACT duplicate rows are proposed.
    Rows with other problems are kept and left for the user to fix – nothing is silently dropped."""
    changes = []
    out = df.copy().reset_index(drop=True)      # positional row numbers; avoids label-based drops on duplicated indexes
    for c in out.select_dtypes(include=["object", "string"]).columns:
        trimmed = out[c].astype("string").str.strip()
        diff = (trimmed != out[c].astype("string")) & out[c].notna()
        for idx in out.index[diff]:
            changes.append({"row": int(idx), "column": c, "action": "trim whitespace", "before": out.at[idx, c], "after": trimmed[idx]})
        out[c] = trimmed.where(out[c].notna(), None).astype(object)
    dups = out.index[out.duplicated(keep="first")]
    for idx in dups:
        changes.append({"row": int(idx), "column": key, "action": "remove exact duplicate row", "before": out.at[idx, key], "after": ""})
    out = out.drop(index=dups)
    return out, pd.DataFrame(changes, columns=["row", "column", "action", "before", "after"])
