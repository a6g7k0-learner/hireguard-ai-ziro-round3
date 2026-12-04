"""Data-access layer. All SQL lives here; every write is parameterised and transactional."""
from __future__ import annotations
import json
import re
from datetime import datetime
import numpy as np
import pandas as pd
from database.db_manager import init_db, transaction, connect

STATUSES = ["Recommended", "Pending Approval", "Approved", "Rejected", "Completed"]
TRANSITIONS = {"Recommended": {"Pending Approval", "Rejected"}, "Pending Approval": {"Approved", "Rejected"},
               "Approved": {"Completed", "Rejected"}, "Rejected": {"Pending Approval"}, "Completed": set()}
HUMAN_ONLY = {"Approved", "Rejected", "Completed"}
CAND_COLS = ["candidate_id", "candidate_name", "email", "phone", "role", "department", "experience_years", "current_company",
             "offer_company", "current_ctc_lpa", "offer_ctc_lpa", "salary_hike_percentage", "role_demand", "notice_period_days",
             "notice_days_remaining", "offer_acceptance_date", "expected_joining_date", "recruiter_id", "candidate_status",
             "final_joining_status", "flight_risk_label", "snapshot_date"]
INT_COLS = ["interaction_id", "candidate_id", "timestamp", "communication_channel", "sender", "message", "response_time_hours",
            "sentiment", "missed_meeting", "competing_offer_mentioned", "salary_concern", "interaction_type"]
CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _clean_none(v):
    if v is None:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    if v is pd.NaT:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, (np.bool_,)):
        return int(v)
    if isinstance(v, bool):
        return int(v)
    return v


class Repository:
    def __init__(self, path=None):
        self.path = path
        init_db(path)

    # ---------- bulk load ----------
    def replace_data(self, candidates: pd.DataFrame, interactions: pd.DataFrame):
        c = candidates.copy()
        for col in CAND_COLS:
            if col not in c.columns:
                c[col] = None
        if c["snapshot_date"].isna().all():
            c["snapshot_date"] = c["offer_acceptance_date"]
        i = interactions.copy()
        for col in INT_COLS:
            if col not in i.columns:
                i[col] = None
        for b in ("missed_meeting", "competing_offer_mentioned", "salary_concern"):
            i[b] = i[b].astype(str).str.lower().isin(["true", "1", "yes", "1.0"]).astype(int)
        i["timestamp"] = pd.to_datetime(i["timestamp"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S")
        i = i[i["candidate_id"].isin(set(c["candidate_id"]))]
        with transaction(self.path) as con:
            for t in ("audit_logs", "generated_messages", "retention_actions", "recommendations", "triggers", "predictions",
                      "interactions", "candidates"):
                con.execute(f"DELETE FROM {t}")
            con.executemany(f"INSERT INTO candidates ({','.join(CAND_COLS)}) VALUES ({','.join('?'*len(CAND_COLS))})",
                            [[_clean_none(v) for v in row] for row in c[CAND_COLS].itertuples(index=False, name=None)])
            con.executemany(f"INSERT INTO interactions ({','.join(INT_COLS)}) VALUES ({','.join('?'*len(INT_COLS))})",
                            [[_clean_none(v) for v in row] for row in i[INT_COLS].itertuples(index=False, name=None)])
            con.execute("INSERT INTO audit_logs(timestamp,actor,event,entity,detail) VALUES (?,?,?,?,?)",
                        (now(), "system", "data_loaded", "dataset", f"{len(c)} candidates, {len(i)} interactions"))

    def is_empty(self) -> bool:
        with transaction(self.path) as con:
            return con.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] == 0

    def _df(self, sql, params=()):
        con = connect(self.path)
        try:
            return pd.read_sql_query(sql, con, params=params)
        finally:
            con.close()

    # ---------- candidates / interactions ----------
    def get_candidates_df(self, ids=None) -> pd.DataFrame:
        if ids is None:
            return self._df("SELECT * FROM candidates")
        ids = list(ids)
        if not ids:
            return self._df("SELECT * FROM candidates WHERE 1=0")
        return self._df(f"SELECT * FROM candidates WHERE candidate_id IN ({','.join('?'*len(ids))})", ids)

    def get_candidate(self, cid: str) -> dict | None:
        df = self.get_candidates_df([cid])
        return None if df.empty else {k: _clean_none(v) for k, v in df.iloc[0].to_dict().items()}

    def find_candidates_by_name(self, name: str) -> pd.DataFrame:
        return self._df("SELECT * FROM candidates WHERE lower(candidate_name) LIKE ?", (f"%{name.lower()}%",))

    def get_interactions_df(self, ids=None) -> pd.DataFrame:
        if ids is None:
            return self._df("SELECT * FROM interactions ORDER BY timestamp")
        ids = list(ids)
        if not ids:
            return self._df("SELECT * FROM interactions WHERE 1=0")
        return self._df(f"SELECT * FROM interactions WHERE candidate_id IN ({','.join('?'*len(ids))}) ORDER BY timestamp", ids)

    def add_interaction(self, candidate_id, sender, message, channel="Email", timestamp=None, interaction_type=None,
                        missed_meeting=False, response_time_hours=None) -> str:
        if self.get_candidate(candidate_id) is None:
            raise ValueError(f"Unknown candidate_id: {candidate_id}")
        if sender not in ("Candidate", "Recruiter", "Manager"):
            raise ValueError("sender must be Candidate, Recruiter or Manager")
        message = CTRL.sub("", (message or "").strip())[:2000]
        if not message:
            raise ValueError("message must not be empty")
        ts = pd.to_datetime(timestamp or datetime.now(), errors="coerce")
        if pd.isna(ts):
            raise ValueError("invalid timestamp")
        with transaction(self.path) as con:
            n = con.execute("SELECT COUNT(*) FROM interactions").fetchone()[0]
            iid = f"INT-U{n + 1:06d}"
            while con.execute("SELECT 1 FROM interactions WHERE interaction_id=?", (iid,)).fetchone():
                n += 1
                iid = f"INT-U{n + 1:06d}"
            con.execute("INSERT INTO interactions (interaction_id,candidate_id,timestamp,communication_channel,sender,message,"
                        "response_time_hours,missed_meeting,interaction_type) VALUES (?,?,?,?,?,?,?,?,?)",
                        (iid, candidate_id, ts.strftime("%Y-%m-%d %H:%M:%S"), channel, sender, message,
                         _clean_none(response_time_hours), int(bool(missed_meeting)),
                         interaction_type or ("candidate_reply" if sender == "Candidate" else "recruiter_followup")))
            con.execute("INSERT INTO audit_logs(timestamp,actor,event,entity,detail) VALUES (?,?,?,?,?)",
                        (now(), "user", "interaction_added", candidate_id, iid))
        return iid

    # ---------- predictions ----------
    def save_prediction(self, p: dict):
        with transaction(self.path) as con:
            con.execute("INSERT INTO predictions (candidate_id,probability,risk_category,factors_json,sufficiency,model_version,as_of,predicted_at)"
                        " VALUES (?,?,?,?,?,?,?,?)",
                        (p["candidate_id"], _clean_none(p.get("probability")), p.get("risk_category"),
                         json.dumps(p.get("factors", [])), p.get("sufficiency"), p.get("model_version"),
                         str(p.get("as_of", ""))[:10], p.get("predicted_at") or now()))

    def save_predictions(self, preds: list[dict]):
        with transaction(self.path) as con:
            con.executemany("INSERT INTO predictions (candidate_id,probability,risk_category,factors_json,sufficiency,model_version,as_of,predicted_at)"
                            " VALUES (?,?,?,?,?,?,?,?)",
                            [(p["candidate_id"], _clean_none(p.get("probability")), p.get("risk_category"), json.dumps(p.get("factors", [])),
                              p.get("sufficiency"), p.get("model_version"), str(p.get("as_of", ""))[:10], p.get("predicted_at") or now())
                             for p in preds])

    def has_predictions(self) -> bool:
        with transaction(self.path) as con:
            return con.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] > 0

    def latest_predictions(self) -> pd.DataFrame:
        df = self._df("SELECT p.* FROM predictions p JOIN (SELECT candidate_id, MAX(prediction_id) m FROM predictions GROUP BY candidate_id) x "
                      "ON p.prediction_id = x.m")
        if not df.empty:
            df["factors"] = df["factors_json"].map(lambda s: json.loads(s) if s else [])
        return df

    def prediction_history(self, cid: str) -> pd.DataFrame:
        return self._df("SELECT * FROM predictions WHERE candidate_id=? ORDER BY as_of, prediction_id", (cid,))

    def all_prediction_history(self) -> pd.DataFrame:
        return self._df("SELECT candidate_id, probability, as_of FROM predictions WHERE probability IS NOT NULL")

    # ---------- triggers ----------
    def save_triggers(self, cid: str, triggers: list[dict]):
        with transaction(self.path) as con:
            con.execute("DELETE FROM triggers WHERE candidate_id=?", (cid,))
            con.executemany("INSERT INTO triggers (candidate_id,category,severity,detected_on,evidence,recommended_action,created_at) VALUES (?,?,?,?,?,?,?)",
                            [(cid, t["category"], t["severity"], t["detected_on"], t["evidence"], t["recommended_action"], now()) for t in triggers])

    def get_triggers(self, cid: str) -> pd.DataFrame:
        return self._df("SELECT * FROM triggers WHERE candidate_id=?", (cid,))

    # ---------- recommendations & approval workflow ----------
    def save_recommendation(self, rec: dict, status: str = "Pending Approval", source: str = "engine") -> int:
        if status not in STATUSES:
            raise ValueError(f"invalid status {status}")
        if self.get_candidate(rec["candidate_id"]) is None:
            raise ValueError("unknown candidate")
        with transaction(self.path) as con:
            ex = con.execute("SELECT a.action_id FROM retention_actions a JOIN recommendations r USING(recommendation_id) "
                             "WHERE r.candidate_id=? AND r.recommendation=? AND a.status IN ('Recommended','Pending Approval','Approved')",
                             (rec["candidate_id"], rec["recommendation"])).fetchone()
            if ex:
                return int(ex[0])
            cur = con.execute("INSERT INTO recommendations (candidate_id,risk_level,trigger,recommendation,reason,priority,deadline,purpose,approval_status,source,created_at)"
                              " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                              (rec["candidate_id"], rec.get("risk_level"), rec.get("trigger"), rec["recommendation"], rec.get("reason"),
                               rec.get("priority"), rec.get("deadline"), rec.get("purpose"), status, source, now()))
            rid = cur.lastrowid
            cur = con.execute("INSERT INTO retention_actions (recommendation_id,candidate_id,status,notes,updated_at) VALUES (?,?,?,?,?)",
                              (rid, rec["candidate_id"], status, "", now()))
            aid = cur.lastrowid
            con.execute("INSERT INTO audit_logs(timestamp,actor,event,entity,detail) VALUES (?,?,?,?,?)",
                        (now(), source, "recommendation_saved", rec["candidate_id"], f"action {aid}: {rec['recommendation'][:80]} [{status}]"))
            return int(aid)

    def update_action_status(self, action_id: int, status: str, note: str = "", actor: str = "human") -> None:
        if status not in STATUSES:
            raise ValueError(f"invalid status {status}")
        if actor != "human" and status in HUMAN_ONLY:
            raise PermissionError(f"Only a human reviewer may set status '{status}'.")
        with transaction(self.path) as con:
            row = con.execute("SELECT status, recommendation_id, candidate_id FROM retention_actions WHERE action_id=?", (action_id,)).fetchone()
            if row is None:
                raise ValueError(f"unknown action_id {action_id}")
            if status not in TRANSITIONS[row["status"]]:
                raise ValueError(f"illegal transition {row['status']} -> {status}")
            ts = now()
            con.execute("UPDATE retention_actions SET status=?, notes=CASE WHEN ?='' THEN notes ELSE ? END, updated_at=?, completed_at=CASE WHEN ?='Completed' THEN ? ELSE completed_at END WHERE action_id=?",
                        (status, note, note, ts, status, ts, action_id))
            con.execute("UPDATE recommendations SET approval_status=? WHERE recommendation_id=?", (status, row["recommendation_id"]))
            con.execute("INSERT INTO audit_logs(timestamp,actor,event,entity,detail) VALUES (?,?,?,?,?)",
                        (ts, actor, "action_status_changed", row["candidate_id"], f"action {action_id}: {row['status']} -> {status}. {note}"))

    def list_actions(self, status: str | None = None, cid: str | None = None) -> pd.DataFrame:
        sql = ("SELECT a.action_id, a.candidate_id, c.candidate_name, r.risk_level, r.trigger, r.recommendation, r.reason, r.priority, "
               "r.deadline, r.purpose, a.status, a.notes, a.updated_at, r.source FROM retention_actions a "
               "JOIN recommendations r USING(recommendation_id) JOIN candidates c ON c.candidate_id=a.candidate_id WHERE 1=1")
        params = []
        if status:
            sql += " AND a.status=?"
            params.append(status)
        if cid:
            sql += " AND a.candidate_id=?"
            params.append(cid)
        return self._df(sql + " ORDER BY r.priority, a.action_id DESC", params)

    # ---------- generated messages ----------
    def save_message(self, cid, kind, tone, subject, body, mode, status="Draft") -> int:
        with transaction(self.path) as con:
            cur = con.execute("INSERT INTO generated_messages (candidate_id,kind,tone,subject,body,mode,status,created_at) VALUES (?,?,?,?,?,?,?,?)",
                              (cid, kind, tone, subject, body, mode, status, now()))
            return int(cur.lastrowid)

    def update_message(self, message_id: int, body=None, subject=None, status=None):
        if status not in (None, "Draft", "Approved", "Discarded"):
            raise ValueError("invalid message status")
        with transaction(self.path) as con:
            con.execute("UPDATE generated_messages SET body=COALESCE(?,body), subject=COALESCE(?,subject), status=COALESCE(?,status) WHERE message_id=?",
                        (body, subject, status, message_id))
            con.execute("INSERT INTO audit_logs(timestamp,actor,event,entity,detail) VALUES (?,?,?,?,?)",
                        (now(), "human", "message_updated", str(message_id), status or "edited"))

    def list_messages(self, cid: str) -> pd.DataFrame:
        return self._df("SELECT * FROM generated_messages WHERE candidate_id=? ORDER BY message_id DESC", (cid,))

    # ---------- audit / deletion ----------
    def audit(self, actor, event, entity, detail=""):
        with transaction(self.path) as con:
            con.execute("INSERT INTO audit_logs(timestamp,actor,event,entity,detail) VALUES (?,?,?,?,?)", (now(), actor, event, entity, detail))

    def audit_log(self, limit=200) -> pd.DataFrame:
        return self._df("SELECT * FROM audit_logs ORDER BY log_id DESC LIMIT ?", (limit,))

    def delete_candidate(self, cid: str) -> bool:
        with transaction(self.path) as con:
            n = con.execute("DELETE FROM candidates WHERE candidate_id=?", (cid,)).rowcount
            con.execute("INSERT INTO audit_logs(timestamp,actor,event,entity,detail) VALUES (?,?,?,?,?)",
                        (now(), "human", "candidate_deleted", cid, "all related records removed (cascade)"))
            return n > 0

    def delete_all(self):
        with transaction(self.path) as con:
            for t in ("generated_messages", "retention_actions", "recommendations", "triggers", "predictions", "interactions", "candidates"):
                con.execute(f"DELETE FROM {t}")
            con.execute("INSERT INTO audit_logs(timestamp,actor,event,entity,detail) VALUES (?,?,?,?,?)",
                        (now(), "human", "all_data_deleted", "dataset", ""))
