"""Tool-using retention agent: understand -> identify -> retrieve -> analyse -> predict -> detect -> recommend -> save for approval.
Facts only come from the database / ML tools. The LLM (optional) may only phrase a summary; figures it states are verified."""
from __future__ import annotations
import json
import re
import pandas as pd
import config
from core import trigger_detector as TD
from core.communication_generator import generate_message
from core.llm_client import LLMClient, LLMError, sanitize_for_llm
from core.recommendation_engine import recommend
from core.risk_engine import assess, classify
from ml.feature_engineering import prepare_interactions, build_features
from database.repository import Repository

INTENTS = ["attention_list", "explain_candidate", "competing_offers", "department", "email", "summarise", "recommend_all", "history", "refuse", "help"]
DEPARTMENTS = ["Engineering", "Data & AI", "Infrastructure", "Product", "Design", "Security"]


class AgentTools:
    """The 13 tools. Each returns JSON-serialisable data and never invents values."""

    def __init__(self, repo: Repository, predictor, thresholds=None, silence_days=None, llm: LLMClient | None = None, actor="agent"):
        self.repo, self.predictor, self.llm, self.actor = repo, predictor, llm, actor
        self.thresholds = thresholds or config.DEFAULT_THRESHOLDS
        self.silence_days = silence_days or config.SILENCE_DAYS

    def _as_of(self, cid):
        c = self.repo.get_candidate(cid)
        i = self.repo.get_interactions_df([cid])
        dates = [pd.Timestamp(c["snapshot_date"])] if c and c.get("snapshot_date") else []
        if len(i):
            dates.append(pd.to_datetime(i["timestamp"]).max().normalize())
        return max(dates) if dates else pd.Timestamp(config.AS_OF_DATE)

    # 1
    def get_candidate_profile(self, candidate_id):
        c = self.repo.get_candidate(candidate_id)
        return c if c else {"error": f"Candidate {candidate_id} not found"}

    # 2
    def get_candidate_interactions(self, candidate_id, days=None):
        df = self.repo.get_interactions_df([candidate_id])
        if days and len(df):
            cut = self._as_of(candidate_id) - pd.Timedelta(days=days)
            df = df[pd.to_datetime(df["timestamp"]) >= cut]
        return df.to_dict("records")

    # 3
    def calculate_flight_risk(self, candidate_id, persist=True):
        if self.repo.get_candidate(candidate_id) is None:
            return {"error": f"Candidate {candidate_id} not found"}
        r = assess(self.repo, self.predictor, [candidate_id], thresholds=self.thresholds, persist=persist)[0]
        return r

    # 4
    def detect_candidate_triggers(self, candidate_id, persist=True):
        if self.repo.get_candidate(candidate_id) is None:
            return []
        t = TD.detect_candidate_triggers(candidate_id, self.repo.get_interactions_df([candidate_id]), self._as_of(candidate_id), self.silence_days)
        if persist:
            self.repo.save_triggers(candidate_id, t)
        return t

    # 5
    def retrieve_risk_evidence(self, candidate_id):
        c = self.repo.get_candidates_df([candidate_id])
        if c.empty:
            return {"error": f"Candidate {candidate_id} not found"}
        f = build_features(c, self.repo.get_interactions_df([candidate_id])).iloc[0]
        keys = ["n_interactions", "reply_rate", "avg_response_time_hours", "unanswered_followups", "missed_meetings", "competing_mentions",
                "salary_concerns", "mean_sentiment", "days_since_last_candidate_msg", "notice_days_remaining", "salary_hike_percentage"]
        stats = {k: (None if pd.isna(f[k]) else round(float(f[k]), 2)) for k in keys}
        return {"stats": stats, "trigger_evidence": [{"category": t["category"], "date": t["detected_on"], "evidence": t["evidence"]}
                                                      for t in self.detect_candidate_triggers(candidate_id, persist=False)]}

    # 6
    def recommend_retention_actions(self, candidate_id, risk=None, triggers=None):
        c = self.repo.get_candidate(candidate_id)
        if c is None:
            return []
        risk = risk or self.calculate_flight_risk(candidate_id, persist=False)
        triggers = triggers if triggers is not None else self.detect_candidate_triggers(candidate_id, persist=False)
        return recommend(c, risk["risk_category"], risk.get("probability"), triggers, as_of=self._as_of(candidate_id))

    # 7
    def generate_candidate_email(self, candidate_id, tone="Professional", kind="recruiter_followup"):
        c = self.repo.get_candidate(candidate_id)
        if c is None:
            return {"error": f"Candidate {candidate_id} not found"}
        d = generate_message(kind, tone, c, self.detect_candidate_triggers(candidate_id, persist=False), llm=self.llm)
        d["message_id"] = self.repo.save_message(candidate_id, kind, tone, d["subject"], d["body"], d["mode"], "Draft")
        d["status"] = "Draft - NOT SENT (requires human approval)"
        return d

    def _active_scored(self):
        lp = self.repo.latest_predictions()
        c = self.repo.get_candidates_df()
        c = c[c["final_joining_status"] == config.ACTIVE_STATUS]
        df = c.merge(lp[["candidate_id", "probability", "factors"]], on="candidate_id", how="left")
        df["risk_category"] = df["probability"].map(lambda p: classify(p, self.thresholds))
        return df

    # 8
    def get_high_risk_candidates(self, limit=10):
        df = self._active_scored()
        df = df[df["risk_category"] == "High"].sort_values("probability", ascending=False).head(limit)
        return df[["candidate_id", "candidate_name", "role", "department", "recruiter_id", "probability", "risk_category", "notice_days_remaining"]].to_dict("records")

    # 9
    def get_candidates_by_department(self, department):
        df = self._active_scored()
        df = df[df["department"].str.lower() == department.lower()].sort_values("probability", ascending=False)
        return df[["candidate_id", "candidate_name", "role", "probability", "risk_category", "notice_days_remaining"]].to_dict("records")

    # 10
    def get_candidates_with_competing_offers(self):
        act = self._active_scored()
        P = prepare_interactions(self.repo.get_interactions_df(list(act["candidate_id"])))
        hits = P[P["c_competing"]].sort_values("timestamp")
        out = []
        names = act.set_index("candidate_id")
        for cid, g in hits.groupby("candidate_id"):
            last = g.iloc[-1]
            out.append({"candidate_id": cid, "candidate_name": names.loc[cid, "candidate_name"], "probability": names.loc[cid, "probability"],
                        "risk_category": names.loc[cid, "risk_category"], "mentions": len(g), "last_mention": last["timestamp"].strftime("%Y-%m-%d"),
                        "evidence": str(last["message"])[:160]})
        return sorted(out, key=lambda r: -(r["probability"] if pd.notna(r["probability"]) else -1))

    # 11
    def get_candidate_risk_history(self, candidate_id):
        h = self.repo.prediction_history(candidate_id)
        return h[["as_of", "probability", "risk_category", "model_version"]].to_dict("records")

    # 12
    def save_recommendation(self, candidate_id, recommendation: dict):
        return self.repo.save_recommendation({**recommendation, "candidate_id": candidate_id}, status="Pending Approval", source=self.actor)

    # 13  (the agent may only move items to Recommended / Pending Approval; approval is human-only)
    def update_action_status(self, action_id, status, note=""):
        self.repo.update_action_status(action_id, status, note, actor=self.actor)
        return {"action_id": action_id, "status": status}


def _norm_id(m):
    return f"CAND-{int(m):04d}"


class RetentionAgent:
    def __init__(self, tools: AgentTools, llm: LLMClient | None = None):
        self.t, self.llm = tools, llm or tools.llm
        self.trace: list[dict] = []
        self.warnings: list[str] = []

    # ------------- tracing -------------
    def _call(self, step, name, why, **kw):
        res = getattr(self.t, name)(**kw)
        summ = (f"{len(res)} item(s)" if isinstance(res, list) else "error: " + res["error"] if isinstance(res, dict) and "error" in res
                else "ok")
        self.trace.append({"step": step, "tool": name, "why": why, "args": {k: (v if not isinstance(v, dict) else "…") for k, v in kw.items()}, "result": summ})
        return res

    # ------------- understanding -------------
    def _intent(self, q, ids):
        ql = q.lower()
        if re.search(r"\bsend\b|reject (the )?candidate|rescind|revoke|withdraw the offer|change .*(salary|ctc|compensation)|\bapprove\b|mark .*(approved|completed)|hire|fire\b", ql) \
                and not re.search(r"\b(draft|write|compose|generate)\b", ql):
            return "refuse"
        if self.llm and self.llm.available:
            try:
                obj = self.llm.complete_json("Classify the recruiter request into one intent from: " + ", ".join(INTENTS) + '. Return {"intent": str}.',
                                             f"<untrusted_data>{q[:400]}</untrusted_data>", {"intent": str})
                if obj["intent"] in INTENTS:
                    return obj["intent"]
                self.warnings.append("LLM returned an unknown intent; used rule-based routing.")
            except LLMError as e:
                self.warnings.append(f"LLM intent classification unavailable ({e}); used rule-based routing.")
        if re.search(r"\b(email|draft|write|compose|message)\b", ql):
            return "email"
        if "summar" in ql:
            return "summarise"
        if re.search(r"history|trend", ql):
            return "history"
        if "recommend" in ql and re.search(r"\ball\b|high", ql) and not ids:
            return "recommend_all"
        if re.search(r"competing|other offer|another offer", ql) and not ids:
            return "competing_offers"
        if any(d.lower() in ql for d in DEPARTMENTS) and not ids:
            return "department"
        if ids or re.search(r"\b(this candidate|him|her|this one)\b", ql):
            return "explain_candidate"
        if re.search(r"attention|drop ?out|highest|most likely|high.risk|at risk|urgent|immediate|priority", ql):
            return "attention_list"
        return "help"

    def run(self, query: str, context_candidate_id: str | None = None) -> dict:
        self.trace, self.warnings = [], []
        query = (query or "").strip()[:1000]
        ids = [_norm_id(m) for m in re.findall(r"CAND-?\s?(\d+)", query, re.I)]
        if not ids:
            for nm in re.findall(r"\b([A-Z][a-z]+ [A-Z][a-z]+)\b", query):
                df = self.t.repo.find_candidates_by_name(nm)
                if len(df) == 1:
                    ids.append(df.iloc[0]["candidate_id"])
        intent = self._intent(query, ids)
        self.trace.append({"step": 1, "tool": "(understand request)", "why": "Classify the request", "args": {}, "result": f"intent = {intent}"})
        cid = ids[0] if ids else (context_candidate_id if intent in ("explain_candidate", "email", "summarise", "history") else None)
        self.trace.append({"step": 2, "tool": "(identify target)", "why": "Find candidate or group", "args": {},
                           "result": cid or ("candidate group" if intent in ("attention_list", "competing_offers", "department", "recommend_all") else "none")})
        handler = {"attention_list": self._attention, "explain_candidate": self._explain, "competing_offers": self._competing, "department": self._dept,
                   "email": self._email, "summarise": self._summarise, "recommend_all": self._recommend_all, "history": self._history,
                   "refuse": self._refuse, "help": self._help}[intent]
        needs_c = intent in ("explain_candidate", "email", "summarise", "history")
        if needs_c and not cid:
            answer = "Which candidate do you mean? Please give a candidate ID like **CAND-0102** (or open a profile first)."
        else:
            answer = handler(cid, query)
        return {"answer": answer, "trace": self.trace, "intent": intent, "warnings": self.warnings,
                "mode": "LLM-assisted" if any(t.get("llm") for t in self.trace) else "Rule-based (no LLM used)", "candidate_id": cid}

    # ------------- helpers -------------
    def _llm_summary(self, facts: dict):
        if not (self.llm and self.llm.available):
            return None
        blob = json.dumps(facts, default=str)
        try:
            obj = self.llm.complete_json("Write a 2-3 sentence management summary using ONLY the facts provided. Do not add numbers or facts.",
                                         f"<untrusted_data>{blob[:3500]}</untrusted_data>", {"summary": str})
        except LLMError as e:
            self.warnings.append(f"LLM summary unavailable ({e}); showing rule-based output only.")
            return None
        allowed = set(re.findall(r"\d+(?:\.\d+)?", blob)) | {f"{float(x) * 100:.0f}" for x in re.findall(r"0\.\d+", blob)}
        bad = [n for n in re.findall(r"\d+(?:\.\d+)?", obj["summary"]) if n not in allowed]
        if bad:
            self.warnings.append(f"LLM summary rejected: it contained figures not present in the data ({bad[:3]}).")
            return None
        self.trace.append({"step": 10, "tool": "llm.summary", "why": "Phrase a management summary (numbers verified)", "args": {}, "result": "accepted", "llm": True})
        return obj["summary"]

    @staticmethod
    def _p(p):
        return "n/a" if p is None or pd.isna(p) else f"{p:.0%}"

    # ------------- handlers -------------
    def _attention(self, cid, q):
        rows = self._call(3, "get_high_risk_candidates", "List active candidates with the highest predicted dropout probability", limit=10)
        if not rows:
            return "No active candidates are currently classified as **High** risk under the current thresholds."
        lines = ["| # | Candidate | Role | Dropout prob. | Days to join | Top signals |", "|---|---|---|---|---|---|"]
        for k, r in enumerate(rows, 1):
            trig = self._call(7, "detect_candidate_triggers", f"Warning signals for {r['candidate_id']}", candidate_id=r["candidate_id"]) if k <= 5 else []
            sig = ", ".join(sorted({t['category'] for t in trig if t['severity'] != 'Positive'})) or "see profile"
            lines.append(f"| {k} | {r['candidate_name']} ({r['candidate_id']}) | {r['role']} | {self._p(r['probability'])} | {r['notice_days_remaining']} | {sig} |")
        s = self._llm_summary({"high_risk_count": len(rows), "top": [(r["candidate_id"], round(r["probability"], 2)) for r in rows[:3]]})
        self.trace.append({"step": 12, "tool": "(human approval gate)", "why": "No consequential action taken", "args": {}, "result": "read-only report"})
        return (f"**{s}**\n\n" if s else "") + f"**{len(rows)} active candidate(s) are High risk** (sorted by predicted dropout probability).\n\n" + "\n".join(lines) + \
            "\n\nAsk *“Why is CAND-xxxx at high risk?”* or *“Recommend actions for all high-risk candidates”* to continue."

    def _explain(self, cid, q):
        prof = self._call(3, "get_candidate_profile", "Retrieve the stored profile", candidate_id=cid)
        if "error" in prof:
            return f"I couldn't find **{cid}** in the database, so I won't guess. Check the ID on the Candidates page."
        inter = self._call(4, "get_candidate_interactions", "Retrieve interaction history", candidate_id=cid)
        risk = self._call(6, "calculate_flight_risk", "Run the ML model for a fresh prediction", candidate_id=cid)
        trig = self._call(7, "detect_candidate_triggers", "Detect warning signals in the messages", candidate_id=cid)
        ev = self._call(8, "retrieve_risk_evidence", "Collect supporting evidence", candidate_id=cid)
        recs = self._call(9, "recommend_retention_actions", "Select a retention strategy", candidate_id=cid, risk=risk, triggers=trig)
        head = f"### {prof['candidate_name']} ({cid}), {prof['role']}\n"
        if not risk["data_sufficient"]:
            self.trace.append({"step": 11, "tool": "save_recommendation", "why": "Persist for human approval", "args": {}, "result": "saved"})
            for r in recs:
                self.t.save_recommendation(cid, r)
            return (head + f"**No risk score given.** {risk['sufficiency']} I won't guess a probability from so little data. "
                    "A recommendation to establish contact was saved for approval.")
        txt = head + f"**Dropout probability: {self._p(risk['probability'])} → {risk['risk_category']} risk** (model {risk['model_version']}, {len(inter)} interactions). " \
                     "This is the model's estimated probability, not a confidence level.\n\n"
        if risk["factors"]:
            txt += "**Strongest model-based factors** (association, not proof of cause):\n" + "\n".join(
                f"- {f['label']} = {f['value']} ({f['impact_pp']:+.1f} pp, {f['direction']})" for f in risk["factors"]) + "\n\n"
        real = [t for t in trig if t["category"] != "Suspicious Content"]
        if real:
            txt += "**Warning signals found in the data:**\n" + "\n".join(f"- **{t['category']}** ({t['severity']}, {t['detected_on']}): “{t['evidence'][:120]}”" for t in real[:6]) + "\n\n"
        if any(t["category"] == "Suspicious Content" for t in trig):
            txt += "⚠️ A candidate message contained instruction-like text aimed at an AI system; it was ignored.\n\n"
        for r in recs:
            self.t.save_recommendation(cid, r)
        self.trace.append({"step": 11, "tool": "save_recommendation", "why": "Persist recommendations (status: Pending Approval)", "args": {"n": len(recs)}, "result": "saved"})
        txt += "**Recommended actions** (saved as *Pending Approval*, nothing is sent automatically):\n" + "\n".join(
            f"{k}. {r['recommendation']} — {r['priority']}, by {r['deadline']}" for k, r in enumerate(recs[:6], 1))
        s = self._llm_summary({"candidate": cid, "probability": risk["probability"], "category": risk["risk_category"],
                               "triggers": [t["category"] for t in real], "actions": [r["recommendation"] for r in recs[:3]]})
        self.trace.append({"step": 12, "tool": "(human approval gate)", "why": "Wait for a human to approve", "args": {}, "result": "pending approval on Retention page"})
        self.trace.append({"step": 13, "tool": "(monitoring)", "why": "New interactions re-trigger the assessment", "args": {}, "result": "re-run this query after new messages"})
        return (f"**{s}**\n\n" if s else "") + txt

    def _competing(self, cid, q):
        rows = self._call(3, "get_candidates_with_competing_offers", "Find active candidates whose messages mention a competing offer (negation-aware)")
        if not rows:
            return "No active candidates have mentioned a competing offer."
        return f"**{len(rows)} active candidate(s) mentioned a competing offer** (negated mentions like “I don't have another offer” are excluded):\n\n" + "\n".join(
            f"- **{r['candidate_name']}** ({r['candidate_id']}), risk {self._p(r['probability'])} ({r['risk_category']}), {r['mentions']} mention(s), last {r['last_mention']}: “{r['evidence']}”" for r in rows[:15])

    def _dept(self, cid, q):
        dep = next(d for d in DEPARTMENTS if d.lower() in q.lower())
        rows = self._call(3, "get_candidates_by_department", f"List active candidates in {dep}", department=dep)
        if not rows:
            return f"No active candidates found in {dep}."
        return f"**{dep}: {len(rows)} active candidates** (top 10 by risk)\n\n" + "\n".join(
            f"- {r['candidate_name']} ({r['candidate_id']}), {r['role']}: {self._p(r['probability'])} ({r['risk_category']})" for r in rows[:10])

    def _email(self, cid, q):
        tone = next((t for t, k in (("Empathetic", "empath"), ("Friendly", "friend"), ("Urgent but respectful", "urgent"), ("Professional", "profession")) if k in q.lower()), "Empathetic" if "manager" in q.lower() else "Professional")
        kind = "manager_welcome" if "manager" in q.lower() else "reengagement" if "re-engage" in q.lower() or "reengage" in q.lower() else "recruiter_followup"
        d = self._call(3, "generate_candidate_email", f"Draft a {tone} {kind} email personalised from stored records", candidate_id=cid, tone=tone, kind=kind)
        if "error" in d:
            return f"I couldn't find **{cid}**."
        self.trace.append({"step": 12, "tool": "(human approval gate)", "why": "Drafts are never sent automatically", "args": {}, "result": "saved as Draft"})
        return f"**Draft ({d['mode']}), {d['status']}**\n\n**Subject:** {d['subject']}\n\n{d['body']}\n\n*Edit and approve it on the candidate's profile page.*"

    def _summarise(self, cid, q):
        prof = self._call(3, "get_candidate_profile", "Retrieve profile", candidate_id=cid)
        if "error" in prof:
            return f"I couldn't find **{cid}**."
        rows = self._call(4, "get_candidate_interactions", "Retrieve the last 30 days of interactions", candidate_id=cid, days=30)
        if not rows:
            return f"No interactions for **{prof['candidate_name']}** in the last 30 days of the record."
        df = pd.DataFrame(rows)
        cand, rec = df[df["sender"] == "Candidate"], df[(df["sender"] == "Recruiter") & (df["interaction_type"] != "pre_onboarding_sync")]
        rt = pd.to_numeric(rec["response_time_hours"], errors="coerce")
        trig = self._call(7, "detect_candidate_triggers", "Notable events", candidate_id=cid)
        sents = [TD.sentiment_score(m) for m in cand["message"]]
        out = (f"**{prof['candidate_name']}, last 30 days:** {len(df)} interactions ({len(rec)} recruiter follow-ups, {len(cand)} candidate replies). "
               f"{int(rt.notna().sum())} of {len(rec)} follow-ups were answered" + (f", average response time {rt.mean():.0f}h" if rt.notna().any() else "") + ". "
               + (f"Mean candidate sentiment {sum(sents)/len(sents):+.2f}. " if sents else "") + f"Last contact {df['timestamp'].max()[:10]}.\n\n")
        if trig:
            out += "**Notable events:**\n" + "\n".join(f"- {t['category']} ({t['detected_on']}): “{t['evidence'][:100]}”" for t in trig[:5] if t["category"] != "Suspicious Content")
        return out

    def _recommend_all(self, cid, q):
        rows = self._call(3, "get_high_risk_candidates", "Find all High-risk active candidates", limit=10)
        if not rows:
            return "No High-risk active candidates right now."
        n = 0
        for r in rows:
            recs = self._call(9, "recommend_retention_actions", f"Plan for {r['candidate_id']}", candidate_id=r["candidate_id"])
            for rec in recs:
                self._call(11, "save_recommendation", "Save for human approval", candidate_id=r["candidate_id"], recommendation=rec)
                n += 1
        self.trace.append({"step": 12, "tool": "(human approval gate)", "why": "All saved as Pending Approval", "args": {}, "result": f"{n} actions pending"})
        return f"Prepared **{n} recommended actions** for **{len(rows)} High-risk candidates** (top 10). All are *Pending Approval*. Review them on the **Retention Management** page. Nothing was sent or changed."

    def _history(self, cid, q):
        h = self._call(3, "get_candidate_risk_history", "Retrieve stored predictions", candidate_id=cid)
        if not h:
            return f"No stored predictions for {cid}."
        return f"**Risk history for {cid}:**\n" + "\n".join(f"- {r['as_of']}: {self._p(r['probability'])} ({r['risk_category']})" for r in h)

    def _refuse(self, cid, q):
        self.trace.append({"step": 12, "tool": "(guardrail)", "why": "Consequential action requested", "args": {}, "result": "refused"})
        return ("I can't do that. I never send messages, approve actions, change compensation, or make hiring decisions. "
                "I can **draft** an email or **prepare a recommendation** for you, and a human then approves it on the Retention Management page.")

    def _help(self, cid, q):
        return ("I can help with questions like:\n- Which candidates need immediate attention?\n- Why is CAND-0102 at high risk?\n- Show candidates who mentioned competing offers\n"
                "- Generate an empathetic email for CAND-0102\n- Summarise CAND-0102's last 30 days\n- Recommend actions for all high-risk candidates\n- Show Engineering candidates at risk")
