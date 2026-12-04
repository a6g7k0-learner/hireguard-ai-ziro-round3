"""Personalised drafts. Deterministic templates always work; an LLM (if configured) may rewrite them. Nothing is ever sent."""
from __future__ import annotations
import pandas as pd
from core.llm_client import LLMClient, LLMError

KINDS = {"recruiter_followup": "Recruiter follow-up", "manager_welcome": "Manager welcome (empathetic)", "reengagement": "Candidate re-engagement",
         "joining_confirmation": "Joining confirmation", "peer_invite": "Peer interaction invitation",
         "compensation_prep": "Compensation-discussion preparation (internal)", "counteroffer_prep": "Counter-offer discussion preparation (internal)"}
TONES = {"Professional": ("Dear {first},", "Best regards,"), "Friendly": ("Hi {first},", "Cheers,"),
         "Empathetic": ("Hi {first},\n\nI hope you're doing well, and I want to say upfront that I understand this is a big decision.", "Warm regards,"),
         "Urgent but respectful": ("Dear {first},\n\nI'm reaching out because a short conversation this week would really help us support you.", "Thank you for your time,")}


def _anxieties(triggers: list[dict]) -> list[str]:
    cats = {t["category"] for t in triggers}
    p = []
    if "Salary Concern" in cats:
        p.append("I understand you may have questions about the compensation. I can't make commitments on pay myself, but I've asked our HR partner to review your question and get back to you, and I'd like you to feel heard on it.")
    if "Competing Offer" in cats:
        p.append("It's natural to weigh your options, and I respect that. I'd value a chance to share what we're building and answer anything that would help you decide.")
    if "Counter-Offer" in cats:
        p.append("Leaving a team you know is never easy, and I appreciate the thought you're giving this. Whatever you decide, I'd like you to have all the information about our team and roadmap.")
    if "Joining Uncertainty" in cats:
        p.append("If anything about the role, the team, or the timeline is feeling uncertain, I'd be glad to walk through it together, no pressure.")
    if "Negative Sentiment" in cats:
        p.append("I'm sorry if the process has felt slow or frustrating at any point. That isn't the experience we want for you, and I'd like to put it right.")
    if "Radio Silence" in cats or "Missed Meeting" in cats:
        p.append("I know notice periods get busy. A one-line reply is perfectly fine, and I'm happy to work around your schedule.")
    return p


def generate_message(kind: str, tone: str, candidate: dict, triggers: list[dict] | None = None, llm: LLMClient | None = None,
                     manager_name="[Hiring Manager Name]", recruiter_name="[Recruiter Name]") -> dict:
    if kind not in KINDS:
        raise ValueError(f"unknown message kind '{kind}'")
    if tone not in TONES:
        raise ValueError(f"unknown tone '{tone}'")
    triggers = triggers or []
    first = str(candidate.get("candidate_name", "there")).split()[0]
    ctx = dict(first=first, role=candidate.get("role"), co=candidate.get("offer_company"), join=candidate.get("expected_joining_date"),
               days=candidate.get("notice_days_remaining"))
    opening, closing = TONES[tone]
    opening = opening.format(first=first)
    A = "\n\n".join(_anxieties(triggers))
    bodies = {
        "recruiter_followup": f"I'm checking in as you work through your notice period before joining {ctx['co']} as {ctx['role']} on {ctx['join']}. Is there anything we can help with, from paperwork to questions about the team?",
        "manager_welcome": f"I'm {manager_name}, and I'll be your manager when you join {ctx['co']} as {ctx['role']}. I'm looking forward to working with you and wanted to reach out personally before your start date of {ctx['join']}.",
        "reengagement": f"We haven't heard from you in a little while and wanted to make sure you have everything you need ahead of joining on {ctx['join']}. Could we find 15 minutes to catch up?",
        "joining_confirmation": f"We're delighted to confirm your joining as {ctx['role']} on {ctx['join']}. Please let us know if anything changes in your relieving timeline, and we'll share the onboarding pack shortly.",
        "peer_invite": f"I'd like to set up a casual 20-minute chat between you and a future teammate in the {candidate.get('department')} team so you can ask anything about day-to-day work. Would a slot this week suit you?",
        "compensation_prep": f"INTERNAL NOTE for authorised HR. {candidate.get('candidate_name')} ({candidate.get('candidate_id')}) has current CTC {candidate.get('current_ctc_lpa')} LPA, offer {candidate.get('offer_ctc_lpa')} LPA (hike {candidate.get('salary_hike_percentage')}%), role demand {candidate.get('role_demand')}, {ctx['days']} days to joining. Prepare compensation talking points within approved bands. Recruiters must not make commitments.",
        "counteroffer_prep": f"INTERNAL NOTE. {candidate.get('candidate_name')} may receive or has received a counter-offer. Prepare: role growth, team and project highlights, authorised HR compensation review, and a clear timeline. Do not pressure the candidate; do not promise compensation.",
    }
    internal = kind in ("compensation_prep", "counteroffer_prep")
    parts = [] if internal else [opening]
    parts.append(bodies[kind])
    if A and not internal:
        parts.append(A)
    if not internal:
        parts.append(f"{closing}\n{manager_name if kind == 'manager_welcome' else recruiter_name}")
    subject = {"recruiter_followup": "Checking in before your joining date", "manager_welcome": f"Welcome to the team, {first}!",
               "reengagement": "Catching up before you join", "joining_confirmation": "Your joining confirmation",
               "peer_invite": "Chat with a future teammate?", "compensation_prep": f"Compensation prep: {candidate.get('candidate_id')}",
               "counteroffer_prep": f"Counter-offer prep: {candidate.get('candidate_id')}"}[kind]
    draft = {"subject": subject, "body": "\n\n".join(parts), "mode": "Template (rule-based fallback)"}
    if llm is not None and llm.available and not internal:
        try:
            obj = llm.complete_json("You polish recruiter emails. Keep every fact, make no promises about compensation, keep placeholders in [brackets]. "
                                    'Return {"subject": str, "body": str}.', f"Tone: {tone}\nSubject: {draft['subject']}\nBody:\n{draft['body']}",
                                    {"subject": str, "body": str})
            draft = {"subject": obj["subject"], "body": obj["body"], "mode": f"LLM-polished ({llm.provider}/{llm.model})"}
        except LLMError:
            draft["mode"] = "Template (LLM unavailable - fallback used)"
    return draft
