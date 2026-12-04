"""Evidence-grounded, rule-based retention recommendations. Every item starts as 'Recommended' – humans approve."""
from __future__ import annotations
from datetime import date, timedelta
import pandas as pd
import config

PRIORITY = {1: "P1 - Critical", 2: "P2 - High", 3: "P3 - Normal"}
DEADLINE_DAYS = {1: 1, 2: 3, 3: 7}


def _has(triggers, *cats):
    return [t for t in triggers if t["category"] in cats]


def recommend(candidate: dict, risk_category: str, probability, triggers: list[dict], as_of=None) -> list[dict]:
    as_of = pd.Timestamp(as_of or config.AS_OF_DATE).date()
    cid = candidate["candidate_id"]
    out: list[dict] = []

    def add(level, trig, text, reason, prio, purpose):
        out.append({"candidate_id": cid, "risk_level": level, "trigger": trig, "recommendation": text, "reason": reason,
                    "priority": PRIORITY[prio], "deadline": (as_of + timedelta(days=DEADLINE_DAYS[prio])).isoformat(),
                    "purpose": purpose, "approval_status": "Recommended"})

    pct = "n/a" if probability is None else f"{probability:.0%}"
    ev = lambda ts: (' Evidence: "' + ts[0]["evidence"][:110] + '"') if ts else ""
    comp, ctr = _has(triggers, "Competing Offer"), _has(triggers, "Counter-Offer")
    sal, sil = _has(triggers, "Salary Concern"), _has(triggers, "Radio Silence")
    unc, neg, mis = _has(triggers, "Joining Uncertainty"), _has(triggers, "Negative Sentiment"), _has(triggers, "Missed Meeting")

    if risk_category == "Insufficient data":
        add("Insufficient data", "Too few interactions", "Reach out to establish an engagement baseline",
            "Fewer than the minimum interactions on record, so no risk score is given. Do not assume low risk.", 2,
            "Collect enough signal to assess risk")
        return out
    if risk_category == "High":
        add("High", "Overall high risk", "Immediate recruiter call (within 24h)", f"Predicted dropout probability {pct}.", 1,
            "Re-establish personal connection and surface concerns")
        add("High", "Overall high risk", "Hiring-manager engagement call", f"Predicted dropout probability {pct}; manager contact builds commitment.", 1,
            "Strengthen the relationship with the future manager")
        if comp:
            add("High", "Competing Offer", "Understand the competing offer (timeline, role, what appeals)", "Candidate mentioned another offer." + ev(comp), 1,
                "Learn what matters most so HR can respond appropriately")
        if sal or comp or ctr:
            add("High", "Salary Concern" if sal else "Competing/Counter-offer", "Discuss compensation concerns through authorised HR personnel (no commitments by recruiter)",
                "Compensation-related signals present." + ev(sal or comp or ctr), 2, "Give the candidate a legitimate channel to raise compensation")
        add("High", "Overall high risk", "Offer a peer-interaction call with a future teammate", "Peer connection reduces uncertainty about the team.", 2,
            "Build belonging before day one")
        add("High", "Overall high risk", "Send a personalised welcome message", "Personal outreach during notice period.", 2, "Show the candidate they are valued")
    elif risk_category == "Medium":
        add("Medium", "Overall medium risk", "Schedule a follow-up call this week", f"Predicted dropout probability {pct}.", 2, "Check in before risk grows")
        add("Medium", "Overall medium risk", "Share onboarding information pack", "Reduces uncertainty about day one.", 3, "Keep the candidate engaged")
        add("Medium", "Joining Uncertainty" if unc else "Role clarity", "Clarify role expectations and growth path",
            "Candidate showed uncertainty." + ev(unc) if unc else "Standard medium-risk step.", 3, "Remove ambiguity about the role")
        add("Medium", "Overall medium risk", "Arrange a team introduction", "Connects candidate to colleagues.", 3, "Build team familiarity")
    else:
        add("Low", "Overall low risk", "Send joining confirmation", f"Predicted dropout probability {pct}.", 3, "Confirm logistics")
        add("Low", "Overall low risk", "Share onboarding updates", "Maintain momentum.", 3, "Stay visible")
        add("Low", "Overall low risk", "Maintain periodic communication (fortnightly)", "Low-risk steady state.", 3, "Prevent silent drift")
    # trigger-specific additions for any level
    if sil:
        add(risk_category, "Radio Silence", "Try an alternate channel (phone/WhatsApp), then escalate to the hiring manager",
            "No candidate reply recently." + ev(sil), 1 if risk_category == "High" else 2, "Restore two-way contact")
    if mis:
        add(risk_category, "Missed Meeting", "Reschedule the pre-onboarding sync at a time the candidate prefers", ev(mis) or "Missed sync.", 2, "Re-engage after a missed touchpoint")
    if ctr:
        add(risk_category, "Counter-Offer", "Prepare a counter-offer discussion with HR (no promises on compensation)", "Current employer is trying to retain the candidate." + ev(ctr), 1,
            "Be prepared for the candidate's decision conversation")
    if neg:
        add(risk_category, "Negative Sentiment", "Empathetic outreach from the hiring manager acknowledging concerns", "Negative sentiment detected." + ev(neg), 2,
            "Address frustration or anxiety directly")
    # de-duplicate by text
    seen, uniq = set(), []
    for r in out:
        if r["recommendation"] not in seen:
            seen.add(r["recommendation"]); uniq.append(r)
    return sorted(uniq, key=lambda r: r["priority"])
