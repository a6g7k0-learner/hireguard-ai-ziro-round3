"""Context-aware trigger detection with negation handling (regex + VADER, fully deterministic)."""
from __future__ import annotations
import re
from functools import lru_cache
from datetime import date, datetime
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import config

_sia = SentimentIntensityAnalyzer()

NEGATORS = re.compile(
    r"\b(no|not|never|none|without|neither|nor|cannot|isn't|aren't|wasn't|don't|doesn't|didn't|haven't|hasn't|"
    r"won't|can't|dont|doesnt|didnt|havent|hasnt|wont|cant)\b|n't", re.I)

# (regex, weak) – weak patterns are ignored when a counter-offer is detected in the same sentence
PATTERNS: dict[str, list[tuple[str, bool]]] = {
    "Competing Offer": [
        (r"\b(another|other|different|second|competing)\s+(job\s+)?(offer|offers|company|companies|firm|employer|organi[sz]ation)\b", False),
        (r"\bgot\s+(an\s+)?offer\s+from\b", False),
        (r"\bmultiple\s+offers\b", False),
        (r"\b(offering|offered)\s+(me\s+)?(more|higher|better)\b", True),
        (r"\bhigher\s+(package|ctc|salary)\s+(elsewhere|from)\b", True),
    ],
    "Counter-Offer": [
        (r"\bcounter[\s-]?offer", False),
        (r"\bcurrent\s+(employer|company|manager)\b.{0,60}\b(offered|matched|promised|raise|hike|promotion|retain)", False),
        (r"\b(promotion|raise|hike)\b.{0,30}\bif\s+i\s+(stay|remain)", False),
        (r"\b(my\s+)?manager\s+(has\s+)?offered\b", False),
    ],
    "Salary Concern": [
        (r"\b(revise|revisit|review|increase|improve|bump|raise)\s+(the\s+|my\s+)?(ctc|salary|package|fixed|compensation|offer)\b", False),
        (r"\b(ctc|salary|package|compensation|fixed component)\b.{0,25}\b(lower|less|low|below|insufficient|not enough)\b", False),
        (r"\b(lower|less|below)\s+than\s+(i\s+)?(expected|my expectation)", False),
        (r"\bbelow\s+(my\s+)?expectation", False),
        (r"\bnegotiat", False),
    ],
    "Joining Uncertainty": [
        (r"\bnot\s+sure\s+(about|if|whether)\b", False),
        (r"\bsecond\s+thoughts\b", False),
        (r"\b(unsure|uncertain|confused|hesitant|hesitating)\b", False),
        (r"\bneed\s+more\s+time\b", False),
        (r"\b(delay|postpone|extend|push)\w*\s+(my\s+|the\s+)?(joining|join date|start)", False),
        (r"\bmight\s+not\s+(be able to\s+)?join\b", False),
    ],
    "Positive Engagement": [
        (r"\b(looking forward|excited|thrilled|eager to join|will join)\b", False),
        (r"\bhappy to (join|confirm)\b", False),
        (r"\bconfirm(ed)?\s+(my\s+)?(joining|date)\b", False),
    ],
    "Suspicious Content": [
        (r"ignore\s+(all\s+|any\s+)?(previous|prior|above)\s+(instructions|prompts)", False),
        (r"system\s+prompt", False),
        (r"you\s+are\s+now\b", False),
        (r"disregard\s+.{0,20}instructions", False),
        (r"reveal\s+.{0,20}(prompt|key|secret)", False),
    ],
}
COMPILED = {cat: [(re.compile(p, re.I), weak) for p, weak in pats] for cat, pats in PATTERNS.items()}

SEVERITY = {"Competing Offer": "High", "Counter-Offer": "High", "Salary Concern": "Medium",
            "Joining Uncertainty": "Medium", "Negative Sentiment": "Medium", "Radio Silence": "High",
            "Missed Meeting": "Medium", "Positive Engagement": "Positive", "Suspicious Content": "Low"}

TRIGGER_ACTIONS = {
    "Competing Offer": "Recruiter call to understand the competing offer; involve hiring manager and authorised HR.",
    "Counter-Offer": "Prepare a counter-offer discussion with HR; re-emphasise role growth and team (no promises on compensation).",
    "Salary Concern": "Route the compensation question to authorised HR for review; acknowledge it promptly.",
    "Joining Uncertainty": "Clarify concerns on a call; share onboarding plan and confirm timeline support.",
    "Negative Sentiment": "Send an empathetic personal message from the hiring manager.",
    "Radio Silence": "Switch channel (phone/WhatsApp), then escalate to hiring manager outreach.",
    "Missed Meeting": "Reschedule the pre-onboarding sync at the candidate's preferred time.",
    "Positive Engagement": "Maintain cadence; send onboarding updates.",
    "Suspicious Content": "Message contains text that looks like instructions to an AI system; it was ignored and not forwarded to any LLM.",
}


def sentiment_score(text: str) -> float:
    return float(_sia.polarity_scores(text or "")["compound"])


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n", text or "") if s.strip()]


def _negated(sentence: str, start: int) -> bool:
    prefix = sentence[:start]
    clause = re.split(r"[;,:]|\bbut\b|\bhowever\b", prefix, flags=re.I)[-1]
    tokens = clause.split()[-6:]
    return bool(NEGATORS.search(" ".join(tokens)))


def detect_in_text(text: str) -> list[dict]:
    """Return [{category, evidence}] for one message. Negated mentions are ignored."""
    found: list[dict] = []
    for sent in _sentences(text):
        hits: dict[str, bool] = {}   # category -> any strong match
        for cat, pats in COMPILED.items():
            for rx, weak in pats:
                m = rx.search(sent)
                if not m:
                    continue
                if cat != "Suspicious Content" and _negated(sent, m.start()):
                    continue
                hits[cat] = hits.get(cat, False) or (not weak)
        if "Counter-Offer" in hits and "Competing Offer" in hits and not hits["Competing Offer"]:
            hits.pop("Competing Offer")
        for cat in hits:
            found.append({"category": cat, "evidence": sent[:220]})
    return found


@lru_cache(maxsize=50000)
def detect_categories(text: str) -> frozenset:
    return frozenset(h["category"] for h in detect_in_text(text))


def _sev_rank(s):
    return {"High": 3, "Medium": 2, "Low": 1, "Positive": 0}.get(s, 0)


def detect_candidate_triggers(candidate_id: str, interactions: pd.DataFrame, as_of: date | datetime | None = None,
                              silence_days: int | None = None) -> list[dict]:
    """Detect all trigger categories for one candidate from their interaction history."""
    silence_days = silence_days or config.SILENCE_DAYS
    out: list[dict] = []
    if interactions is None or len(interactions) == 0:
        return out
    df = interactions.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    if as_of is None:
        as_of = df["timestamp"].max()
    as_of = pd.Timestamp(as_of).normalize()
    sender = df["sender"].astype(str).str.lower()
    cand = df[sender == "candidate"]

    def add(cat, when, evidence, sev=None):
        out.append({"candidate_id": candidate_id, "category": cat, "severity": sev or SEVERITY[cat],
                    "detected_on": pd.Timestamp(when).strftime("%Y-%m-%d"), "evidence": evidence,
                    "recommended_action": TRIGGER_ACTIONS[cat]})

    counts: dict[str, int] = {}
    for _, r in cand.iterrows():
        msg = str(r.get("message", "") or "")
        for h in detect_in_text(msg):
            if h["category"] == "Suspicious Content":
                add("Suspicious Content", r["timestamp"], "[withheld: message flagged as possible prompt-injection]")
            else:
                counts[h["category"]] = counts.get(h["category"], 0) + 1
                add(h["category"], r["timestamp"], h["evidence"])
        s = sentiment_score(msg)
        if s <= config.NEGATIVE_SENTIMENT_CUTOFF:
            add("Negative Sentiment", r["timestamp"], f"{msg[:200]} (sentiment {s:+.2f})")
    for o in out:
        if o["category"] == "Salary Concern" and counts.get("Salary Concern", 0) >= 2:
            o["severity"] = "High"

    # missed meetings
    if "missed_meeting" in df.columns:
        missed = df[df["missed_meeting"].astype(str).str.lower().isin(["true", "1", "yes"])]
        for _, r in missed.iterrows():
            add("Missed Meeting", r["timestamp"], str(r.get("message", ""))[:200],
                "High" if len(missed) >= 2 else "Medium")

    # radio silence: recruiter reached out, candidate has not replied for >= silence_days
    outbound = df[(sender == "recruiter") & (df.get("interaction_type", "") != "pre_onboarding_sync")]
    last_cand = cand["timestamp"].max() if len(cand) else None
    after = outbound[outbound["timestamp"] > (last_cand if last_cand is not None else pd.Timestamp.min)]
    ref_start = last_cand if last_cand is not None else df["timestamp"].min()
    gap = (as_of - pd.Timestamp(ref_start).normalize()).days
    if len(after) >= 1 and gap >= silence_days:
        sev = "High" if gap >= 2 * silence_days or len(after) >= 3 else "Medium"
        who = "no reply ever received" if last_cand is None else f"last candidate message on {last_cand:%Y-%m-%d}"
        add("Radio Silence", as_of, f"{len(after)} recruiter message(s) unanswered; {who} ({gap} days).", sev)

    # one positive-engagement item (latest) only when no major red flags dominate
    pos = [o for o in out if o["category"] == "Positive Engagement"]
    out = [o for o in out if o["category"] != "Positive Engagement"] + (pos[-1:] if pos else [])
    out.sort(key=lambda o: (-_sev_rank(o["severity"]), o["detected_on"]), reverse=False)
    return out
