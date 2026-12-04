from core.recommendation_engine import recommend
from core.communication_generator import generate_message
from core.counteroffer_simulator import simulate, compare
import pytest

CAND = {"candidate_id": "CAND-1", "candidate_name": "Asha Rao", "role": "ML Engineer", "offer_company": "Veridian", "expected_joining_date": "2027-01-10",
        "department": "Data & AI", "current_ctc_lpa": 20, "offer_ctc_lpa": 24, "salary_hike_percentage": 20, "role_demand": "High", "notice_days_remaining": 30}
T = lambda c, e="x": {"category": c, "severity": "High", "detected_on": "2026-11-20", "evidence": e, "recommended_action": ""}


def texts(recs): return " | ".join(r["recommendation"] for r in recs)


def test_high_risk_actions_grounded_in_triggers():
    r = recommend(CAND, "High", 0.8, [T("Competing Offer", "another offer from X")], "2026-12-01")
    t = texts(r)
    assert "Immediate recruiter call" in t and "competing offer" in t.lower() and "authorised HR" in t and "peer" in t.lower()
    assert all({"candidate_id", "risk_level", "trigger", "recommendation", "reason", "priority", "deadline", "purpose", "approval_status"} <= set(x) for x in r)
    assert all(x["approval_status"] == "Recommended" for x in r)
    assert any("another offer from X" in x["reason"] for x in r)


def test_high_risk_without_competing_offer_does_not_invent_one():
    assert "competing offer" not in texts(recommend(CAND, "High", 0.7, [], "2026-12-01")).lower()


def test_medium_low_and_insufficient():
    assert "follow-up" in texts(recommend(CAND, "Medium", 0.4, [], "2026-12-01")).lower()
    assert "joining confirmation" in texts(recommend(CAND, "Low", 0.1, [], "2026-12-01")).lower()
    r = recommend(CAND, "Insufficient data", None, [], "2026-12-01")
    assert len(r) == 1 and "no risk score" in r[0]["reason"].lower()


def test_deadlines_follow_priority():
    r = recommend(CAND, "High", 0.8, [], "2026-12-01")
    assert min(x["deadline"] for x in r) == "2026-12-02"


@pytest.mark.parametrize("tone", ["Professional", "Friendly", "Empathetic", "Urgent but respectful"])
def test_messages_personalised_all_tones(tone):
    d = generate_message("manager_welcome", tone, CAND, [T("Salary Concern"), T("Competing Offer")])
    assert "Asha" in d["body"] and "ML Engineer" in d["body"] and "compensation" in d["body"] and "Template" in d["mode"]
    assert "I can't make commitments" in d["body"]          # no compensation promises


def test_message_bad_inputs():
    with pytest.raises(ValueError): generate_message("nope", "Friendly", CAND)
    with pytest.raises(ValueError): generate_message("peer_invite", "Rude", CAND)


def test_simulator_monotonic_and_validated():
    base = dict(current_ctc=20, offered_ctc=24, role_demand="Medium", notice_days=60, competing_offer=False, salary_concern=False, retention_indication="No indication")
    hi = {**base, "role_demand": "High", "notice_days": 90, "competing_offer": True, "retention_indication": "Formal counter-offer received"}
    assert simulate(**hi)["likelihood"] > simulate(**base)["likelihood"]
    assert "not a scientifically calibrated" in simulate(**base)["disclaimer"]
    assert len(compare({"A": base, "B": hi})) == 2
    with pytest.raises(ValueError): simulate(**{**base, "current_ctc": 0})
