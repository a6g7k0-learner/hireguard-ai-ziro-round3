import pytest
import sqlite3
from database.repository import Repository


REC = {"candidate_id": None, "risk_level": "High", "trigger": "t", "recommendation": "Call the candidate", "reason": "r", "priority": "P1 - Critical", "deadline": "2026-12-02", "purpose": "p"}


def cid(repo): return repo.get_candidates_df().candidate_id.iloc[0]


def test_persistence_across_connections(repo):
    r2 = Repository(repo.path)
    assert len(r2.get_candidates_df()) == 500 and not r2.is_empty()


def test_foreign_keys_enforced(repo):
    with pytest.raises(Exception):
        repo.save_prediction({"candidate_id": "CAND-NOPE", "probability": .5, "risk_category": "Low"})
    with pytest.raises(ValueError):
        repo.add_interaction("CAND-NOPE", "Candidate", "hi")


def test_add_interaction_validation(repo):
    c = cid(repo)
    iid = repo.add_interaction(c, "Candidate", "Hello\x00 there")
    assert "\x00" not in repo.get_interactions_df([c]).query("interaction_id==@iid").message.iloc[0]
    with pytest.raises(ValueError): repo.add_interaction(c, "Candidate", "   ")
    with pytest.raises(ValueError): repo.add_interaction(c, "Hacker", "x")


def test_approval_workflow(repo):
    c = cid(repo)
    aid = repo.save_recommendation({**REC, "candidate_id": c}, "Pending Approval", "agent")
    assert repo.save_recommendation({**REC, "candidate_id": c}, "Pending Approval", "agent") == aid     # no duplicates
    with pytest.raises(PermissionError): repo.update_action_status(aid, "Approved", actor="agent")
    with pytest.raises(ValueError): repo.update_action_status(aid, "Completed", actor="human")           # illegal jump
    repo.update_action_status(aid, "Approved", "ok", actor="human")
    repo.update_action_status(aid, "Completed", "done", actor="human")
    row = repo.list_actions("Completed").iloc[0]
    assert row.status == "Completed" and row.notes == "done"
    with pytest.raises(ValueError): repo.update_action_status(aid, "Pending Approval", actor="human")
    assert (repo.audit_log().event == "action_status_changed").sum() == 2


def test_reject_and_reopen(repo):
    aid = repo.save_recommendation({**REC, "candidate_id": cid(repo)}, "Pending Approval")
    repo.update_action_status(aid, "Rejected", "not needed", "human")
    repo.update_action_status(aid, "Pending Approval", "reconsider", "human")
    assert repo.list_actions("Pending Approval").shape[0] == 1


def test_messages_and_delete_cascade(repo):
    c = cid(repo)
    m = repo.save_message(c, "peer_invite", "Friendly", "s", "b", "Template")
    repo.update_message(m, body="edited", status="Approved")
    assert repo.list_messages(c).iloc[0].status == "Approved"
    with pytest.raises(ValueError): repo.update_message(m, status="Sent")
    repo.save_triggers(c, [{"category": "Salary Concern", "severity": "Medium", "detected_on": "2026-11-01", "evidence": "e", "recommended_action": "a"}])
    assert repo.delete_candidate(c)
    assert repo.get_candidate(c) is None and repo.get_interactions_df([c]).empty and repo.list_messages(c).empty and repo.get_triggers(c).empty


def test_prediction_history_order(seeded):
    c = seeded.latest_predictions().candidate_id.iloc[0]
    h = seeded.prediction_history(c)
    assert len(h) >= 1 and list(h.as_of) == sorted(h.as_of)


def test_sql_injection_safe(repo):
    assert repo.find_candidates_by_name("'; DROP TABLE candidates; --").empty
    assert len(repo.get_candidates_df()) == 500
