import numpy as np, pandas as pd
from data.generate_dataset import generate
from data.validate_data import validate_candidates, validate_interactions, propose_cleaning


def test_generation_reproducible_and_unique(small_data):
    c, i = small_data
    c2, i2 = generate(n=500, seed=7)
    assert c.equals(c2) and i.equals(i2)
    assert c.candidate_id.is_unique and i.interaction_id.is_unique and len(c) == 500


def test_fk_and_date_consistency(small_data):
    c, i = small_data
    assert set(i.candidate_id) <= set(c.candidate_id)
    assert (pd.to_datetime(c.expected_joining_date) > pd.to_datetime(c.offer_acceptance_date)).all()
    m = i.merge(c[["candidate_id", "offer_acceptance_date", "snapshot_date"]], on="candidate_id")
    ts = pd.to_datetime(m.timestamp)
    assert (ts.dt.normalize() >= pd.to_datetime(m.offer_acceptance_date)).all()
    assert (ts <= pd.to_datetime(m.snapshot_date) + pd.Timedelta(hours=24)).all()


def test_labels_follow_behaviour(small_data):
    c, i = small_data
    res = c[c.final_joining_status != "Pending"].set_index("candidate_id")
    comp = set(i[i.competing_offer_mentioned.astype(bool)].candidate_id)
    with_c = res[res.index.isin(comp)].flight_risk_label.mean()
    without = res[~res.index.isin(comp)].flight_risk_label.mean()
    assert with_c > without + 0.15


def test_no_real_pii(small_data):
    c, _ = small_data
    assert c.email.str.endswith("@example.com").all() and c.phone.str.startswith("+91 00000").all()


def test_validation_clean_data_passes(small_data):
    c, i = small_data
    assert validate_candidates(c)["valid"] and validate_interactions(i, c)["valid"]


def test_validation_detects_problems(small_data):
    c, i = small_data
    bad = c.head(10).copy()
    bad.loc[bad.index[0], "candidate_name"] = None
    bad.loc[bad.index[1], "candidate_id"] = bad.iloc[2]["candidate_id"]
    bad.loc[bad.index[3], "offer_acceptance_date"] = "not-a-date"
    bad.loc[bad.index[4], "current_ctc_lpa"] = -5
    bad.loc[bad.index[5], "expected_joining_date"] = "2000-01-01"
    checks = {x["check"] for x in validate_candidates(bad)["issues"]}
    assert {"missing_values", "duplicate_candidate_id", "invalid_date", "negative_value", "date_order"} <= checks
    bi = i.head(5).copy()
    bi.loc[bi.index[0], "candidate_id"] = "CAND-9999"
    assert any(x["check"] == "orphan_candidate_id" for x in validate_interactions(bi, c)["issues"])


def test_validation_empty_and_missing_columns(small_data):
    c, _ = small_data
    assert not validate_candidates(pd.DataFrame())["valid"]
    assert not validate_candidates(c.drop(columns=["role"]))["valid"]
    assert not validate_interactions(pd.DataFrame(), c)["valid"]


def test_cleaning_never_silently_drops(small_data):
    c, _ = small_data
    d = pd.concat([c.head(5), c.head(1)])
    out, log = propose_cleaning(d, "candidate_id")
    assert len(out) == 5 and (log.action == "remove exact duplicate row").sum() == 1
    d2 = c.head(3).copy(); d2.loc[d2.index[0], "candidate_name"] = "  Padded  "
    out2, log2 = propose_cleaning(d2, "candidate_id")
    assert len(out2) == 3 and out2.iloc[0].candidate_name == "Padded" and len(log2) == 1
