from __future__ import annotations
from datetime import datetime, timedelta
import pandas as pd
import config
from ml.feature_engineering import build_features, FEATURE_COLS
from ml.predict import Predictor

INSUFFICIENT = "Insufficient data"


def classify(p, thresholds=None) -> str:
    t = thresholds or config.DEFAULT_THRESHOLDS
    if p is None or pd.isna(p):
        return INSUFFICIENT
    return "High" if p >= t["high"] else "Medium" if p >= t["medium"] else "Low"


def sufficiency(n_interactions) -> tuple[bool, str]:
    n = int(n_interactions or 0)
    if n < config.MIN_INTERACTIONS:
        return False, f"Only {n} interaction(s) on record (minimum {config.MIN_INTERACTIONS}); no reliable prediction possible."
    return True, f"{n} interactions on record."


def assess(repo, predictor: Predictor, candidate_ids=None, as_of=None, thresholds=None, persist=True) -> list[dict]:
    """Compute (and optionally persist) risk for candidates. Probability is the model's estimated dropout probability –
    it is NOT a confidence measure. Candidates with too little data get no probability."""
    cands = repo.get_candidates_df(candidate_ids)
    if cands.empty:
        return []
    inters = repo.get_interactions_df(list(cands["candidate_id"]) if candidate_ids is not None else None)
    X = build_features(cands, inters, as_of=as_of)
    ok = X["n_interactions"] >= config.MIN_INTERACTIONS
    proba = pd.Series(float("nan"), index=X.index)
    deltas = None
    if ok.any():
        proba[ok] = predictor.predict_proba(X[ok])
        deltas = predictor.explain_batch(X[ok])
    names = cands.set_index("candidate_id")["candidate_name"].to_dict()
    results = []
    for cid, row in X.iterrows():
        suff_ok, suff_msg = sufficiency(row["n_interactions"])
        p = float(proba[cid]) if suff_ok else None
        factors = Predictor.top_factors(row[FEATURE_COLS], deltas.loc[cid]) if suff_ok and deltas is not None else []
        ref = pd.Timestamp(row["as_of"])
        res = {"candidate_id": cid, "candidate_name": names.get(cid), "probability": p, "risk_category": classify(p, thresholds),
               "predicted_dropout": None if p is None else bool(p >= predictor.threshold), "factors": factors,
               "sufficiency": suff_msg, "data_sufficient": bool(suff_ok), "model_version": predictor.version,
               "as_of": ref.strftime("%Y-%m-%d"),
               "predicted_at": (datetime.now() if as_of is None else ref).strftime("%Y-%m-%d %H:%M:%S")}
        results.append(res)
    if persist:
        repo.save_predictions(results)
    return results


def backfill_history(repo, predictor, offsets=(21, 14, 7, 0)):
    """Seed prediction history for active candidates by re-scoring them as of earlier dates."""
    cands = repo.get_candidates_df()
    active = cands[cands["final_joining_status"] == config.ACTIVE_STATUS]
    ids = list(active["candidate_id"])
    base = pd.Timestamp(config.AS_OF_DATE)
    for off in offsets:
        assess(repo, predictor, ids, as_of=base - timedelta(days=off), persist=True)
