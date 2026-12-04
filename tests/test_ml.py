import json
import pandas as pd, pytest
import config
from ml.feature_engineering import FEATURE_COLS, FORBIDDEN, build_features
from ml.predict import Predictor, ModelNotFoundError
from core.risk_engine import classify, assess, sufficiency


def test_no_target_leakage_in_features():
    assert not (set(FEATURE_COLS) & FORBIDDEN)


def test_training_outputs_real_metrics(trained):
    meta, d = trained
    m = meta["metrics_at_selected_threshold"]
    assert (d / "m.joblib").exists() and json.loads((d / "meta.json").read_text())["model_version"] == meta["model_version"]
    for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "confusion_matrix"):
        assert k in m
    assert m["roc_auc"] > 0.65 and sum(map(sum, m["confusion_matrix"])) == meta["n_test"]
    assert {"LogisticRegression (baseline)", "RandomForest", "GradientBoosting"} == set(meta["model_comparison"])


def test_prediction_range_and_explanations(predictor, small_data):
    c, i = small_data
    X = build_features(c.head(30), i)
    X = X[X.n_interactions >= 3]
    p = predictor.predict_proba(X)
    assert ((p >= 0) & (p <= 1)).all()
    d = predictor.explain_batch(X)
    assert d.shape == (len(X), len(FEATURE_COLS))


def test_missing_model_raises_clear_error(tmp_path):
    with pytest.raises(ModelNotFoundError):
        Predictor.load(tmp_path / "nope.joblib")


def test_ensure_model_autotrains(small_data, tmp_path):
    p = Predictor.ensure_model(*small_data, path=tmp_path / "x.joblib", metadata_path=tmp_path / "x.json")
    assert (tmp_path / "x.joblib").exists() and p.version


def test_training_rejects_tiny_data(small_data, tmp_path):
    from ml.train_model import train
    with pytest.raises(ValueError):
        train(small_data[0].head(10), small_data[1], save=False)


def test_classification_thresholds():
    assert classify(0.1) == "Low" and classify(0.30) == "Medium" and classify(0.6) == "High" and classify(None) == "Insufficient data"
    assert classify(0.5, {"medium": 0.2, "high": 0.4}) == "High"


def test_candidate_without_interactions_gets_no_prediction(repo, predictor):
    cid = repo.get_candidates_df().candidate_id.iloc[0]
    from database.db_manager import transaction
    with transaction(repo.path) as con:
        con.execute("DELETE FROM interactions WHERE candidate_id=?", (cid,))
    r = assess(repo, predictor, [cid], persist=False)[0]
    assert r["probability"] is None and r["risk_category"] == "Insufficient data" and not r["data_sufficient"]
    assert not sufficiency(0)[0]


def test_empty_candidate_list(repo, predictor):
    assert assess(repo, predictor, [], persist=False) == []
