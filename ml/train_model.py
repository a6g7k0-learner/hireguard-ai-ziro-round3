"""Train + evaluate LR baseline vs RandomForest vs GradientBoosting. Metrics are computed, never hard-coded."""
from __future__ import annotations
import hashlib
import json
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
import config
from ml.data_preprocessing import make_pipeline
from ml.feature_engineering import FEATURE_COLS, FORBIDDEN, LABELS, build_features

assert not (set(FEATURE_COLS) & FORBIDDEN), "target leakage in feature list"


def _models(seed):
    return {"LogisticRegression (baseline)": LogisticRegression(max_iter=2000),
            "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=seed, n_jobs=-1),
            "GradientBoosting": GradientBoostingClassifier(random_state=seed)}


def _metrics(y, p, t):
    pred = (p >= t).astype(int)
    return {"threshold": float(t), "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist()}


def _downsample(*arrs, k=120):
    idx = np.unique(np.linspace(0, len(arrs[0]) - 1, min(k, len(arrs[0]))).astype(int))
    return [np.asarray(a)[idx].round(4).tolist() for a in arrs]


def training_frame(cands: pd.DataFrame, inters: pd.DataFrame):
    resolved = cands[cands["final_joining_status"].isin(["Joined", "Did Not Join"])]
    X = build_features(resolved, inters)
    X = X[X["n_interactions"] >= config.MIN_INTERACTIONS]
    y = (resolved.set_index("candidate_id").loc[X.index, "final_joining_status"] == "Did Not Join").astype(int)
    return X[FEATURE_COLS], y


def train(cands: pd.DataFrame, inters: pd.DataFrame, model_path=None, metadata_path=None, save=True, seed=config.SEED) -> dict:
    model_path, metadata_path = model_path or config.MODEL_PATH, metadata_path or config.METADATA_PATH
    X, y = training_frame(cands, inters)
    if len(X) < 50 or y.nunique() < 2:
        raise ValueError(f"Not enough labelled data to train (rows={len(X)}, classes={y.nunique()}).")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    comparison, fitted = {}, {}
    for name, m in _models(seed).items():
        pipe = make_pipeline(m)
        comparison[name] = {"cv_roc_auc_mean": float(cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="roc_auc").mean())}
    best = max(comparison, key=lambda k: comparison[k]["cv_roc_auc_mean"])
    pipe = make_pipeline(_models(seed)[best])
    # threshold chosen on out-of-fold TRAIN predictions (test set untouched). F2 favours dropout recall.
    oof = cross_val_predict(pipe, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
    grid = np.arange(0.20, 0.71, 0.01)
    f2 = [(5 * precision_score(ytr, oof >= t, zero_division=0) * recall_score(ytr, oof >= t)) /
          max(4 * precision_score(ytr, oof >= t, zero_division=0) + recall_score(ytr, oof >= t), 1e-9) for t in grid]
    thr = float(grid[int(np.argmax(f2))])
    pipe.fit(Xtr, ytr)
    p_te = pipe.predict_proba(Xte)[:, 1]
    # test metrics for every candidate model (fit on same split) for transparency
    for name, m in _models(seed).items():
        pp = make_pipeline(m).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        comparison[name].update({"test_roc_auc": float(roc_auc_score(yte, pp)), "test_pr_auc": float(average_precision_score(yte, pp))})
    fpr, tpr, _ = roc_curve(yte, p_te)
    pr, rc, _ = precision_recall_curve(yte, p_te)
    imp = permutation_importance(pipe, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=seed)
    importance = sorted([{"feature": f, "label": LABELS[f], "importance": float(v)} for f, v in zip(FEATURE_COLS, imp.importances_mean)],
                        key=lambda d: -d["importance"])
    fit_all = make_pipeline(_models(seed)[best]).fit(X, y)      # final model refit on all labelled rows
    stamp = datetime.now().strftime("%Y%m%d")
    h = hashlib.sha1(pd.util.hash_pandas_object(X, index=True).values.tobytes()).hexdigest()[:8]
    version = f"{best.split()[0]}-{stamp}-{h}"
    meta = {"model_version": version, "model_name": best, "trained_at": datetime.now().isoformat(timespec="seconds"),
            "n_train": int(len(Xtr)), "n_test": int(len(Xte)), "dropout_rate": float(y.mean()), "threshold": thr,
            "threshold_rationale": "Chosen on out-of-fold training predictions to maximise F2 (recall weighted 2x precision): a missed dropout "
                                   "costs more than an unnecessary recruiter call. Class imbalance is mild (~29% positives), so no resampling or "
                                   "class weights are used – this keeps probabilities interpretable for the Low/Medium/High bands.",
            "metrics_at_selected_threshold": _metrics(yte, p_te, thr), "metrics_at_0.5": _metrics(yte, p_te, 0.5),
            "model_comparison": comparison, "roc_curve": {"fpr": _downsample(fpr)[0], "tpr": _downsample(tpr)[0]},
            "pr_curve": {"precision": _downsample(pr)[0], "recall": _downsample(rc)[0]}, "feature_importance": importance,
            "features": FEATURE_COLS, "excluded_for_leakage": sorted(FORBIDDEN),
            "disclaimer": config.SYNTHETIC_DISCLAIMER + " Held-out metrics reflect how well the model recovers relationships that were built into the generator."}
    bundle = {"pipeline": fit_all, "threshold": thr, "version": version, "model_name": best,
              "medians": {c: float(X[c].median()) for c in FEATURE_COLS if c != "department"},
              "dept_mode": X["department"].mode().iat[0]}
    if save:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, model_path)
        metadata_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    meta["_bundle"] = bundle
    return meta


if __name__ == "__main__":
    c = pd.read_csv(config.DATASET_DIR / "candidates_1000.csv")
    i = pd.read_csv(config.DATASET_DIR / "interaction_logs.csv")
    m = train(c, i)
    print(m["model_version"], {k: round(v, 3) for k, v in m["metrics_at_selected_threshold"].items() if k != "confusion_matrix"})
    print(m["model_comparison"])
