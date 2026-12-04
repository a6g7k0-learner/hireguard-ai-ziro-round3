from __future__ import annotations
import joblib
import numpy as np
import pandas as pd
import config
from ml.feature_engineering import FEATURE_COLS, LABELS


class ModelNotFoundError(RuntimeError):
    pass


class Predictor:
    def __init__(self, bundle: dict):
        self.bundle = bundle
        self.pipe = bundle["pipeline"]
        self.version = bundle["version"]
        self.threshold = bundle["threshold"]

    @classmethod
    def load(cls, path=None) -> "Predictor":
        path = path or config.MODEL_PATH
        if not path.exists():
            raise ModelNotFoundError(f"Model file not found at {path}. Train it (python -m ml.train_model) or use ensure_model().")
        try:
            return cls(joblib.load(path))
        except Exception as e:  # incompatible sklearn version, corrupt file
            raise ModelNotFoundError(f"Model file could not be loaded ({e}). Retrain the model.") from e

    @classmethod
    def ensure_model(cls, cands: pd.DataFrame, inters: pd.DataFrame, path=None, metadata_path=None) -> "Predictor":
        try:
            return cls.load(path)
        except ModelNotFoundError:
            from ml.train_model import train
            meta = train(cands, inters, model_path=path, metadata_path=metadata_path)
            return cls(meta["_bundle"])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict_proba(X[FEATURE_COLS])[:, 1]

    def explain_batch(self, X: pd.DataFrame) -> pd.DataFrame:
        """Model-agnostic occlusion: how much does the probability fall if a feature is replaced by the training median?
        Positive value = this feature pushes risk UP for this candidate. (Association, not causation.)"""
        X = X[FEATURE_COLS].copy()
        base = self.predict_proba(X)
        out = {}
        for f in FEATURE_COLS:
            Xm = X.copy()
            Xm[f] = self.bundle["dept_mode"] if f == "department" else self.bundle["medians"][f]
            out[f] = base - self.predict_proba(Xm)
        return pd.DataFrame(out, index=X.index)

    @staticmethod
    def top_factors(feature_row: pd.Series, deltas: pd.Series, k=4) -> list[dict]:
        items = []
        for f, d in deltas.sort_values(ascending=False).items():
            if d <= 0.01:
                break
            v = feature_row.get(f)
            items.append({"feature": f, "label": LABELS[f], "value": None if pd.isna(v) else (round(float(v), 2) if not isinstance(v, str) else v),
                          "impact_pp": round(float(d) * 100, 1), "direction": "raises risk"})
            if len(items) >= k:
                break
        prot = deltas.sort_values().head(1)
        for f, d in prot.items():
            if d < -0.02:
                v = feature_row.get(f)
                items.append({"feature": f, "label": LABELS[f], "value": None if pd.isna(v) else (round(float(v), 2) if not isinstance(v, str) else v),
                              "impact_pp": round(float(d) * 100, 1), "direction": "lowers risk"})
        return items
