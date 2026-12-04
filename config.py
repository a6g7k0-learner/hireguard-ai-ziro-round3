"""Central configuration. No secrets are stored here: keys come from env vars or Streamlit secrets."""
from __future__ import annotations
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "datasets"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "hireguard_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
DB_PATH = Path(os.getenv("HIREGUARD_DB", str(ROOT / "hireguard.db")))

APP_VERSION = "1.0.0"
SEED = 42
AS_OF_DATE = "2026-12-01"            # "today" inside the synthetic dataset (reproducible)
DEFAULT_THRESHOLDS = {"medium": 0.30, "high": 0.60}
SILENCE_DAYS = 7                      # radio-silence trigger (configurable in Settings)
MIN_INTERACTIONS = 3                  # below this we refuse to give a risk prediction
NEGATIVE_SENTIMENT_CUTOFF = -0.35
ACTIVE_STATUS = "Pending"             # final_joining_status of candidates still in notice period
SYNTHETIC_DISCLAIMER = ("All data in this demo is synthetic (fictional people, companies and messages). "
                        "Model metrics on synthetic data do NOT establish real-world accuracy.")


def get_secret(name: str, default=None):
    """Environment variable first, then Streamlit secrets. Never hard-code credentials."""
    v = os.getenv(name)
    if v:
        return v
    try:
        import streamlit as st
        return st.secrets.get(name, default)
    except Exception:
        return default
