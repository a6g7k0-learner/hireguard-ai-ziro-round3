"""Bootstrap: datasets -> database -> model -> prediction history. Idempotent; safe to call on every cold start."""
from __future__ import annotations
import pandas as pd
import config
from database.repository import Repository
from ml.predict import Predictor
from core.risk_engine import backfill_history


def bootstrap(db_path=None, dataset_dir=None):
    dataset_dir = dataset_dir or config.DATASET_DIR
    cpath, ipath = dataset_dir / "candidates_1000.csv", dataset_dir / "interaction_logs.csv"
    if not (cpath.exists() and ipath.exists()):
        from data.generate_dataset import write_datasets
        write_datasets(dataset_dir)
    repo = Repository(db_path)
    if repo.is_empty():
        repo.replace_data(pd.read_csv(cpath), pd.read_csv(ipath))
    predictor = Predictor.ensure_model(repo.get_candidates_df(), repo.get_interactions_df())
    if not repo.has_predictions():
        backfill_history(repo, predictor)
    return repo, predictor
