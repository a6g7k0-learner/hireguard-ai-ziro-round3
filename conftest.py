import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import pytest
import config
from data.generate_dataset import generate
from database.repository import Repository
from ml.train_model import train
from ml.predict import Predictor
from core.risk_engine import backfill_history


@pytest.fixture(scope="session")
def small_data():
    return generate(n=500, seed=7)


@pytest.fixture(scope="session")
def trained(small_data, tmp_path_factory):
    d = tmp_path_factory.mktemp("model")
    c, i = small_data
    meta = train(c, i, model_path=d / "m.joblib", metadata_path=d / "meta.json")
    return meta, d


@pytest.fixture(scope="session")
def predictor(trained):
    return Predictor.load(trained[1] / "m.joblib")


@pytest.fixture()
def repo(small_data, tmp_path):
    r = Repository(tmp_path / "t.db")
    r.replace_data(*small_data)
    return r


@pytest.fixture()
def seeded(repo, predictor):
    backfill_history(repo, predictor, offsets=(7, 0))
    return repo
