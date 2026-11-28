import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.config import load_config
from src.train import build_metadata, build_model

CATEGORIES = {
    "workclass": ["Private", "Self-emp-not-inc", "State-gov"],
    "marital_status": ["Married-civ-spouse", "Never-married", "Divorced"],
    "occupation": ["Exec-managerial", "Adm-clerical", "Craft-repair"],
    "relationship": ["Husband", "Wife", "Not-in-family", "Own-child"],
    "native_country": ["United-States", "Mexico", "India"],
}


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {
            "age": rng.integers(17, 90, n),
            "education_num": rng.integers(1, 17, n),
            "capital_gain": rng.integers(0, 5000, n),
            "capital_loss": rng.integers(0, 500, n),
            "hours_per_week": rng.integers(1, 99, n),
            **{col: rng.choice(values, n) for col, values in CATEGORIES.items()},
        }
    )
    df["income"] = (df["education_num"] + rng.normal(0, 3, n) > 10).astype(int)
    return df


@pytest.fixture
def client(synthetic_df, tmp_path, monkeypatch):
    cfg = load_config()
    model_type = cfg["model"]["type"]
    features = cfg["features"]["numeric"] + cfg["features"]["categorical"]

    model = build_model(cfg, model_type).fit(synthetic_df[features], synthetic_df["income"])
    model_path, metadata_path = tmp_path / "model.joblib", tmp_path / "metadata.json"
    joblib.dump(model, model_path)
    metadata_path.write_text(json.dumps(build_metadata(synthetic_df, cfg, model_type, {})))

    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("METADATA_PATH", str(metadata_path))

    from src.api.main import app

    with TestClient(app) as c:
        yield c
