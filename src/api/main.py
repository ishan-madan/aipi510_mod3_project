"""FastAPI service exposing the trained income classifier."""

import json
import os
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import load_config

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    artifacts = load_config()["artifacts"]
    state["model"] = joblib.load(os.environ.get("MODEL_PATH", artifacts["model_path"]))
    with open(os.environ.get("METADATA_PATH", artifacts["metadata_path"])) as f:
        state["metadata"] = json.load(f)
    yield
    state.clear()


app = FastAPI(
    title="Adult Income Classifier",
    description="Predicts whether annual income exceeds $50K from 1994 US Census attributes.",
    version="1.0.0",
    lifespan=lifespan,
)


class AdultFeatures(BaseModel):
    age: int = Field(ge=17, le=100)
    workclass: str
    education_num: int = Field(ge=1, le=16, description="Years of education (1=Preschool, 13=Bachelors, 16=Doctorate)")
    marital_status: str
    occupation: str
    relationship: str
    capital_gain: int = Field(default=0, ge=0)
    capital_loss: int = Field(default=0, ge=0)
    hours_per_week: int = Field(ge=1, le=99)
    native_country: str

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "age": 42,
                    "workclass": "Private",
                    "education_num": 13,
                    "marital_status": "Married-civ-spouse",
                    "occupation": "Exec-managerial",
                    "relationship": "Husband",
                    "capital_gain": 0,
                    "capital_loss": 0,
                    "hours_per_week": 45,
                    "native_country": "United-States",
                }
            ]
        }
    }


class Prediction(BaseModel):
    prediction: int
    label: str
    probability: float = Field(description="Predicted probability of income >50K")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_type": state["metadata"]["model_type"]}


@app.get("/metadata")
def metadata() -> dict:
    return state["metadata"]


@app.post("/predict", response_model=Prediction)
def predict(features: AdultFeatures) -> Prediction:
    row = features.model_dump()
    invalid = {
        col: row[col]
        for col, spec in state["metadata"]["categorical"].items()
        if row[col] not in spec["options"]
    }
    if invalid:
        raise HTTPException(
            status_code=422,
            detail={"message": "Unknown category values; see GET /metadata for valid options", "invalid": invalid},
        )

    probability = float(state["model"].predict_proba(pd.DataFrame([row]))[0, 1])
    prediction = int(probability >= 0.5)
    return Prediction(
        prediction=prediction,
        label=state["metadata"]["labels"][str(prediction)],
        probability=round(probability, 4),
    )
