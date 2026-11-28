"""Train, evaluate, and log a model to MLflow using settings from config.yaml."""

import argparse
import json
import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import load_config
from src.data.ingest import load_data
from src.features import build_preprocessor

MODELS = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
}
LABELS = {"0": "<=50K", "1": ">50K"}


def split_data(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    target, seed, s = cfg["data"]["target"], cfg["seed"], cfg["split"]
    train_val, test = train_test_split(
        df, test_size=s["test_size"], random_state=seed,
        stratify=df[target] if s["stratify"] else None,
    )
    # val_size is a fraction of the full dataset, so rescale it to the remaining rows.
    train, val = train_test_split(
        train_val, test_size=s["val_size"] / (1 - s["test_size"]), random_state=seed,
        stratify=train_val[target] if s["stratify"] else None,
    )
    return train, val, test


def build_model(cfg: dict, model_type: str) -> Pipeline:
    params = cfg["model"]["params"].get(model_type) or {}
    feats = cfg["features"]
    return Pipeline(
        [
            ("preprocess", build_preprocessor(feats["numeric"], feats["categorical"])),
            ("model", MODELS[model_type](random_state=cfg["seed"], **params)),
        ]
    )


def evaluate(model: Pipeline, X: pd.DataFrame, y: pd.Series, prefix: str):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    metrics = {
        f"{prefix}_accuracy": accuracy_score(y, pred),
        f"{prefix}_precision": precision_score(y, pred, zero_division=0),
        f"{prefix}_recall": recall_score(y, pred, zero_division=0),
        f"{prefix}_f1": f1_score(y, pred, zero_division=0),
        f"{prefix}_roc_auc": roc_auc_score(y, proba),
    }
    return metrics, pred


def group_metrics(groups: pd.DataFrame, y_true: pd.Series, y_pred) -> dict:
    """Selection rate (share predicted >50K) and recall for each value of each sensitive column."""
    frame = groups.assign(y_true=y_true.to_numpy(), y_pred=y_pred)
    metrics = {}
    for col in groups.columns:
        for value, sub in frame.groupby(col):
            key = f"fairness/{col}_{value}".replace(" ", "_")
            metrics[f"{key}/selection_rate"] = float(sub["y_pred"].mean())
            positives = sub[sub["y_true"] == 1]
            if len(positives):
                metrics[f"{key}/recall"] = float(positives["y_pred"].mean())
    return metrics


def save_plots(model: Pipeline, X: pd.DataFrame, y: pd.Series, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(model, X, y, display_labels=list(LABELS.values()), ax=ax)
    ax.set_title("Test confusion matrix")
    fig.savefig(out_dir / "confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_estimator(model, X, y, ax=ax)
    ax.set_title("Test ROC curve")
    fig.savefig(out_dir / "roc_curve.png", bbox_inches="tight")
    plt.close(fig)


def build_metadata(train: pd.DataFrame, cfg: dict, model_type: str, test_metrics: dict) -> dict:
    """Feature ranges/options from the training data, used by the API and front end."""
    feats = cfg["features"]
    return {
        "model_type": model_type,
        "target": cfg["data"]["target"],
        "labels": LABELS,
        "numeric": {
            c: {"min": int(train[c].min()), "max": int(train[c].max()), "default": int(train[c].median())}
            for c in feats["numeric"]
        },
        "categorical": {
            c: {"options": sorted(train[c].unique().tolist()), "default": train[c].mode()[0]}
            for c in feats["categorical"]
        },
        "test_metrics": {k: round(float(v), 4) for k, v in test_metrics.items()},
    }


def tracking_uri(cfg: dict) -> str:
    uri = os.environ.get("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"])
    return uri if "://" in uri else Path(uri).resolve().as_uri()


def main(config_path: str | None = None, model_type: str | None = None) -> None:
    cfg = load_config(config_path)
    model_type = model_type or cfg["model"]["type"]
    target = cfg["data"]["target"]
    features = cfg["features"]["numeric"] + cfg["features"]["categorical"]

    df = load_data(cfg)
    train, val, test = split_data(df, cfg)
    model = build_model(cfg, model_type)

    mlflow.set_tracking_uri(tracking_uri(cfg))
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    with mlflow.start_run(run_name=model_type):
        model_params = cfg["model"]["params"].get(model_type) or {}
        mlflow.log_params(
            {
                "model_type": model_type,
                "seed": cfg["seed"],
                "data_source": cfg["data"]["source"],
                "test_size": cfg["split"]["test_size"],
                "val_size": cfg["split"]["val_size"],
                "n_train": len(train),
                "n_val": len(val),
                "n_test": len(test),
                "features": ",".join(features),
                **{f"model__{k}": v for k, v in model_params.items()},
            }
        )

        model.fit(train[features], train[target])

        val_metrics, _ = evaluate(model, val[features], val[target], "val")
        test_metrics, test_pred = evaluate(model, test[features], test[target], "test")
        mlflow.log_metrics(val_metrics | test_metrics)
        mlflow.log_metrics(group_metrics(test[cfg["fairness"]["group_columns"]], test[target], test_pred))

        plots_dir = Path(cfg["artifacts"]["plots_dir"])
        save_plots(model, test[features], test[target], plots_dir)
        mlflow.log_artifacts(str(plots_dir), artifact_path="plots")

        mlflow.sklearn.log_model(model, artifact_path="model", input_example=train[features].head(3))

        model_path = Path(cfg["artifacts"]["model_path"])
        metadata_path = Path(cfg["artifacts"]["metadata_path"])
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)
        metadata_path.write_text(json.dumps(build_metadata(train, cfg, model_type, test_metrics), indent=2))
        mlflow.log_artifact(str(metadata_path))

        run_id = mlflow.active_run().info.run_id

    print(f"Run {run_id} ({model_type})")
    for name, value in (val_metrics | test_metrics).items():
        print(f"  {name:<16} {value:.4f}")
    print(f"Saved model to {model_path} and metadata to {metadata_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--model-type", choices=list(MODELS), default=None,
                        help="override model.type from config.yaml")
    args = parser.parse_args()
    main(args.config, args.model_type)
