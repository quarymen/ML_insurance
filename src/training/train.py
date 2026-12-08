from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    config["_config_path"] = str(path)
    return config


def resolve_project_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_split(path: str | Path, columns: list[str]) -> pd.DataFrame:
    resolved_path = resolve_project_path(path)
    if not resolved_path.exists():
        raise FileNotFoundError(
            f"Не найден файл {resolved_path}. Сначала запустите: "
            "python -m src.data.split"
        )
    return pd.read_csv(resolved_path, usecols=columns)


def build_pipeline(config: dict[str, Any]) -> Pipeline:
    data_config = config["data"]
    model_config = config["model"]
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, data_config["numeric_columns"]),
            ("categorical", categorical_pipeline, data_config["categorical_columns"]),
        ]
    )
    if model_config.get("type") == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=model_config["n_estimators"],
            random_state=model_config["random_state"],
            n_jobs=model_config["n_jobs"],
        )
    else:
        classifier = LogisticRegression(
            C=float(model_config["C"]),
            max_iter=int(model_config["max_iter"]),
            solver=model_config["solver"],
            random_state=int(model_config["random_state"]),
        )
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", classifier)])


def calculate_metrics(y_true: pd.Series, probabilities, threshold: float) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(int)
    return {
        "validation_average_precision": float(average_precision_score(y_true, probabilities)),
        "validation_roc_auc": float(roc_auc_score(y_true, probabilities)),
        "validation_log_loss": float(log_loss(y_true, probabilities)),
        "validation_brier_score": float(brier_score_loss(y_true, probabilities)),
        "validation_precision": float(precision_score(y_true, predictions, zero_division=0)),
        "validation_recall": float(recall_score(y_true, predictions, zero_division=0)),
        "validation_f1": float(f1_score(y_true, predictions, zero_division=0)),
    }


def train(config: dict[str, Any]) -> tuple[Pipeline, dict[str, float], str]:
    data_config = config["data"]
    model_config = config["model"]
    mlflow_config = config["mlflow"]
    feature_columns = data_config["numeric_columns"] + data_config["categorical_columns"]
    required_columns = feature_columns + [data_config["target_column"]]

    train_frame = load_split(data_config["train_path"], required_columns)
    validation_frame = load_split(data_config["validation_path"], required_columns)
    target_column = data_config["target_column"]
    limit = data_config.get("baseline_max_rows")
    if limit is not None and len(train_frame) > limit:
        train_frame, _ = train_test_split(
            train_frame, train_size=limit, stratify=train_frame[target_column],
            random_state=model_config["random_state"],
        )
    X_train, y_train = train_frame[feature_columns], train_frame[target_column]
    X_validation = validation_frame[feature_columns]
    y_validation = validation_frame[target_column]

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", mlflow_config["tracking_uri"])
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(mlflow_config["experiment_name"])
    pipeline = build_pipeline(config)

    with mlflow.start_run(run_name=mlflow_config.get("run_name")) as run:
        mlflow.log_params(
            {
                "model_type": model_config["type"],
                **{k: v for k, v in model_config.items() if k != "type"},
                "train_rows": len(train_frame),
                "validation_rows": len(validation_frame),
            }
        )
        mlflow.set_tags({"pipeline": "baseline", "task": "binary-classification"})
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_validation)[:, 1]
        metrics = calculate_metrics(
            y_validation, probabilities, float(model_config["threshold"])
        )
        metrics["train_positive_rate"] = float(y_train.mean())
        metrics["validation_positive_rate"] = float(y_validation.mean())
        mlflow.log_metrics(metrics)

        input_example = X_validation.head(min(5, len(X_validation)))
        signature = infer_signature(input_example, pipeline.predict_proba(input_example))
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            pyfunc_predict_fn="predict_proba",
            signature=signature,
            input_example=input_example,
        )
        mlflow.log_artifact(config["_config_path"], artifact_path="config")

        bundle_path = resolve_project_path(config["artifacts"]["bundle_path"])
        bundle_path.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "pipeline": pipeline,
            "threshold": float(model_config["threshold"]),
            "features": feature_columns,
            "model_version": run.info.run_id,
            "metrics": metrics,
        }
        joblib.dump(bundle, bundle_path)
        mlflow.log_artifact(str(bundle_path), artifact_path="bundle")

        metadata_path = bundle_path.with_suffix(".json")
        metadata_path.write_text(
            json.dumps(
                {
                    "run_id": run.info.run_id,
                    "experiment_name": mlflow_config["experiment_name"],
                    "tracking_uri": tracking_uri,
                    "metrics": metrics,
                    "features": feature_columns,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        mlflow.log_artifact(str(metadata_path), artifact_path="bundle")
        run_id = run.info.run_id

    logger.info("Обучение завершено. MLflow run_id=%s", run_id)
    logger.info("Model bundle: %s", bundle_path)
    return pipeline, metrics, run_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline model and log it to MLflow")
    parser.add_argument("--config", default="configs/train.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    _, metrics, run_id = train(load_config(args.config))
    logger.info("Validation metrics: %s", json.dumps(metrics, indent=2))
    logger.info("MLflow run_id=%s", run_id)


if __name__ == "__main__":
    main()
