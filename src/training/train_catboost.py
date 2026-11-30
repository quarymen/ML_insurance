from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import mlflow
import mlflow.catboost
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from mlflow.models import infer_signature
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.training.train import calculate_metrics, load_config, load_split, resolve_project_path

logger = logging.getLogger(__name__)


def feature_columns(config: dict[str, Any]) -> list[str]:
    data_config = config["data"]
    return data_config["numeric_columns"] + data_config["categorical_columns"]


def prepare_features(frame: pd.DataFrame, categorical_columns: list[str]) -> pd.DataFrame:
    prepared = frame.copy()
    for column in categorical_columns:
        prepared[column] = prepared[column].fillna("__missing__").astype(str)
    return prepared


def stratified_sample(
    frame: pd.DataFrame,
    target_column: str,
    max_rows: int | None,
    seed: int,
) -> pd.DataFrame:
    if max_rows is None or len(frame) <= int(max_rows):
        return frame.reset_index(drop=True)
    sample, _ = train_test_split(
        frame,
        train_size=int(max_rows),
        random_state=seed,
        stratify=frame[target_column],
    )
    return sample.reset_index(drop=True)


def base_model_params(config: dict[str, Any]) -> dict[str, Any]:
    model_config = config["model"]
    params = {
        "iterations": int(model_config["iterations"]),
        "loss_function": model_config["loss_function"],
        "eval_metric": model_config["eval_metric"],
        "random_seed": int(model_config["random_seed"]),
        "thread_count": int(model_config["thread_count"]),
        "allow_writing_files": False,
        "verbose": False,
    }
    for gpu_param in ("task_type", "devices", "gpu_ram_part"):
        if gpu_param in model_config:
            params[gpu_param] = model_config[gpu_param]
    return params


def selection_score(mean_logloss: float, std_logloss: float, stability_weight: float) -> float:
    return float(mean_logloss + stability_weight * std_logloss)


def cross_validate_params(
    X: pd.DataFrame,
    y: pd.Series,
    categorical_columns: list[str],
    params: dict[str, Any],
    folds: int,
    seed: int,
    early_stopping_rounds: int,
) -> dict[str, Any]:
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    fold_logloss: list[float] = []
    best_iterations: list[int] = []

    for fold_number, (train_indices, validation_indices) in enumerate(
        splitter.split(X, y), start=1
    ):
        X_train, X_validation = X.iloc[train_indices], X.iloc[validation_indices]
        y_train, y_validation = y.iloc[train_indices], y.iloc[validation_indices]
        model = CatBoostClassifier(**params)
        model.fit(
            X_train,
            y_train,
            cat_features=categorical_columns,
            eval_set=(X_validation, y_validation),
            early_stopping_rounds=early_stopping_rounds,
            use_best_model=True,
        )
        probabilities = model.predict_proba(X_validation)[:, 1]
        score = float(log_loss(y_validation, probabilities))
        fold_logloss.append(score)
        best_iterations.append(int(model.get_best_iteration()) + 1)
        logger.info("Fold %d/%d: logloss=%.6f", fold_number, folds, score)

    return {
        "fold_logloss": fold_logloss,
        "mean_logloss": float(np.mean(fold_logloss)),
        "std_logloss": float(np.std(fold_logloss)),
        "mean_best_iteration": int(round(np.mean(best_iterations))),
    }


def suggest_params(trial: optuna.Trial, config: dict[str, Any]) -> dict[str, Any]:
    space = config["tuning"]["search_space"]
    params = base_model_params(config)
    params.update(
        {
            "depth": trial.suggest_int("depth", int(space["depth"][0]), int(space["depth"][1])),
            "learning_rate": trial.suggest_float(
                "learning_rate",
                float(space["learning_rate"][0]),
                float(space["learning_rate"][1]),
                log=True,
            ),
            "l2_leaf_reg": trial.suggest_float(
                "l2_leaf_reg",
                float(space["l2_leaf_reg"][0]),
                float(space["l2_leaf_reg"][1]),
                log=True,
            ),
            "random_strength": trial.suggest_float(
                "random_strength",
                float(space["random_strength"][0]),
                float(space["random_strength"][1]),
                log=True,
            ),
            "bagging_temperature": trial.suggest_float(
                "bagging_temperature",
                float(space["bagging_temperature"][0]),
                float(space["bagging_temperature"][1]),
            ),
            "border_count": trial.suggest_categorical("border_count", space["border_count"]),
        }
    )
    return params


def load_training_data(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = feature_columns(config) + [config["data"]["target_column"]]
    return (
        load_split(config["data"]["train_path"], columns),
        load_split(config["data"]["validation_path"], columns),
    )


def log_final_model(
    model: CatBoostClassifier,
    X_validation: pd.DataFrame,
    metrics: dict[str, float],
    config: dict[str, Any],
    run_id: str,
) -> Path:
    input_example = X_validation.head(min(5, len(X_validation)))
    signature = infer_signature(input_example, model.predict(input_example))
    mlflow.catboost.log_model(
        cb_model=model,
        name="model",
        signature=signature,
        input_example=input_example,
    )

    model_path = resolve_project_path(config["artifacts"]["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(model_path)
    mlflow.log_artifact(str(model_path), artifact_path="bundle")

    metadata_path = model_path.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "threshold": float(config["model"]["threshold"]),
                "features": feature_columns(config),
                "categorical_features": config["data"]["categorical_columns"],
                "metrics": metrics,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    mlflow.log_artifact(str(metadata_path), artifact_path="bundle")

    importance = pd.DataFrame(
        {
            "feature": model.feature_names_,
            "importance": model.get_feature_importance(),
        }
    ).sort_values("importance", ascending=False)
    with TemporaryDirectory() as directory:
        importance_path = Path(directory) / "feature_importance.csv"
        importance.to_csv(importance_path, index=False)
        mlflow.log_artifact(str(importance_path), artifact_path="reports")
    return model_path


def fit_and_evaluate(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    params: dict[str, Any],
    config: dict[str, Any],
) -> tuple[CatBoostClassifier, dict[str, float]]:
    columns = feature_columns(config)
    target = config["data"]["target_column"]
    categorical = config["data"]["categorical_columns"]
    X_train = prepare_features(train_frame[columns], categorical)
    X_validation = prepare_features(validation_frame[columns], categorical)
    y_train = train_frame[target]
    y_validation = validation_frame[target]
    model = CatBoostClassifier(**params)
    model.fit(
        X_train,
        y_train,
        cat_features=categorical,
        eval_set=(X_validation, y_validation),
        early_stopping_rounds=int(config["model"]["early_stopping_rounds"]),
        use_best_model=True,
    )
    probabilities = model.predict_proba(X_validation)[:, 1]
    metrics = calculate_metrics(
        y_validation, probabilities, float(config["model"]["threshold"])
    )
    metrics["train_positive_rate"] = float(y_train.mean())
    metrics["validation_positive_rate"] = float(y_validation.mean())
    metrics["best_iteration"] = float(model.get_best_iteration() + 1)
    return model, metrics


def configure_mlflow(config: dict[str, Any]) -> None:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", config["mlflow"]["tracking_uri"])
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config["mlflow"]["experiment_name"])


def run_baseline(config: dict[str, Any]) -> str:
    configure_mlflow(config)
    train_frame, validation_frame = load_training_data(config)
    seed = int(config["model"]["random_seed"])
    train_frame = stratified_sample(
        train_frame, config["data"]["target_column"], config["data"]["baseline_max_rows"], seed
    )
    params = base_model_params(config)

    with mlflow.start_run(run_name="catboost-baseline") as run:
        mlflow.set_tags({"model": "catboost", "stage": "baseline"})
        mlflow.log_params(params)
        mlflow.log_param("train_rows", len(train_frame))
        model, metrics = fit_and_evaluate(train_frame, validation_frame, params, config)
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(config["_config_path"], artifact_path="config")
        prepared_validation = prepare_features(
            validation_frame[feature_columns(config)], config["data"]["categorical_columns"]
        )
        log_final_model(model, prepared_validation, metrics, config, run.info.run_id)
        run_id = run.info.run_id
    logger.info("CatBoost baseline завершён. run_id=%s", run_id)
    return run_id


def run_tuning(config: dict[str, Any]) -> str:
    configure_mlflow(config)
    train_frame, validation_frame = load_training_data(config)
    target = config["data"]["target_column"]
    seed = int(config["model"]["random_seed"])
    tuning_config = config["tuning"]
    tuning_frame = stratified_sample(
        train_frame, target, config["data"]["tuning_max_rows"], seed
    )
    columns = feature_columns(config)
    categorical = config["data"]["categorical_columns"]
    X = prepare_features(tuning_frame[columns], categorical)
    y = tuning_frame[target].reset_index(drop=True)
    stability_weight = float(tuning_config["stability_weight"])

    with mlflow.start_run(run_name="catboost-tuning") as parent_run:
        mlflow.set_tags({"model": "catboost", "stage": "tuning"})
        mlflow.log_params(
            {
                "folds": int(tuning_config["folds"]),
                "n_trials": int(tuning_config["n_trials"]),
                "stability_weight": stability_weight,
                "tuning_rows": len(tuning_frame),
                "selection_metric": "mean_logloss + stability_weight * std_logloss",
            }
        )

        def objective(trial: optuna.Trial) -> float:
            params = suggest_params(trial, config)
            with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
                mlflow.log_params(params)
                result = cross_validate_params(
                    X=X,
                    y=y,
                    categorical_columns=categorical,
                    params=params,
                    folds=int(tuning_config["folds"]),
                    seed=seed,
                    early_stopping_rounds=int(config["model"]["early_stopping_rounds"]),
                )
                score = selection_score(
                    result["mean_logloss"], result["std_logloss"], stability_weight
                )
                mlflow.log_metrics(
                    {
                        "cv_mean_logloss": result["mean_logloss"],
                        "cv_std_logloss": result["std_logloss"],
                        "cv_selection_score": score,
                        "cv_mean_best_iteration": result["mean_best_iteration"],
                        **{
                            f"fold_{index}_logloss": value
                            for index, value in enumerate(result["fold_logloss"], start=1)
                        },
                    }
                )
                trial.set_user_attr("mean_logloss", result["mean_logloss"])
                trial.set_user_attr("std_logloss", result["std_logloss"])
                trial.set_user_attr("mean_best_iteration", result["mean_best_iteration"])
                return score

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=seed),
        )
        study.optimize(
            objective,
            n_trials=int(tuning_config["n_trials"]),
            timeout=tuning_config.get("timeout_seconds"),
        )
        best_trial = study.best_trial
        best_params = base_model_params(config) | best_trial.params
        best_params["iterations"] = int(best_trial.user_attrs["mean_best_iteration"])
        mlflow.log_params({f"best_{key}": value for key, value in best_trial.params.items()})
        mlflow.log_metrics(
            {
                "best_cv_mean_logloss": best_trial.user_attrs["mean_logloss"],
                "best_cv_std_logloss": best_trial.user_attrs["std_logloss"],
                "best_cv_selection_score": best_trial.value,
            }
        )

        final_train = stratified_sample(
            train_frame, target, config["data"]["baseline_max_rows"], seed
        )
        model, metrics = fit_and_evaluate(final_train, validation_frame, best_params, config)
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(config["_config_path"], artifact_path="config")
        prepared_validation = prepare_features(validation_frame[columns], categorical)
        log_final_model(model, prepared_validation, metrics, config, parent_run.info.run_id)
        run_id = parent_run.info.run_id
    logger.info("CatBoost tuning завершён. run_id=%s", run_id)
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or tune CatBoost with MLflow tracking")
    parser.add_argument("--config", default="configs/catboost.yaml")
    parser.add_argument("--mode", choices=("baseline", "tune"), default="baseline")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config)
    if args.mode == "baseline":
        run_baseline(config)
    else:
        run_tuning(config)


if __name__ == "__main__":
    main()
