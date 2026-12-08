from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import lightgbm as lgb
import mlflow
import mlflow.lightgbm
import mlflow.xgboost
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from mlflow.models import infer_signature
from sklearn.metrics import average_precision_score, log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.training.train import calculate_metrics, load_config, load_split, resolve_project_path

logger = logging.getLogger(__name__)
SUPPORTED_FRAMEWORKS = ("xgboost", "lightgbm")


def feature_columns(config: dict[str, Any]) -> list[str]:
    data_config = config["data"]
    return data_config["numeric_columns"] + data_config["categorical_columns"]


def prepare_features(
    frame: pd.DataFrame,
    categorical_columns: list[str],
    category_levels: dict[str, list[str]] | None = None,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    prepared = frame.copy()
    levels = {} if category_levels is None else category_levels
    for column in categorical_columns:
        values = prepared[column].fillna("__missing__").astype(str)
        if category_levels is None:
            levels[column] = list(pd.unique(values))
        prepared[column] = pd.Categorical(values, categories=levels[column])
    return prepared, levels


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


def selection_score(mean_logloss: float, std_logloss: float, stability_weight: float) -> float:
    return float(mean_logloss + stability_weight * std_logloss)


def tuning_score(
    result: dict[str, Any], metric: str, stability_weight: float
) -> float:
    if metric == "logloss":
        return selection_score(
            result["mean_logloss"], result["std_logloss"], stability_weight
        )
    if metric == "average_precision":
        return float(
            result["mean_average_precision"]
            - stability_weight * result["std_average_precision"]
        )
    raise ValueError(f"Неподдерживаемая tuning objective_metric: {metric}")


def tuning_direction(metric: str) -> str:
    if metric == "logloss":
        return "minimize"
    if metric == "average_precision":
        return "maximize"
    raise ValueError(f"Неподдерживаемая tuning objective_metric: {metric}")


def base_model_params(config: dict[str, Any]) -> dict[str, Any]:
    model_config = config["model"]
    return {
        **model_config["fixed_params"],
        "n_estimators": int(model_config["n_estimators"]),
    }


def suggest_params(trial: optuna.Trial, config: dict[str, Any]) -> dict[str, Any]:
    params = base_model_params(config)
    for name, definition in config["tuning"]["search_space"].items():
        value_type = definition["type"]
        if value_type == "int":
            params[name] = trial.suggest_int(
                name,
                int(definition["low"]),
                int(definition["high"]),
                step=int(definition.get("step", 1)),
                log=bool(definition.get("log", False)),
            )
        elif value_type == "float":
            params[name] = trial.suggest_float(
                name,
                float(definition["low"]),
                float(definition["high"]),
                step=definition.get("step"),
                log=bool(definition.get("log", False)),
            )
        elif value_type == "categorical":
            params[name] = trial.suggest_categorical(name, definition["choices"])
        else:
            raise ValueError(f"Неизвестный тип search space для {name}: {value_type}")
    return params


def create_model(
    framework: str,
    params: dict[str, Any],
    early_stopping_rounds: int,
) -> xgb.XGBClassifier | lgb.LGBMClassifier:
    if framework == "xgboost":
        return xgb.XGBClassifier(
            **params,
            early_stopping_rounds=early_stopping_rounds,
        )
    if framework == "lightgbm":
        return lgb.LGBMClassifier(**params)
    raise ValueError(f"Неподдерживаемый framework: {framework}")


def fit_model(
    model: xgb.XGBClassifier | lgb.LGBMClassifier,
    framework: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    categorical_columns: list[str],
    early_stopping_rounds: int,
) -> None:
    if framework == "xgboost":
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_validation, y_validation)],
            verbose=False,
        )
        return
    model.fit(
        X_train,
        y_train,
        eval_X=X_validation,
        eval_y=y_validation,
        eval_metric="binary_logloss",
        categorical_feature=categorical_columns,
        callbacks=[
            lgb.early_stopping(early_stopping_rounds, verbose=False),
            lgb.log_evaluation(period=0),
        ],
    )


def best_iteration(
    model: xgb.XGBClassifier | lgb.LGBMClassifier,
    framework: str,
) -> int:
    if framework == "xgboost":
        return int(model.best_iteration) + 1
    value = int(model.best_iteration_)
    return value if value > 0 else int(model.n_estimators)


def cross_validate_params(
    framework: str,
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
    fold_average_precision: list[float] = []
    best_iterations: list[int] = []

    for fold_number, (train_indices, validation_indices) in enumerate(
        splitter.split(X, y), start=1
    ):
        X_train, X_validation = X.iloc[train_indices], X.iloc[validation_indices]
        y_train, y_validation = y.iloc[train_indices], y.iloc[validation_indices]
        model = create_model(framework, params, early_stopping_rounds)
        fit_model(
            model,
            framework,
            X_train,
            y_train,
            X_validation,
            y_validation,
            categorical_columns,
            early_stopping_rounds,
        )
        probabilities = model.predict_proba(X_validation)[:, 1]
        score = float(log_loss(y_validation, probabilities))
        average_precision = float(average_precision_score(y_validation, probabilities))
        fold_logloss.append(score)
        fold_average_precision.append(average_precision)
        best_iterations.append(best_iteration(model, framework))
        logger.info(
            "%s fold %d/%d: logloss=%.6f average_precision=%.6f",
            framework,
            fold_number,
            folds,
            score,
            average_precision,
        )

    return {
        "fold_logloss": fold_logloss,
        "mean_logloss": float(np.mean(fold_logloss)),
        "std_logloss": float(np.std(fold_logloss)),
        "fold_average_precision": fold_average_precision,
        "mean_average_precision": float(np.mean(fold_average_precision)),
        "std_average_precision": float(np.std(fold_average_precision)),
        "mean_best_iteration": max(1, int(round(np.mean(best_iterations)))),
    }


def load_training_data(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = feature_columns(config) + [config["data"]["target_column"]]
    return (
        load_split(config["data"]["train_path"], columns),
        load_split(config["data"]["validation_path"], columns),
    )


def fit_and_evaluate(
    framework: str,
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    params: dict[str, Any],
    config: dict[str, Any],
) -> tuple[xgb.XGBClassifier | lgb.LGBMClassifier, dict[str, float], pd.DataFrame]:
    columns = feature_columns(config)
    target = config["data"]["target_column"]
    categorical = config["data"]["categorical_columns"]
    X_train, levels = prepare_features(train_frame[columns], categorical)
    X_validation, _ = prepare_features(validation_frame[columns], categorical, levels)
    y_train = train_frame[target]
    y_validation = validation_frame[target]
    early_stopping_rounds = config["model"].get("early_stopping_rounds")
    model = create_model(framework, params, early_stopping_rounds)
    fit_model(
        model,
        framework,
        X_train,
        y_train,
        X_validation,
        y_validation,
        categorical,
        early_stopping_rounds,
    )
    probabilities = model.predict_proba(X_validation)[:, 1]
    metrics = calculate_metrics(
        y_validation, probabilities, float(config["model"]["threshold"])
    )
    metrics["train_positive_rate"] = float(y_train.mean())
    metrics["validation_positive_rate"] = float(y_validation.mean())
    if early_stopping_rounds is not None:
        metrics["best_iteration"] = float(best_iteration(model, framework))
    return model, metrics, X_validation


def log_final_model(
    framework: str,
    model: xgb.XGBClassifier | lgb.LGBMClassifier,
    X_validation: pd.DataFrame,
    metrics: dict[str, float],
    config: dict[str, Any],
    run_id: str,
) -> Path:
    input_example = X_validation.head(min(5, len(X_validation)))
    signature = infer_signature(input_example, model.predict_proba(input_example))
    if framework == "xgboost":
        mlflow.xgboost.log_model(
            xgb_model=model,
            name="model",
            model_format="json",
            signature=signature,
        )
    else:
        mlflow.lightgbm.log_model(
            lgb_model=model,
            name="model",
            signature=signature,
        )

    model_path = resolve_project_path(config["artifacts"]["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if framework == "xgboost":
        model.save_model(model_path)
    else:
        model.booster_.save_model(str(model_path))
    mlflow.log_artifact(str(model_path), artifact_path="bundle")

    metadata_path = model_path.with_suffix(".metadata.json")
    metadata_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "framework": framework,
                "threshold": float(config["model"]["threshold"]),
                "features": feature_columns(config),
                "categorical_features": config["data"]["categorical_columns"],
                "category_levels": {
                    column: X_validation[column].cat.categories.tolist()
                    for column in config["data"]["categorical_columns"]
                },
                "metrics": metrics,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    mlflow.log_artifact(str(metadata_path), artifact_path="bundle")

    importance = pd.DataFrame(
        {"feature": feature_columns(config), "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)
    with TemporaryDirectory() as directory:
        importance_path = Path(directory) / "feature_importance.csv"
        importance.to_csv(importance_path, index=False)
        mlflow.log_artifact(str(importance_path), artifact_path="reports")
    return model_path


def configure_mlflow(config: dict[str, Any]) -> None:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", config["mlflow"]["tracking_uri"])
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config["mlflow"]["experiment_name"])


def validate_framework(config: dict[str, Any], expected_framework: str | None = None) -> str:
    framework = config["framework"]
    if framework not in SUPPORTED_FRAMEWORKS:
        raise ValueError(f"framework должен быть одним из {SUPPORTED_FRAMEWORKS}")
    if expected_framework is not None and framework != expected_framework:
        raise ValueError(
            f"Конфиг предназначен для {framework}, а команда запускает {expected_framework}"
        )
    return framework


def run_baseline(config: dict[str, Any], expected_framework: str | None = None) -> str:
    framework = validate_framework(config, expected_framework)
    configure_mlflow(config)
    train_frame, validation_frame = load_training_data(config)
    seed = int(config["model"]["fixed_params"]["random_state"])
    train_frame = stratified_sample(
        train_frame,
        config["data"]["target_column"],
        config["data"]["baseline_max_rows"],
        seed,
    )
    params = base_model_params(config)

    model_name = config.get("model_name", framework)
    with mlflow.start_run(run_name=f"{model_name}-gpu-baseline") as run:
        mlflow.set_tags({"model": model_name, "stage": "baseline", "accelerator": "gpu"})
        mlflow.log_params(params)
        mlflow.log_param("train_rows", len(train_frame))
        model, metrics, X_validation = fit_and_evaluate(
            framework, train_frame, validation_frame, params, config
        )
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(config["_config_path"], artifact_path="config")
        log_final_model(framework, model, X_validation, metrics, config, run.info.run_id)
        run_id = run.info.run_id
    logger.info("%s baseline завершён. run_id=%s; validation AP=%.6f", model_name, run_id, metrics["validation_average_precision"])
    return run_id


def run_tuning(config: dict[str, Any], expected_framework: str | None = None) -> str:
    framework = validate_framework(config, expected_framework)
    configure_mlflow(config)
    train_frame, validation_frame = load_training_data(config)
    target = config["data"]["target_column"]
    seed = int(config["model"]["fixed_params"]["random_state"])
    tuning_config = config["tuning"]
    tuning_frame = stratified_sample(
        train_frame, target, config["data"]["tuning_max_rows"], seed
    )
    columns = feature_columns(config)
    categorical = config["data"]["categorical_columns"]
    X, _ = prepare_features(tuning_frame[columns], categorical)
    y = tuning_frame[target].reset_index(drop=True)
    stability_weight = float(tuning_config["stability_weight"])
    objective_metric = tuning_config.get("objective_metric", "logloss")
    direction = tuning_direction(objective_metric)

    with mlflow.start_run(run_name=f"{framework}-gpu-tuning") as parent_run:
        mlflow.set_tags({"model": framework, "stage": "tuning", "accelerator": "gpu"})
        mlflow.log_params(
            {
                "folds": int(tuning_config["folds"]),
                "n_trials": int(tuning_config["n_trials"]),
                "stability_weight": stability_weight,
                "tuning_rows": len(tuning_frame),
                "objective_metric": objective_metric,
                "selection_metric": (
                    "mean_logloss + stability_weight * std_logloss"
                    if objective_metric == "logloss"
                    else "mean_average_precision - stability_weight * std_average_precision"
                ),
            }
        )

        def objective(trial: optuna.Trial) -> float:
            params = suggest_params(trial, config)
            with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
                mlflow.log_params(params)
                result = cross_validate_params(
                    framework=framework,
                    X=X,
                    y=y,
                    categorical_columns=categorical,
                    params=params,
                    folds=int(tuning_config["folds"]),
                    seed=seed,
                    early_stopping_rounds=int(config["model"]["early_stopping_rounds"]),
                )
                score = tuning_score(result, objective_metric, stability_weight)
                mlflow.log_metrics(
                    {
                        "cv_mean_logloss": result["mean_logloss"],
                        "cv_std_logloss": result["std_logloss"],
                        "cv_mean_average_precision": result["mean_average_precision"],
                        "cv_std_average_precision": result["std_average_precision"],
                        "cv_selection_score": score,
                        "cv_mean_best_iteration": result["mean_best_iteration"],
                        **{
                            f"fold_{index}_logloss": value
                            for index, value in enumerate(result["fold_logloss"], start=1)
                        },
                        **{
                            f"fold_{index}_average_precision": value
                            for index, value in enumerate(
                                result["fold_average_precision"], start=1
                            )
                        },
                    }
                )
                trial.set_user_attr("mean_logloss", result["mean_logloss"])
                trial.set_user_attr("std_logloss", result["std_logloss"])
                trial.set_user_attr(
                    "mean_average_precision", result["mean_average_precision"]
                )
                trial.set_user_attr(
                    "std_average_precision", result["std_average_precision"]
                )
                trial.set_user_attr("mean_best_iteration", result["mean_best_iteration"])
                return score

        study = optuna.create_study(
            direction=direction,
            sampler=optuna.samplers.TPESampler(seed=seed),
        )
        study.optimize(
            objective,
            n_trials=int(tuning_config["n_trials"]),
            timeout=tuning_config.get("timeout_seconds"),
        )
        best_trial = study.best_trial
        best_params = base_model_params(config) | best_trial.params
        best_params["n_estimators"] = int(best_trial.user_attrs["mean_best_iteration"])
        mlflow.log_params({f"best_{key}": value for key, value in best_trial.params.items()})
        mlflow.log_metrics(
            {
                "best_cv_mean_logloss": best_trial.user_attrs["mean_logloss"],
                "best_cv_std_logloss": best_trial.user_attrs["std_logloss"],
                "best_cv_mean_average_precision": best_trial.user_attrs[
                    "mean_average_precision"
                ],
                "best_cv_std_average_precision": best_trial.user_attrs[
                    "std_average_precision"
                ],
                "best_cv_selection_score": best_trial.value,
            }
        )

        final_train = stratified_sample(
            train_frame, target, config["data"]["baseline_max_rows"], seed
        )
        model, metrics, X_validation = fit_and_evaluate(
            framework, final_train, validation_frame, best_params, config
        )
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(config["_config_path"], artifact_path="config")
        log_final_model(
            framework,
            model,
            X_validation,
            metrics,
            config,
            parent_run.info.run_id,
        )
        run_id = parent_run.info.run_id
    logger.info("%s tuning завершён. run_id=%s", framework, run_id)
    return run_id


def cli(framework: str, default_config: str) -> None:
    parser = argparse.ArgumentParser(
        description=f"Train or tune {framework} on GPU with MLflow tracking"
    )
    parser.add_argument("--config", default=default_config)
    parser.add_argument("--mode", choices=("baseline", "tune"), default="baseline")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config)
    if args.mode == "baseline":
        run_baseline(config, expected_framework=framework)
    else:
        run_tuning(config, expected_framework=framework)
