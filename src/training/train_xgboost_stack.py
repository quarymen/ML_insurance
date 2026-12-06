from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import joblib
import mlflow
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.training.train import calculate_metrics, load_config, resolve_project_path
from src.training.train_boosting import (
    configure_mlflow,
    feature_columns,
    load_training_data,
    prepare_features,
    selection_score,
    stratified_sample,
)

logger = logging.getLogger(__name__)


def suggest_value(trial: optuna.Trial, name: str, definition: dict[str, Any]) -> Any:
    value_type = definition["type"]
    if value_type == "int":
        return trial.suggest_int(
            name,
            int(definition["low"]),
            int(definition["high"]),
            step=int(definition.get("step", 1)),
            log=bool(definition.get("log", False)),
        )
    if value_type == "float":
        return trial.suggest_float(
            name,
            float(definition["low"]),
            float(definition["high"]),
            step=definition.get("step"),
            log=bool(definition.get("log", False)),
        )
    if value_type == "categorical":
        return trial.suggest_categorical(name, definition["choices"])
    raise ValueError(f"Неизвестный тип search space для {name}: {value_type}")


def baseline_model_params(config: dict[str, Any]) -> list[dict[str, Any]]:
    model_config = config["model"]
    params = []
    for model in model_config["base_models"]:
        params.append(
            {
                **model_config["common_params"],
                **model["params"],
                "n_estimators": int(model_config["n_estimators"]),
            }
        )
    return params


def suggest_stack_params(
    trial: optuna.Trial, config: dict[str, Any]
) -> tuple[list[dict[str, Any]], float]:
    model_params = baseline_model_params(config)
    search_spaces = config["tuning"]["search_space"]
    for index, model in enumerate(config["model"]["base_models"]):
        model_name = model["name"]
        for param_name, definition in search_spaces[model_name].items():
            model_params[index][param_name] = suggest_value(
                trial,
                f"{model_name}_{param_name}",
                definition,
            )
    meta_c = float(suggest_value(trial, "meta_C", config["tuning"]["meta_C"]))
    return model_params, meta_c


def create_xgboost_model(
    params: dict[str, Any], early_stopping_rounds: int
) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        **params,
        early_stopping_rounds=early_stopping_rounds,
    )


def fit_stack_fold(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    model_params: list[dict[str, Any]],
    meta_c: float,
    meta_fraction: float,
    early_stopping_rounds: int,
    seed: int,
) -> tuple[np.ndarray, list[int]]:
    base_indices, meta_indices = train_test_split(
        np.arange(len(X_train)),
        test_size=meta_fraction,
        random_state=seed,
        stratify=y_train,
    )
    X_base, y_base = X_train.iloc[base_indices], y_train.iloc[base_indices]
    X_meta, y_meta = X_train.iloc[meta_indices], y_train.iloc[meta_indices]
    meta_features = np.zeros((len(X_meta), len(model_params)), dtype=np.float64)
    validation_features = np.zeros(
        (len(X_validation), len(model_params)), dtype=np.float64
    )
    best_iterations: list[int] = []

    for model_index, params in enumerate(model_params):
        model = create_xgboost_model(params, early_stopping_rounds)
        model.fit(
            X_base,
            y_base,
            eval_set=[(X_meta, y_meta)],
            verbose=False,
        )
        meta_features[:, model_index] = model.predict_proba(X_meta)[:, 1]
        validation_features[:, model_index] = model.predict_proba(X_validation)[:, 1]
        best_iterations.append(int(model.best_iteration) + 1)

    meta_model = LogisticRegression(
        C=meta_c,
        max_iter=1000,
        random_state=seed,
    )
    meta_model.fit(meta_features, y_meta)
    return meta_model.predict_proba(validation_features)[:, 1], best_iterations


def cross_validate_stack(
    X: pd.DataFrame,
    y: pd.Series,
    model_params: list[dict[str, Any]],
    meta_c: float,
    folds: int,
    meta_fraction: float,
    early_stopping_rounds: int,
    seed: int,
) -> dict[str, Any]:
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    fold_logloss: list[float] = []
    model_best_iterations: list[list[int]] = [[] for _ in model_params]

    for fold_number, (train_indices, validation_indices) in enumerate(
        splitter.split(X, y), start=1
    ):
        probabilities, best_iterations = fit_stack_fold(
            X.iloc[train_indices],
            y.iloc[train_indices],
            X.iloc[validation_indices],
            y.iloc[validation_indices],
            model_params,
            meta_c,
            meta_fraction,
            early_stopping_rounds,
            seed + fold_number,
        )
        score = float(log_loss(y.iloc[validation_indices], probabilities))
        fold_logloss.append(score)
        for model_index, iteration in enumerate(best_iterations):
            model_best_iterations[model_index].append(iteration)
        logger.info("xgboost stack fold %d/%d: logloss=%.6f", fold_number, folds, score)

    return {
        "fold_logloss": fold_logloss,
        "mean_logloss": float(np.mean(fold_logloss)),
        "std_logloss": float(np.std(fold_logloss)),
        "mean_best_iterations": [
            max(1, int(round(np.mean(iterations))))
            for iterations in model_best_iterations
        ],
    }


def fit_final_stack(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    model_params: list[dict[str, Any]],
    meta_c: float,
    config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, float], pd.DataFrame]:
    columns = feature_columns(config)
    target = config["data"]["target_column"]
    categorical = config["data"]["categorical_columns"]
    X_train, levels = prepare_features(train_frame[columns], categorical)
    X_validation, _ = prepare_features(validation_frame[columns], categorical, levels)
    y_train = train_frame[target].reset_index(drop=True)
    y_validation = validation_frame[target].reset_index(drop=True)
    seed = int(model_params[0]["random_state"])
    meta_fraction = float(config["model"]["meta_fraction"])
    base_indices, meta_indices = train_test_split(
        np.arange(len(X_train)),
        test_size=meta_fraction,
        random_state=seed,
        stratify=y_train,
    )
    X_base, y_base = X_train.iloc[base_indices], y_train.iloc[base_indices]
    X_meta, y_meta = X_train.iloc[meta_indices], y_train.iloc[meta_indices]
    meta_features = np.zeros((len(X_meta), len(model_params)), dtype=np.float64)
    validation_features = np.zeros(
        (len(X_validation), len(model_params)), dtype=np.float64
    )
    models: list[xgb.XGBClassifier] = []
    best_iterations: list[int] = []

    for model_index, params in enumerate(model_params):
        model = create_xgboost_model(
            params, int(config["model"]["early_stopping_rounds"])
        )
        model.fit(X_base, y_base, eval_set=[(X_meta, y_meta)], verbose=False)
        meta_features[:, model_index] = model.predict_proba(X_meta)[:, 1]
        validation_features[:, model_index] = model.predict_proba(X_validation)[:, 1]
        best_iterations.append(int(model.best_iteration) + 1)
        models.append(model)

    meta_model = LogisticRegression(C=meta_c, max_iter=1000, random_state=seed)
    meta_model.fit(meta_features, y_meta)
    probabilities = meta_model.predict_proba(validation_features)[:, 1]
    metrics = calculate_metrics(
        y_validation, probabilities, float(config["model"]["threshold"])
    )
    metrics["train_positive_rate"] = float(y_train.mean())
    metrics["validation_positive_rate"] = float(y_validation.mean())
    for model_index, iteration in enumerate(best_iterations, start=1):
        metrics[f"base_{model_index}_best_iteration"] = float(iteration)

    bundle = {
        "models": models,
        "meta_model": meta_model,
        "features": columns,
        "categorical_features": categorical,
        "category_levels": levels,
        "threshold": float(config["model"]["threshold"]),
        "model_params": model_params,
        "meta_C": meta_c,
    }
    return bundle, metrics, X_validation


def log_stack_bundle(
    bundle: dict[str, Any],
    metrics: dict[str, float],
    config: dict[str, Any],
    run_id: str,
) -> Path:
    model_path = resolve_project_path(config["artifacts"]["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle["run_id"] = run_id
    bundle["metrics"] = metrics
    joblib.dump(bundle, model_path)
    mlflow.log_artifact(str(model_path), artifact_path="bundle")

    metadata_path = model_path.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "framework": "xgboost-stack",
                "features": bundle["features"],
                "categorical_features": bundle["categorical_features"],
                "category_levels": bundle["category_levels"],
                "threshold": bundle["threshold"],
                "model_params": bundle["model_params"],
                "meta_C": bundle["meta_C"],
                "meta_coefficients": bundle["meta_model"].coef_[0].tolist(),
                "meta_intercept": float(bundle["meta_model"].intercept_[0]),
                "metrics": metrics,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    mlflow.log_artifact(str(metadata_path), artifact_path="bundle")

    importance_values = np.mean(
        [model.feature_importances_ for model in bundle["models"]], axis=0
    )
    importance = pd.DataFrame(
        {"feature": bundle["features"], "mean_importance": importance_values}
    ).sort_values("mean_importance", ascending=False)
    with TemporaryDirectory() as directory:
        report_path = Path(directory) / "mean_feature_importance.csv"
        importance.to_csv(report_path, index=False)
        mlflow.log_artifact(str(report_path), artifact_path="reports")
    return model_path


def flatten_params(model_params: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        f"base_{model_index}_{name}": value
        for model_index, params in enumerate(model_params, start=1)
        for name, value in params.items()
    }


def run_baseline(config: dict[str, Any]) -> str:
    configure_mlflow(config)
    train_frame, validation_frame = load_training_data(config)
    seed = int(config["model"]["base_models"][0]["params"]["random_state"])
    train_frame = stratified_sample(
        train_frame,
        config["data"]["target_column"],
        config["data"]["baseline_max_rows"],
        seed,
    )
    model_params = baseline_model_params(config)
    meta_c = float(config["model"]["meta_C"])

    with mlflow.start_run(run_name="xgboost-stack-baseline") as run:
        mlflow.set_tags(
            {"model": "xgboost-stack", "stage": "baseline", "accelerator": "gpu"}
        )
        mlflow.log_params(flatten_params(model_params) | {"meta_C": meta_c})
        bundle, metrics, _ = fit_final_stack(
            train_frame, validation_frame, model_params, meta_c, config
        )
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(config["_config_path"], artifact_path="config")
        log_stack_bundle(bundle, metrics, config, run.info.run_id)
        run_id = run.info.run_id
    logger.info("XGBoost stack baseline завершён. run_id=%s", run_id)
    return run_id


def run_tuning(config: dict[str, Any]) -> str:
    configure_mlflow(config)
    train_frame, validation_frame = load_training_data(config)
    target = config["data"]["target_column"]
    seed = int(config["model"]["base_models"][0]["params"]["random_state"])
    tuning_config = config["tuning"]
    tuning_frame = stratified_sample(
        train_frame, target, config["data"]["tuning_max_rows"], seed
    )
    columns = feature_columns(config)
    categorical = config["data"]["categorical_columns"]
    X, _ = prepare_features(tuning_frame[columns], categorical)
    y = tuning_frame[target].reset_index(drop=True)
    stability_weight = float(tuning_config["stability_weight"])

    with mlflow.start_run(run_name="xgboost-stack-tuning") as parent_run:
        mlflow.set_tags(
            {"model": "xgboost-stack", "stage": "tuning", "accelerator": "gpu"}
        )
        mlflow.log_params(
            {
                "folds": int(tuning_config["folds"]),
                "n_trials": int(tuning_config["n_trials"]),
                "stability_weight": stability_weight,
                "tuning_rows": len(tuning_frame),
                "meta_fraction": float(config["model"]["meta_fraction"]),
                "selection_metric": "mean_logloss + stability_weight * std_logloss",
            }
        )

        def objective(trial: optuna.Trial) -> float:
            model_params, meta_c = suggest_stack_params(trial, config)
            with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
                mlflow.log_params(flatten_params(model_params) | {"meta_C": meta_c})
                result = cross_validate_stack(
                    X=X,
                    y=y,
                    model_params=model_params,
                    meta_c=meta_c,
                    folds=int(tuning_config["folds"]),
                    meta_fraction=float(config["model"]["meta_fraction"]),
                    early_stopping_rounds=int(config["model"]["early_stopping_rounds"]),
                    seed=seed,
                )
                score = selection_score(
                    result["mean_logloss"], result["std_logloss"], stability_weight
                )
                mlflow.log_metrics(
                    {
                        "cv_mean_logloss": result["mean_logloss"],
                        "cv_std_logloss": result["std_logloss"],
                        "cv_selection_score": score,
                        **{
                            f"fold_{index}_logloss": value
                            for index, value in enumerate(result["fold_logloss"], start=1)
                        },
                        **{
                            f"base_{index}_mean_best_iteration": value
                            for index, value in enumerate(
                                result["mean_best_iterations"], start=1
                            )
                        },
                    }
                )
                trial.set_user_attr("mean_logloss", result["mean_logloss"])
                trial.set_user_attr("std_logloss", result["std_logloss"])
                trial.set_user_attr(
                    "mean_best_iterations", result["mean_best_iterations"]
                )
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
        best_model_params, best_meta_c = suggest_stack_params(best_trial, config)
        for model_index, iteration in enumerate(
            best_trial.user_attrs["mean_best_iterations"]
        ):
            best_model_params[model_index]["n_estimators"] = int(iteration)
        mlflow.log_params(
            {f"best_{name}": value for name, value in best_trial.params.items()}
        )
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
        bundle, metrics, _ = fit_final_stack(
            final_train,
            validation_frame,
            best_model_params,
            best_meta_c,
            config,
        )
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(config["_config_path"], artifact_path="config")
        log_stack_bundle(bundle, metrics, config, parent_run.info.run_id)
        run_id = parent_run.info.run_id
    logger.info("XGBoost stack tuning завершён. run_id=%s", run_id)
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train or jointly tune a three-model XGBoost stack on GPU"
    )
    parser.add_argument("--config", default="configs/xgboost_stack_gpu.yaml")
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
