import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import pandas as pd

from src.training.train_catboost import (
    cross_validate_params,
    prepare_features,
    run_baseline,
    run_tuning,
    selection_score,
)

_TEMP_DIRECTORIES = []


@contextmanager
def persistent_tempdir():
    directory = TemporaryDirectory()
    _TEMP_DIRECTORIES.append(directory)
    yield directory.name


class CatBoostTrainingTests(unittest.TestCase):
    def test_selection_score_penalizes_unstable_trials(self):
        stable = selection_score(0.30, 0.01, stability_weight=1.0)
        unstable = selection_score(0.30, 0.05, stability_weight=1.0)
        self.assertLess(stable, unstable)

    def test_prepare_features_handles_missing_categories(self):
        frame = pd.DataFrame({"category": ["a", None], "value": [1.0, 2.0]})
        prepared = prepare_features(frame, ["category"])
        self.assertEqual(prepared["category"].tolist(), ["a", "__missing__"])

    def test_cross_validation_returns_mean_and_std(self):
        frame = pd.DataFrame(
            {
                "Age": list(range(20, 44)),
                "Gender": ["Male", "Female"] * 12,
            }
        )
        target = pd.Series([0, 1] * 12)
        result = cross_validate_params(
            X=frame,
            y=target,
            categorical_columns=["Gender"],
            params={
                "iterations": 10,
                "loss_function": "Logloss",
                "eval_metric": "Logloss",
                "random_seed": 42,
                "allow_writing_files": False,
                "verbose": False,
            },
            folds=3,
            seed=42,
            early_stopping_rounds=3,
        )
        self.assertEqual(len(result["fold_logloss"]), 3)
        self.assertGreaterEqual(result["mean_logloss"], 0.0)
        self.assertGreaterEqual(result["std_logloss"], 0.0)

    def test_baseline_logs_catboost_model_to_mlflow(self):
        with persistent_tempdir() as directory:
            root = Path(directory)
            frame = pd.DataFrame(
                {
                    "Age": list(range(20, 60)),
                    "Gender": ["Male", "Female"] * 20,
                    "Response": [0] * 20 + [1] * 20,
                }
            )
            train_path = root / "train.csv"
            validation_path = root / "validation.csv"
            config_path = root / "catboost.yaml"
            model_path = root / "catboost_model.cbm"
            frame.to_csv(train_path, index=False)
            frame.to_csv(validation_path, index=False)
            config_path.write_text("test: true\n", encoding="utf-8")
            config = {
                "data": {
                    "train_path": str(train_path),
                    "validation_path": str(validation_path),
                    "target_column": "Response",
                    "numeric_columns": ["Age"],
                    "categorical_columns": ["Gender"],
                    "baseline_max_rows": None,
                    "tuning_max_rows": None,
                },
                "model": {
                    "iterations": 10,
                    "loss_function": "Logloss",
                    "eval_metric": "Logloss",
                    "random_seed": 42,
                    "early_stopping_rounds": 3,
                    "threshold": 0.5,
                    "thread_count": 1,
                },
                "mlflow": {
                    "tracking_uri": f"sqlite:///{root / 'mlflow.db'}",
                    "experiment_name": "catboost-integration-test",
                },
                "tuning": {
                    "n_trials": 1,
                    "folds": 2,
                    "stability_weight": 1.0,
                    "timeout_seconds": None,
                    "search_space": {
                        "depth": [2, 3],
                        "learning_rate": [0.05, 0.1],
                        "l2_leaf_reg": [1.0, 2.0],
                        "random_strength": [0.1, 1.0],
                        "bagging_temperature": [0.0, 1.0],
                        "border_count": [32],
                    },
                },
                "artifacts": {"model_path": str(model_path)},
                "_config_path": str(config_path),
            }

            run_id = run_baseline(config)

            run = mlflow.get_run(run_id)
            self.assertTrue(model_path.exists())
            self.assertIn("validation_log_loss", run.data.metrics)

            tuning_run_id = run_tuning(config)
            tuning_run = mlflow.get_run(tuning_run_id)
            self.assertIn("best_cv_mean_logloss", tuning_run.data.metrics)
            self.assertIn("best_cv_std_logloss", tuning_run.data.metrics)


if __name__ == "__main__":
    unittest.main()
