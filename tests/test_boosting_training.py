import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import pandas as pd

from src.training.train_boosting import (
    cross_validate_params,
    prepare_features,
    run_baseline,
    run_tuning,
    selection_score,
    tuning_direction,
    tuning_score,
)

_TEMP_DIRECTORIES = []


@contextmanager
def persistent_tempdir():
    directory = TemporaryDirectory()
    _TEMP_DIRECTORIES.append(directory)
    yield directory.name


class BoostingTrainingTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            {
                "Age": list(range(20, 60)),
                "Gender": ["Male", "Female"] * 20,
                "Response": [0, 1] * 20,
            }
        )

    def test_selection_score_penalizes_fold_variance(self):
        self.assertLess(
            selection_score(0.3, 0.01, 1.0),
            selection_score(0.3, 0.05, 1.0),
        )

    def test_average_precision_objective_rewards_stable_high_pr_auc(self):
        stable_high = tuning_score(
            {"mean_average_precision": 0.44, "std_average_precision": 0.002},
            "average_precision",
            1.0,
        )
        unstable_low = tuning_score(
            {"mean_average_precision": 0.43, "std_average_precision": 0.010},
            "average_precision",
            1.0,
        )
        self.assertGreater(stable_high, unstable_low)
        self.assertEqual(tuning_direction("average_precision"), "maximize")

    def test_prepare_features_reuses_category_vocabulary(self):
        train, levels = prepare_features(
            pd.DataFrame({"category": ["a", "b", None]}), ["category"]
        )
        validation, _ = prepare_features(
            pd.DataFrame({"category": ["b", "c"]}), ["category"], levels
        )
        self.assertEqual(str(train["category"].dtype), "category")
        self.assertEqual(validation["category"].astype(str).tolist(), ["b", "nan"])

    def test_cpu_cross_validation_for_xgboost_and_lightgbm(self):
        X, _ = prepare_features(self.frame[["Age", "Gender"]], ["Gender"])
        y = self.frame["Response"]
        configurations = {
            "xgboost": {
                "n_estimators": 12,
                "objective": "binary:logistic",
                "eval_metric": "logloss",
                "tree_method": "hist",
                "device": "cpu",
                "enable_categorical": True,
                "random_state": 42,
                "verbosity": 0,
            },
            "lightgbm": {
                "n_estimators": 12,
                "objective": "binary",
                "device_type": "cpu",
                "random_state": 42,
                "verbosity": -1,
                "n_jobs": 1,
            },
        }
        for framework, params in configurations.items():
            with self.subTest(framework=framework):
                result = cross_validate_params(
                    framework=framework,
                    X=X,
                    y=y,
                    categorical_columns=["Gender"],
                    params=params,
                    folds=2,
                    seed=42,
                    early_stopping_rounds=3,
                )
                self.assertEqual(len(result["fold_logloss"]), 2)
                self.assertGreaterEqual(result["mean_logloss"], 0.0)
                self.assertGreaterEqual(result["std_logloss"], 0.0)
                self.assertGreaterEqual(result["mean_average_precision"], 0.0)
                self.assertLessEqual(result["mean_average_precision"], 1.0)
                self.assertGreaterEqual(result["std_average_precision"], 0.0)

    def test_baselines_log_separate_mlflow_runs(self):
        with persistent_tempdir() as directory:
            root = Path(directory)
            train_path = root / "train.csv"
            validation_path = root / "validation.csv"
            config_path = root / "config.yaml"
            self.frame.to_csv(train_path, index=False)
            self.frame.to_csv(validation_path, index=False)
            config_path.write_text("test: true\n", encoding="utf-8")

            framework_params = {
                "xgboost": {
                    "objective": "binary:logistic",
                    "eval_metric": "logloss",
                    "tree_method": "hist",
                    "device": "cpu",
                    "enable_categorical": True,
                    "random_state": 42,
                    "verbosity": 0,
                },
                "lightgbm": {
                    "objective": "binary",
                    "device_type": "cpu",
                    "random_state": 42,
                    "verbosity": -1,
                    "n_jobs": 1,
                },
            }
            for framework, fixed_params in framework_params.items():
                with self.subTest(framework=framework):
                    suffix = "json" if framework == "xgboost" else "txt"
                    model_path = root / f"{framework}_model.{suffix}"
                    config = {
                        "framework": framework,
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
                            "n_estimators": 12,
                            "early_stopping_rounds": 3,
                            "threshold": 0.5,
                            "fixed_params": fixed_params,
                        },
                        "tuning": {
                            "n_trials": 1,
                            "folds": 2,
                            "stability_weight": 1.0,
                            "timeout_seconds": None,
                            "search_space": {},
                        },
                        "mlflow": {
                            "tracking_uri": f"sqlite:///{root / 'mlflow.db'}",
                            "experiment_name": f"{framework}-integration-test",
                        },
                        "artifacts": {"model_path": str(model_path)},
                        "_config_path": str(config_path),
                    }
                    run_id = run_baseline(config, expected_framework=framework)
                    run = mlflow.get_run(run_id)
                    self.assertTrue(model_path.exists())
                    self.assertIn("validation_log_loss", run.data.metrics)
                    self.assertEqual(run.data.tags["model"], framework)

                    tuning_run_id = run_tuning(config, expected_framework=framework)
                    tuning_run = mlflow.get_run(tuning_run_id)
                    self.assertIn("best_cv_mean_logloss", tuning_run.data.metrics)
                    self.assertIn("best_cv_std_logloss", tuning_run.data.metrics)


if __name__ == "__main__":
    unittest.main()
