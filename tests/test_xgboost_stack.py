import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import pandas as pd

from src.training.train_xgboost_stack import run_baseline, run_tuning

_TEMP_DIRECTORIES = []


@contextmanager
def persistent_tempdir():
    directory = TemporaryDirectory()
    _TEMP_DIRECTORIES.append(directory)
    yield directory.name


class XGBoostStackTests(unittest.TestCase):
    def test_baseline_and_joint_tuning(self):
        with persistent_tempdir() as directory:
            root = Path(directory)
            frame = pd.DataFrame(
                {
                    "Age": list(range(20, 140)),
                    "Gender": ["Male", "Female"] * 60,
                    "Response": [0, 1] * 60,
                }
            )
            train_path = root / "train.csv"
            validation_path = root / "validation.csv"
            config_path = root / "stack.yaml"
            model_path = root / "stack.joblib"
            frame.to_csv(train_path, index=False)
            frame.to_csv(validation_path, index=False)
            config_path.write_text("test: true\n", encoding="utf-8")

            base_models = []
            for index, depth in enumerate((2, 3, 4), start=1):
                base_models.append(
                    {
                        "name": f"model_{index}",
                        "params": {
                            "max_depth": depth,
                            "learning_rate": 0.1,
                            "min_child_weight": 1.0,
                            "subsample": 0.9,
                            "colsample_bytree": 0.9,
                            "reg_alpha": 0.01,
                            "reg_lambda": 1.0,
                            "random_state": 40 + index,
                        },
                    }
                )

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
                    "n_estimators": 20,
                    "early_stopping_rounds": 3,
                    "threshold": 0.5,
                    "meta_fraction": 0.25,
                    "meta_C": 1.0,
                    "common_params": {
                        "objective": "binary:logistic",
                        "eval_metric": "logloss",
                        "tree_method": "hist",
                        "device": "cpu",
                        "enable_categorical": True,
                        "verbosity": 0,
                    },
                    "base_models": base_models,
                },
                "tuning": {
                    "n_trials": 1,
                    "folds": 2,
                    "stability_weight": 1.0,
                    "timeout_seconds": None,
                    "meta_C": {
                        "type": "float",
                        "low": 0.1,
                        "high": 2.0,
                        "log": True,
                    },
                    "search_space": {
                        model["name"]: {
                            "max_depth": {"type": "int", "low": 2, "high": 4},
                            "learning_rate": {
                                "type": "float",
                                "low": 0.05,
                                "high": 0.2,
                                "log": True,
                            },
                            "min_child_weight": {
                                "type": "float",
                                "low": 1.0,
                                "high": 3.0,
                            },
                            "colsample_bytree": {
                                "type": "float",
                                "low": 0.7,
                                "high": 1.0,
                            },
                        }
                        for model in base_models
                    },
                },
                "mlflow": {
                    "tracking_uri": f"sqlite:///{root / 'mlflow.db'}",
                    "experiment_name": "xgboost-stack-integration-test",
                },
                "artifacts": {"model_path": str(model_path)},
                "_config_path": str(config_path),
            }

            baseline_run_id = run_baseline(config)
            baseline_run = mlflow.get_run(baseline_run_id)
            self.assertTrue(model_path.exists())
            self.assertIn("validation_log_loss", baseline_run.data.metrics)

            tuning_run_id = run_tuning(config)
            tuning_run = mlflow.get_run(tuning_run_id)
            self.assertIn("best_cv_mean_logloss", tuning_run.data.metrics)
            self.assertIn("best_cv_std_logloss", tuning_run.data.metrics)
            self.assertIn("validation_log_loss", tuning_run.data.metrics)


if __name__ == "__main__":
    unittest.main()
