import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import mlflow
import numpy as np
import pandas as pd

from src.training.train import build_pipeline, calculate_metrics, train

_TEMP_DIRECTORIES = []


@contextmanager
def persistent_tempdir():
    directory = TemporaryDirectory()
    _TEMP_DIRECTORIES.append(directory)
    yield directory.name


class TrainingPipelineTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "data": {
                "numeric_columns": ["Age", "Annual_Premium", "Vintage"],
                "categorical_columns": ["Gender", "Vehicle_Age"],
            },
            "model": {
                "C": 1.0,
                "max_iter": 100,
                "solver": "lbfgs",
                "random_state": 42,
            },
        }

    def test_pipeline_handles_unknown_categories(self):
        train = pd.DataFrame(
            {
                "Age": [20, 30, 45, 60],
                "Annual_Premium": [10000, 20000, 40000, 50000],
                "Vintage": [10, 50, 100, 200],
                "Gender": ["Male", "Female", "Male", "Female"],
                "Vehicle_Age": ["< 1 Year", "1-2 Year", "1-2 Year", "> 2 Years"],
            }
        )
        target = pd.Series([0, 0, 1, 1])
        model = build_pipeline(self.config).fit(train, target)
        unknown = train.iloc[[0]].assign(Gender="Unknown")
        probability = model.predict_proba(unknown)[0, 1]
        self.assertGreaterEqual(probability, 0.0)
        self.assertLessEqual(probability, 1.0)

    def test_metrics_include_ranking_and_probability_quality(self):
        metrics = calculate_metrics(
            pd.Series([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]), 0.5
        )
        self.assertEqual(metrics["validation_average_precision"], 1.0)
        self.assertEqual(metrics["validation_roc_auc"], 1.0)
        self.assertEqual(metrics["validation_f1"], 1.0)

    def test_training_creates_mlflow_run_and_bundle(self):
        with persistent_tempdir() as directory:
            root = Path(directory)
            frame = pd.DataFrame(
                {
                    "Age": [20, 25, 30, 35, 45, 50, 55, 60],
                    "Annual_Premium": [10000, 12000, 15000, 18000, 35000, 40000, 45000, 50000],
                    "Vintage": [10, 20, 30, 40, 100, 120, 150, 200],
                    "Gender": ["Male", "Female"] * 4,
                    "Vehicle_Age": ["< 1 Year"] * 4 + ["> 2 Years"] * 4,
                    "Response": [0, 0, 0, 0, 1, 1, 1, 1],
                }
            )
            train_path = root / "train.csv"
            validation_path = root / "validation.csv"
            config_path = root / "train.yaml"
            bundle_path = root / "model_bundle.joblib"
            frame.to_csv(train_path, index=False)
            frame.to_csv(validation_path, index=False)
            config_path.write_text("test: true\n", encoding="utf-8")
            config = {
                **self.config,
                "data": {
                    **self.config["data"],
                    "train_path": str(train_path),
                    "validation_path": str(validation_path),
                    "target_column": "Response",
                },
                "model": {
                    **self.config["model"],
                    "type": "logistic_regression",
                    "threshold": 0.5,
                },
                "mlflow": {
                    "tracking_uri": f"sqlite:///{root / 'mlflow.db'}",
                    "experiment_name": "integration-test",
                    "run_name": "test-run",
                },
                "artifacts": {"bundle_path": str(bundle_path)},
                "_config_path": str(config_path),
            }

            _, metrics, run_id = train(config)

            bundle = joblib.load(bundle_path)
            run = mlflow.get_run(run_id)
            self.assertEqual(bundle["model_version"], run_id)
            self.assertEqual(run.data.metrics["validation_roc_auc"], 1.0)
            self.assertEqual(metrics["validation_average_precision"], 1.0)


if __name__ == "__main__":
    unittest.main()
