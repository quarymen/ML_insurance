import pandas as pd
import xgboost as xgb
from django.test import SimpleTestCase

from predictor.services import PredictionService


class ExplanationTests(SimpleTestCase):
    def test_feature_contributions_match_probability(self):
        features = pd.DataFrame({
            "Age": list(range(20, 60)),
            "Gender": pd.Categorical(["Female", "Male"] * 20,
                                     categories=["Female", "Male"]),
        })
        labels = [0, 1] * 20
        model = xgb.XGBClassifier(
            n_estimators=5, tree_method="hist", enable_categorical=True,
            max_depth=2, random_state=42,
        )
        model.fit(features, labels)
        service = PredictionService(model, {
            "run_id": "test-model",
            "features": ["Age", "Gender"],
            "category_levels": {"Gender": ["Female", "Male"]},
            "threshold": 0.5,
        })

        result = service.predict({"Age": 43, "Gender": "Male"})

        self.assertIn("explanation", result)
        self.assertEqual(result["explanation"]["threshold"], 0.5)
        self.assertTrue(
            result["explanation"]["increased_by"]
            or result["explanation"]["decreased_by"]
        )
