import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from django.conf import settings
from scipy.special import expit
from xgboost import XGBClassifier
from xgboost.core import XGBoostError

from .schema import INPUT_SCHEMA


class ModelUnavailable(RuntimeError):
    pass


class PredictionService:
    def __init__(self, model, metadata):
        self.model = model
        self.metadata = metadata
        self.version = metadata["run_id"]

    @classmethod
    def load(cls, path=None):
        path = Path(path or settings.MODEL_BUNDLE_PATH)
        try:
            with path.open("rb") as stream:
                if stream.read(42).startswith(b"version https://git-lfs.github.com/"):
                    raise ModelUnavailable("Скачайте веса модели через git lfs pull.")
            metadata = json.loads(path.with_suffix(".metadata.json").read_text())
            model = XGBClassifier()
            model.load_model(path)
            model.set_params(device="cpu")
            if model.get_booster().feature_names != metadata["features"]:
                raise ModelUnavailable("Список признаков не соответствует модели.")
            return cls(model, metadata)
        except (OSError, ValueError, KeyError, XGBoostError) as exc:
            raise ModelUnavailable("Не удалось загрузить модель или её метаданные.") from exc

    def predict(self, payload):
        frame = pd.DataFrame([payload], columns=self.metadata["features"])
        for column, levels in self.metadata["category_levels"].items():
            frame[column] = pd.Categorical(frame[column].astype(str), categories=levels)
        probability = float(self.model.predict_proba(frame)[0, 1])
        best_iteration = getattr(self.model, "best_iteration", None)
        iteration_range = (0, best_iteration + 1) if best_iteration is not None else (0, 0)
        contributions = self.model.get_booster().predict(
            xgb.DMatrix(frame, enable_categorical=True),
            pred_contribs=True,
            iteration_range=iteration_range,
        )[0]
        if not np.isclose(expit(contributions.sum()), probability, atol=1e-5):
            raise ModelUnavailable("Не удалось построить объяснение прогноза.")
        impacts = []
        for name, impact in zip(self.metadata["features"], contributions[:-1]):
            field = INPUT_SCHEMA[name]
            labels = {str(value): label for value, label in field.get("choices", [])}
            impacts.append({
                "feature": name,
                "label": field["label"],
                "value": str(labels.get(str(payload[name]), payload[name])),
                "impact": float(impact),
            })
        explanation = {
            "baseline_probability": float(expit(contributions[-1])),
            "threshold": float(self.metadata["threshold"]),
            "increased_by": sorted(
                (item for item in impacts if item["impact"] > 0),
                key=lambda item: item["impact"], reverse=True,
            )[:3],
            "decreased_by": sorted(
                (item for item in impacts if item["impact"] < 0),
                key=lambda item: item["impact"],
            )[:3],
        }
        return {
            "probability": probability,
            "prediction": int(probability >= self.metadata["threshold"]),
            "model_version": self.version,
            "explanation": explanation,
        }


@lru_cache(maxsize=1)
def get_service():
    return PredictionService.load()
