import json
from functools import lru_cache
from pathlib import Path

import pandas as pd
from django.conf import settings
from xgboost import XGBClassifier
from xgboost.core import XGBoostError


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
        return {
            "probability": probability,
            "prediction": int(probability >= self.metadata["threshold"]),
            "model_version": self.version,
        }


@lru_cache(maxsize=1)
def get_service():
    return PredictionService.load()
