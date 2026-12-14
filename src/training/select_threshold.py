"""Select an F1-optimal decision threshold on the validation split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
from xgboost import XGBClassifier


def select_threshold(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        precision[:-1] + recall[:-1],
        out=np.zeros_like(thresholds),
        where=(precision[:-1] + recall[:-1]) > 0,
    )
    best_index = int(np.flatnonzero(f1 == f1.max())[-1])
    baseline_predictions = probabilities >= 0.5
    true_positives = int(np.count_nonzero(baseline_predictions & (labels == 1)))
    predicted_positives = int(np.count_nonzero(baseline_predictions))
    actual_positives = int(np.count_nonzero(labels == 1))
    baseline_precision = true_positives / predicted_positives if predicted_positives else 0.0
    baseline_recall = true_positives / actual_positives
    baseline_f1 = (
        2 * baseline_precision * baseline_recall / (baseline_precision + baseline_recall)
        if baseline_precision + baseline_recall else 0.0
    )
    return {
        "threshold": float(thresholds[best_index]),
        "precision": float(precision[best_index]),
        "recall": float(recall[best_index]),
        "f1": float(f1[best_index]),
        "baseline_0_5": {
            "precision": baseline_precision,
            "recall": baseline_recall,
            "f1": baseline_f1,
        },
        "average_precision": float(average_precision_score(labels, probabilities)),
        "curve": (thresholds, precision[:-1], recall[:-1], f1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", default="data/splits/val.csv")
    parser.add_argument("--model", default="trained_models/xgboost_tuned/bundle/xgboost_gpu_model.json")
    parser.add_argument("--output-dir", default="results/threshold")
    parser.add_argument("--apply", action="store_true", help="Use the selected threshold in the web app")
    args = parser.parse_args()

    model_path = Path(args.model)
    metadata_path = model_path.with_suffix(".metadata.json")
    metadata = json.loads(metadata_path.read_text())
    frame = pd.read_csv(args.validation, usecols=metadata["features"] + ["Response"])
    if frame["Response"].isna().any() or set(frame["Response"].unique()) != {0, 1}:
        raise ValueError("Validation Response must contain both classes 0 and 1 without missing values")
    features = frame[metadata["features"]].copy()
    for column, levels in metadata["category_levels"].items():
        features[column] = pd.Categorical(
            features[column].fillna("__missing__").astype(str), categories=levels
        )

    model = XGBClassifier()
    model.load_model(model_path)
    model.set_params(device="cpu")
    probabilities = model.predict_proba(features)[:, 1]
    result = select_threshold(frame["Response"].to_numpy(), probabilities)
    thresholds, precision, recall, f1 = result.pop("curve")
    result["model_version"] = metadata["run_id"]
    result["validation_rows"] = len(frame)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")

    fig, axis = plt.subplots(figsize=(10, 6))
    axis.plot(thresholds, precision, label="Precision")
    axis.plot(thresholds, recall, label="Recall")
    axis.plot(thresholds, f1, label="F1")
    axis.axvline(result["threshold"], color="black", linestyle="--",
                 label=f"Max F1: {result['threshold']:.3f}")
    axis.axvline(0.5, color="gray", linestyle=":", label="Reference: 0.5")
    axis.set(xlabel="Decision threshold", ylabel="Score", xlim=(0, 1), ylim=(0, 1),
             title="Validation precision, recall and F1 by threshold")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "threshold_curve.png", dpi=160)
    plt.close(fig)

    if args.apply:
        metadata["threshold"] = result["threshold"]
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"Graph: {output_dir / 'threshold_curve.png'}")


if __name__ == "__main__":
    main()
