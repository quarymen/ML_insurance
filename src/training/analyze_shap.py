"""Explain the published XGBoost model on a reproducible validation sample."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import expit
from sklearn.model_selection import train_test_split


def load_features(frame: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    features = frame[metadata["features"]].copy()
    for column, levels in metadata["category_levels"].items():
        features[column] = pd.Categorical(
            features[column].fillna("__missing__").astype(str), categories=levels
        )
    return features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", default="data/splits/val.csv")
    parser.add_argument("--model", default="trained_models/xgboost_tuned/bundle/xgboost_gpu_model.json")
    parser.add_argument("--output-dir", default="results/shap")
    parser.add_argument("--sample-rows", type=int, default=10000)
    parser.add_argument("--row-index", type=int, help="Zero-based row number in val.csv for the local explanation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.sample_rows < 2:
        parser.error("--sample-rows must be at least 2")

    model_path = Path(args.model)
    metadata = json.loads(model_path.with_suffix(".metadata.json").read_text())
    frame = pd.read_csv(args.validation, usecols=metadata["features"] + ["Response"])
    if frame.empty or frame["Response"].isna().any() or set(frame["Response"].unique()) != {0, 1}:
        raise ValueError("Validation Response must contain classes 0 and 1 without missing values")
    if args.row_index is not None and not 0 <= args.row_index < len(frame):
        parser.error("--row-index must refer to a row in val.csv")

    if len(frame) > args.sample_rows:
        sample_indices, _ = train_test_split(
            np.arange(len(frame)), train_size=args.sample_rows,
            stratify=frame["Response"], random_state=args.seed,
        )
    else:
        sample_indices = np.arange(len(frame))
    local_index = int(args.row_index if args.row_index is not None else sample_indices[0])
    if local_index not in sample_indices:
        sample_indices[0] = local_index
    sample = frame.iloc[sample_indices]
    features = load_features(sample, metadata)

    model = xgb.XGBClassifier()
    model.load_model(model_path)
    model.set_params(device="cpu")
    booster = model.get_booster()
    if booster.feature_names != metadata["features"]:
        raise ValueError("Model features differ from metadata")
    contributions = booster.predict(
        xgb.DMatrix(features, enable_categorical=True), pred_contribs=True,
        iteration_range=(0, model.best_iteration + 1)
        if getattr(model, "best_iteration", None) is not None else (0, 0),
    )
    probabilities = model.predict_proba(features)[:, 1]
    if not np.allclose(expit(contributions.sum(axis=1)), probabilities, atol=1e-5):
        raise ValueError("SHAP contributions do not match model probabilities")

    names = metadata["features"]
    importance = pd.DataFrame({
        "feature": names,
        "mean_abs_shap_log_odds": np.abs(contributions[:, :-1]).mean(axis=0),
    }).sort_values("mean_abs_shap_log_odds", ascending=False)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    importance.to_csv(output_dir / "global_importance.csv", index=False)

    fig, axis = plt.subplots(figsize=(9, 6))
    ordered = importance.iloc[::-1]
    axis.barh(ordered["feature"], ordered["mean_abs_shap_log_odds"], color="#6e2fc7")
    axis.set(xlabel="Mean |SHAP| in log-odds", title="XGBoost feature impact on validation sample")
    fig.tight_layout()
    fig.savefig(output_dir / "global_importance.png", dpi=160)
    plt.close(fig)

    local_position = int(np.flatnonzero(sample_indices == local_index)[0])
    local_values = contributions[local_position, :-1]
    local = pd.DataFrame({"feature": names, "shap_log_odds": local_values})
    local = local.reindex(local["shap_log_odds"].abs().sort_values().index)
    fig, axis = plt.subplots(figsize=(9, 6))
    colors = np.where(local["shap_log_odds"] >= 0, "#cc4b37", "#3476b5")
    axis.barh(local["feature"], local["shap_log_odds"], color=colors)
    axis.axvline(0, color="#333333", linewidth=0.8)
    axis.set(xlabel="SHAP contribution in log-odds",
             title=f"Validation row {local_index}, predicted probability {probabilities[local_position]:.3f}")
    fig.tight_layout()
    fig.savefig(output_dir / "local_explanation.png", dpi=160)
    plt.close(fig)

    raw_values = frame.loc[local_index, names].to_dict()
    report = {
        "model_version": metadata["run_id"],
        "validation_rows": len(frame),
        "sample_rows": len(sample),
        "sample_positive_rate": float(sample["Response"].mean()),
        "seed": args.seed,
        "local_row_index": local_index,
        "local_true_label": int(frame.loc[local_index, "Response"]),
        "local_probability": float(probabilities[local_position]),
        "base_log_odds": float(contributions[local_position, -1]),
        "local_features": [
            {"feature": name, "value": raw_values[name], "shap_log_odds": float(value)}
            for name, value in zip(names, local_values)
        ],
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Saved SHAP analysis to {output_dir}")
    print(importance.to_string(index=False))


if __name__ == "__main__":
    main()
