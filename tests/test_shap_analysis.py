import json
import sys
from pathlib import Path
from subprocess import run

import pandas as pd
import xgboost as xgb


def test_shap_analysis_with_categorical_feature(tmp_path: Path):
    frame = pd.DataFrame({
        "Age": list(range(20, 60)),
        "Gender": ["Female", "Male"] * 20,
        "Response": [0, 1] * 20,
    })
    model_features = frame[["Age", "Gender"]].copy()
    model_features["Gender"] = pd.Categorical(
        model_features["Gender"], categories=["Female", "Male"]
    )
    model = xgb.XGBClassifier(
        n_estimators=5, tree_method="hist", enable_categorical=True,
        max_depth=2, random_state=42,
    )
    model.fit(model_features, frame["Response"])
    model_path = tmp_path / "model.json"
    model.save_model(model_path)
    model_path.with_suffix(".metadata.json").write_text(json.dumps({
        "features": ["Age", "Gender"],
        "category_levels": {"Gender": ["Female", "Male"]},
        "run_id": "test-model",
    }))
    validation_path = tmp_path / "val.csv"
    frame.to_csv(validation_path, index=False)
    output_dir = tmp_path / "output"

    result = run([
        sys.executable, "-m", "src.training.analyze_shap",
        "--validation", str(validation_path),
        "--model", str(model_path),
        "--output-dir", str(output_dir),
        "--sample-rows", "20",
        "--row-index", "5",
    ], capture_output=True, text=True)

    assert result.returncode == 0, result.stderr
    assert (output_dir / "global_importance.png").is_file()
    assert (output_dir / "local_explanation.png").is_file()
    assert len(pd.read_csv(output_dir / "global_importance.csv")) == 2
    report = json.loads((output_dir / "report.json").read_text())
    assert report["local_row_index"] == 5
    assert report["model_version"] == "test-model"
