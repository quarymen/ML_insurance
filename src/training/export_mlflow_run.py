from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
from mlflow.entities import Run
from mlflow.tracking import MlflowClient

from src.training.train import resolve_project_path


def timestamp_to_iso(timestamp_ms: int | None) -> str | None:
    if timestamp_ms is None:
        return None
    return datetime.fromtimestamp(timestamp_ms / 1000, tz=timezone.utc).isoformat()


def find_best_child(client: MlflowClient, parent_run: Run) -> Run | None:
    children = client.search_runs(
        experiment_ids=[parent_run.info.experiment_id],
        filter_string=f"tags.mlflow.parentRunId = '{parent_run.info.run_id}'",
        max_results=1000,
    )
    scored_children = [
        run for run in children if "cv_selection_score" in run.data.metrics
    ]
    if not scored_children:
        return None
    return min(
        scored_children,
        key=lambda run: run.data.metrics["cv_selection_score"],
    )


def run_payload(run: Run) -> dict[str, Any]:
    return {
        "run_id": run.info.run_id,
        "experiment_id": run.info.experiment_id,
        "status": run.info.status,
        "started_at": timestamp_to_iso(run.info.start_time),
        "ended_at": timestamp_to_iso(run.info.end_time),
        "parameters": dict(sorted(run.data.params.items())),
        "metrics": dict(sorted(run.data.metrics.items())),
        "tags": dict(sorted(run.data.tags.items())),
    }


def export_run(run_id: str, output_path: str | Path, tracking_uri: str) -> Path:
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    parent_run = client.get_run(run_id)
    best_child = find_best_child(client, parent_run)

    payload = {
        "tracking_uri": tracking_uri,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "run": run_payload(parent_run),
        "best_parameters": {
            key.removeprefix("best_"): value
            for key, value in sorted(parent_run.data.params.items())
            if key.startswith("best_")
        },
        "best_trial": run_payload(best_child) if best_child is not None else None,
    }

    resolved_output = resolve_project_path(output_path)
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    resolved_output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return resolved_output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export an MLflow run, metrics and best CV trial to a Git-friendly JSON file"
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
    )
    args = parser.parse_args()
    output = export_run(args.run_id, args.output, args.tracking_uri)
    print(f"MLflow run exported to {output}")


if __name__ == "__main__":
    main()
