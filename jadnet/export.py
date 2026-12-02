"""Export an MLflow run (params, metric histories, artifacts, submission) to a local report folder."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient


def export_runs(tracking_uri: str, experiment: str, run_names: list[str], output_dir: Path) -> list[Path]:
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        raise ValueError(f"experiment '{experiment}' not found in {tracking_uri}")
    runs = client.search_runs([exp.experiment_id], order_by=["attributes.start_time DESC"], max_results=500)
    if run_names:
        runs = [r for r in runs if any(r.info.run_name.startswith(n) for n in run_names)]
    exported = []
    for run in runs:
        target = output_dir / run.info.run_name
        target.mkdir(parents=True, exist_ok=True)
        (target / "params.json").write_text(json.dumps(run.data.params, indent=2, sort_keys=True))
        (target / "tags.json").write_text(
            json.dumps({k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.log-model")}, indent=2)
        )
        (target / "metrics_final.json").write_text(json.dumps(run.data.metrics, indent=2, sort_keys=True))
        rows = []
        for key in run.data.metrics:
            if key.startswith("system/"):
                continue
            rows += [{"metric": key, "step": m.step, "value": m.value, "timestamp": m.timestamp}
                     for m in client.get_metric_history(run.info.run_id, key)]
        pd.DataFrame(rows).sort_values(["metric", "step"]).to_csv(target / "metrics_history.csv", index=False)
        artifacts = target / "artifacts"
        shutil.rmtree(artifacts, ignore_errors=True)
        mlflow.artifacts.download_artifacts(run_id=run.info.run_id, dst_path=str(artifacts))
        for csv in (artifacts / "submission").glob("*.csv"):
            shutil.copy2(csv, target / "submission.csv")
        exported.append(target)
        print(f"exported {run.info.run_name} ({run.info.status}) -> {target}")
    return exported
