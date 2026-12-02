"""U-Net + per-hour ridge on Modal (CPU): validation of the average on the standard fold and the full-data submission.

    modal run -m modal_app.hybrid --near-run <U-Net run validated on 17-30 Jun> --full-run <U-Net run trained on all data>

In ONE container (single writer of mlflow.db; do not run while a GPU job is training):
  1. ridge on the standard validation fold      -> averaged with `--near-run` = honest validation score (near regime)
  2. ridge on the extrapolation fold (far regime: train < 15 May, validate June); scored against the U-Net locally
  3. ridge on all of train.npz                  -> averaged with `--full-run` = submission
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

from modal_app.common import ARTIFACTS_DIR, VOLUMES, download_artifact, image, synced_mlflow_db, to_volume_path

app = modal.App("jadnet-hybrid")


@app.function(image=image, cpu=8.0, memory=32768, timeout=60 * 60, volumes=VOLUMES)
def hybrid(near_run: str, full_run: str) -> dict:
    from jadnet.config import RuntimeSettings
    from jadnet.pipeline import run_ensemble
    from jadnet.ridge import RidgeConfig, run_ridge

    settings = RuntimeSettings(device="cpu")
    runs = Path(ARTIFACTS_DIR) / "runs"
    out: dict = {}
    with synced_mlflow_db() as sync:
        out["ridge_near"] = run_ridge(RidgeConfig(), settings)
        out["hybrid_near"] = run_ensemble([runs / near_run, Path(out["ridge_near"]["run_dir"])], settings)
        sync()
        out["ridge_far"] = run_ridge(RidgeConfig(name="ridgefar", val_days=30, embargo_hours=408), settings)
        sync()
        out["ridge_full"] = run_ridge(RidgeConfig(full_data=True), settings)
        out["hybrid_full"] = run_ensemble([runs / full_run, Path(out["ridge_full"]["run_dir"])], settings)
    return out


@app.local_entrypoint()
def main(near_run: str, full_run: str) -> None:
    out = hybrid.remote(near_run, full_run)
    for key, summary in out.items():
        metrics = summary.get("metrics") or summary["final"]
        print(f"{key}: {summary['run_name']}\n{json.dumps(metrics, indent=2)}")
        local = download_artifact(to_volume_path(summary["submission"]), Path("submissions") / f"{key}_{summary['run_name']}.csv")
        print(f"  submission -> {local}")
        if key.startswith("ridge"):  # predictions for local analysis
            run_dir = Path("/tmp/jadnet-artifacts/runs") / summary["run_name"]
            download_artifact(f"runs/{summary['run_name']}/predictions.npz", run_dir / "predictions.npz")
    print("App completed.")
