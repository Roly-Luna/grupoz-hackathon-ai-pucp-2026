"""EOF-MLP (CPU) + blend with JADNet runs, on Modal.

    modal run -m modal_app.blend --val-run <jadnet val run name> --full-run <jadnet full-data run name>

In ONE container (single writer of mlflow.db; do not run while a GPU sweep is training):
  1. EOF-MLP on the standard validation fold  -> blended with `--val-run`  = honest validation score
  2. EOF-MLP on all of train.npz              -> blended with `--full-run` = final submission
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

from modal_app.common import ARTIFACTS_DIR, VOLUMES, download_artifact, image, synced_mlflow_db, to_volume_path

app = modal.App("jadnet-blend")


@app.function(image=image, cpu=8.0, memory=16384, timeout=60 * 60, volumes=VOLUMES)
def blend(val_run: str, full_run: str) -> dict:
    from jadnet.config import RuntimeSettings
    from jadnet.eofmlp import EofMlpConfig, run_eof_mlp
    from jadnet.pipeline import run_ensemble

    settings = RuntimeSettings(device="cpu")
    runs = Path(ARTIFACTS_DIR) / "runs"
    out: dict = {}
    with synced_mlflow_db() as sync:
        if val_run:
            out["eofmlp_val"] = run_eof_mlp(EofMlpConfig(), settings)
            out["blend_val"] = run_ensemble([runs / val_run, Path(out["eofmlp_val"]["run_dir"])], settings)
            sync()
        if full_run:
            out["eofmlp_full"] = run_eof_mlp(EofMlpConfig(full_data=True), settings)
            out["blend_full"] = run_ensemble([runs / full_run, Path(out["eofmlp_full"]["run_dir"])], settings)
    return out


@app.local_entrypoint()
def main(val_run: str = "", full_run: str = "") -> None:
    out = blend.remote(val_run, full_run)
    for key, summary in out.items():
        metrics = summary.get("metrics") or {k: v for k, v in summary["final"].items() if k.startswith("final/")}
        print(f"{key}: {summary['run_name']}\n{json.dumps(metrics, indent=2)}")
        local = download_artifact(to_volume_path(summary["submission"]), Path("submissions") / f"{key}_{summary['run_name']}.csv")
        print(f"  submission -> {local}")
