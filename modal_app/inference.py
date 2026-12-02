"""Test-set inference from a checkpoint stored in the jadnet-artifacts volume.

    modal run -m modal_app.inference --run-name <run_name> [--checkpoint best.pt]
"""

from __future__ import annotations

from pathlib import Path

import modal

from modal_app.common import (
    ARTIFACTS_DIR,
    GPU,
    VOLUMES,
    artifacts_volume,
    download_artifact,
    image,
    to_volume_path,
)

app = modal.App("jadnet-inference")


@app.function(image=image, gpu=GPU, timeout=30 * 60, volumes=VOLUMES)
def predict(run_name: str, checkpoint: str) -> str:
    from jadnet.config import RuntimeSettings
    from jadnet.pipeline import run_inference

    artifacts_volume.reload()
    run_dir = Path(ARTIFACTS_DIR) / "runs" / run_name
    ckpt = run_dir / "checkpoints" / checkpoint
    output = run_inference(ckpt, RuntimeSettings(), run_dir / f"submission_{ckpt.stem}.csv")
    artifacts_volume.commit()
    return str(output)


@app.local_entrypoint()
def main(run_name: str, checkpoint: str = "best.pt") -> None:
    remote = predict.remote(run_name, checkpoint)
    local = download_artifact(to_volume_path(remote), Path("submissions") / f"{run_name}_{Path(checkpoint).stem}.csv")
    print(f"Submission downloaded to {local}")