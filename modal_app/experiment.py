"""Run an ad-hoc experiment / analysis script on a Modal T4 instead of the local machine.

    modal run -m modal_app.experiment --script experiments/blend_members.py --args "--flag value"

The script runs inside the training image with the data volume at /data (JADNET_DATA_DIR) and the
artifacts volume at /tmp/jadnet-artifacts (runs/<run>/predictions.npz, ...). It must not write
mlflow.db (single writer: use modal_app.train / sweep / blend for tracked runs). Anything written
under /tmp/jadnet-artifacts/experiments/ is committed to the volume when the script ends.
"""

from __future__ import annotations

from pathlib import Path

import modal

from modal_app.common import ARTIFACTS_DIR, GPU, VOLUMES, artifacts_volume, image

app = modal.App("jadnet-experiment")


@app.function(image=image, gpu=GPU, cpu=8.0, memory=32768, timeout=2 * 60 * 60, volumes=VOLUMES)
def run_script(name: str, source: str, args: list[str]) -> int:
    import subprocess
    import sys

    out_dir = Path(ARTIFACTS_DIR) / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    script = Path("/root") / name
    script.write_text(source)
    code = subprocess.run([sys.executable, str(script), *args], check=False).returncode
    artifacts_volume.commit()
    return code


@app.local_entrypoint()
def main(script: str, args: str = "") -> None:
    path = Path(script)
    code = run_script.remote(path.name, path.read_text(), args.split())
    if code:
        raise SystemExit(f"{script} exited with code {code}")
