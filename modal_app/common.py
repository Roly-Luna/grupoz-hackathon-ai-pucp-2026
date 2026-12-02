"""Shared Modal resources: image, volumes and helpers.

Volumes
- jadnet-data      -> /data                  raw train/test/static npz + sample_submission.csv
- jadnet-artifacts -> /tmp/jadnet-artifacts  runs/<run_name>/ (checkpoints, figures, submission),
                                             mlartifacts/ (MLflow artifacts) and mlflow.db
The artifacts mount path is also used locally (`modal volume get jadnet-artifacts / /tmp/jadnet-artifacts`)
so the absolute artifact paths stored by MLflow resolve on both sides.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import modal

DATA_DIR = "/data"
ARTIFACTS_DIR = "/tmp/jadnet-artifacts"
LOCAL_MLFLOW_DB = "/root/mlflow.db"  # SQLite needs POSIX locks -> work on local disk, sync to the volume.
GPU = "T4"

data_volume = modal.Volume.from_name("jadnet-data", create_if_missing=True)
artifacts_volume = modal.Volume.from_name("jadnet-artifacts", create_if_missing=True)
VOLUMES = {DATA_DIR: data_volume, ARTIFACTS_DIR: artifacts_volume}

image = (
    modal.Image.debian_slim(python_version="3.13")
    .uv_pip_install(
        "torch==2.15.0",
        "numpy==2.5.5",
        "pandas==3.1.1",
        "mlflow==3.18.0",
        "pydantic==2.14.4",
        "pydantic-settings==2.16.3",
        "pyyaml==6.0.4",
        "matplotlib==3.11.2",
        "psutil==7.2.2",  # MLflow system metrics (CPU / RAM / disk)
        "nvidia-ml-py==13.615.71",  # MLflow system metrics (GPU)
    )
    .env(
        {
            "JADNET_DATA_DIR": DATA_DIR,
            "JADNET_ARTIFACTS_DIR": ARTIFACTS_DIR,
            "JADNET_MLFLOW_TRACKING_URI": f"sqlite:///{LOCAL_MLFLOW_DB}",
            "JADNET_DEVICE": "cuda",
            "PYTHONUNBUFFERED": "1",
            "GIT_PYTHON_REFRESH": "quiet",  # no git binary in the image; commit comes from JADNET_GIT_COMMIT
        }
    )
    .add_local_python_source("jadnet", "modal_app")
)


@contextmanager
def synced_mlflow_db() -> Iterator[Callable[[], None]]:
    """Copy mlflow.db from the volume to local disk, and back (+ commit) when the block ends.

    Yields `sync()` to publish intermediate results (e.g. after each run of a sweep).
    Only one container should write the DB at a time: the last copy wins.
    """
    shared = Path(ARTIFACTS_DIR) / "mlflow.db"
    artifacts_volume.reload()
    if shared.exists():
        shutil.copy2(shared, LOCAL_MLFLOW_DB)

    def sync() -> None:
        if Path(LOCAL_MLFLOW_DB).exists():
            shutil.copy2(LOCAL_MLFLOW_DB, shared)
        artifacts_volume.commit()

    try:
        yield sync
    finally:
        sync()


def to_volume_path(container_path: str) -> str:
    """'/tmp/jadnet-artifacts/runs/x/sub.csv' -> 'runs/x/sub.csv' (path inside the volume)."""
    return str(Path(container_path).relative_to(ARTIFACTS_DIR))


def download_artifact(volume_path: str, local_path: Path) -> Path:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    with local_path.open("wb") as fh:
        for chunk in artifacts_volume.read_file(volume_path):
            fh.write(chunk)
    return local_path
