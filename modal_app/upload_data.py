"""Upload the competition files to the Modal volume `jadnet-data`.

    modal run -m modal_app.upload_data [--data-dir data]
"""

from __future__ import annotations

from pathlib import Path

import modal

from modal_app.common import data_volume

app = modal.App("jadnet-upload-data")

DATA_FILES = ("train.npz", "test.npz", "static.npz", "sample_submission.csv")


@app.local_entrypoint()
def main(data_dir: str = "data") -> None:
    missing = [name for name in DATA_FILES if not (Path(data_dir) / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing in {data_dir}: {missing}")
    with data_volume.batch_upload(force=True) as batch:
        for name in DATA_FILES:
            batch.put_file(Path(data_dir) / name, f"/{name}")
    print(f"Uploaded {DATA_FILES} to volume jadnet-data")
