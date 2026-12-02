"""JADNet training on a Modal T4.

    modal run -m modal_app.upload_data                                # once: data/ -> volume jadnet-data
    modal run -m modal_app.train --overrides "training.epochs=1"      # quick check (1 epoch)
    modal run --detach -m modal_app.train                             # full config, survives closing the terminal
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

from modal_app.common import GPU, VOLUMES, download_artifact, image, synced_mlflow_db, to_volume_path

app = modal.App("jadnet-train")


@app.function(image=image, gpu=GPU, cpu=4.0, memory=16384, timeout=4 * 60 * 60, volumes=VOLUMES)
def train(config_yaml: str, overrides: list[str], config_source: str, git_commit: str | None) -> dict:
    import os

    from jadnet.config import RuntimeSettings, parse_config
    from jadnet.pipeline import run_training

    if git_commit:
        os.environ["JADNET_GIT_COMMIT"] = git_commit
    cfg = parse_config(config_yaml, overrides)
    with synced_mlflow_db():
        return run_training(cfg, RuntimeSettings(), config_source=config_source)


@app.local_entrypoint()
def main(config: str = "configs/jadnet.yaml", overrides: str = "", download: bool = True) -> None:
    from jadnet.config import dump_config, parse_config
    from jadnet.reproducibility import git_commit

    items = overrides.split()
    config_yaml = Path(config).read_text()
    cfg = parse_config(config_yaml, items)  # fail fast locally, before requesting a GPU
    print(f"Config OK ({config}, overrides={items}):\n{dump_config(cfg)}")

    summary = train.remote(config_yaml, items, f"{config} {' '.join(items)}".strip(), git_commit())
    print(json.dumps(summary, indent=2))
    if download and summary.get("submission"):
        local = download_artifact(to_volume_path(summary["submission"]), Path("submissions") / f"{summary['run_name']}.csv")
        print(f"Submission downloaded to {local}")
