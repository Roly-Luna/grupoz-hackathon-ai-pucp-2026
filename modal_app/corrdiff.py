"""CorrDiff (regression mean + EDM residual diffusion) on a Modal T4, with cross-fitted regression means.

    modal run --detach -m modal_app.corrdiff --mean-run v2skill_k5g_c64_bs16_lr0.0002_ep60_s42_20261126-002219

1. Cross-fitting: 4 regression U-Nets, each validated on one block of the training period (<= 15 Jun) it never saw.
   Finished folds found on the volume are reused.
2. EDM diffusion of the residual WRF - mu, conditioned on [inputs, mu]; validation uses the mu of `mean_run`.
Everything runs sequentially in ONE container (single writer of mlflow.db).
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

from modal_app.common import ARTIFACTS_DIR, GPU, VOLUMES, download_artifact, image, synced_mlflow_db, to_volume_path

app = modal.App("jadnet-corrdiff")

FOLDS = {  # contiguous blocks of the training period of the standard split (18 Feb - 15 Jun)
    "cf1": ("2024-02-18", "2024-03-17"),
    "cf2": ("2024-03-18", "2024-04-16"),
    "cf3": ("2024-04-17", "2024-05-16"),
    "cf4": ("2024-05-17", "2024-06-15"),
}
FOLD_OVERRIDES = [
    "data.train_end=2024-06-15", "training.fixed_epochs=true", "training.epochs=20", "training.loss=skill",
    "inference.make_submission=false", "tracking.log_model=false",
]


@app.function(image=image, gpu=GPU, cpu=4.0, memory=24576, timeout=6 * 60 * 60, volumes=VOLUMES)
def pipeline(config_yaml: str, mean_run: str, epochs: int, members: int, steps: int, git_commit: str | None) -> dict:
    import os

    import numpy as np

    from jadnet.config import RuntimeSettings, parse_config
    from jadnet.corrdiff import run_corrdiff
    from jadnet.pipeline import run_training

    if git_commit:
        os.environ["JADNET_GIT_COMMIT"] = git_commit
    settings = RuntimeSettings()
    runs = Path(ARTIFACTS_DIR) / "runs"
    fold_runs = []
    with synced_mlflow_db() as sync:
        for name, (start, end) in FOLDS.items():
            done = [d.name for d in sorted(runs.glob(f"{name}_k*")) if (d / "predictions.npz").exists() and "val_all" in np.load(d / "predictions.npz").files]
            if done:
                print(f"CROSSFIT {name}: reusing {done[-1]}", flush=True)
                fold_runs.append(done[-1])
                continue
            cfg = parse_config(config_yaml, [f"name={name}", f"data.holdout=[{start},{end}]", *FOLD_OVERRIDES])
            summary = run_training(cfg, settings, config_source=f"crossfit {name} {start}..{end}")
            fold_runs.append(summary["run_name"])
            sync()
            print(f"CROSSFIT {name}: held-out skill {summary['final']['final/skill_score']:.4f}", flush=True)
        summary = run_corrdiff(settings, mean_run, fold_runs, epochs=epochs, members=members, steps=steps)
    summary["fold_runs"] = fold_runs
    return summary


@app.local_entrypoint()
def main(mean_run: str, config: str = "configs/jadnet.yaml", epochs: int = 50, members: int = 16, steps: int = 18) -> None:
    from jadnet.config import parse_config
    from jadnet.reproducibility import git_commit

    config_yaml = Path(config).read_text()
    for name, (start, end) in FOLDS.items():  # fail fast locally, before requesting a GPU
        parse_config(config_yaml, [f"name={name}", f"data.holdout=[{start},{end}]", *FOLD_OVERRIDES])
    summary = pipeline.remote(config_yaml, mean_run, epochs, members, steps, git_commit())
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
    if summary.get("submission"):
        local = download_artifact(to_volume_path(summary["submission"]), Path("submissions") / f"{summary['run_name']}.csv")
        print(f"Submission downloaded to {local}")
