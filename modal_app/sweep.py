"""Sweeps and ensembles on a Modal T4.

    modal run --detach -m modal_app.sweep --phase phase1                 # ablations (configs/sweep_v2.yaml)
    modal run --detach -m modal_app.sweep --phase phase2                 # seeds / full-data fits + ensembles

The variants of a phase run sequentially in ONE container: they share mlflow.db (SQLite on a
volume cannot take concurrent writers), which is synced back to the volume after every run.
A phase may define `<phase>_ensembles: {name: [variant, ...]}` to average members afterwards.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import modal

from modal_app.common import GPU, VOLUMES, download_artifact, image, synced_mlflow_db, to_volume_path

app = modal.App("jadnet-sweep")


@app.function(image=image, gpu=GPU, cpu=4.0, memory=16384, timeout=8 * 60 * 60, volumes=VOLUMES)
def train_many(config_yaml: str, variants: dict[str, list[str]], config_source: str, git_commit: str | None) -> list[dict]:
    import os

    from jadnet.config import RuntimeSettings, parse_config
    from jadnet.pipeline import run_training

    if git_commit:
        os.environ["JADNET_GIT_COMMIT"] = git_commit
    results = []
    with synced_mlflow_db() as sync:
        for name, overrides in variants.items():
            try:
                cfg = parse_config(config_yaml, [f"name={name}", *overrides])
                summary = run_training(cfg, RuntimeSettings(), config_source=f"{config_source} [{name}] {' '.join(overrides)}")
                results.append({"variant": name, **summary})
            except Exception as exc:  # one failing variant must not kill the sweep
                logging.getLogger(__name__).exception("Variant %s failed", name)
                results.append({"variant": name, "error": repr(exc)})
            sync()
            print(f"SWEEP RESULT {json.dumps(_row(results[-1]))}", flush=True)
    return results


@app.function(image=image, cpu=4.0, memory=16384, timeout=60 * 60, volumes=VOLUMES)
def ensemble(run_dirs: list[str]) -> dict:
    from jadnet.config import RuntimeSettings
    from jadnet.pipeline import run_ensemble

    with synced_mlflow_db():
        return run_ensemble([Path(d) for d in run_dirs], RuntimeSettings())


def _row(result: dict) -> dict:
    final = result.get("final", {})
    return {
        "variant": result["variant"],
        "val_skill": final.get("final/skill_score"),
        "train_skill": final.get("final/train_skill_score"),
        "best_epoch": result.get("best_epoch"),
        "epochs": result.get("epochs_run"),
        "min": round(result.get("duration_min", math.nan), 1),
        "run_dir": result.get("run_dir"),
        "error": result.get("error"),
    }


@app.local_entrypoint()
def main(phase: str = "phase1", spec: str = "configs/sweep_v2.yaml", config: str = "configs/jadnet.yaml") -> None:
    import yaml

    from jadnet.config import parse_config
    from jadnet.reproducibility import git_commit

    sweep = yaml.safe_load(Path(spec).read_text())
    variants: dict[str, list[str]] = {name: list(o or []) for name, o in sweep[phase].items()}
    config_yaml = Path(config).read_text()
    for name, overrides in variants.items():  # fail fast locally, before requesting a GPU
        parse_config(config_yaml, [f"name={name}", *overrides])
    print(f"{phase}: {len(variants)} variants -> {list(variants)}")

    results = train_many.remote(config_yaml, variants, f"{config} {spec}:{phase}", git_commit())
    rows = sorted((_row(r) for r in results), key=lambda r: -(r["val_skill"] if r["val_skill"] is not None else -math.inf))
    print("\nLEADERBOARD (validation skill, same split for all)")
    for row in rows:
        print(json.dumps(row))
    for r in results:
        if r.get("submission"):
            download_artifact(to_volume_path(r["submission"]), Path("submissions") / f"{r['run_name']}.csv")

    by_variant = {r["variant"]: r for r in results if "run_dir" in r}
    for name, members in (sweep.get(f"{phase}_ensembles") or {}).items():
        dirs = [by_variant[m]["run_dir"] for m in members if m in by_variant]
        if len(dirs) < 2:
            print(f"Ensemble {name}: not enough finished members ({dirs})")
            continue
        summary = ensemble.remote(dirs)
        local = download_artifact(to_volume_path(summary["submission"]), Path("submissions") / f"{name}_{summary['run_name']}.csv")
        print(f"ENSEMBLE {name}: {json.dumps(summary['metrics'])} -> {local}")
