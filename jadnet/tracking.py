"""MLflow wrapper: run naming, flattened params, metrics, figures, datasets, tables and the pyfunc model."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mlflow
import mlflow.data
import mlflow.pyfunc
import numpy as np
from matplotlib.figure import Figure
from mlflow.models import infer_signature

from jadnet.config import ExperimentConfig

logging.getLogger("alembic").setLevel(logging.WARNING)

PACKAGE_DIR = Path(__file__).resolve().parent
SERVING_REQUIREMENTS = ("torch", "numpy", "pandas", "pydantic", "pydantic-settings", "pyyaml", "mlflow")


def build_run_name(cfg: ExperimentConfig, started_at: datetime) -> str:
    """e.g. jadnet_k5g_c64_bs16_lr0.0002_ep60_s42_20261125-183000 (UTC).

    k = number of GFS hours in the context, g = full-domain GFS encoder, `_full` = trained on all data.
    """
    data = cfg.data
    return (
        f"{cfg.name}_k{len(data.context_offsets)}{'g' if data.use_coarse_gfs else ''}_c{cfg.model.base_channels}"
        f"_bs{cfg.training.batch_size}_lr{cfg.optimizer.lr:g}_ep{cfg.training.epochs}"
        f"_s{cfg.training.seed}{'_full' if cfg.training.full_data else ''}_{started_at:%Y%m%d-%H%M%S}"
    )


def flatten(tree: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in tree.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat |= flatten(value, f"{name}.")
        else:
            flat[name] = value
    return flat


class MLflowTracker:
    def __init__(self, tracking_uri: str, experiment_name: str, artifact_location: Path) -> None:
        mlflow.set_tracking_uri(tracking_uri)
        if mlflow.get_experiment_by_name(experiment_name) is None:
            # Absolute but NOT resolved: on Modal the mount is a symlink and the mount path is
            # what makes the artifacts resolvable locally after `modal volume get`.
            mlflow.create_experiment(experiment_name, artifact_location=str(artifact_location.absolute()))
        mlflow.set_experiment(experiment_name)

    @contextmanager
    def start_run(
        self,
        run_name: str,
        tags: dict[str, str] | None = None,
        description: str | None = None,
        log_system_metrics: bool = False,
    ) -> Iterator[str]:
        with mlflow.start_run(
            run_name=run_name, tags=tags, description=description, log_system_metrics=log_system_metrics
        ) as run:
            yield run.info.run_id

    def log_params(self, params: Mapping[str, Any]) -> None:
        mlflow.log_params({k: str(v) for k, v in flatten(params).items()})

    def log_metrics(
        self,
        metrics: Mapping[str, float],
        step: int | None = None,
        model_id: str | None = None,
        dataset: mlflow.data.dataset.Dataset | None = None,
    ) -> None:
        """`model_id`/`dataset` link the metrics to a LoggedModel (shown in its Models tab)."""
        clean = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
        mlflow.log_metrics(clean, step=step, model_id=model_id, dataset=dataset if model_id else None)

    def set_tags(self, tags: Mapping[str, Any]) -> None:
        mlflow.set_tags({k: str(v) for k, v in tags.items()})

    def log_artifact(self, path: Path, artifact_path: str | None = None) -> None:
        mlflow.log_artifact(str(path), artifact_path=artifact_path)

    def log_dict(self, data: Mapping[str, Any], filename: str) -> None:
        mlflow.log_dict(dict(data), filename)

    def log_figure(self, figure: Figure, artifact_file: str) -> None:
        """Shown in the run's Artifacts tab (re-logging the same name overwrites it)."""
        mlflow.log_figure(figure, artifact_file, save_kwargs={"dpi": 110})
        plt.close(figure)

    def log_table(self, table: Mapping[str, list[Any]], artifact_file: str) -> None:
        mlflow.log_table(dict(table), artifact_file)

    def log_dataset(
        self, name: str, features: np.ndarray, targets: np.ndarray | None, source: str, context: str
    ) -> mlflow.data.dataset.Dataset:
        """Registers the exact split used (digest + schema) in the run's Datasets section."""
        dataset = mlflow.data.from_numpy(features, source=source, targets=targets, name=name)
        mlflow.log_input(dataset, context=context)
        return dataset

    def log_pyfunc_model(
        self,
        checkpoint: Path,
        static_file: Path,
        input_example: dict[str, np.ndarray],
        output_example: np.ndarray,
        registered_model_name: str | None,
    ) -> str:
        """Logs (and optionally registers) the GFS -> WRF pyfunc model; returns its MLflow model_id."""
        from jadnet.serving import JADNetDownscaler

        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=JADNetDownscaler(),
            artifacts={"checkpoint": str(checkpoint), "static": str(static_file)},
            code_paths=[str(PACKAGE_DIR)],
            signature=infer_signature(input_example, output_example),
            input_example=input_example,
            pip_requirements=[f"{pkg}=={version(pkg)}" for pkg in SERVING_REQUIREMENTS],
            registered_model_name=registered_model_name,
        )
        return info.model_id
