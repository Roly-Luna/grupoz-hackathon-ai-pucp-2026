from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.ensemble.blend import Recipe
from src.paths import WorkPaths, read_done

PREDICTIONS_FILE = "predictions.npz"
# Linear models in the order the notebook trains them; models with versions have one sub-folder per version.
LINEAR_MODELS: tuple[str, ...] = ("kernel_ridge", "mos", "day_mos", "utc00_mix8")


@dataclass(frozen=True)
class MemberRun:
    """One member of the ensemble and the folder of its run.

    Attributes:
        component: ``unet_standard``, ``unet_ic``, ``kernel_ridge``, ``mos``, ``day_mos`` or ``utc00_mix8``.
        name: Member name (U-Net name or linear version; the model name for models without versions).
        folder: Run folder in the work directory.
        key: Key of ``predictions.npz`` read by the blend.
        weight: Weight in the U-Net mean (None for linear members).
        command: The CLI command that trains the member (shown when it is missing).
    """

    component: str
    name: str
    folder: Path
    key: str
    weight: float | None
    command: str

    @property
    def predictions(self) -> Path:
        """``predictions.npz`` of the run."""
        return self.folder / PREDICTIONS_FILE


def linear_folder(
    paths: WorkPaths,
    model: str,
    version: str | None,
) -> Path:
    """Run folder of one linear model (and version).

    Args:
        paths: Work-directory layout.
        model: ``kernel_ridge``, ``mos``, ``day_mos`` or ``utc00_mix8``.
        version: Version name (``v3pt3h``, ``m3a`` ...) or None for models without versions.

    Returns:
        ``runs/linear/<model>/<version>`` or ``runs/linear/<model>``.
    """
    folder = paths.linear_run(model)
    return folder / version if version else folder


def planned_runs(
    paths: WorkPaths,
    recipe: Recipe,
) -> list[MemberRun]:
    """Every member the recipe needs, in blend order.

    Args:
        paths: Work-directory layout.
        recipe: The ensemble recipe.

    Returns:
        The 28 U-Nets, then the kernel ridges, the local MOS, the day-view MOS and the 00 UTC map.
    """
    runs = [MemberRun(f"unet_{m.family}", m.name, paths.unet_run(m.name), m.output_key, m.weight,
                      f"python -m src.train_unet --member {m.name}") for m in recipe.unets]
    for model, versions in (("kernel_ridge", recipe.ridge_versions), ("mos", recipe.mos_versions)):
        runs += [MemberRun(model, version, linear_folder(paths, model, version), "test", None,
                           f"python -m src.train_linear --model {model} --version {version}") for version in versions]
    for model in ("day_mos", "utc00_mix8"):
        runs.append(MemberRun(model, model, linear_folder(paths, model, None), "test", None,
                              f"python -m src.train_linear --model {model}"))
    return runs


def run_state(
    run: MemberRun,
) -> str:
    """State of a member run.

    Args:
        run: The member.

    Returns:
        ``done`` (finished real run), ``smoke`` (finished smoke run), ``started`` (folder exists, no ``DONE``)
        or ``missing``.
    """
    done = read_done(run.folder)
    if done is not None:
        return "smoke" if done.get("smoke", False) else "done"
    return "started" if run.folder.exists() else "missing"


def done_info(
    run: MemberRun,
) -> dict[str, Any]:
    """Content of the ``DONE`` marker of a run (empty when not finished).

    Args:
        run: The member.

    Returns:
        The marker content.
    """
    return read_done(run.folder) or {}


def load_prediction(
    run: MemberRun,
) -> tuple[np.ndarray, np.ndarray]:
    """Read the test prediction of a member.

    Args:
        run: The member.

    Returns:
        Prediction (264, 4, 70, 35) with the dtype stored in the file, and its valid times as strings.

    Raises:
        FileNotFoundError: If ``predictions.npz`` is missing.
        KeyError: If the file lacks the key the recipe reads.
    """
    if not run.predictions.is_file():
        raise FileNotFoundError(f"{run.predictions} not found. Train it with: {run.command}")
    with np.load(run.predictions) as saved:
        if run.key not in saved.files:
            raise KeyError(f"{run.predictions} has no '{run.key}' (keys: {saved.files}). Retrain with: {run.command} --force")
        return saved[run.key], saved["test_times"].astype(str)
