from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ENV_WORK_DIR = "ANDES_WORK_DIR"
ENV_DATA_DIR = "ANDES_DATA_DIR"
DEFAULT_WORK_DIR = Path("/content/drive/MyDrive/andes3km")

TRAINING_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = TRAINING_ROOT / "configs"
MEMBER_CONFIGS_DIR = CONFIGS_DIR / "members"
LINEAR_CONFIGS_DIR = CONFIGS_DIR / "linear"
ENSEMBLE_CONFIG = CONFIGS_DIR / "ensemble.yaml"
REPO_DATA_DIR = TRAINING_ROOT / "data"

RAW_FILES: tuple[str, ...] = ("train.npz", "test.npz", "static.npz")
OPTIONAL_RAW_FILES: tuple[str, ...] = ("sample_submission.csv",)
DONE_FILE = "DONE"


@dataclass(frozen=True)
class WorkPaths:
    """Paths inside one work directory.

    Attributes:
        root: The work directory itself.
    """

    root: Path

    @property
    def data(self) -> Path:
        """Persistent copy of the raw competition files."""
        return self.root / "data"

    @property
    def processed(self) -> Path:
        """Outputs of ``src.process`` (the feature store contract)."""
        return self.root / "processed"

    @property
    def manifest(self) -> Path:
        """``processed/manifest.json``: checksums, shapes and time ranges of the raw data."""
        return self.processed / "manifest.json"

    @property
    def standardization(self) -> Path:
        """``processed/standardization.json``: the normalizer of the full-data fits."""
        return self.processed / "standardization.json"

    @property
    def splits(self) -> Path:
        """``processed/splits.json``: full-data mode and the validation cuts used in the analysis."""
        return self.processed / "splits.json"

    @property
    def features(self) -> Path:
        """``processed/features.json``: input channels of every member family."""
        return self.processed / "features.json"

    @property
    def time_index(self) -> Path:
        """``processed/time_index.csv``: one row per train / test hour."""
        return self.processed / "time_index.csv"

    @property
    def arrays(self) -> Path:
        """``processed/arrays.npz``: small index arrays the training recomputes and compares."""
        return self.processed / "arrays.npz"

    @property
    def runs(self) -> Path:
        """Root of every training run."""
        return self.root / "runs"

    @property
    def unets(self) -> Path:
        """Root of the U-Net member runs."""
        return self.runs / "unets"

    @property
    def linear(self) -> Path:
        """Root of the linear model runs."""
        return self.runs / "linear"

    @property
    def ensemble(self) -> Path:
        """Blend outputs (fields, submission, report)."""
        return self.root / "ensemble"

    @property
    def bundle(self) -> Path:
        """API bundle (drop-in replacement of ``app_modelo/artifacts``)."""
        return self.root / "bundle"

    @property
    def export_marker(self) -> Path:
        """Folder of the ``DONE`` marker and comparison report of ``src.export_bundle``."""
        return self.ensemble / "export"

    def unet_run(
        self,
        member: str,
    ) -> Path:
        """Run folder of one U-Net member.

        Args:
            member: Member name, e.g. ``fm30d3``.

        Returns:
            ``runs/unets/<member>``.
        """
        return self.unets / member

    def linear_run(
        self,
        model: str,
    ) -> Path:
        """Run folder of one linear model.

        Args:
            model: Model name, e.g. ``kernel_ridge``.

        Returns:
            ``runs/linear/<model>``.
        """
        return self.linear / model

    def raw(
        self,
        name: str,
    ) -> Path:
        """Path of one raw file inside the work directory.

        Args:
            name: File name, e.g. ``train.npz``.

        Returns:
            ``data/<name>``.
        """
        return self.data / name


def resolve_work_dir(
    work: str | Path | None = None,
) -> Path:
    """Work directory from the CLI argument, else ``$ANDES_WORK_DIR``, else the Colab default.

    Args:
        work: Value of the ``--work`` CLI argument (may be None).

    Returns:
        The absolute work directory (not created).
    """
    if work:
        return Path(work).expanduser().resolve()
    env = os.environ.get(ENV_WORK_DIR)
    if env:
        return Path(env).expanduser().resolve()
    return DEFAULT_WORK_DIR


def work_paths(
    work: str | Path | None = None,
) -> WorkPaths:
    """Build the :class:`WorkPaths` of a work directory.

    Args:
        work: Value of the ``--work`` CLI argument (may be None).

    Returns:
        The work-directory layout.
    """
    return WorkPaths(resolve_work_dir(work))


def member_config_path(
    member: str,
) -> Path:
    """YAML config of one U-Net member.

    Args:
        member: Member name, e.g. ``fm30d3``.

    Returns:
        ``configs/members/<member>.yaml``.
    """
    return MEMBER_CONFIGS_DIR / f"{member}.yaml"


def list_members() -> list[str]:
    """Names of every U-Net member with a config in ``configs/members``.

    Returns:
        Sorted member names.
    """
    return sorted(path.stem for path in MEMBER_CONFIGS_DIR.glob("*.yaml"))


def utc_now() -> str:
    """Current UTC time as an ISO-8601 string (seconds).

    Returns:
        e.g. ``2026-12-07T18:30:00+00:00``.
    """
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def write_done(
    folder: Path,
    info: dict[str, Any],
) -> Path:
    """Mark a step as finished by writing ``DONE`` (JSON) last, after every other output.

    Args:
        folder: Step folder.
        info: Free-form details; ``smoke`` (bool) tells a smoke run from a real one.

    Returns:
        Path of the marker.
    """
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / DONE_FILE
    payload = {"finished_utc": utc_now(), "smoke": False, **info}
    tmp = marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(marker)
    return marker


def read_done(
    folder: Path,
) -> dict[str, Any] | None:
    """Read the ``DONE`` marker of a step.

    Args:
        folder: Step folder.

    Returns:
        The marker content, or None when the step is not finished.
    """
    marker = folder / DONE_FILE
    if not marker.is_file():
        return None
    text = marker.read_text().strip()
    try:
        content = json.loads(text) if text else {}
    except json.JSONDecodeError:
        content = {"raw": text}
    content.setdefault("smoke", False)
    return content


def is_done(
    folder: Path,
    smoke: bool = False,
) -> bool:
    """Whether a step finished in the requested mode.

    A real run is never satisfied by a smoke marker; a smoke run is satisfied by either.

    Args:
        folder: Step folder.
        smoke: True when the caller runs in smoke mode.

    Returns:
        True when the step can be skipped.
    """
    done = read_done(folder)
    if done is None:
        return False
    return smoke or not done.get("smoke", False)


def invalidate_downstream(
    paths: WorkPaths,
) -> list[Path]:
    """Remove the ``DONE`` markers of the blend and the bundle export after a model was (re)trained.

    The next ``src.blend`` / ``src.export_bundle`` then rebuilds its outputs from the current models instead of
    skipping as already done.

    Args:
        paths: Work-directory layout.

    Returns:
        The markers that were removed.
    """
    removed = []
    for folder in (paths.ensemble, paths.export_marker):
        marker = folder / DONE_FILE
        if marker.is_file():
            marker.unlink()
            removed.append(marker)
    return removed
