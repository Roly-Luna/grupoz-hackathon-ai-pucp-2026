from __future__ import annotations

import os
import platform
import random
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import numpy as np
import torch


def seed_everything(
    seed: int,
    deterministic: bool = True,
) -> None:
    """Seed Python, NumPy and PyTorch (CPU + CUDA) and optionally force determinism.

    Args:
        seed: Global seed.
        deterministic: Force deterministic cuDNN / cuBLAS kernels (warn-only for kernels without one).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Some CUDA kernels (e.g. upsampling backward) have no deterministic version.
        torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(
    worker_id: int,
) -> None:
    """DataLoader ``worker_init_fn``: derive NumPy / random seeds from the torch worker seed.

    Args:
        worker_id: Worker index (unused; the torch seed already includes it).
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(
    seed: int,
) -> torch.Generator:
    """A fresh CPU generator seeded with ``seed`` (one per DataLoader, as in the original).

    Args:
        seed: Seed.

    Returns:
        The generator.
    """
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def resolve_device(
    preference: str = "auto",
) -> torch.device:
    """Pick the device: CUDA, then MPS, then CPU, unless one is forced.

    Args:
        preference: ``auto``, ``cuda``, ``mps`` or ``cpu``.

    Returns:
        The torch device.
    """
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def rng_snapshot() -> dict[str, Any]:
    """Capture the main-process RNG states (Python, NumPy, torch CPU and CUDA).

    Returns:
        A dict that :func:`restore_rng` accepts.
    """
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(
    snapshot: dict[str, Any],
) -> None:
    """Restore the RNG states captured by :func:`rng_snapshot`.

    Args:
        snapshot: Output of :func:`rng_snapshot`.
    """
    random.setstate(snapshot["python"])
    np.random.set_state(snapshot["numpy"])
    torch.set_rng_state(snapshot["torch_cpu"])
    if snapshot["torch_cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(snapshot["torch_cuda"])


def _package_version(
    name: str,
) -> str | None:
    """Installed version of a package.

    Args:
        name: Distribution name.

    Returns:
        The version, or None when not installed.
    """
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def git_commit() -> str | None:
    """HEAD sha of the repository (+ ``-dirty`` with uncommitted changes).

    Returns:
        The commit, or None outside a git checkout.
    """
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=5
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True, timeout=5
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except (OSError, subprocess.SubprocessError):
        return None


def collect_environment() -> dict[str, Any]:
    """Library versions and hardware of the current run (written to ``environment.json``).

    Returns:
        Environment description.
    """
    cuda = torch.cuda.is_available()
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda if cuda else None,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "numpy": np.__version__,
        "pandas": _package_version("pandas"),
        "pydantic": _package_version("pydantic"),
        "git_commit": git_commit(),
    }
