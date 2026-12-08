from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from src import VARIABLES  # noqa: E402

UNITS = {"RH": "%", "T": "K", "U": "m/s", "V": "m/s"}
COLORS = {"RH": "tab:blue", "T": "tab:red", "U": "tab:green", "V": "tab:purple"}


def _series(
    history: list[dict[str, float]],
    key: str,
) -> tuple[list[float], list[float]]:
    """(epochs, values) of one metric, skipping missing / NaN entries.

    Args:
        history: Per-epoch metric dicts.
        key: Metric name.

    Returns:
        x and y lists.
    """
    points = [(h["epoch"], h[key]) for h in history if key in h and not math.isnan(h[key])]
    return [p[0] for p in points], [p[1] for p in points]


def learning_curves_figure(
    history: list[dict[str, float]],
    steps: list[dict[str, float]] | None = None,
) -> Figure:
    """Loss, official skill score on the training eval hours, per-variable ratios and learning rate.

    Args:
        history: Per-epoch metric dicts (``train/loss``, ``train/eval_loss``, ``train/skill_score`` ...).
        steps: Optional per-step dicts (``step``, ``loss``) drawn as a thin line on the loss panel.

    Returns:
        The figure.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    ax_loss, ax_skill, ax_ratio, ax_lr = axes.flat

    if steps and history:
        steps_per_epoch = max(1, max(s["step"] for s in steps) / max(1, len(history)))
        ax_loss.plot(
            [s["step"] / steps_per_epoch for s in steps],
            [s["loss"] for s in steps],
            "-",
            color="lightgray",
            linewidth=0.8,
            label="train (per step)",
        )
    for key, label, style in [
        ("train/loss", "train (dropout on, batch mean)", ":"),
        ("train/eval_loss", "train (eval mode)", "--"),
    ]:
        ax_loss.plot(*_series(history, key), style, marker=".", label=label)
    ax_loss.set(xlabel="epoch", ylabel="loss", title="Loss (skill surrogate on standardized residuals)")
    ax_loss.legend()

    ax_skill.plot(*_series(history, "train/skill_score"), "--", marker=".", label="train eval hours")
    ax_skill.set(xlabel="epoch", ylabel="1 - mean(RMSE/RMSE_clim)", title="Skill score (Kaggle metric, in-sample)")
    ax_skill.legend()

    for name in VARIABLES:
        ax_ratio.plot(*_series(history, f"train/ratio_{name}"), "--", marker=".", color=COLORS[name], label=name)
    ax_ratio.set(xlabel="epoch", ylabel="RMSE / RMSE_clim", title="Per variable (train eval hours)")
    ax_ratio.legend()

    ax_lr.plot(*_series(history, "lr"), marker=".")
    ax_lr.set(xlabel="epoch", ylabel="learning rate", title="Learning rate (end of epoch)")
    return fig


def sample_figure(
    base: np.ndarray,
    prediction: np.ndarray,
    target: np.ndarray,
    title: str,
) -> Figure:
    """Rows = variables; columns = bilinear GFS, JADNet, WRF, JADNet - WRF.

    Args:
        base: (4, H, W) bilinear GFS.
        prediction: (4, H, W) prediction.
        target: (4, H, W) WRF.
        title: Figure title.

    Returns:
        The figure.
    """
    fig, axes = plt.subplots(len(VARIABLES), 4, figsize=(11, 4 * len(VARIABLES) * 0.9), constrained_layout=True)
    for row, name in enumerate(VARIABLES):
        vmin, vmax = np.percentile(target[row], [1, 99])
        panels = [("GFS bilinear", base[row]), ("JADNet", prediction[row]), ("WRF", target[row])]
        for col, (label, field) in enumerate(panels):
            im = axes[row, col].imshow(field, origin="lower", cmap="viridis", vmin=vmin, vmax=vmax)
            axes[row, col].set_title(f"{label} · {name}")
        fig.colorbar(im, ax=axes[row, :3], shrink=0.8, label=UNITS[name])
        error = prediction[row] - target[row]
        lim = float(np.abs(error).max()) or 1.0
        im = axes[row, 3].imshow(error, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
        axes[row, 3].set_title(f"error · {name}")
        fig.colorbar(im, ax=axes[row, 3], shrink=0.8)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title)
    return fig


def save_figure(
    fig: Figure,
    path: Path,
) -> Path:
    """Save a figure as PNG and close it.

    Args:
        fig: The figure.
        path: Output path.

    Returns:
        The path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
