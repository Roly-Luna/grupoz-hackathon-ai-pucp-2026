"""Diagnostic figures (north up: WRF row 0 = south, so imshow uses origin='lower').

Every function returns a matplotlib Figure; the caller logs it (mlflow.log_figure) and closes it.
"""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from jadnet import VARIABLES  # noqa: E402

UNITS = {"RH": "%", "T": "K", "U": "m/s", "V": "m/s"}
COLORS = {"RH": "tab:blue", "T": "tab:red", "U": "tab:green", "V": "tab:purple"}


def sample_figure(base: np.ndarray, prediction: np.ndarray, target: np.ndarray, title: str) -> Figure:
    """Rows = variables; columns = bilinear GFS, JADNet, WRF, JADNet - WRF. Arrays (4, H, W)."""
    fig, axes = plt.subplots(len(VARIABLES), 4, figsize=(11, 4 * len(VARIABLES) * 0.9), constrained_layout=True)
    for row, name in enumerate(VARIABLES):
        vmin, vmax = np.percentile(target[row], [1, 99])
        panels = [("GFS bilineal", base[row]), ("JADNet", prediction[row]), ("WRF", target[row])]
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


def _series(history: list[dict[str, float]], key: str) -> tuple[list[float], list[float]]:
    points = [(h["epoch"], h[key]) for h in history if key in h and not math.isnan(h[key])]
    return [p[0] for p in points], [p[1] for p in points]


def learning_curves_figure(history: list[dict[str, float]], baselines: dict[str, float] | None = None) -> Figure:
    """Train vs validation: loss, official skill score, per-variable RMSE/RMSE_clim and learning rate."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    ax_loss, ax_skill, ax_ratio, ax_lr = axes.flat

    for key, label, style in [
        ("train/loss", "train (dropout on, batch mean)", ":"),
        ("train/eval_loss", "train (eval mode)", "--"),
        ("val/loss", "val", "-"),
    ]:
        ax_loss.plot(*_series(history, key), style, marker=".", label=label)
    ax_loss.set(xlabel="epoch", ylabel="loss", title="Loss (standardized residuals)")
    ax_loss.legend()

    ax_skill.plot(*_series(history, "train/skill_score"), "--", marker=".", label="train")
    ax_skill.plot(*_series(history, "val/skill_score"), "-", marker="o", label="val")
    for key, label, color in [
        ("baseline_climatology/skill_score", "val climatology", "gray"),
        ("baseline_bilinear/skill_score", "val bilinear GFS", "black"),
    ]:
        if baselines and key in baselines:
            ax_skill.axhline(baselines[key], color=color, linestyle=":", label=label)
    ax_skill.set(xlabel="epoch", ylabel="1 - mean(RMSE/RMSE_clim)", title="Skill score (Kaggle metric)")
    ax_skill.legend()

    for name in VARIABLES:
        ax_ratio.plot(*_series(history, f"train/ratio_{name}"), "--", color=COLORS[name], alpha=0.7)
        ax_ratio.plot(*_series(history, f"val/ratio_{name}"), "-", marker=".", color=COLORS[name], label=name)
    ax_ratio.set(xlabel="epoch", ylabel="RMSE / RMSE_clim", title="Per variable (dashed = train, solid = val)")
    ax_ratio.legend()

    ax_lr.plot(*_series(history, "lr"), marker=".")
    ax_lr.set(xlabel="epoch", ylabel="learning rate", title="Learning rate (end of epoch)")
    return fig


def hourly_rmse_figure(hours: np.ndarray, ratios: dict[str, np.ndarray]) -> Figure:
    """ratios[method] = (n_hours, 4) RMSE/RMSE_clim per UTC hour; one panel per variable."""
    fig, axes = plt.subplots(1, len(VARIABLES), figsize=(16, 3.8), constrained_layout=True, sharex=True)
    for col, name in enumerate(VARIABLES):
        for method, values in ratios.items():
            axes[col].plot(hours, values[:, col], marker="o", label=method)
        axes[col].set(title=name, xlabel="UTC hour", xticks=hours)
    axes[0].set_ylabel("RMSE / RMSE_clim")
    axes[0].legend()
    fig.suptitle("Validation error by hour of day")
    return fig


def spatial_rmse_figure(rmse_maps: np.ndarray, dem: np.ndarray, title: str) -> Figure:
    """rmse_maps (4, H, W) in physical units, with DEM contours for orientation."""
    fig, axes = plt.subplots(1, len(VARIABLES), figsize=(14, 6), constrained_layout=True)
    for col, name in enumerate(VARIABLES):
        im = axes[col].imshow(rmse_maps[col], origin="lower", cmap="magma")
        axes[col].contour(dem, levels=[2000, 4000], colors="white", linewidths=0.6, origin="lower")
        axes[col].set(title=f"RMSE {name} ({UNITS[name]})", xticks=[], yticks=[])
        fig.colorbar(im, ax=axes[col], shrink=0.7)
    fig.suptitle(title)
    return fig
