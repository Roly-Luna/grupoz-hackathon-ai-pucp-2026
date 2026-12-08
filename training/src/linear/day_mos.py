from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.data.preprocessing import regrid_bilinear
from src.linear.common import (
    GFS_SHAPE,
    PIXELS,
    day_numbers,
    hour_centre,
    make_field,
    make_shift,
    stencil_groups,
)

Config = dict[str, Any]
DAY_HOURS: tuple[int, ...] = (3, 6, 9, 12, 15, 18, 21)


# ---------------------------------------------------------------- configuration


def build_config(
    settings: dict[str, Any],
) -> Config:
    """Rebuild ``ivmos.with_mult(ivmos.VIEWS["day"], 0.125)`` from the YAML settings.

    Args:
        settings: Content of ``configs/linear/day_mos.yaml``.

    Returns:
        Configuration with ``per_target`` = (thermo, thermo, wind, wind) (shared dictionaries are fitted once).

    Raises:
        ValueError: If an option removed from the port is set.
    """
    base = {key: tuple(value) if isinstance(value, list) else value for key, value in settings["base"].items()}
    if base.get("rh_lapse"):
        raise ValueError("rh_lapse is not used by the day view and is not ported")
    multiplier = float(settings["penalty_multiplier"])
    per_target: list[Config | None] = [None] * 4
    for design in settings["designs"].values():
        blocks = tuple(
            dict(f=name, cells=block["cells"], offs=tuple(block["offsets"]), scale=float(block["scale"]))
            for block in design["blocks"]
            for name in block["fields"]
        )
        cfg = dict(base, blocks=blocks)
        cfg = dict(cfg, lam_neff=cfg["lam_neff"] * multiplier)
        for target in design["targets"]:
            per_target[target] = cfg
    return dict(per_target[0], per_target=tuple(per_target))


# ---------------------------------------------------------------- estimator (ivmos.view_fit_predict)


def view_fit_predict(
    cube: np.ndarray,
    times: pd.DatetimeIndex,
    truth: np.ndarray,
    fit_mask: np.ndarray,
    pred_idx: np.ndarray,
    static: dict[str, np.ndarray],
    train_end: int | None,
    cfg: Config,
    base: np.ndarray | None = None,
    served: tuple[int, ...] = (0, 1, 2, 3),
) -> np.ndarray:
    """Fit on the ``fit_mask`` rows and predict the ``pred_idx`` rows.

    Args:
        cube: GFS of the whole timeline, shape (M, 17, 13, 4).
        times: Valid times, length M.
        truth: WRF, shape (M, 70, 35, 4), read at the fit rows.
        fit_mask: Fit rows, shape (M,).
        pred_idx: Rows to predict.
        static: Static grid fields.
        train_end: Day index anchoring the recency weights; None = last fit day.
        cfg: The configuration (with ``per_target``) or one design.
        base: Optional precomputed bilinear GFS of the timeline, shape (M, 4, 70, 35).
        served: Targets filled by this design (the others stay NaN).

    Returns:
        Prediction, shape (len(pred_idx), 4, 70, 35), float32, NaN at 00 UTC, RH clipped to 0-100.

    Raises:
        KeyError: If a block uses an unknown cell set.
    """
    if cfg.get("per_target"):
        groups: dict[int, tuple[Config, list[int]]] = {}
        for v, sub in enumerate(cfg["per_target"]):
            groups.setdefault(id(sub), (sub, []))[1].append(v)
        out = None
        for sub, targets in groups.values():
            prediction = view_fit_predict(
                cube, times, truth, fit_mask, pred_idx, static, train_end, dict(sub), base, tuple(targets)
            )
            if out is None:
                out = prediction.copy()
            out[..., list(targets), :, :] = prediction[..., list(targets), :, :]
        return out
    m = len(times)
    hour = times.hour.to_numpy()
    pred_idx = np.asarray(pred_idx)
    dnum = day_numbers(times)
    train_end = dnum[fit_mask].max() if train_end is None else train_end
    if base is None:
        base = regrid_bilinear(cube, static["gfs_lats"], static["gfs_lons"], static["wrf_lats"], static["wrf_lons"])
    shift = make_shift(times)
    w = np.exp(-np.abs(train_end - dnum) / cfg["tau"])
    fit_rows = np.flatnonzero(fit_mask & (hour > 0))
    residual = np.zeros((m, 4, PIXELS), np.float64)
    residual[fit_rows] = truth[fit_rows].transpose(0, 3, 1, 2).reshape(len(fit_rows), 4, -1).astype(np.float64) - base[
        fit_rows
    ].reshape(len(fit_rows), 4, -1)
    residual_flat = residual.reshape(m, -1)
    residual_means = hour_centre(residual_flat, hour, fit_rows, w)
    out = np.full((len(pred_idx), 4, PIXELS), np.nan)
    mean_part = np.zeros((len(pred_idx), 4, PIXELS))
    pred_sel = hour[pred_idx] > 0
    pred_hours = np.unique(hour[pred_idx][pred_sel])

    def hour_weights(
        target_hour: int,
    ) -> np.ndarray:
        """Hour-kernel weight of every fit row for one target hour.

        Args:
            target_hour: Hour of the day being fitted.

        Returns:
            Array of shape (len(fit_rows),).
        """
        return cfg["a"] + (1 - cfg["a"]) * np.exp(-0.5 * ((hour[fit_rows] - target_hour) / cfg["sigma"]) ** 2)

    lams = np.array(cfg["lams"], float)
    if cfg.get("lam_neff"):
        day_weight = pd.Series(w[fit_rows]).groupby(dnum[fit_rows]).mean().to_numpy()
        n_eff = day_weight.sum() ** 2 / (day_weight**2).sum()
        lams = lams * cfg["lam_neff"] / n_eff
    fields = {}
    for block in cfg["blocks"]:
        if block["f"] not in fields:
            fields[block["f"]] = make_field(block["f"], cube, dnum).reshape(m, *GFS_SHAPE)
    for pixels, rows, cols in stencil_groups(static, 2):
        blocks, scales = [], []
        for block in cfg["blocks"]:
            field = fields[block["f"]]
            if block["cells"] == "s4":
                cells = field[:, rows][:, :, cols].reshape(m, -1)
            elif block["cells"] == "s2":
                cells = field[:, rows[1:3]][:, :, cols[1:3]].reshape(m, -1)
            else:
                raise KeyError(block["cells"])
            cells = cells.astype(np.float64)
            for offset in block["offs"]:
                blocks.append(cells[shift(offset)])
                scales.append(np.full(cells.shape[1], block.get("scale", 1.0)))
        features = np.hstack(blocks)
        column_weight = np.concatenate(scales)
        hour_centre(features, hour, fit_rows, w)
        features = (
            features
            / (np.sqrt((w[fit_rows, None] * features[fit_rows] ** 2).sum(0) / w[fit_rows].sum()) + 1e-9)
            * column_weight
        )
        fit_features = features[fit_rows]
        target_columns = np.arange(4)[:, None] * PIXELS + pixels[None, :]
        fit_target = residual_flat[fit_rows][:, target_columns.ravel()]
        for target_hour in pred_hours:
            wa = w[fit_rows] * hour_weights(target_hour)
            wa = wa / wa.sum()
            sel = np.flatnonzero(pred_sel & (hour[pred_idx] == target_hour))
            gram = (fit_features * wa[:, None]).T @ fit_features
            ev, vectors = np.linalg.eigh(gram)
            rhs = (vectors.T @ ((fit_features * wa[:, None]).T @ fit_target)).reshape(len(ev), 4, len(pixels))
            pred_design = features[pred_idx[sel]] @ vectors
            for v in served:
                coef = rhs[:, v] / (ev + lams[v])[:, None]
                out[np.ix_(sel, [v], pixels)] = (pred_design @ coef)[:, None, :]
                mean_part[np.ix_(sel, [v], pixels)] = residual_means[target_hour].reshape(4, PIXELS)[v, pixels][
                    None, None, :
                ]
    out = out.reshape(len(pred_idx), 4, 70, 35) + mean_part.reshape(len(pred_idx), 4, 70, 35)
    pred = out + base[pred_idx]
    pred[:, 0] = np.clip(pred[:, 0], 0.0, 100.0)
    return pred.astype(np.float32)


# ---------------------------------------------------------------- API coefficient file (export_day_mix8.py)


def day_designs(
    cfg: Config,
) -> list[tuple[Config, tuple[int, ...]]]:
    """Designs of the day-view MOS and the targets each one predicts.

    Args:
        cfg: The configuration from ``build_config``.

    Returns:
        List of (design, target indices), in the order of first use.
    """
    groups: dict[int, tuple[Config, list[int]]] = {}
    for target, sub in enumerate(cfg["per_target"]):
        groups.setdefault(id(sub), (sub, []))[1].append(target)
    return [(dict(sub), tuple(targets)) for sub, targets in groups.values()]


def day_design_state(
    cfg: Config,
    targets: tuple[int, ...],
    cube: np.ndarray,
    times: pd.DatetimeIndex,
    residual: np.ndarray,
    fit_rows: np.ndarray,
    weights: np.ndarray,
    static: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Fit one day-view design as ``view_fit_predict`` does and keep its state for the target hours.

    Args:
        cfg: The design (blocks, a, sigma, lams, lam_neff).
        targets: WRF variables the design predicts.
        cube: Training GFS, shape (n, 17, 13, 4).
        times: Training valid times.
        residual: Hour-centred WRF minus bilinear GFS, shape (n, 4 * 2450).
        fit_rows: Training rows used in the fit (hours 01-23).
        weights: Recency weight of every row.
        static: Static grid fields.

    Returns:
        Arrays "mean" (groups, hours, p), "scale" (groups, p), "coef" (hours, len(targets), p, 2450) float32 and "lams"
        (len(targets),), the penalties actually used.

    Raises:
        ValueError: If a block uses an hour offset other than 0 or an unknown cell set.
    """
    n = len(times)
    hour = times.hour.to_numpy()
    dnum = day_numbers(times)
    day_weights = pd.Series(weights[fit_rows]).groupby(dnum[fit_rows]).mean().to_numpy()
    lams = np.array(cfg["lams"], float) * cfg["lam_neff"] / (day_weights.sum() ** 2 / (day_weights**2).sum())
    fields = {b["f"]: make_field(b["f"], cube, dnum).reshape(n, *GFS_SHAPE) for b in cfg["blocks"]}
    kernel = {
        h: cfg["a"] + (1 - cfg["a"]) * np.exp(-0.5 * ((hour[fit_rows] - h) / cfg["sigma"]) ** 2) for h in DAY_HOURS
    }
    means, scales, coef = [], [], None
    for pixels, rows, cols in stencil_groups(static, 2):
        columns, column_weight = [], []
        for block in cfg["blocks"]:
            if tuple(block["offs"]) != (0,) or block["cells"] not in ("s4", "s2"):
                raise ValueError(f"Unsupported block {block}")
            r, c = (rows, cols) if block["cells"] == "s4" else (rows[1:3], cols[1:3])
            values = fields[block["f"]][:, r][:, :, c].reshape(n, -1).astype(np.float64)
            columns.append(values)
            column_weight.append(np.full(values.shape[1], block.get("scale", 1.0)))
        features = np.hstack(columns)
        hour_means = hour_centre(features, hour, fit_rows, weights)
        scale = np.concatenate(column_weight) / (
            np.sqrt((weights[fit_rows, None] * features[fit_rows] ** 2).sum(0) / weights[fit_rows].sum()) + 1e-9
        )
        features *= scale
        means.append(np.stack([hour_means[h] for h in DAY_HOURS]))
        scales.append(scale)
        if coef is None:
            coef = np.zeros((len(DAY_HOURS), len(targets), features.shape[1], PIXELS), np.float32)
        fit_features = features[fit_rows]
        target_cols = (np.arange(4)[:, None] * PIXELS + pixels[None, :]).ravel()
        fit_target = residual[fit_rows][:, target_cols]
        for k, h in enumerate(DAY_HOURS):
            wa = weights[fit_rows] * kernel[h]
            wa = wa / wa.sum()
            ev, vectors = np.linalg.eigh((fit_features * wa[:, None]).T @ fit_features)
            rhs = (vectors.T @ ((fit_features * wa[:, None]).T @ fit_target)).reshape(len(ev), 4, len(pixels))
            for j, v in enumerate(targets):
                coef[k, j][:, pixels] = vectors @ (rhs[:, v] / (ev + lams[v])[:, None])
    return {"mean": np.stack(means), "scale": np.stack(scales), "coef": coef, "lams": lams[list(targets)]}


def export_arrays(
    cube: np.ndarray,
    times: pd.DatetimeIndex,
    truth: np.ndarray,
    static: dict[str, np.ndarray],
    cfg: Config,
    settings: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Fit the day-view MOS on the training rows and build the arrays of ``linear/day_mos.npz`` (API format).

    The fit uses the training timeline alone, which is equivalent to the joined timeline of the test fit (offsets are
    0 only and the daily statistics of the training days do not involve the test days).

    Args:
        cube: Training GFS, shape (n, 17, 13, 4).
        times: Training valid times.
        truth: Training WRF, shape (n, 70, 35, 4).
        static: Static grid fields.
        cfg: The configuration from ``build_config``.
        settings: Content of ``configs/linear/day_mos.yaml`` (view name and multiplier for the metadata).

    Returns:
        Arrays in the order written by ``scripts/api_bundle/export_day_mix8.py`` (metadata JSON in ``meta``).

    Raises:
        ValueError: If the designs do not share the recency constant.
    """
    designs = day_designs(cfg)
    taus = {design["tau"] for design, _ in designs}
    if len(taus) != 1:
        raise ValueError(f"Designs with different recency constants: {taus}")
    hour = times.hour.to_numpy()
    dnum = day_numbers(times)
    train_end = dnum.max()
    weights = np.exp(-np.abs(train_end - dnum) / taus.pop())
    fit_rows = np.flatnonzero(hour > 0)
    base = regrid_bilinear(cube, static["gfs_lats"], static["gfs_lons"], static["wrf_lats"], static["wrf_lons"])
    residual = truth.transpose(0, 3, 1, 2).reshape(len(times), -1).astype(np.float64) - base.reshape(len(times), -1)
    del base
    residual_means = hour_centre(residual, hour, fit_rows, weights)
    group_of_pixel = np.empty(PIXELS, dtype=np.int64)
    for index, (pixels, _, _) in enumerate(stencil_groups(static, 2)):
        group_of_pixel[pixels] = index
    arrays: dict[str, np.ndarray] = {
        "residual_mean": np.stack([residual_means[h].reshape(4, PIXELS) for h in DAY_HOURS]),
        "group_of_pixel": group_of_pixel,
    }
    meta: dict[str, Any] = {
        "model": "day-view MOS",
        "view": settings["view"],
        "penalty_multiplier": float(settings["penalty_multiplier"]),
        "hours": list(DAY_HOURS),
        "train_end": str((pd.Timestamp("2024-01-01") + pd.Timedelta(days=int(train_end))).date()),
        "designs": [],
    }
    for k, (design, targets) in enumerate(designs):
        name = ("thermo", "wind")[k] if len(designs) == 2 else f"design{k}"
        state = day_design_state(design, targets, cube, times, residual, fit_rows, weights, static)
        arrays.update({f"{name}_{key}": state[key] for key in ("mean", "scale", "coef")})
        meta["designs"].append(
            {
                "name": name,
                "targets": list(targets),
                "lams": state["lams"].tolist(),
                "blocks": [[b["f"], b["cells"]] for b in design["blocks"]],
            }
        )
        print(
            f"day-view MOS design {name}: targets {targets}, {state['scale'].shape[1]} predictors, "
            f"{state['scale'].shape[0]} groups, lams {state['lams'].round(4)}",
            flush=True,
        )
    return {"meta": np.array(json.dumps(meta)), **arrays}
