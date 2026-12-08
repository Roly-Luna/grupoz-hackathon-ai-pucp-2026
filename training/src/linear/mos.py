from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

from src.data.preprocessing import regrid_bilinear
from src.linear.common import (
    GFS_SHAPE,
    PIXELS,
    Timeline,
    day_numbers,
    hour_centre,
    make_field,
    make_shift,
    stencil_groups,
)

Config = dict[str, Any]
SCORED_HOURS: tuple[int, ...] = (3, 6, 9, 12, 15, 18, 21)
STENCIL_HALF = 2


# ---------------------------------------------------------------- configuration


def _as_config(
    values: dict[str, Any],
) -> Config:
    """Turn YAML lists into the tuples used by the original configuration dictionaries.

    Args:
        values: Settings read from YAML.

    Returns:
        A copy with every list replaced by a tuple.
    """
    return {key: tuple(value) if isinstance(value, list) else value for key, value in values.items()}


def _with(
    base: Config,
    targets: tuple[int, ...] = (0, 1, 2, 3),
    **options: Any,
) -> Config:
    """A per-target version with ``options`` added to the configurations of ``targets`` (``jadnet.mos._with``).

    Args:
        base: A version with ``per_target``.
        targets: Targets whose configuration gets the options (each one becomes a new dictionary).
        **options: Settings to add.

    Returns:
        The new version.
    """
    per_target = tuple(dict(c, **options) if i in targets else c for i, c in enumerate(base["per_target"]))
    return dict(base, per_target=per_target)


def build_versions(
    settings: dict[str, Any],
) -> dict[str, Config]:
    """Rebuild the ``jadnet.mos`` configuration dictionaries of the v10b MOS versions from the YAML settings.

    The result has the same keys, values and object sharing as ``jadnet.mos.VERSIONS[v]`` (targets that share a
    dictionary come from one fit).

    Args:
        settings: Content of ``configs/linear/mos.yaml``.

    Returns:
        Mapping version -> configuration with ``per_target`` (RH, T, U, V), in YAML order.

    Raises:
        ValueError: If an option removed from the port (first, pcs, smooth) is set.
    """
    defaults = _as_config(settings["defaults"])
    if defaults["first"] or defaults["pcs"] or defaults["smooth"]:
        raise ValueError("The options first, pcs and smooth are not used by v10b and are not ported")
    m2 = dict(defaults, **_as_config(settings["m2"]))
    norh = dict(m2, fvars=tuple(settings["wind_fvars"]))
    uvdir = dict(settings["uvdir"])
    versions = {}
    for name, spec in settings["versions"].items():
        offsets = tuple(spec["offsets"])
        full = dict(m2, lam_neff=float(spec["lam_neff"]), offsets=offsets)
        wind = dict(norh, lam_neff=float(spec["lam_neff"]), offsets=offsets)
        cfg = dict(full, per_target=(full, full, wind, wind))
        if spec.get("wind_uvdir"):
            cfg = _with(cfg, (2, 3), uvdir=uvdir)
        if spec.get("pool"):
            cfg = _with(cfg, pool=tuple(spec["pool"]))
        versions[name] = cfg
    return versions


# ---------------------------------------------------------------- estimator (jadnet.mos.mos_fit_predict)


def mos_fit_predict(
    cube: np.ndarray,
    times: pd.DatetimeIndex,
    truth: np.ndarray,
    fit_mask: np.ndarray,
    pred_idx: np.ndarray,
    static: dict[str, np.ndarray],
    train_end: int | None,
    cfg: Config,
    base: np.ndarray | None = None,
    verbose: bool = False,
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
        cfg: A version (with ``per_target``) or one per-target configuration.
        base: Optional precomputed bilinear GFS of the timeline, shape (M, 4, 70, 35).
        verbose: Print the effective sample size and penalties.

    Returns:
        Prediction, shape (len(pred_idx), 4, 70, 35), float32, NaN at 00 UTC, RH clipped to 0-100.
    """
    if cfg.get("per_target"):  # one configuration per WRF target; identical dictionaries are fitted once
        out, done = None, {}
        for v, sub in enumerate(cfg["per_target"]):
            if id(sub) not in done:
                done[id(sub)] = mos_fit_predict(
                    cube, times, truth, fit_mask, pred_idx, static, train_end, sub, base, verbose
                )
            if out is None:
                out = done[id(sub)].copy()
            out[:, v] = done[id(sub)][:, v]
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
    # Target residual, centred per hour (all pixels at once): (M, 4, 2450).
    residual = np.zeros((m, 4, PIXELS), np.float64)
    residual[fit_rows] = truth[fit_rows].transpose(0, 3, 1, 2).reshape(len(fit_rows), 4, -1).astype(np.float64) - base[
        fit_rows
    ].reshape(len(fit_rows), 4, -1)
    residual_flat = residual.reshape(m, -1)
    residual_means = hour_centre(residual_flat, hour, fit_rows, w)  # rows outside the fit are unused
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
        if verbose:
            print(f"   n_eff {n_eff:.1f} days -> lams {lams.round(3)}", flush=True)
    derived = None
    if cfg.get("fields"):
        derived = np.stack([make_field(f, cube, dnum).reshape(m, *GFS_SHAPE) for f in cfg["fields"]], -1)
    for pixels, rows, cols in stencil_groups(static, cfg["half"]):
        cells = cube[:, rows][:, :, cols][..., list(cfg["fvars"])].reshape(m, -1).astype(np.float64)
        if derived is not None:
            cells = np.hstack([cells, derived[:, rows][:, :, cols].reshape(m, -1)])
        blocks = [cells[shift(o)] for o in cfg["offsets"]]
        features = np.hstack(blocks)
        hour_centre(features, hour, fit_rows, w)
        sd = np.sqrt((w[fit_rows, None] * features[fit_rows] ** 2).sum(0) / w[fit_rows].sum()) + 1e-9
        features /= sd
        if derived is not None and cfg["fscale"] != 1.0:  # down-weight the derived-field columns
            per_block = cells.shape[1]
            n_raw = len(rows) * len(cols) * len(cfg["fvars"])
            for j in range(len(blocks)):
                features[:, j * per_block + n_raw : (j + 1) * per_block] *= cfg["fscale"]
        with_directions = None
        if cfg.get("uvdir"):  # wind-direction rectifiers on the 2 x 2 enclosing cells, U and V targets only
            sub_rows, sub_cols = rows[1:3], cols[1:3]
            n_dir = cfg["uvdir"].get("ndir", 8)
            angles = np.arange(n_dir) * 2 * np.pi / n_dir
            u = cube[:, sub_rows][:, :, sub_cols][..., 2].reshape(m, -1).astype(np.float64)
            v = cube[:, sub_rows][:, :, sub_cols][..., 3].reshape(m, -1).astype(np.float64)
            directions = np.maximum(u[:, :, None] * np.cos(angles) + v[:, :, None] * np.sin(angles), 0).reshape(m, -1)
            hour_centre(directions, hour, fit_rows, w)
            directions /= np.sqrt((w[fit_rows, None] * directions[fit_rows] ** 2).sum(0) / w[fit_rows].sum()) + 1e-9
            with_directions = np.hstack([features, directions * cfg["uvdir"]["scale"]])
        fit_features = features[fit_rows]
        if with_directions is None:
            designs = [(features, fit_features, range(4))]
        else:
            designs = [(features, fit_features, (0, 1)), (with_directions, with_directions[fit_rows], (2, 3))]
        target_columns = np.arange(4)[:, None] * PIXELS + pixels[None, :]  # (4, npix) columns of residual_flat
        fit_target = residual_flat[fit_rows][:, target_columns.ravel()]
        for target_hour in pred_hours:
            wa = w[fit_rows] * hour_weights(target_hour)
            wa = wa / wa.sum()
            sel = np.flatnonzero(pred_sel & (hour[pred_idx] == target_hour))
            for design, fit_design, served in designs:
                gram = (fit_design * wa[:, None]).T @ fit_design
                ev, vectors = np.linalg.eigh(gram)
                rhs = vectors.T @ ((fit_design * wa[:, None]).T @ fit_target)  # (p, 4 * npix)
                pred_design = design[pred_idx[sel]] @ vectors
                rhs = rhs.reshape(len(ev), 4, len(pixels))
                for v in served:
                    if cfg.get("pool"):  # shrink each pixel's coefficients toward its group's mean coefficients
                        mean_factor, deviation_factor = cfg["pool"]
                        r = rhs[:, v]
                        r_mean = r.mean(1, keepdims=True)
                        coef = (r - r_mean) / (ev + lams[v] * deviation_factor)[:, None] + r_mean / (
                            ev + lams[v] * mean_factor
                        )[:, None]
                    else:
                        coef = rhs[:, v] / (ev + lams[v])[:, None]
                    out[np.ix_(sel, [v], pixels)] = (pred_design @ coef)[:, None, :]
                    mean_part[np.ix_(sel, [v], pixels)] = residual_means[target_hour].reshape(4, PIXELS)[v, pixels][
                        None, None, :
                    ]
    out = out.reshape(len(pred_idx), 4, 70, 35)
    out = out + mean_part.reshape(out.shape)
    pred = out + base[pred_idx]
    pred[:, 0] = np.clip(pred[:, 0], 0.0, 100.0)
    return pred.astype(np.float32)


# ---------------------------------------------------------------- API coefficient file (export_ridge_mos.py)


@dataclass
class MosDesign:
    """One distinct MOS sub-configuration and the (member, target) pairs it serves.

    Attributes:
        cfg: The sub-configuration.
        users: (member name, target variable) pairs.
    """

    cfg: Config
    users: list[tuple[str, int]]

    @property
    def targets(self) -> list[int]:
        """Target variables served by the design.

        Returns:
            Sorted distinct targets.
        """
        return sorted({target for _, target in self.users})


def mos_designs(
    versions: dict[str, Config],
) -> list[MosDesign]:
    """Distinct sub-configurations of the members with their users, after checking the shared settings.

    Args:
        versions: Member name -> configuration, in bundle order.

    Returns:
        The designs, in order of first use.

    Raises:
        ValueError: If the members do not share the settings the exact merge relies on.
    """
    designs: list[MosDesign] = []
    for member, cfg_member in versions.items():
        for target, sub in enumerate(cfg_member["per_target"]):
            cfg = dict(sub)
            match = next((design for design in designs if design.cfg == cfg), None)
            if match is None:
                designs.append(MosDesign(cfg, [(member, target)]))
            else:
                match.users.append((member, target))
    reference = designs[0].cfg
    direction = reference_direction(designs)
    for design in designs:
        cfg = design.cfg
        for key in ("half", "tau", "a", "sigma", "fields", "fscale"):
            if cfg[key] != reference[key]:
                raise ValueError(f"MOS members differ in {key}")
        if cfg["first"] or cfg["pcs"] or cfg["smooth"] or not cfg["lam_neff"]:
            raise ValueError("Unsupported MOS options for the merged export")
        if cfg.get("uvdir") and (not set(design.targets) <= {2, 3} or cfg["uvdir"] != direction):
            raise ValueError("Wind directions must serve U and V only, with shared settings")
        if 0 in design.targets and tuple(cfg["fvars"]) != (0, 1, 2, 3):
            raise ValueError("RH designs must use the four GFS variables")
    return designs


def reference_direction(
    designs: list[MosDesign],
) -> dict[str, Any]:
    """Wind-direction settings shared by every design that uses them.

    Args:
        designs: The designs.

    Returns:
        The ``uvdir`` dictionary of the first design that has one.
    """
    return next(design.cfg["uvdir"] for design in designs if design.cfg.get("uvdir"))


def union_offsets(
    designs: list[MosDesign],
) -> tuple[int, ...]:
    """Hour offsets of all designs, the longest list first so that every RH design uses a prefix of the columns.

    Args:
        designs: The designs.

    Returns:
        The ordered union of offsets.

    Raises:
        ValueError: If an RH design's offsets are not a prefix of the union.
    """
    offsets = list(max((design.cfg["offsets"] for design in designs), key=len))
    for design in designs:
        offsets += [o for o in design.cfg["offsets"] if o not in offsets]
    for design in designs:
        if 0 in design.targets and tuple(offsets[: len(design.cfg["offsets"])]) != tuple(design.cfg["offsets"]):
            raise ValueError("RH design offsets must be a prefix of the shared offsets")
    return tuple(offsets)


def design_columns(
    cfg: Config,
    offsets: tuple[int, ...],
    fields: int,
    directions: int,
) -> np.ndarray:
    """Columns of the shared predictor layout that a design uses, in the design's own column order.

    Args:
        cfg: The design configuration.
        offsets: Hour offsets of the shared layout.
        fields: Number of derived fields.
        directions: Number of wind directions in the shared layout.

    Returns:
        Integer column indices.
    """
    cells = (2 * STENCIL_HALF) ** 2
    per_block = cells * (4 + fields)
    columns = []
    for offset in cfg["offsets"]:
        start = offsets.index(offset) * per_block
        columns += [start + cell * 4 + v for cell in range(cells) for v in cfg["fvars"]]
        columns += [start + cells * 4 + cell * fields + f for cell in range(cells) for f in range(fields)]
    if cfg.get("uvdir"):
        columns += list(range(len(offsets) * per_block, len(offsets) * per_block + 4 * directions))
    return np.array(columns)


def column_scale(
    offsets: tuple[int, ...],
    fields: int,
    directions: int,
    field_scale: float,
    direction_scale: float,
) -> np.ndarray:
    """Weight of every standardized predictor of the shared layout.

    Args:
        offsets: Hour offsets of the shared layout.
        fields: Number of derived fields.
        directions: Number of wind directions.
        field_scale: Weight of the derived-field columns.
        direction_scale: Weight of the wind-direction columns.

    Returns:
        Array of shape (P,).
    """
    cells = (2 * STENCIL_HALF) ** 2
    block = np.concatenate([np.ones(cells * 4), np.full(cells * fields, field_scale)])
    return np.concatenate([np.tile(block, len(offsets)), np.full(4 * directions, direction_scale)])


def solve_design(
    gram: np.ndarray,
    rhs: np.ndarray,
    penalty: float,
    pool: tuple[float, float] | None,
) -> np.ndarray:
    """Ridge coefficients of every pixel of a group for one target (the MOS solve written with Cholesky).

    Args:
        gram: Weighted predictor Gram matrix, shape (p, p).
        rhs: Weighted predictor-target products, shape (p, pixels).
        penalty: Ridge penalty of the target.
        pool: Optional (mean factor, deviation factor) that shrinks each pixel toward the group mean.

    Returns:
        Coefficients, shape (p, pixels).
    """
    eye = np.eye(len(gram))
    if pool is None:
        return cho_solve(cho_factor(gram + penalty * eye), rhs)
    mean_factor, deviation_factor = pool
    mean = rhs.mean(1, keepdims=True)
    return cho_solve(cho_factor(gram + penalty * deviation_factor * eye), rhs - mean) + cho_solve(
        cho_factor(gram + penalty * mean_factor * eye), mean
    )


def hour_row_weights(
    weights: np.ndarray,
    hours: np.ndarray,
    share: float,
    sigma: float,
) -> np.ndarray:
    """Normalized row weights of the fit for every scored hour: recency times hour similarity.

    Args:
        weights: Recency weights of the fit rows, shape (n,).
        hours: Hour of the day of the fit rows, shape (n,).
        share: Constant part of the hour similarity.
        sigma: Width in hours of its Gaussian part.

    Returns:
        Array of shape (len(SCORED_HOURS), n); every row sums to 1.
    """
    rows = np.stack(
        [weights * (share + (1 - share) * np.exp(-0.5 * ((hours - hour) / sigma) ** 2)) for hour in SCORED_HOURS]
    )
    return rows / rows.sum(1, keepdims=True)


def group_features(
    cube: np.ndarray,
    derived: np.ndarray,
    gfs_rows: np.ndarray,
    gfs_cols: np.ndarray,
    neighbours: list[np.ndarray],
    directions: int,
) -> np.ndarray:
    """Raw predictors of one stencil group in the shared column layout (``service.core.mos.group_features``).

    Per hour offset: the 4 x 4 cells of RH, T, U, V (cell-major, variable-minor), then the 4 x 4 cells of the
    derived fields (cell-major, field-minor); after all offsets, the rectified wind directions on the 2 x 2 cells.

    Args:
        cube: GFS fields, shape (n, 17, 13, 4).
        derived: Derived fields, shape (n, 17, 13, k).
        gfs_rows: The 4 GFS rows of the group's stencil.
        gfs_cols: The 4 GFS columns of the group's stencil.
        neighbours: For every hour offset, the row read by each frame.
        directions: Number of wind directions.

    Returns:
        Array of shape (n, len(neighbours) * 16 * (4 + k) + 4 * directions), float64.
    """
    n = len(cube)
    cells = np.hstack(
        [
            cube[:, gfs_rows][:, :, gfs_cols].reshape(n, -1).astype(np.float64),
            derived[:, gfs_rows][:, :, gfs_cols].reshape(n, -1),
        ]
    )
    blocks = [cells[rows] for rows in neighbours]
    enclosing = cube[:, gfs_rows[1:3]][:, :, gfs_cols[1:3]].reshape(n, -1, 4).astype(np.float64)
    angles = np.arange(directions) * 2 * np.pi / directions
    projected = enclosing[:, :, 2, None] * np.cos(angles) + enclosing[:, :, 3, None] * np.sin(angles)
    return np.hstack([*blocks, np.maximum(projected, 0).reshape(n, -1)])


def standardize_group(
    raw: np.ndarray,
    hours: np.ndarray,
    fit_rows: np.ndarray,
    weights: np.ndarray,
    scale: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centre a group's raw predictors per hour of the day and standardize them.

    Args:
        raw: Raw predictors of every frame, shape (M, P); centred in place.
        hours: Hour of the day of every frame, shape (M,).
        fit_rows: Fit frames (training, hours 01-23).
        weights: Recency weights of every frame, shape (M,).
        scale: Weight of every standardized predictor, shape (P,).

    Returns:
        Hour means at the scored hours (len(SCORED_HOURS), P), standard deviations (P,) and the standardized predictors
        of the fit rows (len(fit_rows), P).
    """
    means = hour_centre(raw, hours, fit_rows, weights)
    sd = np.sqrt((weights[fit_rows, None] * raw[fit_rows] ** 2).sum(0) / weights[fit_rows].sum()) + 1e-9
    return np.stack([means[hour] for hour in SCORED_HOURS]), sd, raw[fit_rows] / sd * scale


def fit_design(
    design_x: np.ndarray,
    targets: np.ndarray,
    row_weights: np.ndarray,
    penalties: np.ndarray,
    pool: tuple[float, float] | None,
) -> np.ndarray:
    """Coefficients of one design for every scored hour and target, for the pixels of one group.

    Args:
        design_x: Standardized predictors of the fit rows, shape (n, p).
        targets: Hour-centred residuals of the fit rows for the served targets, shape (n, k, pixels).
        row_weights: Normalized row weights per scored hour, shape (len(SCORED_HOURS), n).
        penalties: Ridge penalty of each served target, shape (k,).
        pool: Optional pooling toward the group mean (see ``solve_design``).

    Returns:
        Array of shape (len(SCORED_HOURS), k, p, pixels).
    """
    coef = np.empty((len(row_weights), targets.shape[1], design_x.shape[1], targets.shape[2]))
    for h, weight in enumerate(row_weights):
        weighted = design_x * weight[:, None]
        gram = weighted.T @ design_x
        for k in range(targets.shape[1]):
            coef[h, k] = solve_design(gram, weighted.T @ targets[:, k], penalties[k], pool)
    return coef


def export_arrays(
    timeline: Timeline,
    versions: dict[str, Config],
    static: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Fit the members on the fit rows and build the arrays of ``linear/mos.npz`` (API format).

    T, U, V coefficients are averaged over the members into one set (exact: same standardized predictors, no clip);
    RH keeps one set per distinct design (each member is clipped before the mean).

    Args:
        timeline: The joined timeline.
        versions: Member name -> configuration, in bundle order.
        static: Static grid fields.

    Returns:
        Arrays in the order written by ``scripts/api_bundle/export_ridge_mos.py`` (metadata JSON in ``meta``).
    """
    names = list(versions)
    print("MOS: fitting", tuple(names), flush=True)
    designs = mos_designs(versions)
    reference, direction = designs[0].cfg, reference_direction(designs)
    offsets = union_offsets(designs)
    fields, n_dir = tuple(reference["fields"]), direction.get("ndir", 8)
    scale = column_scale(offsets, len(fields), n_dir, reference["fscale"], direction["scale"])
    hours, days = timeline.times.hour.to_numpy(), day_numbers(timeline.times)
    train_end = int(days[timeline.fit].max())
    weights = np.exp(-np.abs(train_end - days) / reference["tau"])
    fit_rows = np.flatnonzero(timeline.fit & (hours > 0))
    # WRF - bilinear GFS (float64) on the fit rows, zero elsewhere (the exporter's joined timeline).
    fit_all = np.flatnonzero(timeline.fit)
    base = regrid_bilinear(
        timeline.cube[fit_all], static["gfs_lats"], static["gfs_lons"], static["wrf_lats"], static["wrf_lons"]
    )
    residual = np.zeros((len(hours), 4, PIXELS))
    residual[fit_all] = (timeline.truth[fit_all].transpose(0, 3, 1, 2).astype(np.float64) - base).reshape(
        len(fit_all), 4, PIXELS
    )
    del base
    residual = residual.reshape(len(hours), -1)
    residual_means = hour_centre(residual, hours, fit_rows, weights)
    residual_fit = residual[fit_rows].reshape(len(fit_rows), 4, PIXELS)
    del residual
    day_weight = pd.Series(weights[fit_rows]).groupby(days[fit_rows]).mean().to_numpy()
    n_eff = day_weight.sum() ** 2 / (day_weight**2).sum()
    row_weights = hour_row_weights(weights[fit_rows], hours[fit_rows], reference["a"], reference["sigma"])
    rh_designs = [design for design in designs if 0 in design.targets]
    print(
        f"  offsets {offsets}, {len(designs)} distinct designs, {len(rh_designs)} distinct RH members, "
        f"n_eff {n_eff:.2f} days",
        flush=True,
    )
    for design in designs:
        print(
            f"   design targets {design.targets} users {design.users} offsets {design.cfg['offsets']} "
            f"fvars {design.cfg['fvars']} uvdir {bool(design.cfg.get('uvdir'))} pool {design.cfg.get('pool')} "
            f"lam_neff {design.cfg['lam_neff']}",
            flush=True,
        )
    columns = [design_columns(design.cfg, offsets, len(fields), n_dir) for design in designs]
    derived = np.stack([make_field(name, timeline.cube, days).reshape(len(hours), *GFS_SHAPE) for name in fields], -1)
    shift = make_shift(timeline.times)
    neighbours = [shift(offset) for offset in offsets]
    groups = stencil_groups(static, STENCIL_HALF)
    feature_mean = np.zeros((len(groups), len(SCORED_HOURS), len(scale)))
    feature_sd = np.zeros((len(groups), len(scale)))
    coef_tuv = np.zeros((len(SCORED_HOURS), 3, len(scale), PIXELS))
    coef_rh = [np.zeros((len(SCORED_HOURS), len(columns[designs.index(d)]), PIXELS), np.float32) for d in rh_designs]
    group_of_pixel = np.empty(PIXELS, dtype=np.int64)
    for g, (pixels, gfs_rows, gfs_cols) in enumerate(groups):
        group_of_pixel[pixels] = g
        raw = group_features(timeline.cube, derived, gfs_rows, gfs_cols, neighbours, n_dir)
        feature_mean[g], feature_sd[g], standardized = standardize_group(raw, hours, fit_rows, weights, scale)
        for design, design_cols in zip(designs, columns):
            penalties = np.array(design.cfg["lams"], float)[design.targets] * design.cfg["lam_neff"] / n_eff
            coef = fit_design(
                standardized[:, design_cols],
                residual_fit[:, design.targets][:, :, pixels],
                row_weights,
                penalties,
                design.cfg.get("pool"),
            )
            for k, target in enumerate(design.targets):
                users = sum(used == target for _, used in design.users)
                if target == 0:
                    coef_rh[rh_designs.index(design)][:, :, pixels] = coef[:, k]
                else:
                    coef_tuv[:, target - 1, design_cols[:, None], pixels[None, :]] += coef[:, k] * users / len(names)
        print(f"  group {g + 1}/{len(groups)}: {len(pixels)} pixels", flush=True)
    rh_meta = [
        dict(
            members=[m for m, t in d.users if t == 0],
            columns=int(coef_rh[i].shape[1]),
            weight=sum(t == 0 for _, t in d.users) / len(names),
        )
        for i, d in enumerate(rh_designs)
    ]
    meta = dict(
        members=names,
        offsets=list(offsets),
        fields=list(fields),
        directions=n_dir,
        hours=list(SCORED_HOURS),
        rh_members=rh_meta,
        train_end_day=train_end,
    )
    arrays = {
        "meta": np.array(json.dumps(meta)),
        "feature_mean": feature_mean,
        "feature_sd": feature_sd,
        "feature_scale": scale,
        "group_of_pixel": group_of_pixel,
        "residual_mean": np.stack([residual_means[hour].reshape(4, PIXELS) for hour in SCORED_HOURS]),
        "coef_wind_temperature": coef_tuv.astype(np.float32),
    }
    arrays |= {f"coef_rh_{index}": coef for index, coef in enumerate(coef_rh)}
    print(f"  RH members {rh_meta}", flush=True)
    return arrays
