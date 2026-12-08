from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.data.preprocessing import regrid_bilinear
from src.linear.common import (
    GFS_SHAPE,
    PIXELS,
    Timeline,
    day_numbers,
    es_bolton,
    first_rows,
    make_field,
    make_shift,
    pixel_ridge,
    stencil_cells,
)

Config = dict[str, Any]


# ---------------------------------------------------------------- configuration


def build_versions(
    settings: dict[str, Any],
) -> dict[str, Config]:
    """Rebuild the ``jadnet.kridge`` configuration dictionaries of the v3pt3 versions from the YAML settings.

    The result has the same keys, values and object sharing as ``jadnet.kridge.VERSIONS[v]["per_target"]``
    (U and V use the same dictionary, so they come from one fit).

    Args:
        settings: Content of ``configs/linear/kernel_ridge.yaml``.

    Returns:
        Mapping version -> ``{"per_target": (rh, t, uv, uv), "stencil_00utc": {...}}``.
    """
    groups = tuple((tuple(g["offsets"]), float(g["weight"])) for g in settings["groups"])
    scale = float(settings["derived_weight_scale"])
    half = tuple((offsets, weight * scale) for offsets, weight in groups)
    blocks = tuple(dict(f=name, kv=int(settings["raw_components"]), groups=groups) for name in settings["raw_fields"])
    blocks += tuple(
        dict(f=name, kv=int(settings["derived_components"]), groups=half) for name in settings["derived_fields"]
    )
    shared = dict(
        g=float(settings["pc_exponent"]),
        a=float(settings["hour_kernel_share"]),
        tau=float(settings["recency_days"]),
        window=tuple(settings["window"]),
    )
    versions = {}
    for version, multiplier in settings["versions"].items():
        kernels = []
        for kernel in settings["kernels"].values():
            kernel_blocks = blocks
            if kernel["drop_first_group"]:
                kernel_blocks = tuple(
                    dict(b, groups=tuple(g for g in b["groups"] if g[0] != ("first",))) for b in kernel_blocks
                )
            if kernel["drop_rh_block"]:
                kernel_blocks = tuple(b for b in kernel_blocks if b["f"] != "rh")
            lams = tuple(lam * float(multiplier) for lam in settings["penalties"])
            cfg = dict(shared, sigma=float(kernel["sigma"]), lams=lams, blocks=kernel_blocks)
            kernels.extend([cfg] * len(kernel["targets"]))
        versions[version] = {"per_target": tuple(kernels), "stencil_00utc": dict(settings["stencil_00utc"])}
    return versions


# ---------------------------------------------------------------- estimator (jadnet.kridge.fit_predict, test mode)


def stencil_map(
    cube0: np.ndarray,
    base0: np.ndarray,
    truth0: np.ndarray,
    fit: np.ndarray,
    pred: np.ndarray,
    weights: np.ndarray,
    static: dict[str, np.ndarray],
    stencil: dict[str, float],
) -> np.ndarray:
    """00 UTC frames as a per-pixel linear mix of the 4 x 4 GFS cells around the pixel (``jadnet.kridge.stencil_map``).

    T, U, V: ridge on the 16 cells of the variable (wind: plus the 4 enclosing cells of the other component).
    RH: log vapour pressure of the 16 cells plus bilinear U, V; saturated targets carry no weight; back to RH with the
    mapped T.

    Args:
        cube0: GFS at 00 UTC, shape (n, 17, 13, 4).
        base0: Bilinear GFS at 00 UTC, shape (n, 4, 70, 35).
        truth0: WRF at 00 UTC, shape (n, 4, 70, 35), read at the ``fit`` rows only.
        fit: Fit rows.
        pred: Rows to predict.
        weights: Recency weight of the fit rows.
        static: Static grid fields.
        stencil: ``ridge_t_u_v`` and ``ridge_rh`` penalties.

    Returns:
        Prediction, shape (len(pred), 4, 70, 35), float64, RH clipped to 0-100.
    """
    es = es_bolton
    s2 = [stencil_cells(cube0, static, v, 1).astype(np.float64) for v in range(4)]
    s4 = [stencil_cells(cube0, static, v, 2).astype(np.float64) for v in range(4)]
    base0 = base0.astype(np.float64)
    out = np.empty((len(pred), 4) + base0.shape[2:])
    ridge = float(stencil["ridge_t_u_v"])
    out[:, 1] = base0[pred, 1] + pixel_ridge(s4[1][fit], truth0[fit, 1] - base0[fit, 1], s4[1][pred], weights, ridge)
    for v, other in ((2, 3), (3, 2)):
        design = np.concatenate([s4[v], s2[other]], 1)
        out[:, v] = base0[pred, v] + pixel_ridge(
            design[fit], truth0[fit, v] - base0[fit, v], design[pred], weights, ridge
        )
    rh = truth0[fit, 0].astype(np.float64)
    rh_weights = weights[:, None, None] * (rh < 99.5) + 1e-6
    vapour = np.maximum(base0[:, 0], 1.0) * es(base0[:, 1]) / 100
    design = np.concatenate([np.log(np.maximum(s4[0], 1.0) * es(s4[1]) / 100), base0[:, 2:]], 1)
    target = np.log(np.maximum(rh, 1.0) * es(truth0[fit, 1].astype(np.float64)) / 100) - np.log(vapour[fit])
    z = pixel_ridge(design[fit], target, design[pred], rh_weights, float(stencil["ridge_rh"]))
    out[:, 0] = (100 * vapour[pred] * np.exp(z) / es(out[:, 1])).clip(0, 100)
    return out


def fit_predict(
    cube: np.ndarray,
    times: pd.DatetimeIndex,
    truth: np.ndarray,
    fit_mask: np.ndarray,
    pred_idx: np.ndarray,
    static: dict[str, np.ndarray],
    train_end: int | None,
    cfg: Config,
    stencil: dict[str, float] | None = None,
) -> np.ndarray:
    """Fit on the ``fit_mask`` rows and predict the ``pred_idx`` rows (``jadnet.kridge.fit_predict``).

    Args:
        cube: GFS of the whole timeline, shape (M, 17, 13, 4).
        times: Valid times, length M.
        truth: WRF, shape (M, 70, 35, 4), read where ``fit_mask`` is True.
        fit_mask: Fit rows, shape (M,).
        pred_idx: Rows to predict.
        static: Static grid fields.
        train_end: Day index anchoring the recency weights; None = last fit day.
        cfg: A version (``{"per_target": ..., "stencil_00utc": ...}``) or one per-target configuration.
        stencil: 00 UTC stencil settings (taken from the version when ``cfg`` is a version).

    Returns:
        Prediction, shape (len(pred_idx), 4, 70, 35), float32, RH clipped to 0-100.
    """
    if cfg.get("per_target"):  # one kernel per WRF target; identical sub-configurations are fitted once
        stencil = cfg["stencil_00utc"]
        out, done = None, {}
        for v, sub in enumerate(cfg["per_target"]):
            if id(sub) not in done:
                done[id(sub)] = fit_predict(cube, times, truth, fit_mask, pred_idx, static, train_end, sub, stencil)
            if out is None:
                out = done[id(sub)].copy()
            out[:, v] = done[id(sub)][:, v]
        return out
    m = len(times)
    hour = times.hour.to_numpy()
    pred_idx = np.asarray(pred_idx)
    dnum = day_numbers(times)
    train_end = dnum[fit_mask].max() if train_end is None else train_end
    base = regrid_bilinear(cube, static["gfs_lats"], static["gfs_lons"], static["wrf_lats"], static["wrf_lons"])
    residual = np.zeros((m, base[0].size), np.float32)
    target = truth[fit_mask].transpose(0, 3, 1, 2) - base[fit_mask]
    residual[fit_mask] = target.reshape(int(fit_mask.sum()), -1)
    shift = make_shift(times)
    first = first_rows(dnum)

    def take(
        scores: np.ndarray,
        offset: int | str,
    ) -> np.ndarray:
        """Scores read at an hour offset ("first" = first frame of the UTC day).

        Args:
            scores: Per-row values, shape (M, k).
            offset: Hour offset or "first".

        Returns:
            Array of shape (M, k).
        """
        return scores[first] if offset == "first" else scores[shift(offset)]

    out = np.zeros((len(pred_idx), residual.shape[1]), np.float32)

    a = np.flatnonzero(fit_mask & (hour > 0))
    sel = hour[pred_idx] > 0
    b = pred_idx[sel]
    w = np.exp(-np.abs(train_end - dnum[a]) / cfg["tau"])
    w = w / w.mean()
    k_aa = np.zeros((len(a), len(a)))
    k_ba = np.zeros((len(b), len(a)))

    def add(
        features: np.ndarray,
        weight: float,
        column_scale: np.ndarray,
    ) -> None:
        """Add one feature group to the kernels (hour-centred, scaled, normalized by the mean row norm).

        Args:
            features: Group features of every row, shape (M, d).
            weight: Kernel weight of the group.
            column_scale: Per-column scale (S_j / S_1) ** g.
        """
        fa, fb = features[a].copy(), features[b].copy()
        for h in range(1, 24):
            sa = hour[a] == h
            mean = (w[sa, None] * fa[sa]).sum(0) / w[sa].sum()
            fa[sa] -= mean
            fb[hour[b] == h] -= mean
        scale = column_scale / (np.sqrt((w[:, None] * fa**2).sum(0) / w.sum()) + 1e-6)
        fa *= scale
        fb *= scale
        norm = weight / (fa**2).sum(1).mean()
        k_aa.__iadd__(norm * (fa @ fa.T))
        k_ba.__iadd__(norm * (fb @ fa.T))

    for block in cfg["blocks"]:
        field = make_field(block["f"], cube, dnum)
        if cfg.get("window") and field.shape[1] == GFS_SHAPE[0] * GFS_SHAPE[1]:
            r0, r1, c0, c1 = cfg["window"]
            field = field.reshape(m, *GFS_SHAPE)[:, r0:r1, c0:c1].reshape(m, -1)
        mu = field[fit_mask].mean(0)
        sd = field[fit_mask].std()
        standardized = (field - mu) / sd
        centre = standardized[fit_mask].mean(0)
        _, singular, axes = np.linalg.svd(standardized[fit_mask] - centre, full_matrices=False)
        kv = min(block["kv"], len(singular))
        scores = (standardized - centre) @ axes[:kv].T
        component_scale = (singular[:kv] / singular[0]) ** block.get("g", cfg["g"])
        for offsets, weight in block["groups"]:
            if weight > 0:
                add(np.hstack([take(scores, o) for o in offsets]), weight, np.tile(component_scale, len(offsets)))
    dh = np.arange(24)[:, None] - np.arange(24)[None, :]
    hk = cfg["a"] + (1 - cfg["a"]) * np.exp(-0.5 * (dh / cfg["sigma"]) ** 2)
    k_aa *= hk[hour[a]][:, hour[a]]
    k_ba *= hk[hour[b]][:, hour[a]]
    ya = residual[a].copy()
    mean_b = np.zeros((len(b), residual.shape[1]), np.float32)
    for h in range(1, 24):
        sa = hour[a] == h
        mean = ((w[sa, None] * ya[sa]).sum(0) / w[sa].sum()).astype(np.float32)
        ya[sa] -= mean
        mean_b[hour[b] == h] = mean
    sw = np.sqrt(w)
    ev, vectors = np.linalg.eigh(sw[:, None] * k_aa * sw[None, :])
    projected = (vectors.T.astype(np.float32) @ (sw[:, None].astype(np.float32) * ya)).reshape(len(a), 4, -1)
    q = (k_ba * sw[None, :]) @ vectors
    prediction = (
        np.stack([(q / (ev + cfg["lams"][v])).astype(np.float32) @ projected[:, v] for v in range(4)], 1).reshape(
            len(b), -1
        )
        + mean_b
    )
    out[sel] = prediction

    b0 = pred_idx[~sel]
    out = out.reshape(len(pred_idx), 4, 70, 35)
    pred = out + base[pred_idx]
    if len(b0):  # 00 UTC: per-pixel stencil map fitted on the 00 UTC fit rows (fixed recency constant)
        a0 = np.flatnonzero(fit_mask & (hour == 0))
        w0 = np.exp(-np.abs(train_end - dnum[a0]) / float(stencil["recency_days"]))
        rows = np.concatenate([a0, b0])
        fit_rows, pred_rows = np.arange(len(a0)), len(a0) + np.arange(len(b0))
        truth0 = np.zeros((len(rows), 4, 70, 35))
        truth0[fit_rows] = truth[a0].transpose(0, 3, 1, 2)
        pred[~sel] = stencil_map(cube[rows], base[rows], truth0, fit_rows, pred_rows, w0, static, stencil)
    pred[:, 0] = np.clip(pred[:, 0], 0.0, 100.0)
    return pred


# ---------------------------------------------------------------- API coefficient file (export_ridge_mos.py)


@dataclass(frozen=True)
class KernelSpec:
    """One kernel of the per-target kernel ridge, shared by the versions.

    Attributes:
        name: Short name used in the bundle (``rh``, ``t``, ``uv``).
        variables: Served WRF variables.
        cfg: The per-target configuration without its penalties.
        penalties: Ridge penalty per version (rows) and served variable (columns).
    """

    name: str
    variables: tuple[int, ...]
    cfg: Config
    penalties: np.ndarray


@dataclass(frozen=True)
class PcaGroup:
    """One offset group of a fitted block: a contiguous slice of the feature columns.

    Attributes:
        offsets: Hour offsets ("first" = first frame of the UTC day).
        start: First feature column.
        stop: End feature column (exclusive).
    """

    offsets: tuple[int | str, ...]
    start: int
    stop: int


@dataclass(frozen=True)
class PcaBlock:
    """Principal-component projection of one predictor field over the window cells.

    Attributes:
        field: Field name.
        mean: Training mean of every window cell, shape (d,).
        scale: Training standard deviation of the whole field (0-d array).
        centre: Training mean of the standardized field, shape (d,).
        components: Leading principal axes, shape (k, d).
        groups: Feature groups built from the scores, in column order.
    """

    field: str
    mean: np.ndarray
    scale: np.ndarray
    centre: np.ndarray
    components: np.ndarray
    groups: tuple[PcaGroup, ...]


def _without(
    cfg: Config,
    *keys: str,
) -> Config:
    """Copy of a configuration without some keys.

    Args:
        cfg: The configuration.
        *keys: Keys to drop.

    Returns:
        The reduced copy.
    """
    return {key: value for key, value in cfg.items() if key not in keys}


def kernel_specs(
    versions: dict[str, Config],
) -> list[KernelSpec]:
    """Group the targets of the versions into kernels and check that the versions differ only in penalties.

    Args:
        versions: Version name -> version configuration, in bundle order.

    Returns:
        The kernels in target order.

    Raises:
        ValueError: If two versions differ beyond their penalties.
    """
    per_version = [cfg["per_target"] for cfg in versions.values()]
    names = {(0,): "rh", (1,): "t", (2, 3): "uv"}
    groups: list[tuple[Config, list[int]]] = []
    for target, cfg in enumerate(per_version[0]):
        stripped = _without(cfg, "lams")
        match = next((members for known, members in groups if known == stripped), None)
        if match is None:
            groups.append((stripped, [target]))
        else:
            match.append(target)
    specs = []
    for stripped, targets in groups:
        for configs in per_version[1:]:
            if not all(_without(configs[target], "lams") == stripped for target in targets):
                raise ValueError("The kernel ridge versions differ beyond their penalties")
        penalties = np.array([[configs[target]["lams"][target] for target in targets] for configs in per_version])
        specs.append(KernelSpec(names[tuple(targets)], tuple(targets), stripped, penalties))
    for spec in specs:
        print(
            f"  kernel {spec.name}: targets {spec.variables}, sigma {spec.cfg['sigma']}, a {spec.cfg['a']}, "
            f"{sum(len(b['groups']) for b in spec.cfg['blocks'])} groups, penalties {spec.penalties.tolist()}",
            flush=True,
        )
    return specs


def union_blocks(
    specs: list[KernelSpec],
) -> list[dict[str, Any]]:
    """Union of the predictor blocks and offset groups of all kernels (field order of first use).

    Args:
        specs: The kernels.

    Returns:
        Block descriptions ``{f, kv, g, groups: [(offsets, weight), ...]}``.

    Raises:
        ValueError: If two kernels use the same block or group with different settings.
    """
    blocks: dict[str, dict[str, Any]] = {}
    for spec in specs:
        for block in spec.cfg["blocks"]:
            known = blocks.setdefault(
                block["f"], dict(f=block["f"], kv=block["kv"], g=block.get("g", spec.cfg["g"]), groups=[])
            )
            if known["kv"] != block["kv"] or known["g"] != block.get("g", spec.cfg["g"]):
                raise ValueError(f"Block {block['f']} has different settings in two kernels")
            for offsets, weight in block["groups"]:
                existing = [w for o, w in known["groups"] if o == offsets]
                if existing and existing[0] != weight:
                    raise ValueError(f"Group {offsets} of block {block['f']} has two weights")
                if not existing and weight > 0:
                    known["groups"].append((offsets, weight))
    return list(blocks.values())


def hour_kernel(
    share: float,
    sigma: float,
) -> np.ndarray:
    """Similarity between hours of the day.

    Args:
        share: Constant part ``a``.
        sigma: Width in hours of the Gaussian part.

    Returns:
        Matrix (24, 24): ``share + (1 - share) exp(-(i - j)^2 / (2 sigma^2))``.
    """
    distance = np.arange(24)[:, None] - np.arange(24)[None, :]
    return share + (1 - share) * np.exp(-0.5 * (distance / sigma) ** 2)


def window_columns(
    window: tuple[int, int, int, int],
) -> np.ndarray:
    """Flat indices (row * 13 + column) of a rectangular window of GFS cells.

    Args:
        window: First row, end row, first column, end column (ends exclusive).

    Returns:
        Integer array of the window cells in row-major order.
    """
    row_start, row_stop, col_start, col_stop = window
    cells = np.arange(GFS_SHAPE[0] * GFS_SHAPE[1]).reshape(GFS_SHAPE)
    return cells[row_start:row_stop, col_start:col_stop].ravel()


def fit_ridge_features(
    timeline: Timeline,
    blocks: list[dict[str, Any]],
    window: tuple[int, int, int, int],
    tau: float,
) -> tuple[list[PcaBlock], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit the PCA projections and the per-group centring and scaling of the kernel features.

    Each group's normalization is folded into the features as sqrt(norm), so that a plain dot product of the
    features gives the weighted kernel of ``fit_predict``.

    Args:
        timeline: The joined timeline.
        blocks: Union of the predictor blocks.
        window: GFS cell window of the predictor fields.
        tau: Recency time scale in days.

    Returns:
        PCA blocks, feature hour means (24, D), feature scale (D,), training features (A, D) float64, training rows
        (A,) and recency weights of the training rows (A,).
    """
    hours, days = timeline.times.hour.to_numpy(), day_numbers(timeline.times)
    train_end = int(days[timeline.fit].max())
    train_rows = np.flatnonzero(timeline.fit & (hours > 0))
    weights = np.exp(-np.abs(train_end - days[train_rows]) / tau)
    weights = weights / weights.mean()
    columns = window_columns(window)
    shift, first = make_shift(timeline.times), first_rows(days)
    pca_blocks, hour_means, scales, features = [], [], [], []
    start = 0
    for block in blocks:
        field = make_field(block["f"], timeline.cube, days)[:, columns]
        mean = field[timeline.fit].mean(0)
        scale = np.asarray(field[timeline.fit].std())
        standardized = (field - mean) / scale
        centre = standardized[timeline.fit].mean(0)
        _, singular, axes = np.linalg.svd(standardized[timeline.fit] - centre, full_matrices=False)
        k = min(block["kv"], len(singular))
        scores = (standardized - centre) @ axes[:k].T
        component_scale = (singular[:k] / singular[0]) ** block["g"]
        groups = []
        for offsets, weight in block["groups"]:
            train = np.hstack([scores[(first if o == "first" else shift(int(o)))[train_rows]] for o in offsets])
            hour_mean = np.zeros((24, train.shape[1]))
            for hour in range(1, 24):
                rows = hours[train_rows] == hour
                hour_mean[hour] = (weights[rows, None] * train[rows]).sum(0) / weights[rows].sum()
                train[rows] -= hour_mean[hour]
            scale_group = np.tile(component_scale, len(offsets)) / (
                np.sqrt((weights[:, None] * train**2).sum(0) / weights.sum()) + 1e-6
            )
            train *= scale_group
            norm = weight / (train**2).sum(1).mean()
            hour_means.append(hour_mean)
            scales.append(scale_group * np.sqrt(norm))
            features.append(train * np.sqrt(norm))
            groups.append(PcaGroup(tuple(offsets), start, start + train.shape[1]))
            start += train.shape[1]
        pca_blocks.append(PcaBlock(block["f"], mean, scale, centre, axes[:k].copy(), tuple(groups)))
    return pca_blocks, np.hstack(hour_means), np.concatenate(scales), np.hstack(features), train_rows, weights


def group_indices(
    spec: KernelSpec,
    pca_blocks: list[PcaBlock],
) -> tuple[int, ...]:
    """Indices (over all blocks, in column order) of the feature groups that enter one kernel.

    Args:
        spec: The kernel.
        pca_blocks: The fitted union of blocks.

    Returns:
        Group indices.
    """
    wanted = {
        (block["f"], tuple(offsets))
        for block in spec.cfg["blocks"]
        for offsets, weight in block["groups"]
        if weight > 0
    }
    flat = [(block.field, group.offsets) for block in pca_blocks for group in block.groups]
    return tuple(index for index, key in enumerate(flat) if key in wanted)


def dual_coefficients(
    spec: KernelSpec,
    features: np.ndarray,
    train_hours: np.ndarray,
    weights: np.ndarray,
    residual: np.ndarray,
) -> np.ndarray:
    """Dual ridge coefficients of every version for the variables of one kernel.

    Args:
        spec: The kernel.
        features: Training features of the kernel's groups, shape (A, d), float64.
        train_hours: Hour of the day of the training rows, shape (A,).
        weights: Recency weights of the training rows (mean 1), shape (A,).
        residual: Hour-centred training residuals of the kernel's variables, shape (A, len(variables) * 2450), float32.

    Returns:
        Coefficients, shape (versions, A, len(variables) * 2450), float64.
    """
    gram = (features @ features.T) * hour_kernel(spec.cfg["a"], spec.cfg["sigma"])[train_hours][:, train_hours]
    root = np.sqrt(weights)
    eigenvalues, vectors = np.linalg.eigh(root[:, None] * gram * root[None, :])
    projected = (vectors.T.astype(np.float32) @ (root[:, None].astype(np.float32) * residual)).astype(np.float64)
    projected = projected.reshape(len(weights), len(spec.variables), PIXELS)
    coef = np.empty((len(spec.penalties), len(weights), len(spec.variables), PIXELS))
    for version, penalties in enumerate(spec.penalties):
        for position, penalty in enumerate(penalties):
            coef[version, :, position] = root[:, None] * (
                vectors @ (projected[:, position] / (eigenvalues + penalty)[:, None])
            )
    return coef.reshape(len(spec.penalties), len(weights), -1)


def export_arrays(
    timeline: Timeline,
    versions: dict[str, Config],
    static: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Fit the versions on the fit rows and build the arrays of ``linear/kernel_ridge.npz`` (API format).

    RH keeps one coefficient set per version (each version is clipped before the mean); T and U/V store the mean over
    versions, which is exact for linear models without a clip. The 00 UTC stencil map is not exported (the API takes
    00 UTC from the mix8 map).

    Args:
        timeline: The joined timeline.
        versions: Version name -> configuration, in bundle order.
        static: Static grid fields.

    Returns:
        Arrays in the order written by ``scripts/api_bundle/export_ridge_mos.py`` (metadata JSON in ``meta``).
    """
    print("kernel ridge: fitting", tuple(versions), flush=True)
    specs = kernel_specs(versions)
    blocks = union_blocks(specs)
    common = specs[0].cfg
    pca_blocks, hour_mean, scale, features, train_rows, weights = fit_ridge_features(
        timeline, blocks, common["window"], common["tau"]
    )
    hours = timeline.times.hour.to_numpy()
    train_hours = hours[train_rows]
    all_groups = [group for block in pca_blocks for group in block.groups]
    # WRF - bilinear GFS in float64, then float32 (as the exporter's joined timeline); rows are independent.
    base = regrid_bilinear(
        timeline.cube[train_rows], static["gfs_lats"], static["gfs_lons"], static["wrf_lats"], static["wrf_lons"]
    )
    residual = (timeline.truth[train_rows].transpose(0, 3, 1, 2).astype(np.float64) - base).reshape(len(train_rows), -1)
    residual = residual.astype(np.float32)
    del base
    target_hour_mean = np.zeros((24, 4 * PIXELS), np.float32)
    for hour in range(1, 24):
        rows = train_hours == hour
        target_hour_mean[hour] = ((weights[rows, None] * residual[rows]).sum(0) / weights[rows].sum()).astype(
            np.float32
        )
        residual[rows] -= target_hour_mean[hour]
    residual = residual.reshape(len(train_rows), 4, PIXELS)
    print(f"  {len(train_rows)} training frames, {features.shape[1]} features in {len(all_groups)} groups", flush=True)
    names = list(versions)
    coefficients, meta_kernels = {}, []
    for spec in specs:
        indices = group_indices(spec, pca_blocks)
        columns = np.concatenate([np.arange(all_groups[i].start, all_groups[i].stop) for i in indices])
        coef = dual_coefficients(
            spec,
            features[:, columns],
            train_hours,
            weights,
            residual[:, list(spec.variables)].reshape(len(train_rows), -1),
        )
        members = coef if 0 in spec.variables else coef.mean(0, keepdims=True)
        coefficients[f"coef_{spec.name}"] = members.astype(np.float32)
        meta_kernels.append(
            dict(
                name=spec.name,
                variables=list(spec.variables),
                groups=list(indices),
                share=spec.cfg["a"],
                sigma=spec.cfg["sigma"],
                members=names if len(members) > 1 else ["mean"],
            )
        )
        print(f"  kernel {spec.name}: {len(columns)} features, coefficients {members.shape}", flush=True)
    meta = dict(
        versions=names,
        train_end_day=int(day_numbers(timeline.times)[timeline.fit].max()),
        window=list(common["window"]),
        kernels=meta_kernels,
        blocks=[
            dict(field=b.field, groups=[dict(offsets=list(g.offsets), start=g.start, stop=g.stop) for g in b.groups])
            for b in pca_blocks
        ],
    )
    arrays = {
        "meta": np.array(json.dumps(meta)),
        "feature_hour_mean": hour_mean,
        "feature_scale": scale,
        "train_features": features.astype(np.float32),
        "train_hours": train_hours.astype(np.int64),
        "target_hour_mean": target_hour_mean.reshape(24, 4, PIXELS),
    }
    for index, block in enumerate(pca_blocks):
        arrays |= {
            f"pca_mean_{index}": block.mean,
            f"pca_scale_{index}": block.scale,
            f"pca_centre_{index}": block.centre,
            f"pca_components_{index}": block.components,
        }
    arrays |= coefficients
    return arrays
