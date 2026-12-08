from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.data.preprocessing import regrid_bilinear
from src.linear.common import (
    EVAL_HOURS,
    GFS_SHAPE,
    VARIABLES,
    day_numbers,
    make_field,
    pixel_ridge,
    stencil_cells,
)
from src.linear.common import (
    es_bolton as es,
)

Member = dict[str, Any]
FeatureSpec = tuple[Any, ...]


def build_members(
    settings: dict[str, Any],
) -> dict[str, list[Member]]:
    """Read the members of the recipe from the YAML settings (feature specs as tuples, as in ``members.MEM``).

    Args:
        settings: Content of ``configs/linear/utc00_mix8.yaml``.

    Returns:
        Mapping variable ("T", "U", "V", "RH") -> members in averaging order.
    """
    members = {}
    for variable in ("T", "U", "V", "RH"):
        members[variable] = [
            dict(
                name=m["name"],
                ridge=float(m["ridge"]),
                tau=float(m["tau"]),
                mode=m.get("mode"),
                feats=[tuple(spec) for spec in m["feats"]],
            )
            for m in settings["members"][variable]
        ]
    return members


class Utc00Timeline:
    """The 00 UTC rows of a timeline and their predictors (``lib2.Data``).

    Attributes:
        cube: GFS of every frame, shape (M, 17, 13, 4).
        static: Static grid fields.
        n_train: Number of training rows (the first rows of the timeline).
        rows0: Timeline rows at 00 UTC.
        day0: Day index of the 00 UTC rows.
        is_train: True for the 00 UTC rows of the training part.
        truth0: WRF at the 00 UTC rows, shape (n0, 4, 70, 35), float64 (zero on test rows).
        base0: Bilinear GFS at the 00 UTC rows, shape (n0, 4, 70, 35), float64.
    """

    def __init__(
        self,
        cube: np.ndarray,
        times: pd.DatetimeIndex,
        truth: np.ndarray,
        n_train: int,
        static: dict[str, np.ndarray],
    ) -> None:
        """Index the 00 UTC rows and compute their bilinear GFS.

        Args:
            cube: GFS of every frame, shape (M, 17, 13, 4).
            times: Valid times, length M.
            truth: WRF of every frame, shape (M, 70, 35, 4) (zero on test rows).
            n_train: Number of training rows.
            static: Static grid fields.
        """
        self.cube, self.static, self.n_train, self.m = cube, static, n_train, len(times)
        hour = times.hour.to_numpy()
        self.day_index = day_numbers(times)
        self.absolute = ((times - pd.Timestamp("1970-01-01")) // pd.Timedelta(hours=1)).to_numpy()
        self.position = {h: i for i, h in enumerate(self.absolute)}
        self.rows0 = np.flatnonzero(hour == 0)
        self.day0 = self.day_index[self.rows0]
        self.is_train = self.rows0 < n_train
        self.truth0 = truth[self.rows0].transpose(0, 3, 1, 2).astype(np.float64)
        self.cache: dict[FeatureSpec, np.ndarray] = {}
        self.base0 = self.bilinear(self.rows0)

    def window(
        self,
        start: int,
        stop: int,
    ) -> list[np.ndarray]:
        """For every 00 UTC row, the timeline rows at hours h+start..h+stop that exist.

        If none exists, the same number of nearest existing rows on that side is used; for the first row of the data,
        the row itself.

        Args:
            start: First hour offset.
            stop: Last hour offset (inclusive).

        Returns:
            One integer array per 00 UTC row.
        """
        out = []
        for r in self.rows0:
            h = self.absolute[r]
            rows = [self.position[h + k] for k in range(start, stop + 1) if h + k in self.position]
            if not rows:
                n = stop - start + 1
                rows = list(range(max(r - n, 0), r)) if stop < 0 else list(range(r + 1, min(r + 1 + n, self.m)))
                if not rows:
                    rows = [r]
            out.append(np.array(rows))
        return out

    def at(
        self,
        offset: int,
    ) -> np.ndarray:
        """Row read by every 00 UTC row at an hour offset.

        Args:
            offset: Hour offset.

        Returns:
            Integer array of shape (n0,).
        """
        if offset == 0:
            return self.rows0
        return np.array([w[-1] if offset < 0 else w[0] for w in self.window(offset, offset)])

    def bilinear(
        self,
        rows: np.ndarray,
    ) -> np.ndarray:
        """Bilinear GFS of some rows.

        Args:
            rows: Timeline rows.

        Returns:
            Array of shape (len(rows), 4, 70, 35), float64.
        """
        st = self.static
        return regrid_bilinear(self.cube[rows], st["gfs_lats"], st["gfs_lons"], st["wrf_lats"], st["wrf_lons"]).astype(
            np.float64
        )

    def _window_mean(
        self,
        variable: int,
        start: int,
        stop: int,
    ) -> np.ndarray:
        """Mean of one GFS variable over a time window, for every 00 UTC row.

        Args:
            variable: GFS variable.
            start: First hour offset.
            stop: Last hour offset (inclusive).

        Returns:
            Array of shape (n0, 17, 13, 1).
        """
        acc = np.zeros((len(self.rows0), *GFS_SHAPE))
        for i, rows in enumerate(self.window(start, stop)):
            acc[i] = self.cube[rows].astype(np.float64)[..., variable].mean(0)
        return acc[..., None]

    def feature(
        self,
        spec: FeatureSpec,
    ) -> np.ndarray:
        """Predictor of one feature spec at the 00 UTC rows (cached).

        Args:
            spec: Feature spec (see ``configs/linear/utc00_mix8.yaml``).

        Returns:
            Array of shape (n0, p, 70, 35), float64.

        Raises:
            KeyError: If the spec kind is not supported.
        """
        if spec in self.cache:
            return self.cache[spec]
        kind, st = spec[0], self.static
        if kind == "st":
            _, v, half, off = spec
            values = stencil_cells(self.cube[self.at(off)], st, v, half).astype(np.float64)
        elif kind == "le":
            _, half, off = spec
            rows = self.at(off)
            rh = stencil_cells(self.cube[rows], st, 0, half).astype(np.float64)
            temperature = stencil_cells(self.cube[rows], st, 1, half).astype(np.float64)
            values = np.log(np.maximum(rh, 1.0) * es(temperature) / 100)
        elif kind == "lrh":
            _, half, off = spec
            values = np.log(np.maximum(stencil_cells(self.cube[self.at(off)], st, 0, half).astype(np.float64), 1.0))
        elif kind == "bil":
            _, v, off = spec
            if off:
                raise KeyError(spec)
            values = self.base0[:, v : v + 1]
        elif kind == "f":
            _, name, half, off = spec
            field = make_field(name, self.cube, self.day_index).reshape(self.m, *GFS_SHAPE, 1)
            values = stencil_cells(field[self.at(off)], st, 0, half).astype(np.float64)
        elif kind == "lagm":
            _, v, half, n = spec
            values = stencil_cells(self._window_mean(v, -n, -1), st, 0, half).astype(np.float64)
        else:
            raise KeyError(spec)
        self.cache[spec] = values
        return values

    def design(
        self,
        specs: list[FeatureSpec],
    ) -> np.ndarray:
        """Concatenated predictors of several feature specs.

        Args:
            specs: Feature specs.

        Returns:
            Array of shape (n0, p, 70, 35).
        """
        return np.concatenate([self.feature(s) for s in specs], 1)


def recency(
    data: Utc00Timeline,
    fit: np.ndarray,
    train_end: int,
    tau: float,
) -> np.ndarray:
    """Recency weights of the fit rows.

    Args:
        data: The 00 UTC timeline.
        fit: Positions (in the 00 UTC rows) of the fit rows.
        train_end: Day index of the anchor.
        tau: Time scale in days (0 = uniform).

    Returns:
        Array of shape (len(fit),).
    """
    return np.exp(-np.abs(train_end - data.day0[fit]) / tau) if tau else np.ones(len(fit))


def predict_var(
    data: Utc00Timeline,
    member: Member,
    variable: str,
    fit: np.ndarray,
    pred: np.ndarray,
    train_end: int,
) -> np.ndarray:
    """T, U or V map at the pred rows: bilinear GFS + per-pixel ridge correction.

    Args:
        data: The 00 UTC timeline.
        member: The member.
        variable: "T", "U" or "V".
        fit: Positions of the fit rows.
        pred: Positions of the predicted rows.
        train_end: Day index anchoring the recency weights.

    Returns:
        Array of shape (len(pred), 70, 35), float64.
    """
    v = {"T": 1, "U": 2, "V": 3}[variable]
    design, base, truth = data.design(member["feats"]), data.base0, data.truth0
    weights = recency(data, fit, train_end, member["tau"])
    return base[pred, v] + pixel_ridge(
        design[fit], truth[fit, v] - base[fit, v], design[pred], weights, member["ridge"]
    )


def predict_rh(
    data: Utc00Timeline,
    member: Member,
    fit: np.ndarray,
    pred: np.ndarray,
    train_end: int,
    temperature_map: np.ndarray,
) -> np.ndarray:
    """RH map at the pred rows ("loge": log vapour pressure residual; "logrh": log RH residual), clipped to 0-100.

    Args:
        data: The 00 UTC timeline.
        member: The member.
        fit: Positions of the fit rows.
        pred: Positions of the predicted rows.
        train_end: Day index anchoring the recency weights.
        temperature_map: Averaged T map at the pred rows (loge mode converts back with it).

    Returns:
        Array of shape (len(pred), 70, 35), float64.

    Raises:
        ValueError: If the mode is not "loge" or "logrh".
    """
    design, base, truth = data.design(member["feats"]), data.base0, data.truth0
    rh = truth[fit, 0]
    weights = recency(data, fit, train_end, member["tau"])
    rh_weights = weights[:, None, None] * (rh < 99.5) + 1e-6
    if member["mode"] == "loge":
        vapour = np.maximum(base[:, 0], 1.0) * es(base[:, 1]) / 100
        target = np.log(np.maximum(rh, 1.0) * es(truth[fit, 1]) / 100) - np.log(vapour[fit])
        z = pixel_ridge(design[fit], target, design[pred], rh_weights, member["ridge"])
        return (100 * vapour[pred] * np.exp(z) / es(temperature_map)).clip(0, 100)
    if member["mode"] == "logrh":
        log_base = np.log(np.maximum(base[:, 0], 1.0))
        target = np.log(np.maximum(rh, 1.0)) - log_base[fit]
        return np.exp(
            log_base[pred] + pixel_ridge(design[fit], target, design[pred], rh_weights, member["ridge"])
        ).clip(0, 100)
    raise ValueError(f"Unsupported RH mode {member['mode']!r}")


def frames(
    data: Utc00Timeline,
    members: dict[str, list[Member]],
    fit: np.ndarray,
    pred: np.ndarray,
    train_end: int,
) -> np.ndarray:
    """The four 00 UTC maps of the recipe (``p1_produce.frames``).

    Args:
        data: The 00 UTC timeline.
        members: Members per variable.
        fit: Positions of the fit rows.
        pred: Positions of the predicted rows.
        train_end: Day index anchoring the recency weights.

    Returns:
        Array of shape (len(pred), 4, 70, 35) (RH, T, U, V), float64.
    """
    maps = {v: np.mean([predict_var(data, m, v, fit, pred, train_end) for m in members[v]], 0) for v in ("T", "U", "V")}
    rh = np.mean([predict_rh(data, m, fit, pred, train_end, maps["T"]) for m in members["RH"]], 0)
    return np.stack([rh, maps["T"], maps["U"], maps["V"]], 1)


def predict_test(
    data: Utc00Timeline,
    members: dict[str, list[Member]],
    test_times: np.ndarray,
    smoke_days: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit on the training 00 UTC rows and predict the scored test frames (``p1_produce.py`` test part).

    Args:
        data: The joined train + test 00 UTC timeline.
        members: Members per variable.
        test_times: All test times as ``YYYYMMDDHH`` strings (the test part of the timeline).
        smoke_days: If set, fit only on the last ``smoke_days`` training days.

    Returns:
        Prediction (264, 4, 70, 35) float32 (NaN except at 00 UTC) and its valid times.

    Raises:
        ValueError: If the 00 UTC test rows do not match the scored test frames.
    """
    fit_mask = data.is_train.copy()
    if smoke_days is not None:
        fit_mask &= data.day0 > data.day0[fit_mask].max() - smoke_days
    fit = np.flatnonzero(fit_mask)
    pred = np.flatnonzero(~data.is_train)
    train_end = data.day0[fit].max()
    maps = frames(data, members, fit, pred, train_end)
    test_hours = np.array([int(x[-2:]) for x in test_times])
    scored = np.flatnonzero(np.isin(test_hours, EVAL_HOURS))
    test = np.full((len(scored), 4, 70, 35), np.nan, np.float32)
    zero = test_hours[scored] == 0
    if not np.array_equal(data.rows0[pred] - data.n_train, scored[zero]):
        raise ValueError("The 00 UTC test rows do not match the scored test frames")
    test[zero] = maps.astype(np.float32)
    return test, np.asarray(test_times)[scored]


# ---------------------------------------------------------------- API coefficient file (export_day_mix8.py)


def ridge_state(
    design: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray,
    ridge: float,
) -> dict[str, np.ndarray]:
    """Fit a per-pixel weighted ridge with intercept as ``pixel_ridge`` and return its state.

    Args:
        design: Predictors, shape (n, p, 70, 35).
        target: Target, shape (n, 70, 35).
        weights: Row weights, shape (n,) or (n, 70, 35).
        ridge: Penalty on the standardized coefficients.

    Returns:
        Arrays "mean_x", "scale_x", "coef" (p, 70, 35) and "mean_y" (70, 35), float64.
    """
    p = design.shape[1]
    w = np.broadcast_to(weights if np.ndim(weights) == 3 else np.asarray(weights)[:, None, None], target.shape).astype(
        float
    )
    w = w / w.sum(0)
    mean_x = np.einsum("nhw,nphw->phw", w, design)
    mean_y = (w * target).sum(0)
    scale_x = np.sqrt(np.einsum("nhw,nphw->phw", w, (design - mean_x) ** 2)) + 1e-9
    z = ((design - mean_x) / scale_x).transpose(0, 2, 3, 1)
    wz = z * w[..., None]
    gram = np.einsum("nhwp,nhwq->hwpq", wz, z)
    rhs = np.einsum("nhwp,nhw->hwp", wz, target - mean_y)
    coef = np.linalg.solve(gram + ridge * np.eye(p), rhs[..., None])[..., 0]
    return {"mean_x": mean_x, "scale_x": scale_x, "coef": coef.transpose(2, 0, 1), "mean_y": mean_y}


def member_target(
    data: Utc00Timeline,
    fit: np.ndarray,
    variable: str,
    member: Member,
) -> tuple[np.ndarray, np.ndarray | float, str | None]:
    """Target, extra weight mask and RH mode of one member, as ``predict_var`` / ``predict_rh``.

    Args:
        data: The 00 UTC timeline.
        fit: Positions of the fitted 00 UTC rows.
        variable: "RH", "T", "U" or "V".
        member: The member.

    Returns:
        Target (n, 70, 35), multiplicative row-weight mask (n, 70, 35) for RH or 1.0, and the RH mode (None otherwise).

    Raises:
        ValueError: If the RH mode is not "loge" or "logrh".
    """
    truth, base = data.truth0[fit], data.base0[fit]
    if variable != "RH":
        v = VARIABLES.index(variable)
        return truth[:, v] - base[:, v], 1.0, None
    rh, mode = truth[:, 0], member["mode"]
    if mode == "loge":
        vapour = np.maximum(base[:, 0], 1.0) * es(base[:, 1]) / 100
        target = np.log(np.maximum(rh, 1.0) * es(truth[:, 1]) / 100) - np.log(vapour)
    elif mode == "logrh":
        target = np.log(np.maximum(rh, 1.0)) - np.log(np.maximum(base[:, 0], 1.0))
    else:
        raise ValueError(f"Unsupported RH mode {mode!r}")
    return target, (rh < 99.5), mode


def export_arrays(
    data: Utc00Timeline,
    members: dict[str, list[Member]],
    recipe: dict[str, str],
    smoke_days: int | None = None,
) -> dict[str, np.ndarray]:
    """Fit every member on the training 00 UTC rows and build the arrays of ``linear/utc00_mix8.npz`` (API format).

    Args:
        data: The joined train + test 00 UTC timeline (as the test fit).
        members: Members per variable.
        recipe: Recipe names per variable (metadata).
        smoke_days: If set, fit only on the last ``smoke_days`` training days.

    Returns:
        Arrays ``member<i>_{mean_x, scale_x, coef, mean_y}`` in the order T, U, V, RH, and the metadata JSON in
        ``meta``.
    """
    fit_mask = data.is_train.copy()
    if smoke_days is not None:
        fit_mask &= data.day0 > data.day0[fit_mask].max() - smoke_days
    fit = np.flatnonzero(fit_mask)
    train_end = data.day0[fit].max()
    arrays: dict[str, np.ndarray] = {}
    meta_members = []
    for variable in ("T", "U", "V", "RH"):
        for member in members[variable]:
            target, mask, mode = member_target(data, fit, variable, member)
            weights = recency(data, fit, train_end, member["tau"])
            if mode is not None:
                weights = weights[:, None, None] * mask + 1e-6
            state = ridge_state(data.design(member["feats"])[fit], target, weights, member["ridge"])
            index = len(meta_members)
            arrays.update({f"member{index}_{key}": value for key, value in state.items()})
            meta_members.append(
                {
                    "target": variable.lower(),
                    "name": member["name"],
                    "mode": mode,
                    "ridge": member["ridge"],
                    "tau": member["tau"],
                    "features": [list(f) for f in member["feats"]],
                }
            )
    meta = {
        "model": "00 UTC map mix8",
        "recipe": dict(recipe),
        "fit_rows": int(len(fit)),
        "train_end": str((pd.Timestamp("2024-01-01") + pd.Timedelta(days=int(train_end))).date()),
        "members": meta_members,
    }
    print(
        f"mix8: {len(meta_members)} members fitted on {len(fit)} rows, train_end {meta['train_end']}: "
        + ", ".join(f"{m['target']}/{m['name']}" for m in meta_members),
        flush=True,
    )
    return {"meta": np.array(json.dumps(meta)), **arrays}
