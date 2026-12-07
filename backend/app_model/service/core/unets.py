"""The 28 U-Nets of the v10b blend: input building, residual decoding and their weighted mean.

Each member is a JADNet that corrects the bilinear GFS: it predicts the standardized WRF - bilinear-GFS residual
of hour t from the GFS at several context hours, the static fields and the full 17 x 13 GFS domain. Everything
here reproduces how ``jadnet/pipeline.py`` predicted the test set (``jadnet.data.dataset.build_series``,
``jadnet.evaluation.predict`` and ``predict_overlapping``), without the training package or any data file.

Bundle layout (written by ``scripts/api_bundle/export_unets.py``)::

    <bundle_dir>/unets/members.json   name, file, family, weight in the U-Net mean, output, epoch, parameters
    <bundle_dir>/unets/<name>.pt      {"state_dict": ..., "meta": {network, inputs, normalizer, epoch, run_name}}
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from service.core.grid import RH_RANGE, StaticGrid, regrid_bilinear
from service.core.network import JADNet, NetworkConfig, TowerJADNet, build_network
from service.core.timeline import GfsSeries, absolute_hours, first_rows, neighbour_rows

MEMBERS_FILE = "members.json"
BATCH_SIZE = 16
# Training standard deviation of the five derived fields (dT/dx, dT/dy, divergence, wind speed - 2.5, U|U|).
DERIVED_SCALE = np.array([3.7, 3.2, 1.4, 2.0, 5.8], dtype=np.float32)


@dataclass(frozen=True)
class SeriesInputs:
    """Physical inputs of one GFS series shared by every member (computed once per request).

    Attributes:
        hours: Hours since 1970-01-01 of every frame, shape (n,).
        hour_of_day: UTC hour of every frame, shape (n,).
        calendar: [day of year, hour of day] of every frame, shape (n, 2), float32.
        base: Bilinear GFS on the WRF grid, shape (n, 4, 70, 35), float32, row 0 south.
        coarse: Raw GFS channel-first, shape (n, 4, 17, 13), float32, row 0 north.
        derived: Scaled derived GFS fields on the WRF grid, shape (n, 5, 70, 35), float32.
        neighbours: Frame index of hour t + offset for every offset used by a member, each of shape (n,).
        day_start: Frame index of the first frame of each frame's UTC day, shape (n,).
    """

    hours: np.ndarray
    hour_of_day: np.ndarray
    calendar: np.ndarray
    base: np.ndarray
    coarse: np.ndarray
    derived: np.ndarray
    neighbours: dict[int, np.ndarray]
    day_start: np.ndarray

    @classmethod
    def build(cls, series: GfsSeries, grid: StaticGrid, offsets: set[int]) -> SeriesInputs:
        """Regrid the series and index its neighbouring hours.

        Args:
            series: The hourly GFS series sent by the client.
            grid: The static grid.
            offsets: Context hour offsets needed by the members.

        Returns:
            The shared inputs.
        """
        times = series.times
        calendar = np.stack([times.dayofyear, times.hour], axis=1).astype(np.float32)
        return cls(
            hours=absolute_hours(times),
            hour_of_day=series.hours,
            calendar=calendar,
            base=regrid_bilinear(series.cube, grid),
            coarse=np.ascontiguousarray(series.cube.transpose(0, 3, 1, 2), dtype=np.float32),
            derived=derived_fields(series.cube, grid),
            neighbours={offset: neighbour_rows(times, offset) for offset in sorted(offsets)},
            day_start=first_rows(times),
        )


@dataclass(frozen=True)
class Standardization:
    """Per-variable statistics a member was trained with (fitted on its training hours only).

    Attributes:
        input_mean: Mean of the bilinear GFS, shape (1, 4, 1, 1).
        input_std: Standard deviation of the bilinear GFS, shape (1, 4, 1, 1).
        residual_mean: Mean of WRF - bilinear GFS, shape (1, 4, 1, 1).
        residual_std: Standard deviation of WRF - bilinear GFS, shape (1, 4, 1, 1).
        coarse_mean: Mean of the raw GFS over its full domain, shape (1, 4, 1, 1).
        coarse_std: Standard deviation of the raw GFS over its full domain, shape (1, 4, 1, 1).
        dem_mean: Mean terrain height (m).
        dem_std: Standard deviation of the terrain height (m).
    """

    input_mean: np.ndarray
    input_std: np.ndarray
    residual_mean: np.ndarray
    residual_std: np.ndarray
    coarse_mean: np.ndarray
    coarse_std: np.ndarray
    dem_mean: float
    dem_std: float

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> Standardization:
        """Build the statistics from the exported normalizer.

        Args:
            values: The training ``Normalizer`` as a dict (lists of 4 floats and two floats).

        Returns:
            The statistics as float32 arrays broadcastable over (n, 4, H, W).
        """
        def view(key: str) -> np.ndarray:
            """Return one statistic as a (1, 4, 1, 1) float32 array.

            Args:
                key: Name of the statistic.

            Returns:
                The broadcastable array.
            """
            return np.asarray(values[key], dtype=np.float32)[None, :, None, None]

        return cls(
            input_mean=view("input_mean"),
            input_std=view("input_std"),
            residual_mean=view("residual_mean"),
            residual_std=view("residual_std"),
            coarse_mean=view("coarse_mean"),
            coarse_std=view("coarse_std"),
            dem_mean=float(values["dem_mean"]),
            dem_std=float(values["dem_std"]),
        )

    def standardize_inputs(self, base: np.ndarray) -> np.ndarray:
        """Standardize bilinear GFS fields.

        Args:
            base: Bilinear GFS, shape (n, 4, 70, 35).

        Returns:
            Standardized fields, same shape, float32.
        """
        return ((base - self.input_mean) / self.input_std).astype(np.float32)

    def standardize_coarse(self, coarse: np.ndarray) -> np.ndarray:
        """Standardize raw full-domain GFS fields.

        Args:
            coarse: Raw GFS channel-first, shape (n, 4, 17, 13).

        Returns:
            Standardized fields, same shape, float32.
        """
        return ((coarse - self.coarse_mean) / self.coarse_std).astype(np.float32)

    def decode(self, residual: np.ndarray, base: np.ndarray) -> np.ndarray:
        """Turn standardized residuals into physical fields and clip RH to 0-100 %.

        Args:
            residual: Standardized residuals, shape (n, 4, 70, 35).
            base: Bilinear GFS of the same frames, shape (n, 4, 70, 35).

        Returns:
            Physical fields (RH %, T K, U and V m/s), shape (n, 4, 70, 35), float32.
        """
        fields = (base + residual.astype(np.float32) * self.residual_std + self.residual_mean).astype(np.float32)
        fields[:, 0] = fields[:, 0].clip(*RH_RANGE)
        return fields


@dataclass(frozen=True)
class InputRecipe:
    """Which inputs a member reads, besides the target-hour GFS.

    Attributes:
        context_offsets: GFS hours relative to t stacked as input, sorted, containing 0.
        initial_state: Whether the GFS at the first hour of the day is appended as a last context slot.
        derived_fields: Whether the five derived GFS fields of hour t are appended as extra channels.
    """

    context_offsets: tuple[int, ...]
    initial_state: bool
    derived_fields: bool

    def context(self, inputs: SeriesInputs) -> np.ndarray:
        """Frame indices of the context hours of every frame.

        Args:
            inputs: The shared series inputs.

        Returns:
            Shape (n, k): one column per context offset, plus the first hour of the day when ``initial_state``.
        """
        columns = [inputs.neighbours[offset] for offset in self.context_offsets]
        if self.initial_state:
            columns.append(inputs.day_start)
        return np.stack(columns, axis=1)


@dataclass(frozen=True)
class _StackedInputs:
    """Inputs of one member for a whole series.

    Attributes:
        fields: Standardized bilinear GFS, shape (n, 4, 70, 35).
        coarse: Standardized full-domain GFS, shape (n, 4, 17, 13).
        context: Context frame indices, shape (n, k).
    """

    fields: np.ndarray
    coarse: np.ndarray
    context: np.ndarray


class UNetMember:
    """One exported U-Net with the input recipe and statistics it was trained with."""

    def __init__(
        self,
        name: str,
        network: JADNet | TowerJADNet,
        config: NetworkConfig,
        recipe: InputRecipe,
        scaling: Standardization,
        grid: StaticGrid,
    ) -> None:
        """Keep the network in evaluation mode and precompute its static channels.

        Args:
            name: Short member name (the run prefix, e.g. ``fm30d3``).
            network: The network with its trained weights.
            config: Its architecture.
            recipe: Its inputs.
            scaling: Its standardization statistics.
            grid: The static grid.
        """
        self.name = name
        self.network = network.eval()
        self.config = config
        self.recipe = recipe
        self.scaling = scaling
        self.static = torch.from_numpy(static_channels(grid, scaling.dem_mean, scaling.dem_std))

    @classmethod
    def load(cls, path: Path, grid: StaticGrid) -> UNetMember:
        """Read a slim checkpoint written by the exporter.

        Args:
            path: The ``<name>.pt`` file.
            grid: The static grid.

        Returns:
            The member, ready for inference on CPU.

        Raises:
            RuntimeError: If the stored weights do not match the rebuilt architecture.
        """
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        meta = checkpoint["meta"]
        config = NetworkConfig.from_dict(meta["network"])
        network = build_network(config)
        network.load_state_dict(checkpoint["state_dict"], strict=True)
        inputs = meta["inputs"]
        recipe = InputRecipe(tuple(inputs["context_offsets"]), bool(inputs["initial_state"]), bool(inputs["derived_fields"]))
        return cls(meta["name"], network, config, recipe, Standardization.from_dict(meta["normalizer"]), grid)

    @property
    def multi_hour(self) -> bool:
        """Whether the member predicts several hours per sample and averages the overlapping windows.

        Returns:
            True for a multi-hour member (saved test key ``test_mo``).
        """
        return len(self.config.out_offsets) > 1

    def predict(self, inputs: SeriesInputs, rows: np.ndarray) -> np.ndarray:
        """Predict the WRF fields of some frames.

        Args:
            inputs: The shared series inputs.
            rows: Frame indices to predict, shape (m,).

        Returns:
            Physical fields, shape (m, 4, 70, 35), float32, RH clipped to 0-100 %.
        """
        stacked = _StackedInputs(
            fields=self.scaling.standardize_inputs(inputs.base),
            coarse=self.scaling.standardize_coarse(inputs.coarse),
            context=self.recipe.context(inputs),
        )
        if self.multi_hour:
            residual = self._overlapping_residual(inputs, stacked, rows)
        else:
            residual = self._residual(inputs, stacked, rows, all_slots=False)
        return self.scaling.decode(residual, inputs.base[rows])

    def _overlapping_residual(self, inputs: SeriesInputs, stacked: _StackedInputs, rows: np.ndarray) -> np.ndarray:
        """Average, for every frame, the predictions of all windows that contain its hour.

        The prediction of hour T made by the sample at hour T - o is that sample's output slot o. Only exact
        hours are used. At 00 UTC, when the network has a closed-form map, only the frame's own slot counts.

        Args:
            inputs: The shared series inputs.
            stacked: Standardized inputs of this member.
            rows: Frame indices to predict, shape (m,).

        Returns:
            Mean standardized residual, shape (m, 4, 70, 35), float32.
        """
        position = {int(hour): index for index, hour in enumerate(inputs.hours)}
        closed_form = self.config.initial_map & (inputs.hour_of_day == 0)
        wanted: dict[int, list[tuple[int, int]]] = {}
        for target, row in enumerate(rows.tolist()):
            for slot, offset in enumerate(self.config.out_offsets):
                source = position.get(int(inputs.hours[row]) - offset)
                if source is not None and not (closed_form[row] and offset != 0):
                    wanted.setdefault(source, []).append((target, slot))
        sources = np.array(sorted(wanted), dtype=np.int64)
        outputs = self._residual(inputs, stacked, sources, all_slots=True)
        variables = self.config.out_channels
        total = np.zeros((len(rows), variables, *inputs.base.shape[-2:]), dtype=np.float32)
        count = np.zeros(len(rows), dtype=np.float32)
        for fields, source in zip(outputs, sources.tolist(), strict=True):
            for target, slot in wanted[source]:
                total[target] += fields[slot * variables : (slot + 1) * variables]
                count[target] += 1
        return total / count[:, None, None, None]

    @torch.inference_mode()
    def _residual(self, inputs: SeriesInputs, stacked: _StackedInputs, samples: np.ndarray, all_slots: bool) -> np.ndarray:
        """Run the network on some frames, in batches.

        Args:
            inputs: The shared series inputs.
            stacked: Standardized inputs of this member.
            samples: Frame indices whose input stacks are fed to the network, shape (s,).
            all_slots: Return every predicted hour of a multi-hour network.

        Returns:
            Standardized residuals, shape (s, 4 * slots, 70, 35) with ``all_slots`` else (s, 4, 70, 35), float32.
        """
        outputs = []
        for start in range(0, len(samples), BATCH_SIZE):
            batch = samples[start : start + BATCH_SIZE]
            x, coarse = self._batch(inputs, stacked, batch)
            time = torch.from_numpy(inputs.calendar[batch])
            outputs.append(self.network(x, time, coarse, all_slots=all_slots).float().numpy())
        return np.concatenate(outputs)

    def _batch(self, inputs: SeriesInputs, stacked: _StackedInputs, batch: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Assemble the fine and coarse input tensors of some frames (oldest context hour first).

        Args:
            inputs: The shared series inputs.
            stacked: Standardized inputs of this member.
            batch: Frame indices, shape (b,).

        Returns:
            Fine inputs (b, in_channels, 70, 35) = [context GFS, static, derived fields] and coarse inputs
            (b, coarse_in_channels, 17, 13).
        """
        hours = stacked.context[batch]
        dynamic = torch.from_numpy(stacked.fields[hours]).flatten(1, 2)
        parts = [dynamic, self.static.expand(len(batch), -1, -1, -1)]
        if self.recipe.derived_fields:
            parts.append(torch.from_numpy(inputs.derived[batch]))
        coarse = torch.from_numpy(stacked.coarse[hours]).flatten(1, 2)
        return torch.cat(parts, dim=1), coarse


@dataclass(frozen=True)
class MemberEntry:
    """A member as listed in ``members.json``.

    Attributes:
        name: Short name (the run prefix).
        file: Checkpoint file name inside ``unets/``.
        family: ``standard`` or ``ic`` (initial-condition U-Nets).
        weight: Weight of the member in the U-Net mean.
    """

    name: str
    file: str
    family: str
    weight: float


class UNetEnsemble:
    """Weighted mean of the 28 U-Nets: 60 % for the 16 standard ones, 40 % for the 12 initial-condition ones."""

    def __init__(self, members: list[UNetMember], weights: np.ndarray, families: list[str], grid: StaticGrid) -> None:
        """Hold the loaded members.

        Args:
            members: The loaded networks.
            weights: Weight of every member in the mean, shape (len(members),), summing to 1.
            families: ``standard`` or ``ic`` for every member.
            grid: The static grid.
        """
        self.members = members
        self.weights = weights
        self.families = families
        self.grid = grid

    @classmethod
    def load(cls, bundle_dir: Path, grid: StaticGrid) -> UNetEnsemble:
        """Load every member listed in ``<bundle_dir>/unets/members.json``.

        Args:
            bundle_dir: Root of the model bundle.
            grid: The static grid.

        Returns:
            The ensemble.

        Raises:
            ValueError: If the member weights do not sum to 1.
        """
        folder = bundle_dir / "unets"
        entries = [
            MemberEntry(item["name"], item["file"], item["family"], float(item["weight"]))
            for item in json.loads((folder / MEMBERS_FILE).read_text())["members"]
        ]
        weights = np.array([entry.weight for entry in entries], dtype=np.float64)
        if not np.isclose(weights.sum(), 1.0, atol=1e-9):
            raise ValueError(f"U-Net weights sum to {weights.sum()}, expected 1")
        members = [UNetMember.load(folder / entry.file, grid) for entry in entries]
        return cls(members, weights, [entry.family for entry in entries], grid)

    @property
    def names(self) -> list[str]:
        """Names of the members, in member order.

        Returns:
            One short name per member.
        """
        return [member.name for member in self.members]

    def family_shares(self) -> dict[str, float]:
        """Total weight of each family in the U-Net mean.

        Returns:
            Weight per family name, in order of first appearance (``standard`` 0.6 and ``ic`` 0.4 in v10b).
        """
        shares: dict[str, float] = {}
        for weight, family in zip(self.weights, self.families, strict=True):
            shares[family] = shares.get(family, 0.0) + float(weight)
        return shares

    def first_of_each_family(self, per_family: int) -> UNetEnsemble:
        """A smaller ensemble with the first members of each family, keeping the family shares.

        The members are shared with this ensemble (nothing is loaded again). Inside each family the kept weights are
        rescaled so that the family keeps its total weight in the mean.

        Args:
            per_family: Members kept per family, in member order.

        Returns:
            The reduced ensemble, whose weights still sum to 1.

        Raises:
            ValueError: If ``per_family`` is not positive.
        """
        if per_family < 1:
            raise ValueError(f"per_family must be positive, got {per_family}")
        shares = self.family_shares()
        kept: list[int] = []
        seen = dict.fromkeys(shares, 0)
        for index, family in enumerate(self.families):
            if seen[family] < per_family:
                kept.append(index)
                seen[family] += 1
        kept_share = {family: float(sum(self.weights[i] for i in kept if self.families[i] == family))
                      for family in shares}
        weights = np.array([self.weights[i] * shares[self.families[i]] / kept_share[self.families[i]] for i in kept],
                           dtype=np.float64)
        return UNetEnsemble([self.members[i] for i in kept], weights, [self.families[i] for i in kept], self.grid)

    def prepare(self, series: GfsSeries) -> SeriesInputs:
        """Compute the inputs shared by all members.

        Args:
            series: The hourly GFS series.

        Returns:
            The shared inputs.
        """
        offsets = {offset for member in self.members for offset in member.recipe.context_offsets}
        return SeriesInputs.build(series, self.grid, offsets)

    def combine(self, predictions: list[np.ndarray]) -> np.ndarray:
        """Weighted mean of the member predictions.

        Args:
            predictions: One (m, 4, 70, 35) array per member, in member order.

        Returns:
            The U-Net mean, shape (m, 4, 70, 35), float32.
        """
        total = np.zeros(predictions[0].shape, dtype=np.float64)
        for weight, prediction in zip(self.weights, predictions, strict=True):
            total += weight * prediction.astype(np.float64)
        return total.astype(np.float32)

    def predict(self, series: GfsSeries, rows: np.ndarray) -> np.ndarray:
        """Predict the U-Net share of the blend for some frames.

        Args:
            series: The hourly GFS series (the neighbouring hours of ``rows`` are read from it).
            rows: Frame indices to predict, shape (m,). The blend never requests 00 UTC frames.

        Returns:
            The weighted mean of the members (in v10b, 0.6 x mean(standard U-Nets) + 0.4 x mean(initial-condition
            U-Nets)), shape (m, 4, 70, 35), float32.
        """
        inputs = self.prepare(series)
        return self.combine([member.predict(inputs, rows) for member in self.members])


def derived_fields(cube: np.ndarray, grid: StaticGrid) -> np.ndarray:
    """Horizontal gradients and wind terms of the coarse GFS, regridded to the WRF grid.

    Args:
        cube: Raw GFS, shape (n, 17, 13, 4), row 0 north.
        grid: The static grid.

    Returns:
        dT/dx, dT/dy, divergence, wind speed - 2.5 and U|U|, each divided by its training standard deviation,
        shape (n, 5, 70, 35), float32.
    """
    temp, u, v = (cube[..., i].astype(np.float32) for i in (1, 2, 3))
    fields = np.stack(
        [
            np.gradient(temp, axis=2),
            -np.gradient(temp, axis=1),
            np.gradient(u, axis=2) - np.gradient(v, axis=1),
            np.sqrt(u * u + v * v) - 2.5,
            u * np.abs(u),
        ],
        axis=-1,
    ) / DERIVED_SCALE
    return regrid_bilinear(fields, grid).astype(np.float32)


def static_channels(grid: StaticGrid, dem_mean: float, dem_std: float) -> np.ndarray:
    """Standardized terrain height and latitude / longitude scaled to [-1, 1].

    Args:
        grid: The static grid.
        dem_mean: Training mean of the terrain height (m).
        dem_std: Training standard deviation of the terrain height (m).

    Returns:
        Shape (3, 70, 35), float32.
    """
    def unit(values: np.ndarray) -> np.ndarray:
        """Scale coordinates linearly to [-1, 1].

        Args:
            values: Coordinates, shape (k,).

        Returns:
            Scaled coordinates, shape (k,).
        """
        return 2 * (values - values.min()) / (values.max() - values.min()) - 1

    lats, lons = grid.wrf_lats.astype(np.float64), grid.wrf_lons.astype(np.float64)
    lat_grid, lon_grid = np.meshgrid(unit(lats), unit(lons), indexing="ij")
    dem = (grid.dem.astype(np.float32) - dem_mean) / dem_std
    return np.stack([dem, lat_grid, lon_grid]).astype(np.float32)

