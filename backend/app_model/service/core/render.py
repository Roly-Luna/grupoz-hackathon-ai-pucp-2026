"""PNG maps of a predicted hour (or of its frost probability) on the WRF grid, with terrain contours and a colour bar.

Matplotlib is used through ``Figure`` objects only (no pyplot global state), so rendering is thread-safe.
"""

from __future__ import annotations

import io

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.colors import Normalize
from matplotlib.figure import Figure

from service.core.grid import VARIABLES, StaticGrid
from service.core.products import KELVIN, wind_speed

RH, T, U, V = (VARIABLES.index(name) for name in ("rh", "t", "u", "v"))
TERRAIN_LEVELS_M = (1000, 2000, 3000, 4000, 5000)
ARROW_STEP = 3
ARROW_INCHES = 0.3
DPI = 110
FIGURE_INCHES = (4.6, 7.6)
# Frost probability maps: a fixed 0-100 % scale, so maps of different hours and thresholds compare directly, and a
# contour where the probability crosses the frost decision value.
FROST_CMAP = "PuBu"
FROST_NORM = Normalize(0.0, 100.0)
FROST_CONTOUR_COLOUR = "#b2182b"


def add_terrain(axes: Axes, grid: StaticGrid) -> None:
    """Draw labelled terrain contours every 1000 m.

    Args:
        axes: Target axes.
        grid: The static grid (elevation in metres).
    """
    contours = axes.contour(grid.wrf_lons, grid.wrf_lats, grid.dem, levels=TERRAIN_LEVELS_M, colors="#3d3d3d",
                            linewidths=0.6, alpha=0.7)
    axes.clabel(contours, fmt="%d m", fontsize=6, inline=True)


def draw_field(axes: Axes, grid: StaticGrid, values: np.ndarray, cmap: str, norm: Normalize) -> QuadMesh:
    """Draw a field as coloured pixels.

    Args:
        axes: Target axes.
        grid: The static grid.
        values: Field of shape (70, 35).
        cmap: Matplotlib colour-map name.
        norm: Value-to-colour normalisation.

    Returns:
        The mesh, used to build the colour bar.
    """
    return axes.pcolormesh(grid.wrf_lons, grid.wrf_lats, values, cmap=cmap, norm=norm, shading="nearest")


def add_wind_arrows(axes: Axes, grid: StaticGrid, u: np.ndarray, v: np.ndarray) -> None:
    """Draw wind arrows on every third pixel; the fastest wind of the hour gets an arrow of ``ARROW_INCHES``.

    Args:
        axes: Target axes.
        grid: The static grid.
        u: West-to-east wind (70, 35), m/s.
        v: South-to-north wind (70, 35), m/s.
    """
    lons, lats = np.meshgrid(grid.wrf_lons, grid.wrf_lats)
    step = slice(ARROW_STEP // 2, None, ARROW_STEP)
    peak = max(float(np.hypot(u, v).max()), 1.0)
    axes.quiver(lons[step, step], lats[step, step], u[step, step], v[step, step], color="#1a1a1a",
                scale_units="inches", scale=peak / ARROW_INCHES, width=0.004)


def layer_for(variable: str, fields: np.ndarray) -> tuple[np.ndarray, str, Normalize, str]:
    """Choose the field, colour map, normalisation and label of a map.

    Relative humidity and wind speed are magnitudes (one-hue sequential maps); temperature is shown in °C with a
    diverging map centred on 0 °C, so freezing areas read as blue and warm valleys as red.

    Args:
        variable: ``rh``, ``t`` or ``wind``.
        fields: Predicted maps of one hour, shape (4, 70, 35).

    Returns:
        The field to colour, the colour-map name, the normalisation and the colour-bar label.

    Raises:
        ValueError: If the variable is unknown.
    """
    if variable == "rh":
        return fields[RH], "Blues", Normalize(0.0, 100.0), "Relative humidity (%)"
    if variable == "t":
        t_c = fields[T] - KELVIN
        limit = max(float(np.abs(t_c).max()), 1.0)
        return t_c, "RdBu_r", Normalize(-limit, limit), "Temperature (°C)"
    if variable == "wind":
        speed = wind_speed(fields[U], fields[V])
        return speed, "Purples", Normalize(0.0, max(float(speed.max()), 1.0)), "Wind speed (m/s), arrows: direction"
    raise ValueError(f"Unknown map variable {variable!r}")


def field_figure(grid: StaticGrid, values: np.ndarray, cmap: str, norm: Normalize, label: str,
                 title: str) -> tuple[Figure, Axes]:
    """Draw a field over the terrain contours with its colour bar, axis labels and title.

    Args:
        grid: The static grid.
        values: Field of shape (70, 35).
        cmap: Matplotlib colour-map name.
        norm: Value-to-colour normalisation.
        label: Colour-bar label.
        title: Title written above the map.

    Returns:
        The figure and its map axes, ready for extra layers.
    """
    figure = Figure(figsize=FIGURE_INCHES, layout="constrained")
    axes = figure.add_subplot()
    mesh = draw_field(axes, grid, values, cmap, norm)
    add_terrain(axes, grid)
    figure.colorbar(mesh, ax=axes, label=label, shrink=0.85)
    axes.set_aspect(1.0 / np.cos(np.radians(float(grid.wrf_lats.mean()))))
    axes.set_xlabel("Longitude (°)")
    axes.set_ylabel("Latitude (°)")
    axes.set_title(title, fontsize=9)
    return figure, axes


def png_bytes(figure: Figure) -> bytes:
    """Encode a figure as PNG.

    Args:
        figure: The figure.

    Returns:
        The PNG image bytes.
    """
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=DPI)
    return buffer.getvalue()


def render_map(fields: np.ndarray, grid: StaticGrid, variable: str, title: str) -> bytes:
    """Render one predicted hour as a PNG map.

    Args:
        fields: Predicted maps of one hour, shape (4, 70, 35), model units.
        grid: The static grid.
        variable: ``rh``, ``t`` or ``wind``.
        title: Title written above the map (e.g. model and valid time).

    Returns:
        The PNG image bytes.
    """
    values, cmap, norm, label = layer_for(variable, fields.astype(np.float64))
    figure, axes = field_figure(grid, values, cmap, norm, label, title)
    if variable == "wind":
        add_wind_arrows(axes, grid, fields[U], fields[V])
    return png_bytes(figure)


def render_probability_map(probability: np.ndarray, grid: StaticGrid, threshold_c: float, decision_p: float,
                           title: str) -> bytes:
    """Render the frost probability of one hour as a PNG map, outlining where it reaches the decision value.

    Args:
        probability: Frost probability of every pixel, shape (70, 35), in [0, 1].
        grid: The static grid.
        threshold_c: Frost threshold in °C, written in the colour-bar label.
        decision_p: Probability from which a pixel counts as frost; its contour is drawn when the map crosses it.
        title: Title written above the map (e.g. model and valid time).

    Returns:
        The PNG image bytes.
    """
    label = f"Probability of T < {threshold_c:g} °C (%), red line: {100 * decision_p:g} %"
    percent = 100.0 * probability
    figure, axes = field_figure(grid, percent, FROST_CMAP, FROST_NORM, label, title)
    if percent.min() < 100 * decision_p < percent.max():
        axes.contour(grid.wrf_lons, grid.wrf_lats, percent, levels=[100 * decision_p], colors=FROST_CONTOUR_COLOUR,
                     linewidths=1.0)
    return png_bytes(figure)
