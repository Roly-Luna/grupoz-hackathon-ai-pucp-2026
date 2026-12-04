"""Pure helpers used by the model HTTP routes."""

from datetime import datetime

import numpy as np


def prediction_rows(
    times: list[datetime], values: np.ndarray, cells: list[tuple[int, int]]
) -> list[tuple]:
    """Convert model output to the stable API/storage row format."""
    rows_idx, cols_idx = np.array(cells).T
    selected = values[:, :, rows_idx, cols_idx].transpose(0, 2, 1).astype(np.float64).round(4).tolist()
    rows = []
    for time_, cell_values in zip(times, selected, strict=True):
        stamp = time_.strftime("%Y%m%d%H")
        for (row, col), (rh, temperature, u, v) in zip(cells, cell_values, strict=True):
            rows.append((f"{stamp}_{row:02d}_{col:02d}", time_, row, col, rh, temperature, u, v))
    return rows
