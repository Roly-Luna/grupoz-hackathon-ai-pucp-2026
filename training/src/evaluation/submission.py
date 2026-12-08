from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src import VARIABLES


def build_submission_ids(
    times: Sequence[str],
    n_rows: int,
    n_cols: int,
) -> np.ndarray:
    """ids ``YYYYMMDDHH_row_col`` in time -> row -> column order (row 0 = south, col 0 = west).

    Args:
        times: Scored test times.
        n_rows: WRF rows (70).
        n_cols: WRF columns (35).

    Returns:
        (len(times) * n_rows * n_cols,) id strings.
    """
    rows, cols = np.meshgrid(np.arange(n_rows), np.arange(n_cols), indexing="ij")
    pixel = np.char.add(
        np.char.add(np.char.zfill(rows.ravel().astype(str), 2), "_"), np.char.zfill(cols.ravel().astype(str), 2)
    )
    return np.char.add(
        np.repeat(np.asarray(times, dtype=str), pixel.size), np.char.add("_", np.tile(pixel, len(times)))
    )


def write_submission(
    predictions: np.ndarray,
    times: Sequence[str],
    sample_path: Path | None,
    output_path: Path,
) -> pd.DataFrame:
    """Write the submission CSV (``id,RH,T,U,V``, 4 decimals).

    Args:
        predictions: (T, 4, H, W) physical units for the scored hours ``times``.
        times: Scored test times.
        sample_path: ``sample_submission.csv`` to validate the ids against (None skips the check).
        output_path: CSV to write.

    Returns:
        The written frame.

    Raises:
        ValueError: If shapes do not match, values are not finite or ids differ from the sample.
    """
    n_times, n_vars, n_rows, n_cols = predictions.shape
    if n_times != len(times) or n_vars != len(VARIABLES):
        raise ValueError(f"Predictions {predictions.shape} do not match {len(times)} times x {len(VARIABLES)} vars")
    if not np.isfinite(predictions).all():
        raise ValueError("Predictions contain NaN or inf")

    ids = build_submission_ids(times, n_rows, n_cols)
    if sample_path is not None:
        sample_ids = pd.read_csv(sample_path, usecols=["id"])["id"].to_numpy(dtype=str)
        if len(ids) != len(sample_ids) or not np.array_equal(ids, sample_ids):
            raise ValueError("Submission ids do not match sample_submission.csv (content or order)")

    values = predictions.transpose(0, 2, 3, 1).reshape(-1, n_vars)
    frame = pd.DataFrame(values, columns=list(VARIABLES))
    frame.insert(0, "id", ids)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False, float_format="%.4f")
    return frame
