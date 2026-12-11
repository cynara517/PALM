"""Within-batch forecasting windows and evaluation utilities."""
from __future__ import annotations
from typing import Literal
import numpy as np
import pandas as pd
from batch_data import BATCH_COL, dynamic_frame, static_frame, batch_frame


ForecastTask = Literal["target_forecast", "all_forecast"]
FORECAST_WINDOWS = {
    "EP": {"lookback": 24, "stride": 4},
    "PPAPC": {"lookback": 48, "stride": 8},
    "PPO": {"lookback": 48, "stride": 8},
    "PPR": {"lookback": 48, "stride": 8},
}


def task_list(task: str) -> tuple[ForecastTask, ...]:
    if task == "both":
        return ("target_forecast", "all_forecast")
    if task in ("target_forecast", "all_forecast"):
        return (task,)  # type: ignore[return-value]
    raise ValueError("task must be target_forecast, all_forecast, or both")


def horizon_list(horizons: str) -> tuple[int, ...]:
    values = tuple(int(item.strip()) for item in horizons.split(",") if item.strip())
    if not values:
        raise ValueError("At least one horizon must be provided")
    if any(value <= 0 for value in values):
        raise ValueError("All horizons must be positive")
    return values


def collect_forecast_arrays(
    complete_df: pd.DataFrame,
    missing_df: pd.DataFrame,
    mask_df: pd.DataFrame,
    phase_df: pd.DataFrame,
    batch_ids: list[object],
    data_cols: list[str],
    static_len: int,
    dynamic_len: int,
) -> dict[str, np.ndarray]:
    phase_by_batch = {row[BATCH_COL]: row for _, row in phase_df.iterrows()}
    static_complete = []
    static_missing = []
    static_mask = []
    dynamic_full = []

    for batch_id in batch_ids:
        phase_row = phase_by_batch[batch_id]
        complete_batch = batch_frame(complete_df, batch_id)
        static_complete_df = static_frame(complete_batch, phase_row).tail(static_len)
        dynamic_df = dynamic_frame(complete_batch, phase_row).head(dynamic_len)
        static_index = static_complete_df.index

        static_complete.append(static_complete_df[data_cols].to_numpy(float))
        static_missing.append(missing_df.loc[static_index, data_cols].to_numpy(float))
        static_mask.append(mask_df.loc[static_index, data_cols].to_numpy(int).astype(bool))
        dynamic_full.append(dynamic_df[data_cols].to_numpy(float))

    return {
        "static_complete": np.stack(static_complete, axis=0),
        "static_missing": np.stack(static_missing, axis=0),
        "static_mask": np.stack(static_mask, axis=0),
        "dynamic_full": np.stack(dynamic_full, axis=0),
    }


def make_windows(
    dynamic_full: np.ndarray,
    batch_ids: list[object],
    lookback: int,
    horizon: int,
    stride: int,
    task: ForecastTask,
    target_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    x_rows = []
    y_rows = []
    batch_offsets = []
    meta_rows = []
    total_len = int(dynamic_full.shape[1])
    last_start = total_len - lookback - horizon
    if last_start < 0:
        raise ValueError(
            f"Dynamic sequence length {total_len} is shorter than lookback+horizon={lookback + horizon}"
        )

    for batch_offset, batch_id in enumerate(batch_ids):
        for start in range(0, last_start + 1, stride):
            future = dynamic_full[batch_offset, start + lookback : start + lookback + horizon, :]
            if task == "target_forecast":
                y = future[:, target_idx : target_idx + 1]
            else:
                y = future
            x_rows.append(dynamic_full[batch_offset, start : start + lookback, :])
            y_rows.append(y)
            batch_offsets.append(batch_offset)
            meta_rows.append(
                {
                    "batch": batch_id,
                    "window_start": start,
                    "forecast_origin": start + lookback - 1,
                    "future_start": start + lookback,
                }
            )

    return (
        np.stack(x_rows, axis=0),
        np.stack(y_rows, axis=0),
        np.asarray(batch_offsets, dtype=int),
        pd.DataFrame(meta_rows),
    )
