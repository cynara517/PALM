"""Model input packing and orthogonal basis preparation."""
from __future__ import annotations
from settings import RunConfig
import numpy as np
from prior import fit_static_ortho


def tail_static(x: np.ndarray, max_steps: int) -> np.ndarray:
    if max_steps > 0 and x.shape[1] > max_steps:
        return x[:, -max_steps:, :]
    return x


def prepare_model_ortho(ortho, train_static_for_model: np.ndarray, config: RunConfig):
    """Use a compact static basis when the raw static phase is very long."""
    if int(train_static_for_model.shape[1]) == int(ortho.q_static.shape[1]):
        return ortho, "original_static_basis", int(ortho.q_static.shape[0])

    model_ortho, static_basis_mode, static_components = fit_static_ortho(train_static_for_model, config)
    model_ortho.q_dynamic = ortho.q_dynamic
    model_ortho.dynamic_mean = ortho.dynamic_mean
    model_ortho.dynamic_std = ortho.dynamic_std
    return model_ortho, f"tail_{static_basis_mode}", int(static_components)


def pack_ss_arrays(
    arrays: dict[str, np.ndarray],
    completed_static: np.ndarray,
    y_mean: float,
    y_std: float,
    max_static_steps: int,
) -> dict[str, np.ndarray]:
    return {
        "static_missing": tail_static(arrays["static_missing"], max_static_steps),
        "static_true": tail_static(arrays["static_complete"], max_static_steps),
        "static_mask": tail_static(arrays["static_mask"], max_static_steps),
        "static_gpukf": tail_static(completed_static, max_static_steps),
        "dynamic_raw": arrays["dynamic_input"],
        "y_norm": (arrays["dynamic_target"] - y_mean) / y_std,
    }


def pack_forecast_arrays(
    arrays: dict[str, np.ndarray],
    completed_static: np.ndarray,
    dynamic_windows: np.ndarray,
    batch_offsets: np.ndarray,
    y_norm: np.ndarray,
    max_static_steps: int,
) -> dict[str, np.ndarray]:
    return {
        "static_missing": tail_static(arrays["static_missing"], max_static_steps)[batch_offsets],
        "static_true": tail_static(arrays["static_complete"], max_static_steps)[batch_offsets],
        "static_mask": tail_static(arrays["static_mask"], max_static_steps)[batch_offsets],
        "static_gpukf": tail_static(completed_static, max_static_steps)[batch_offsets],
        "dynamic_raw": dynamic_windows,
        "y_norm": y_norm,
    }
