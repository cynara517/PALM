"""Reference bases fitted from training batches."""
from __future__ import annotations
from settings import RunConfig
import numpy as np
from phase import PhaseAwareOrthoTrans


def ratio_tag(ratio: float) -> str:
    return f"{int(round(ratio * 100)):02d}"


def temporal_pearson_basis_low_rank(x_phase: np.ndarray, eps: float, max_components: int) -> np.ndarray:
    """Top temporal eigenvectors of Pearson matrix without forming T x T."""
    time_observations = np.transpose(x_phase, (1, 0, 2)).reshape(x_phase.shape[1], -1)
    centered = time_observations - np.nanmean(time_observations, axis=1, keepdims=True)
    denom = np.linalg.norm(centered, axis=1, keepdims=True)
    normalized = centered / np.maximum(denom, eps)
    normalized = np.nan_to_num(normalized, nan=0.0)

    u, singular_values, _ = np.linalg.svd(normalized, full_matrices=False)
    rank = int(np.sum(singular_values > eps))
    n_components = max(1, min(max_components, rank, x_phase.shape[1]))
    return u[:, :n_components].T.astype(np.float32)


def fit_static_ortho(
    train_static: np.ndarray,
    config: RunConfig,
) -> tuple[PhaseAwareOrthoTrans, str, int]:
    """Fit a static-only PA-OrthoTrans basis for one target static length."""
    static_len = int(train_static.shape[1])
    ortho = PhaseAwareOrthoTrans(static_len=static_len)
    train_static = np.asarray(train_static, dtype=np.float64)

    ortho.static_mean = np.nanmean(train_static, axis=(0, 1), keepdims=True)
    ortho.static_std = np.nanstd(train_static, axis=(0, 1), keepdims=True) + ortho.eps
    train_static_n = ortho._normalize_phase(train_static, "static")

    if static_len <= config.full_eig_max_len:
        ortho.q_static = ortho._temporal_pearson_basis(train_static_n)
        basis_mode = "full_temporal_pearson_evd"
    else:
        ortho.q_static = temporal_pearson_basis_low_rank(
            train_static_n,
            eps=ortho.eps,
            max_components=config.low_rank_max_components,
        )
        basis_mode = "low_rank_temporal_pearson_svd"

    # Dynamic statistics/basis are not used by standalone static completion, but
    # keep harmless placeholders so the object remains internally consistent.
    ortho.dynamic_mean = np.zeros((1, 1, train_static.shape[2]), dtype=np.float64)
    ortho.dynamic_std = np.ones((1, 1, train_static.shape[2]), dtype=np.float64)
    ortho.q_dynamic = np.ones((1, 1), dtype=np.float32)
    return ortho, basis_mode, int(ortho.q_static.shape[0])
