"""Batch splitting, masking, and phase-specific tensor construction."""
from __future__ import annotations
from settings import ROOT, RunConfig
import numpy as np
import pandas as pd
from prior import fit_static_ortho, ratio_tag, temporal_pearson_basis_low_rank
from phase import OrthogonalGPUKFCompletion, PhaseAwareOrthoTrans
DATASET_DIR = ROOT / "datasets"
BATCH_COL = "Batch"
TIME_COL = "Time(h)"


def load_dataset(dataset: str, config: RunConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    tag = ratio_tag(config.missing_ratio)
    complete_path = DATASET_DIR / f"{dataset}.csv"
    missing_path = config.missing_dir / f"{dataset}_static_point_missing{tag}_seed{config.mask_seed}.csv"
    mask_path = config.missing_dir / f"{dataset}_static_point_missing_mask{tag}_seed{config.mask_seed}.csv"
    phase_path = config.missing_dir / f"{dataset}_phase_by_batch.csv"
    for path in (complete_path, missing_path, mask_path, phase_path):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run: python prepare_data.py --datasets {dataset} --missing-ratio "
                f"{config.missing_ratio} --seed {config.mask_seed}"
            )

    complete_df = pd.read_csv(complete_path)
    missing_df = pd.read_csv(missing_path)
    mask_df = pd.read_csv(mask_path)
    phase_df = pd.read_csv(phase_path)
    if "batch" in phase_df.columns and BATCH_COL not in phase_df.columns:
        phase_df = phase_df.rename(columns={"batch": BATCH_COL})
    data_cols = [col for col in complete_df.columns if col not in (BATCH_COL, TIME_COL)]
    return complete_df, missing_df, mask_df, phase_df.sort_values(BATCH_COL).reset_index(drop=True), data_cols


def split_batch_ids(batch_ids: list[object], dataset: str, config: RunConfig) -> list[dict[str, object]]:
    n_batches = len(batch_ids)
    n_train = int(round(n_batches * config.train_ratio))
    n_val = int(round(n_batches * config.val_ratio))
    n_train = max(1, min(n_train, n_batches - 2))
    n_val = max(1, min(n_val, n_batches - n_train - 1))
    return [
        {
            "fold": "split_7_2_1",
            "train": batch_ids[:n_train],
            "val": batch_ids[n_train : n_train + n_val],
            "test": batch_ids[n_train + n_val :],
        }
    ]


def batch_frame(df: pd.DataFrame, batch_id: object) -> pd.DataFrame:
    return df[df[BATCH_COL].eq(batch_id)].sort_values(TIME_COL)


def static_frame(df: pd.DataFrame, phase_row: pd.Series) -> pd.DataFrame:
    return df[df[TIME_COL].astype(float) <= float(phase_row["static_end_time"])].sort_values(TIME_COL)


def dynamic_frame(df: pd.DataFrame, phase_row: pd.Series) -> pd.DataFrame:
    return df[df[TIME_COL].astype(float) >= float(phase_row["dynamic_start_time"])].sort_values(TIME_COL)


def common_lengths(complete_df: pd.DataFrame, phase_df: pd.DataFrame, batch_ids: list[object]) -> tuple[int, int]:
    phase_by_batch = {row[BATCH_COL]: row for _, row in phase_df.iterrows()}
    static_lengths = []
    dynamic_lengths = []
    for batch_id in batch_ids:
        batch = batch_frame(complete_df, batch_id)
        phase_row = phase_by_batch[batch_id]
        static_lengths.append(len(static_frame(batch, phase_row)))
        dynamic_lengths.append(len(dynamic_frame(batch, phase_row)))
    return int(min(static_lengths)), int(min(dynamic_lengths))


def collect_arrays(
    complete_df: pd.DataFrame,
    missing_df: pd.DataFrame,
    mask_df: pd.DataFrame,
    phase_df: pd.DataFrame,
    batch_ids: list[object],
    input_cols: list[str],
    target_col: str,
    static_len: int,
    dynamic_len: int,
) -> dict[str, np.ndarray]:
    phase_by_batch = {row[BATCH_COL]: row for _, row in phase_df.iterrows()}
    static_complete = []
    static_missing = []
    static_mask = []
    dynamic_input = []
    dynamic_target = []

    for batch_id in batch_ids:
        phase_row = phase_by_batch[batch_id]
        complete_batch = batch_frame(complete_df, batch_id)
        static_complete_df = static_frame(complete_batch, phase_row).tail(static_len)
        dynamic_df = dynamic_frame(complete_batch, phase_row).head(dynamic_len)

        static_index = static_complete_df.index
        static_complete.append(static_complete_df[input_cols].to_numpy(float))
        static_missing.append(missing_df.loc[static_index, input_cols].to_numpy(float))
        static_mask.append(mask_df.loc[static_index, input_cols].to_numpy(int).astype(bool))
        dynamic_input.append(dynamic_df[input_cols].to_numpy(float))
        dynamic_target.append(dynamic_df[[target_col]].to_numpy(float))

    return {
        "static_complete": np.stack(static_complete, axis=0),
        "static_missing": np.stack(static_missing, axis=0),
        "static_mask": np.stack(static_mask, axis=0),
        "dynamic_input": np.stack(dynamic_input, axis=0),
        "dynamic_target": np.stack(dynamic_target, axis=0),
    }


def fit_dynamic_basis(
    ortho: PhaseAwareOrthoTrans,
    train_dynamic: np.ndarray,
    config: RunConfig,
) -> tuple[str, int]:
    train_dynamic = np.asarray(train_dynamic, dtype=np.float64)
    ortho.dynamic_mean = np.nanmean(train_dynamic, axis=(0, 1), keepdims=True)
    ortho.dynamic_std = np.nanstd(train_dynamic, axis=(0, 1), keepdims=True) + ortho.eps
    train_dynamic_n = ortho._normalize_phase(train_dynamic, "dynamic")
    dynamic_len = int(train_dynamic.shape[1])
    if dynamic_len <= config.full_eig_max_len:
        ortho.q_dynamic = ortho._temporal_pearson_basis(train_dynamic_n)
        basis_mode = "full_temporal_pearson_evd"
    else:
        ortho.q_dynamic = temporal_pearson_basis_low_rank(
            train_dynamic_n,
            eps=ortho.eps,
            max_components=config.low_rank_max_components,
        )
        basis_mode = "low_rank_temporal_pearson_svd"
    return basis_mode, int(ortho.q_dynamic.shape[0])


def complete_static_with_train_prior(
    train_arrays: dict[str, np.ndarray],
    val_arrays: dict[str, np.ndarray] | None,
    test_arrays: dict[str, np.ndarray],
    config: RunConfig,
) -> tuple[PhaseAwareOrthoTrans, dict[str, np.ndarray], dict[str, float]]:

    ortho, static_basis_mode, static_components = fit_static_ortho(train_arrays["static_complete"], config)
    z_static_train = ortho.project_static(train_arrays["static_complete"])
    gp_ukf = OrthogonalGPUKFCompletion(obs_noise=config.gp_obs_noise).fit(
        z_static_train,
        static_train=train_arrays["static_complete"],
    )

    completed: dict[str, np.ndarray] = {}
    completion_metrics: dict[str, float] = {
        "static_basis_mode": static_basis_mode,
        "static_basis_components": float(static_components),
    }
    for split_name, arrays in (("train", train_arrays), ("val", val_arrays), ("test", test_arrays)):
        if arrays is None:
            continue
        completed_static, _ = gp_ukf.complete(arrays["static_missing"], arrays["static_mask"], ortho)
        completed[f"{split_name}_static"] = completed_static

        hidden = ~arrays["static_mask"].astype(bool)
        if np.any(hidden):
            err = completed_static[hidden] - arrays["static_complete"][hidden]
            completion_metrics[f"{split_name}_comp_MSE"] = float(np.mean(err * err))
            completion_metrics[f"{split_name}_comp_RMSE"] = float(np.sqrt(np.mean(err * err)))
            completion_metrics[f"{split_name}_comp_MAE"] = float(np.mean(np.abs(err)))
        else:
            completion_metrics[f"{split_name}_comp_MSE"] = np.nan
            completion_metrics[f"{split_name}_comp_RMSE"] = np.nan
            completion_metrics[f"{split_name}_comp_MAE"] = np.nan
    return ortho, completed, completion_metrics
