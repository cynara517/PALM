"""Prepare reproducible static-phase missingness masks for the four paper datasets."""
from __future__ import annotations
import argparse
import zlib
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "datasets"
DEFAULT_OUT_DIR = DATASET_DIR / "static_point_missing_batchwise"
BATCH_COL = "Batch"
TIME_COL = "Time(h)"
DEFAULT_DATASETS = ("EP", "PPAPC", "PPO", "PPR")
FIXED_PHASE_CONFIG = {
    "EP": {"T_h": 23, "static_end": 68.0, "dynamic_start": 69.0},
    "PPAPC": {"T_h": 30, "static_end": 6.0, "dynamic_start": 6.2},
    "PPO": {"T_h": 32, "static_end": 6.4, "dynamic_start": 6.6},
    "PPR": {"T_h": 29, "static_end": 5.8, "dynamic_start": 6.0},
}


@dataclass(frozen=True)
class PhaseBoundary:
    dataset: str
    static_len: int
    static_end_median: float
    dynamic_start_median: float
    method: str
    aligned_len: int
    fcm_low_center: float | None = None
    fcm_high_center: float | None = None
    smooth_window: int | None = None
    persistence: int | None = None


@dataclass
class DatasetBundle:
    name: str
    path: Path
    df: pd.DataFrame
    batches: list[pd.DataFrame]
    data_cols: list[str]
    boundary: PhaseBoundary


def ratio_tag(missing_ratio: float) -> str:
    return f"{int(round(missing_ratio * 100)):02d}"


def dataset_seed(name: str, seed: int) -> int:
    """Use a stable dataset-specific seed independent of Python hash state."""
    return int(seed + zlib.crc32(name.encode("utf-8")) % 1_000_000)


def load_batches(name: str) -> tuple[pd.DataFrame, list[pd.DataFrame], list[str]]:
    path = DATASET_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    missing_cols = {BATCH_COL, TIME_COL} - set(df.columns)
    if missing_cols:
        raise ValueError(f"{path} is missing required columns: {sorted(missing_cols)}")

    data_cols = [c for c in df.columns if c not in (BATCH_COL, TIME_COL)]
    if not data_cols:
        raise ValueError(f"{path} has no variable columns after {BATCH_COL}/{TIME_COL}")

    batches = [
        batch.sort_values(TIME_COL).copy()
        for _, batch in df.groupby(BATCH_COL, sort=True, dropna=False)
    ]
    if len(batches) < 2:
        raise ValueError(f"{name} must contain at least two batches")
    return df, batches, data_cols


def fixed_phase_boundary(name: str, batches: list[pd.DataFrame]) -> PhaseBoundary:
    cfg = FIXED_PHASE_CONFIG[name]
    static_len = int(cfg["T_h"])
    if any(static_len >= len(batch) for batch in batches):
        raise ValueError(f"{name} has a batch shorter than fixed T_h={static_len}")
    return PhaseBoundary(
        dataset=name,
        static_len=static_len,
        static_end_median=float(cfg["static_end"]),
        dynamic_start_median=float(cfg["dynamic_start"]),
        method="fixed_manuscript_boundary",
        aligned_len=int(min(len(batch) for batch in batches)),
    )


def load_dataset_bundle(name: str) -> DatasetBundle:
    df, batches, data_cols = load_batches(name)
    boundary = fixed_phase_boundary(name, batches)
    return DatasetBundle(name=name, path=DATASET_DIR / f"{name}.csv", df=df, batches=batches, data_cols=data_cols, boundary=boundary)


def build_missing_for_bundle(
    bundle: DatasetBundle,
    missing_ratio: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    if not 0.0 < missing_ratio < 1.0:
        raise ValueError("missing_ratio must be between 0 and 1")

    rng = np.random.default_rng(dataset_seed(bundle.name, seed))
    missing_df = bundle.df.copy()
    mask_df = pd.DataFrame(1, index=bundle.df.index, columns=bundle.df.columns)
    mask_df[BATCH_COL] = bundle.df[BATCH_COL]
    mask_df[TIME_COL] = bundle.df[TIME_COL]

    static_len = bundle.boundary.static_len
    static_end = bundle.boundary.static_end_median
    dynamic_start = bundle.boundary.dynamic_start_median
    batch_phase_rows: list[dict[str, object]] = []
    batch_missing_rows: list[dict[str, object]] = []

    total_hidden = 0
    total_candidates = 0
    static_lengths: list[int] = []

    for batch in bundle.batches:
        batch_id = batch[BATCH_COL].iloc[0]
        static_part = batch[batch[TIME_COL].astype(float) <= static_end]
        dynamic_part = batch[batch[TIME_COL].astype(float) >= dynamic_start]
        if static_part.empty or dynamic_part.empty:
            raise ValueError(
                f"{bundle.name} batch {batch_id} cannot be split by "
                f"static_end={static_end}, dynamic_start={dynamic_start}"
            )
        eligible_index = static_part.index
        candidate_cells = len(eligible_index) * len(bundle.data_cols)
        static_lengths.append(int(len(static_part)))

        random_values = rng.random((len(eligible_index), len(bundle.data_cols)))
        hidden_mask = random_values < missing_ratio
        hidden_cells = int(hidden_mask.sum())

        for col_idx, col in enumerate(bundle.data_cols):
            hidden_index = eligible_index[hidden_mask[:, col_idx]]
            if len(hidden_index) > 0:
                missing_df.loc[hidden_index, col] = np.nan
                mask_df.loc[hidden_index, col] = 0

        total_hidden += hidden_cells
        total_candidates += candidate_cells

        batch_phase_rows.append(
            {
                "dataset": bundle.name,
                "batch": batch_id,
                "batch_rows": int(len(batch)),
                "T_h_steps": int(len(static_part)),
                "T_h_nominal": int(static_len),
                "static_start_time": float(static_part[TIME_COL].iloc[0]),
                "static_end_time": float(static_part[TIME_COL].iloc[-1]),
                "dynamic_start_time": float(dynamic_part[TIME_COL].iloc[0]),
                "dynamic_end_time": float(dynamic_part[TIME_COL].iloc[-1]),
                "boundary_method": bundle.boundary.method,
            }
        )
        batch_missing_rows.append(
            {
                "dataset": bundle.name,
                "batch": batch_id,
                "T_h_steps": int(len(static_part)),
                "T_h_nominal": int(static_len),
                "features": int(len(bundle.data_cols)),
                "static_candidate_values": int(candidate_cells),
                "hidden_values": int(hidden_cells),
                "actual_static_missing_ratio": float(hidden_cells / max(candidate_cells, 1)),
                "dynamic_hidden_values": 0,
                "seed": int(seed),
            }
        )

    dynamic_hidden = 0
    for batch in bundle.batches:
        dynamic_index = batch[batch[TIME_COL].astype(float) >= dynamic_start].index
        dynamic_hidden += int((mask_df.loc[dynamic_index, bundle.data_cols] == 0).sum().sum())
    if dynamic_hidden != 0:
        raise RuntimeError(f"{bundle.name}: dynamic phase contains hidden values")
    if not mask_df[[BATCH_COL, TIME_COL]].equals(bundle.df[[BATCH_COL, TIME_COL]]):
        raise RuntimeError(f"{bundle.name}: Batch/Time columns were changed in the mask file")

    phase_by_batch = pd.DataFrame(batch_phase_rows)
    missing_by_batch = pd.DataFrame(batch_missing_rows)
    summary = {
        "dataset": bundle.name,
        "source_file": str(bundle.path.relative_to(ROOT)),
        "batches": int(len(bundle.batches)),
        "rows": int(len(bundle.df)),
        "min_rows_per_batch": int(min(len(batch) for batch in bundle.batches)),
        "max_rows_per_batch": int(max(len(batch) for batch in bundle.batches)),
        "features": int(len(bundle.data_cols)),
        "T_h_steps": int(static_len),
        "static_steps_min": int(np.min(static_lengths)),
        "static_steps_median": float(np.median(static_lengths)),
        "static_steps_max": int(np.max(static_lengths)),
        "static_end_median": float(static_end),
        "dynamic_start_median": float(dynamic_start),
        "boundary_method": bundle.boundary.method,
        "aligned_len_for_detection": int(bundle.boundary.aligned_len),
        "fcm_low_center": bundle.boundary.fcm_low_center,
        "fcm_high_center": bundle.boundary.fcm_high_center,
        "smooth_window": bundle.boundary.smooth_window,
        "persistence": bundle.boundary.persistence,
        "missing_type": "batchwise_static_sparse_point",
        "requested_static_missing_ratio": float(missing_ratio),
        "hidden_values": int(total_hidden),
        "static_candidate_values": int(total_candidates),
        "dynamic_hidden_values": 0,
        "actual_static_missing_ratio": float(total_hidden / max(total_candidates, 1)),
        "actual_overall_variable_missing_ratio": float(total_hidden / max(len(bundle.df) * len(bundle.data_cols), 1)),
        "seed": int(seed),
    }
    return missing_df, mask_df, phase_by_batch, missing_by_batch, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", type=str.upper, choices=DEFAULT_DATASETS, default=list(DEFAULT_DATASETS), help="Dataset stems to construct.")
    parser.add_argument("--missing-ratio", type=float, default=0.10, help="Static point missing probability.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tag = ratio_tag(args.missing_ratio)
    phase_summary_rows: list[dict[str, object]] = []
    missing_summary_rows: list[dict[str, object]] = []
    all_phase_batches: list[pd.DataFrame] = []
    all_missing_batches: list[pd.DataFrame] = []

    for dataset in args.datasets:
        name = dataset.upper()
        bundle = load_dataset_bundle(name)
        missing_df, mask_df, phase_by_batch, missing_by_batch, summary = build_missing_for_bundle(
            bundle,
            missing_ratio=args.missing_ratio,
            seed=args.seed,
        )

        missing_name = f"{name}_static_point_missing{tag}_seed{args.seed}.csv"
        mask_name = f"{name}_static_point_missing_mask{tag}_seed{args.seed}.csv"
        phase_batch_name = f"{name}_phase_by_batch.csv"
        missing_batch_name = f"{name}_missing_by_batch{tag}_seed{args.seed}.csv"

        missing_df.to_csv(args.out_dir / missing_name, index=False)
        mask_df.to_csv(args.out_dir / mask_name, index=False)
        phase_by_batch.to_csv(args.out_dir / phase_batch_name, index=False)
        missing_by_batch.to_csv(args.out_dir / missing_batch_name, index=False)

        phase_summary_rows.append(
            {
                "dataset": name,
                "batches": summary["batches"],
                "min_rows_per_batch": summary["min_rows_per_batch"],
                "max_rows_per_batch": summary["max_rows_per_batch"],
                "features": summary["features"],
                "T_h_steps": summary["T_h_steps"],
                "static_steps_min": summary["static_steps_min"],
                "static_steps_median": summary["static_steps_median"],
                "static_steps_max": summary["static_steps_max"],
                "static_end_median": summary["static_end_median"],
                "dynamic_start_median": summary["dynamic_start_median"],
                "boundary_method": summary["boundary_method"],
                "aligned_len_for_detection": summary["aligned_len_for_detection"],
            }
        )
        missing_summary_rows.append(summary)
        all_phase_batches.append(phase_by_batch)
        all_missing_batches.append(missing_by_batch)

        print(
            f"{name}: T_h={summary['T_h_steps']}, "
            f"static_steps={summary['static_steps_min']}/"
            f"{summary['static_steps_median']:.1f}/"
            f"{summary['static_steps_max']}, "
            f"static_end={summary['static_end_median']}, "
            f"dynamic_start={summary['dynamic_start_median']}, "
            f"hidden={summary['hidden_values']}, "
            f"static_missing={summary['actual_static_missing_ratio']:.4f}, "
            f"method={summary['boundary_method']}"
        )

    pd.DataFrame(phase_summary_rows).to_csv(args.out_dir / "phase_summary.csv", index=False)
    pd.DataFrame(missing_summary_rows).to_csv(args.out_dir / "missing_summary.csv", index=False)
    pd.concat(all_phase_batches, ignore_index=True).to_csv(args.out_dir / "phase_batch_summary.csv", index=False)
    pd.concat(all_missing_batches, ignore_index=True).to_csv(args.out_dir / "missing_batch_summary.csv", index=False)
    print(f"Wrote batch-wise missing datasets and masks to {args.out_dir}")


if __name__ == "__main__":
    main()
