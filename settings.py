"""Shared settings for the paper experiments and model layers."""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results"
MISSING_DIR = ROOT / "datasets" / "static_point_missing_batchwise"
DEFAULT_DATASETS = ("EP", "PPAPC", "PPO", "PPR")


@dataclass
class RunConfig:
    dataset: str = "ALL"
    mode: str = "all"
    task: str = "both"
    horizons: str = "12,6,3"
    model_name: str = "PALM"
    setting_name: str = "default"
    missing_ratio: float = 0.10
    seed: int = 42
    mask_seed: int = 42
    output_dir: Path = OUT_DIR
    missing_dir: Path = MISSING_DIR
    train_ratio: float = 0.70
    val_ratio: float = 0.20
    test_ratio: float = 0.10
    forecast_epochs: int = 100
    ss_epochs: int = 120
    forecast_patience: int = 15
    ss_patience: int = 20
    batch_size: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    hidden_dim: int = 64
    graph_emb_dim: int = 16
    random_feature_dim: int = 32
    graph_hops: int = 2
    dropout: float = 0.10
    pred_weight: float = 1.0
    raw_weight: float = 0.05
    comp_weight: float = 0.01
    graph_weight: float = 0.0001
    z_recon_weight: float = 0.0
    orthogonal_init_weight: float = 0.05
    gp_obs_noise: float = 1e-2
    full_eig_max_len: int = 2048
    low_rank_max_components: int = 128
    max_model_static_steps: int = 1024
    device: str = "cpu"


@dataclass
class ModelConfig:
    static_steps: int
    dynamic_steps: int
    static_components: int
    dynamic_components: int
    n_nodes: int
    pred_len: int
    out_dim: int
    target_index: Optional[int] = None
    hidden_dim: int = 64
    temporal_kernel: int = 3
    graph_emb_dim: int = 32
    random_feature_dim: int = 64
    graph_hops: int = 2
    dropout: float = 0.1
    temperature: float = 0.2
    eps: float = 1e-8
    residual_init_scale: float = 0.02
    orthogonal_init_weight: float = 0.05
