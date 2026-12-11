"""Gated graph branch and trainable static completion adapter."""
from __future__ import annotations
from settings import ModelConfig
import torch
import torch.nn as nn
from phase import LinearizedSpatialGraphConv, LinearizedTemporalExtractor


Tensor = torch.Tensor


class StaticCompletionAdapter(nn.Module):
    """Trainable residual adapter on top of Orthogonal GP-UKF completion.

    The GP-UKF output remains the static completion prior. The adapter learns a
    small residual only for hidden cells, while observed cells are preserved
    exactly. This makes L_comp part of the model training loop without changing
    the deterministic GP-UKF implementation.
    """

    def __init__(self, n_nodes: int, hidden_dim: int, kernel_size: int, dropout: float, init_scale: float) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.residual_scale = nn.Parameter(torch.tensor(float(init_scale)))
        self.net = nn.Sequential(
            nn.Conv1d(n_nodes * 3, hidden_dim, kernel_size=kernel_size, padding=padding),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=padding),
            nn.GELU(),
            nn.Conv1d(hidden_dim, n_nodes, kernel_size=kernel_size, padding=padding),
        )

    def forward(self, static_missing_n: Tensor, static_gpukf_n: Tensor, observed_mask: Tensor) -> Tensor:
        mask = observed_mask.to(dtype=static_gpukf_n.dtype, device=static_gpukf_n.device)
        observed = torch.nan_to_num(static_missing_n, nan=0.0)
        base = torch.where(mask.bool(), observed, static_gpukf_n)
        features = torch.cat([base, static_gpukf_n, mask], dim=-1)
        residual = self.net(features.transpose(1, 2)).transpose(1, 2)
        completed = torch.where(mask.bool(), observed, static_gpukf_n + self.residual_scale * residual)
        return completed


class GatedOrthogonalGraphBranch(nn.Module):
    """Orthogonal-domain linearized STGCN with gated static conditioning."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.temporal = LinearizedTemporalExtractor(
            n_nodes=config.n_nodes,
            hidden_dim=config.hidden_dim,
            random_feature_dim=config.random_feature_dim,
            kernel_size=config.temporal_kernel,
            dropout=config.dropout,
        )
        self.spatial = LinearizedSpatialGraphConv(
            n_nodes=config.n_nodes,
            dynamic_len=config.dynamic_components,
            hidden_dim=config.hidden_dim,
            graph_emb_dim=config.graph_emb_dim,
            random_feature_dim=config.random_feature_dim,
            temperature=config.temperature,
            graph_hops=config.graph_hops,
            eps=config.eps,
        )
        self.static_context_proj = nn.Linear(config.static_components, config.hidden_dim)
        self.static_gate = nn.Sequential(
            nn.Linear(config.hidden_dim * 2, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.Sigmoid(),
        )
        self.dropout = nn.Dropout(config.dropout)
        self.head = nn.Sequential(
            nn.Linear(config.hidden_dim * 2, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.pred_len * config.out_dim),
        )

    def forward(self, z_dynamic: Tensor, z_static_context: Tensor) -> dict[str, Tensor]:
        h_long, z_tilde = self.temporal(z_dynamic)
        h_graph_nodes, adjacency = self.spatial(z_dynamic)

        static_nodes = self.static_context_proj(z_static_context.transpose(1, 2))
        static_gate = self.static_gate(torch.cat([h_graph_nodes, static_nodes], dim=-1))
        h_graph_nodes = h_graph_nodes + static_gate * static_nodes

        h_graph = h_graph_nodes.mean(dim=1)
        h_ortho = torch.cat([h_graph, h_long], dim=-1)
        pred = self.head(self.dropout(h_ortho)).view(z_dynamic.shape[0], self.config.pred_len, self.config.out_dim)
        return {
            "orthogonal_prediction": pred,
            "z_tilde": z_tilde,
            "adjacency": adjacency,
            "h_graph": h_graph_nodes,
            "h_long": h_long,
            "h_ortho": h_ortho,
            "static_gate": static_gate,
        }
