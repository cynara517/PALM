"""Phase-aware multitask fermentation model and training loss."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from settings import ModelConfig
from layers import GatedOrthogonalGraphBranch, StaticCompletionAdapter


Tensor = torch.Tensor


@dataclass
class LossWeights:
    pred: float = 1.0
    raw: float = 0.05
    comp: float = 0.01
    graph: float = 1e-4
    z_recon: float = 0.0


class NodeWiseSeq2SeqBranch(nn.Module):
    """Node-wise raw-time sequence-to-sequence forecaster.

    The branch uses a shared temporal encoder for every variable, a lightweight
    cross-node mixer, learned horizon embeddings, and a direct linear
    autoregressive path. The decoder
    preserves variable identity for all-variable forecasting.
    """

    def __init__(
        self,
        n_nodes: int,
        dynamic_steps: int,
        hidden_dim: int,
        pred_len: int,
        out_dim: int,
    target_index: Optional[int],
        kernel_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if target_index is not None and not 0 <= target_index < n_nodes:
            raise ValueError("target_index must be within the node range")
        if target_index is None and out_dim not in (1, n_nodes):
            raise ValueError("target_index=None expects out_dim == n_nodes for all-forecast or out_dim == 1 for soft-sensing")
        if target_index is not None and out_dim != 1:
            raise ValueError("target-forecast mode expects out_dim == 1")

        padding = kernel_size // 2
        self.n_nodes = n_nodes
        self.pred_len = pred_len
        self.out_dim = out_dim
        self.target_index = target_index
        self.global_target_mode = target_index is None and out_dim == 1
        self.encoder = nn.Sequential(
            nn.Conv1d(1, hidden_dim, kernel_size=kernel_size, padding=padding),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=padding),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=padding),
            nn.GELU(),
        )
        self.context_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.node_mixer = nn.Sequential(
            nn.Linear(n_nodes, n_nodes),
            nn.GELU(),
            nn.Linear(n_nodes, n_nodes),
        )
        self.horizon_emb = nn.Parameter(torch.randn(pred_len, hidden_dim) * 0.02)
        self.node_emb = nn.Parameter(torch.randn(n_nodes, hidden_dim) * 0.02)
        self.global_target_emb = nn.Parameter(torch.randn(1, hidden_dim) * 0.02)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.ar_projection = nn.Linear(dynamic_steps, pred_len)

    def _select_nodes(self, tensor: Tensor) -> Tensor:
        if self.global_target_mode:
            return tensor.mean(dim=2, keepdim=True)
        if self.target_index is None:
            return tensor
        return tensor[:, :, self.target_index : self.target_index + 1]

    def forward(self, dynamic_raw_n: Tensor) -> tuple[Tensor, Tensor]:
        batch, steps, nodes = dynamic_raw_n.shape
        if nodes != self.n_nodes:
            raise ValueError(f"Expected {self.n_nodes} nodes, got {nodes}")

        node_series = dynamic_raw_n.transpose(1, 2).reshape(batch * nodes, 1, steps)
        encoded = self.encoder(node_series)
        last = encoded[:, :, -1].reshape(batch, nodes, -1)
        pooled = encoded.mean(dim=-1).reshape(batch, nodes, -1)
        trend = (dynamic_raw_n[:, -1, :] - dynamic_raw_n[:, 0, :]).unsqueeze(-1)
        context = self.context_proj(torch.cat([last, pooled, trend], dim=-1))

        mixed = context + self.node_mixer(context.transpose(1, 2)).transpose(1, 2)
        if self.global_target_mode:
            selected_context = mixed.mean(dim=1, keepdim=True)
            selected_node_emb = self.global_target_emb
        elif self.target_index is None:
            selected_context = mixed
            selected_node_emb = self.node_emb
        else:
            selected_context = mixed[:, self.target_index : self.target_index + 1, :]
            selected_node_emb = self.node_emb[self.target_index : self.target_index + 1, :]

        out_nodes = selected_context.shape[1]
        context_exp = selected_context.unsqueeze(1).expand(batch, self.pred_len, out_nodes, -1)
        horizon_exp = self.horizon_emb.view(1, self.pred_len, 1, -1).expand(batch, -1, out_nodes, -1)
        node_exp = selected_node_emb.view(1, 1, out_nodes, -1).expand(batch, self.pred_len, -1, -1)
        nonlinear = self.decoder(torch.cat([context_exp, horizon_exp, node_exp], dim=-1)).squeeze(-1)

        ar_all = self.ar_projection(dynamic_raw_n.transpose(1, 2)).transpose(1, 2)
        ar = self._select_nodes(ar_all)
        pred = ar + nonlinear
        raw_summary = mixed.mean(dim=1)
        return pred, raw_summary


class PALMModel(nn.Module):
    """Raw-dominant PALM forecaster with orthogonal residual routing."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.static_completion = StaticCompletionAdapter(
            n_nodes=config.n_nodes,
            hidden_dim=config.hidden_dim,
            kernel_size=config.temporal_kernel,
            dropout=config.dropout,
            init_scale=config.residual_init_scale,
        )
        self.raw_seq2seq = NodeWiseSeq2SeqBranch(
            n_nodes=config.n_nodes,
            dynamic_steps=config.dynamic_steps,
            hidden_dim=config.hidden_dim,
            pred_len=config.pred_len,
            out_dim=config.out_dim,
            target_index=config.target_index,
            kernel_size=config.temporal_kernel,
            dropout=config.dropout,
        )
        self.ortho_branch = GatedOrthogonalGraphBranch(config)  # type: ignore[arg-type]
        init = min(max(config.orthogonal_init_weight, 1e-4), 1.0 - 1e-4)
        self.orthogonal_logit = nn.Parameter(
            torch.full((config.pred_len, config.out_dim), float(np.log(init / (1.0 - init))), dtype=torch.float32)
        )

        self.register_buffer("q_static", torch.eye(config.static_components, config.static_steps))
        self.register_buffer("q_dynamic", torch.eye(config.dynamic_components, config.dynamic_steps))
        self.register_buffer("static_mean", torch.zeros(1, 1, config.n_nodes))
        self.register_buffer("static_std", torch.ones(1, 1, config.n_nodes))
        self.register_buffer("dynamic_mean", torch.zeros(1, 1, config.n_nodes))
        self.register_buffer("dynamic_std", torch.ones(1, 1, config.n_nodes))

    def set_orthogonal_state(
        self,
        q_static: np.ndarray,
        q_dynamic: np.ndarray,
        static_mean: np.ndarray,
        static_std: np.ndarray,
        dynamic_mean: np.ndarray,
        dynamic_std: np.ndarray,
    ) -> None:
        state = {
            "q_static": q_static,
            "q_dynamic": q_dynamic,
            "static_mean": static_mean,
            "static_std": static_std,
            "dynamic_mean": dynamic_mean,
            "dynamic_std": dynamic_std,
        }
        for name, value in state.items():
            tensor = torch.as_tensor(value, dtype=torch.float32, device=getattr(self, name).device)
            if tuple(tensor.shape) != tuple(getattr(self, name).shape):
                raise ValueError(f"{name} shape mismatch: expected {tuple(getattr(self, name).shape)}, got {tuple(tensor.shape)}")
            getattr(self, name).copy_(tensor)

    def normalize_static(self, x: Tensor) -> Tensor:
        return (x - self.static_mean) / self.static_std.clamp_min(self.config.eps)

    def denormalize_static(self, x_n: Tensor) -> Tensor:
        return x_n * self.static_std + self.static_mean

    def normalize_dynamic(self, x: Tensor) -> Tensor:
        return (x - self.dynamic_mean) / self.dynamic_std.clamp_min(self.config.eps)

    def project_static_normalized(self, static_n: Tensor) -> Tensor:
        return torch.einsum("btf,kt->bkf", static_n, self.q_static)

    def project_dynamic_normalized(self, dynamic_n: Tensor) -> Tensor:
        return torch.einsum("btf,kt->bkf", dynamic_n, self.q_dynamic)

    def forward(
        self,
        static_missing: Tensor,
        static_gpukf: Tensor,
        static_observed_mask: Tensor,
        dynamic_raw: Tensor,
    ) -> dict[str, Tensor]:
        static_missing_n = self.normalize_static(static_missing)
        static_gpukf_n = self.normalize_static(static_gpukf)
        dynamic_raw_n = self.normalize_dynamic(dynamic_raw)

        static_completed_n = self.static_completion(static_missing_n, static_gpukf_n, static_observed_mask)
        static_completed = self.denormalize_static(static_completed_n)
        z_static = self.project_static_normalized(static_completed_n)
        z_dynamic = self.project_dynamic_normalized(dynamic_raw_n)

        raw_pred, raw_summary = self.raw_seq2seq(dynamic_raw_n)
        ortho_out = self.ortho_branch(z_dynamic, z_static)
        orthogonal_weight = torch.sigmoid(self.orthogonal_logit).view(1, self.config.pred_len, self.config.out_dim)
        prediction = (1.0 - orthogonal_weight) * raw_pred + orthogonal_weight * ortho_out["orthogonal_prediction"]

        return {
            "prediction": prediction,
            "raw_prediction": raw_pred,
            "orthogonal_prediction": ortho_out["orthogonal_prediction"],
            "fusion_gate": orthogonal_weight.expand_as(raw_pred),
            "static_completed": static_completed,
            "static_completed_n": static_completed_n,
            "z_static": z_static,
            "z_dynamic": z_dynamic,
            "z_tilde": ortho_out["z_tilde"],
            "adjacency": ortho_out["adjacency"],
            "raw_summary": raw_summary,
            "static_gate": ortho_out["static_gate"],
        }


def masked_mse(pred: Tensor, target: Tensor, mask: Optional[Tensor] = None) -> Tensor:
    if mask is None:
        return F.mse_loss(pred, target)
    mask = mask.to(device=pred.device, dtype=pred.dtype)
    err = (pred - target) ** 2 * mask
    return err.sum() / mask.sum().clamp_min(1.0)


class PALMLoss(nn.Module):
    """Prediction-dominant PALM objective."""

    def __init__(self, weights: LossWeights, eps: float = 1e-8) -> None:
        super().__init__()
        self.weights = weights
        self.eps = eps

    def graph_regularizer(self, adjacency: Tensor, graph_prior: Tensor) -> Tensor:
        graph_prior = graph_prior.to(device=adjacency.device, dtype=adjacency.dtype)
        row_sum = graph_prior.sum(dim=-1, keepdim=True)
        prior_norm = torch.where(row_sum > 0.0, graph_prior / row_sum.clamp_min(self.eps), torch.zeros_like(graph_prior))
        valid_rows = (row_sum.squeeze(-1) > 0.0).to(dtype=adjacency.dtype)
        if float(valid_rows.sum().detach().cpu()) == 0.0:
            return adjacency.sum() * 0.0
        row_loss = -(prior_norm.unsqueeze(0) * torch.log(adjacency.clamp_min(self.eps))).sum(dim=-1)
        return (row_loss * valid_rows.unsqueeze(0)).sum() / (valid_rows.sum().clamp_min(1.0) * adjacency.shape[0])

    def forward(
        self,
        outputs: dict[str, Tensor],
        static_true: Tensor,
        static_observed_mask: Tensor,
        dynamic_true: Tensor,
        graph_prior: Tensor,
    ) -> dict[str, Tensor]:
        hidden_mask = (~static_observed_mask.bool()).to(dtype=static_true.dtype, device=static_true.device)
        l_pred = masked_mse(outputs["prediction"], dynamic_true)
        l_raw = masked_mse(outputs["raw_prediction"], dynamic_true)
        l_comp = masked_mse(outputs["static_completed"], static_true, hidden_mask)
        l_graph = self.graph_regularizer(outputs["adjacency"], graph_prior)
        l_z = F.l1_loss(outputs["z_tilde"], outputs["z_dynamic"]) if self.weights.z_recon > 0.0 else l_pred * 0.0
        total = (
            self.weights.pred * l_pred
            + self.weights.raw * l_raw
            + self.weights.comp * l_comp
            + self.weights.graph * l_graph
            + self.weights.z_recon * l_z
        )
        return {
            "loss": total,
            "L_pred": l_pred.detach(),
            "L_raw": l_raw.detach(),
            "L_comp": l_comp.detach(),
            "L_graph": l_graph.detach(),
            "L_z": l_z.detach(),
        }


def make_model(config: ModelConfig) -> PALMModel:
    return PALMModel(config)


def build_model(config: ModelConfig, ortho, device: torch.device | str = "cpu") -> PALMModel:
    model = make_model(config).to(device)
    model.set_orthogonal_state(
        q_static=np.asarray(ortho.q_static, dtype=np.float32),
        q_dynamic=np.asarray(ortho.q_dynamic, dtype=np.float32),
        static_mean=np.asarray(ortho.static_mean, dtype=np.float32),
        static_std=np.asarray(ortho.static_std, dtype=np.float32),
        dynamic_mean=np.asarray(ortho.dynamic_mean, dtype=np.float32),
        dynamic_std=np.asarray(ortho.dynamic_std, dtype=np.float32),
    )
    return model
