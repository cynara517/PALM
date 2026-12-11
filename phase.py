"""Phase transforms, static coefficient updates, and graph-temporal layers."""
from __future__ import annotations
from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


Array = np.ndarray


Tensor = torch.Tensor


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


class PhaseAwareOrthoTrans:
    """Phase-specific orthogonal projection from temporal Pearson matrices.

    This follows the OLinear/OrthoTrans principle: build a temporal Pearson
    correlation matrix from training trajectories, eigendecompose it, and use
    the orthogonal eigenvectors as the transform basis.
    """

    def __init__(self, static_len: int, eps: float = 1e-8, normalize: bool = True) -> None:
        self.static_len = static_len
        self.eps = eps
        self.normalize = normalize
        self.q_static: Optional[Array] = None
        self.q_dynamic: Optional[Array] = None
        self.static_mean: Optional[Array] = None
        self.static_std: Optional[Array] = None
        self.dynamic_mean: Optional[Array] = None
        self.dynamic_std: Optional[Array] = None

    @staticmethod
    def _as_float(x: Array) -> Array:
        return np.asarray(x, dtype=np.float64)

    def fit(self, train_seq: Array) -> "PhaseAwareOrthoTrans":
        """Fit static and dynamic orthogonal bases.

        Args:
            train_seq: [B, T, F] training batch trajectories.
        """
        x = self._as_float(train_seq)
        if x.ndim != 3:
            raise ValueError("train_seq must have shape [batch, time, feature]")
        if not 1 <= self.static_len < x.shape[1]:
            raise ValueError("static_len must split the time axis into two phases")

        x_static = x[:, : self.static_len, :]
        x_dynamic = x[:, self.static_len :, :]

        self.static_mean = np.nanmean(x_static, axis=(0, 1), keepdims=True)
        self.static_std = np.nanstd(x_static, axis=(0, 1), keepdims=True) + self.eps
        self.dynamic_mean = np.nanmean(x_dynamic, axis=(0, 1), keepdims=True)
        self.dynamic_std = np.nanstd(x_dynamic, axis=(0, 1), keepdims=True) + self.eps

        x_static_n = self._normalize_phase(x_static, "static")
        x_dynamic_n = self._normalize_phase(x_dynamic, "dynamic")
        self.q_static = self._temporal_pearson_basis(x_static_n)
        self.q_dynamic = self._temporal_pearson_basis(x_dynamic_n)
        return self

    def _normalize_phase(self, x: Array, phase: str) -> Array:
        if not self.normalize:
            return x
        if phase == "static":
            if self.static_mean is None or self.static_std is None:
                raise RuntimeError("Static normalization statistics are not fitted")
            return (x - self.static_mean) / self.static_std
        if phase == "dynamic":
            if self.dynamic_mean is None or self.dynamic_std is None:
                raise RuntimeError("Dynamic normalization statistics are not fitted")
            return (x - self.dynamic_mean) / self.dynamic_std
        raise ValueError(f"Unknown phase: {phase}")

    def _denormalize_phase(self, x: Array, phase: str) -> Array:
        if not self.normalize:
            return x
        if phase == "static":
            return x * self.static_std + self.static_mean
        if phase == "dynamic":
            return x * self.dynamic_std + self.dynamic_mean
        raise ValueError(f"Unknown phase: {phase}")

    def _temporal_pearson_basis(self, x_phase: Array) -> Array:
        """Return Q with eigenvectors stored as rows.

        For input X [B, T, F], temporal positions are variables in the Pearson
        matrix. Batch and feature axes are flattened into observations.
        """
        # [T, B*F]
        time_observations = np.transpose(x_phase, (1, 0, 2)).reshape(x_phase.shape[1], -1)
        centered = time_observations - np.nanmean(time_observations, axis=1, keepdims=True)
        denom = np.linalg.norm(centered, axis=1, keepdims=True)
        normalized = centered / np.maximum(denom, self.eps)
        corr = normalized @ normalized.T
        corr = np.nan_to_num((corr + corr.T) * 0.5, nan=0.0)
        eigvals, eigvecs = np.linalg.eigh(corr)
        order = np.argsort(eigvals)[::-1]
        eigvecs = eigvecs[:, order]
        # Store eigenvectors as rows so projection is x @ Q.T and inverse is z @ Q.
        return eigvecs.T.astype(np.float32)

    @staticmethod
    def _project_with_q(x: Array, q: Array) -> Array:
        return np.einsum("btf,kt->bkf", x, q, optimize=True)

    @staticmethod
    def _inverse_with_q(z: Array, q: Array) -> Array:
        return np.einsum("bkf,kt->btf", z, q, optimize=True)

    def split(self, seq: Array) -> tuple[Array, Array]:
        return seq[:, : self.static_len, :], seq[:, self.static_len :, :]

    def project_static(self, static_seq: Array) -> Array:
        if self.q_static is None:
            raise RuntimeError("PhaseAwareOrthoTrans is not fitted")
        x = self._normalize_phase(self._as_float(static_seq), "static")
        return self._project_with_q(x, self.q_static)

    def inverse_static(self, z_static: Array, denormalize: bool = True) -> Array:
        if self.q_static is None:
            raise RuntimeError("PhaseAwareOrthoTrans is not fitted")
        x = self._inverse_with_q(self._as_float(z_static), self.q_static)
        return self._denormalize_phase(x, "static") if denormalize else x

    def project_dynamic(self, dynamic_seq: Array) -> Array:
        if self.q_dynamic is None:
            raise RuntimeError("PhaseAwareOrthoTrans is not fitted")
        x = self._normalize_phase(self._as_float(dynamic_seq), "dynamic")
        return self._project_with_q(x, self.q_dynamic)

    def inverse_dynamic(self, z_dynamic: Array, denormalize: bool = True) -> Array:
        if self.q_dynamic is None:
            raise RuntimeError("PhaseAwareOrthoTrans is not fitted")
        x = self._inverse_with_q(self._as_float(z_dynamic), self.q_dynamic)
        return self._denormalize_phase(x, "dynamic") if denormalize else x

    def transform(self, seq: Array) -> tuple[Array, Array]:
        x_static, x_dynamic = self.split(self._as_float(seq))
        return self.project_static(x_static), self.project_dynamic(x_dynamic)


class OrthogonalGPUKFCompletion:
    """Diagonal GP-UKF-style completion in the static orthogonal domain.

    The class uses a Gaussian prior over orthogonal eigen-trajectories learned
    from historical static batches. Available time-domain observations are
    projected into the same orthogonal basis and used as UKF-like corrections.

    This module is intentionally lightweight: it captures the manuscript logic
    that GP-UKF should operate after PA-OrthoTrans rather than on raw coupled
    time-domain trajectories.
    """

    def __init__(self, obs_noise: float = 1e-2, eps: float = 1e-8) -> None:
        self.obs_noise = obs_noise
        self.eps = eps
        self.mean_z: Optional[Array] = None
        self.var_z: Optional[Array] = None
        self.template_static: Optional[Array] = None

    def fit(self, z_static_train: Array, static_train: Optional[Array] = None) -> "OrthogonalGPUKFCompletion":
        z = np.asarray(z_static_train, dtype=np.float64)
        self.mean_z = np.nanmean(z, axis=0)
        self.var_z = np.nanvar(z, axis=0) + self.obs_noise
        if static_train is not None:
            self.template_static = np.nanmean(static_train, axis=0)
        return self

    def complete(
        self,
        static_seq: Array,
        observed_mask: Optional[Array],
        ortho: PhaseAwareOrthoTrans,
    ) -> tuple[Array, Array]:
        """Complete static time-domain sequence.

        Args:
            static_seq: [B, Ts, F] sequence with missing values as NaN or masked.
            observed_mask: [B, Ts, F] boolean/0-1 mask; True means observed.
            ortho: fitted phase-aware orthogonal transform.

        Returns:
            completed_static: [B, Ts, F] time-domain completion.
            completed_z: [B, Ts, F] static orthogonal representation.
        """
        if self.mean_z is None or self.var_z is None:
            raise RuntimeError("OrthogonalGPUKFCompletion is not fitted")
        x = np.asarray(static_seq, dtype=np.float64)
        if observed_mask is None:
            mask = np.isfinite(x)
        else:
            mask = np.asarray(observed_mask, dtype=bool) & np.isfinite(x)

        if self.template_static is None:
            template = ortho.inverse_static(self.mean_z[None, :, :], denormalize=True)[0]
        else:
            template = self.template_static
        filled = np.where(mask, x, template[None, :, :])

        z_prior = np.broadcast_to(self.mean_z[None, :, :], (x.shape[0],) + self.mean_z.shape).copy()
        x_prior = ortho.inverse_static(z_prior, denormalize=True)
        innovation_time = np.where(mask, x - x_prior, 0.0)

        # Project the observed innovation into the static orthogonal basis.
        # For residuals, normalization is linear scaling by std only; subtracting
        # the phase mean again would bias the UKF correction.
        innovation_norm = innovation_time / np.maximum(ortho.static_std, self.eps)
        innovation_z = ortho._project_with_q(innovation_norm, ortho.q_static)

        support = np.einsum("btf,kt->bkf", mask.astype(np.float64), np.abs(ortho.q_static), optimize=True)
        support = support / np.maximum(np.sum(np.abs(ortho.q_static), axis=1)[None, :, None], self.eps)
        support = np.clip(np.abs(support), 0.0, 1.0)
        kalman_gain = self.var_z[None, :, :] / (self.var_z[None, :, :] + self.obs_noise)
        z_completed = z_prior + kalman_gain * support * innovation_z

        completed = ortho.inverse_static(z_completed, denormalize=True)
        # Preserve actually observed values exactly.
        completed = np.where(mask, x, completed)
        return completed.astype(np.float32), z_completed.astype(np.float32)


class PositiveRandomFeatures(nn.Module):
    """Positive random feature map used by linearized attention/graph kernels."""

    def __init__(self, in_dim: int, out_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.eps = eps
        weight = torch.randn(in_dim, out_dim)
        self.register_buffer("weight", weight)

    def forward(self, x: Tensor) -> Tensor:
        # Performer/BigST-style positive kernel features:
        # exp(w^T x - ||x||^2 / 2) / sqrt(r).
        norm_term = 0.5 * torch.sum(x * x, dim=-1, keepdim=True)
        exponent = torch.matmul(x, self.weight) - norm_term
        exponent = torch.clamp(exponent, min=-30.0, max=30.0)
        return torch.exp(exponent) / (self.out_dim**0.5) + self.eps


class LinearizedTemporalExtractor(nn.Module):
    """BigST-style temporal feature extractor with linear attention."""

    def __init__(self, n_nodes: int, hidden_dim: int, random_feature_dim: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.context_conv = nn.Sequential(
            nn.Conv1d(n_nodes, hidden_dim, kernel_size=kernel_size, padding=padding),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=padding),
            nn.GELU(),
        )
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.feature_map = PositiveRandomFeatures(hidden_dim, random_feature_dim)
        self.aux_decoder = nn.Linear(hidden_dim, n_nodes)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, z_dynamic: Tensor) -> tuple[Tensor, Tensor]:
        """Return long temporal representation and auxiliary Z reconstruction.

        Args:
            z_dynamic: [B, Td, N] dynamic orthogonal-domain sequence.

        Returns:
            h_long: [B, H]
            z_tilde: [B, Td, N]
        """
        context = self.context_conv(z_dynamic.transpose(1, 2)).transpose(1, 2)
        q = self.feature_map(self.q_proj(context))
        k = self.feature_map(self.k_proj(context))
        v = self.v_proj(context)

        kv = torch.einsum("btr,bth->brh", k, v)
        k_sum = torch.sum(k, dim=1)
        denom = torch.einsum("btr,br->bt", q, k_sum).unsqueeze(-1).clamp_min(1e-6)
        attended = torch.einsum("btr,brh->bth", q, kv) / denom
        attended = self.norm(attended + context)
        z_tilde = self.aux_decoder(attended)
        h_long = torch.mean(attended, dim=1)
        return h_long, z_tilde


class LinearizedSpatialGraphConv(nn.Module):
    """Linearized global spatial convolution following the BigST pattern."""

    def __init__(
        self,
        n_nodes: int,
        dynamic_len: int,
        hidden_dim: int,
        graph_emb_dim: int,
        random_feature_dim: int,
        temperature: float,
        graph_hops: int,
        eps: float,
    ) -> None:
        super().__init__()
        self.n_nodes = n_nodes
        self.temperature = temperature
        self.graph_hops = graph_hops
        self.eps = eps

        self.patch_proj = nn.Linear(dynamic_len, hidden_dim)
        self.static_emb = nn.Parameter(torch.randn(n_nodes, graph_emb_dim) * 0.02)
        self.dynamic_emb = nn.Linear(dynamic_len, graph_emb_dim)
        self.e1_proj = nn.Linear(graph_emb_dim * 2, graph_emb_dim)
        self.e2_proj = nn.Linear(graph_emb_dim * 2, graph_emb_dim)
        self.graph_feature_map = PositiveRandomFeatures(graph_emb_dim, random_feature_dim)
        self.hop_weights = nn.ModuleList(nn.Linear(hidden_dim, hidden_dim) for _ in range(graph_hops))
        self.out_proj = nn.Linear(hidden_dim * (graph_hops + 1), hidden_dim)

    def _embeddings(self, z_dynamic: Tensor) -> tuple[Tensor, Tensor]:
        # z_dynamic: [B, T, N] -> node patches [B, N, T]
        node_patch = z_dynamic.transpose(1, 2)
        dyn = self.dynamic_emb(node_patch)
        static = self.static_emb.unsqueeze(0).expand(z_dynamic.shape[0], -1, -1)
        emb = torch.cat([dyn, static], dim=-1)
        e1 = self.e1_proj(emb)
        e2 = self.e2_proj(emb)
        return e1, e2

    def learned_adjacency(self, z_dynamic: Tensor) -> Tensor:
        e1, e2 = self._embeddings(z_dynamic)
        logits = torch.matmul(e1, e2.transpose(1, 2)) / max(self.temperature, self.eps)
        return torch.softmax(logits, dim=-1)

    def forward(self, z_dynamic: Tensor) -> tuple[Tensor, Tensor]:
        node_patch = z_dynamic.transpose(1, 2)
        h0 = self.patch_proj(node_patch)
        e1, e2 = self._embeddings(z_dynamic)

        e1_hat = self.graph_feature_map(e1) / max(self.temperature, self.eps) ** 0.5
        e2_hat = self.graph_feature_map(e2) / max(self.temperature, self.eps) ** 0.5

        a_learned = torch.softmax(torch.matmul(e1, e2.transpose(1, 2)) / max(self.temperature, self.eps), dim=-1)
        states = [h0]
        h = h0
        ones = torch.ones(z_dynamic.shape[0], self.n_nodes, 1, device=z_dynamic.device, dtype=z_dynamic.dtype)
        degree = torch.matmul(e1_hat, torch.matmul(e2_hat.transpose(1, 2), ones)).clamp_min(self.eps)

        for hop in range(self.graph_hops):
            msg = torch.matmul(e2_hat.transpose(1, 2), h)
            h = torch.matmul(e1_hat, msg) / degree
            h = F.gelu(self.hop_weights[hop](h))
            states.append(h)

        out = self.out_proj(torch.cat(states, dim=-1))
        return out, a_learned
