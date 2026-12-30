
import torch
import torch.nn as nn
import torch.nn.functional as F


class SceneConditionedCopula(nn.Module):
    """
    Permutation-equivariant scene-conditioned copula predictor.

    node_features: [batch, senders, 3]
    pair_features: [batch, senders, senders, 2]

    Outputs:
        R:  [batch, senders, senders]
        nu: [batch]
    """

    def __init__(self, node_dim=3, pair_dim=2, hidden_dim=64,
                 nu_min=2.1, eps=1e-5):

        super().__init__()

        self.nu_min = nu_min
        self.eps = eps

        self.node_encoder = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        self.pair_encoder = nn.Sequential(
            nn.Linear(2 * hidden_dim + pair_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

        self.nu_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, node_features, pair_features):

        if node_features.ndim != 3:
            raise ValueError("node_features must be [B, N, F]")

        if pair_features.ndim != 4:
            raise ValueError("pair_features must be [B, N, N, F]")

        B, N, _ = node_features.shape

        if N < 2:
            raise ValueError("At least two senders are required")

        if pair_features.shape[:3] != (B, N, N):
            raise ValueError("Pair feature dimensions do not match nodes")

        if not torch.isfinite(node_features).all():
            raise ValueError("Node features must be finite")

        if not torch.isfinite(pair_features).all():
            raise ValueError("Pair features must be finite")

        # Encode individual senders.
        h = self.node_encoder(node_features)

        # Construct pairwise representations.
        hi = h.unsqueeze(2).expand(-1, -1, N, -1)
        hj = h.unsqueeze(1).expand(-1, N, -1, -1)

        pair_input = torch.cat(
            [hi, hj, pair_features], dim=-1
        )

        # Symmetric pairwise matrix.
        A = self.pair_encoder(pair_input).squeeze(-1)
        A = 0.5 * (A + A.transpose(1, 2))

        # Positive diagonal contribution.
        diagonal = F.softplus(A.diagonal(dim1=1, dim2=2))
        A = A - torch.diag_embed(A.diagonal(dim1=1, dim2=2))
        A = A + torch.diag_embed(diagonal + self.eps)

        # Positive-definite covariance construction.
        covariance = A @ A.transpose(1, 2)
        covariance = covariance + self.eps * torch.eye(
            N, device=A.device, dtype=A.dtype
        ).unsqueeze(0)

        # Normalize into a correlation matrix.
        scales = torch.sqrt(
            torch.diagonal(covariance, dim1=1, dim2=2)
        )

        R = covariance / (
            scales.unsqueeze(2) * scales.unsqueeze(1)
        )

        # Scene-level pooled representation.
        node_pool = h.mean(dim=1)

        pair_pool = torch.cat(
            [node_pool, h.sum(dim=1) / N], dim=-1
        )

        raw_nu = self.nu_head(pair_pool).squeeze(-1)
        nu = self.nu_min + F.softplus(raw_nu)

        return R, nu
