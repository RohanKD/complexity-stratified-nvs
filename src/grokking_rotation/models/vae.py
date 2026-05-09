"""Conditional VAE with disentangled identity/rotation latents."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

Z_ID_DIM  = 128
Z_ROT_DIM = 32


def _enc_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 4, stride=2, padding=1),
        nn.GroupNorm(8, out_ch),
        nn.SiLU(),
    )


def _dec_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1),
        nn.GroupNorm(8, out_ch),
        nn.SiLU(),
    )


class IdentityEncoder(nn.Module):
    """CNN: 3×64×64 → (μ, logvar) ∈ ℝ^{Z_ID_DIM}."""

    def __init__(self, z_dim: int = Z_ID_DIM) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            _enc_block(3,   32),
            _enc_block(32,  64),
            _enc_block(64,  128),
            _enc_block(128, 256),
        )
        self.fc      = nn.Linear(256 * 4 * 4, 512)
        self.mu_head = nn.Linear(512, z_dim)
        self.lv_head = nn.Linear(512, z_dim)

    def forward(self, x: torch.Tensor):
        h = F.silu(self.fc(self.cnn(x).flatten(1)))
        return self.mu_head(h), self.lv_head(h)


class RotationEmbedder(nn.Module):
    """Δθ (radians, shape B) → z_rot ∈ ℝ^{Z_ROT_DIM} via MLP([sin Δθ, cos Δθ])."""

    def __init__(self, z_dim: int = Z_ROT_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(),
            nn.Linear(64, z_dim),
        )

    def forward(self, delta_theta: torch.Tensor) -> torch.Tensor:
        sc = torch.stack([delta_theta.sin(), delta_theta.cos()], dim=-1).float()
        return self.net(sc)


class Decoder(nn.Module):
    """[z_id ‖ z_rot] → 3×64×64 image in [0, 1]."""

    def __init__(self, z_id_dim: int = Z_ID_DIM,
                 z_rot_dim: int = Z_ROT_DIM) -> None:
        super().__init__()
        z_in = z_id_dim + z_rot_dim
        self.fc = nn.Sequential(
            nn.Linear(z_in, 512), nn.SiLU(),
            nn.Linear(512, 256 * 4 * 4), nn.SiLU(),
        )
        self.net = nn.Sequential(
            _dec_block(256, 128),
            _dec_block(128, 64),
            _dec_block(64,  32),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z_id: torch.Tensor, z_rot: torch.Tensor) -> torch.Tensor:
        h = self.fc(torch.cat([z_id, z_rot], dim=-1)).reshape(-1, 256, 4, 4)
        return self.net(h)


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    std = (0.5 * logvar).exp()
    return mu + std * torch.randn_like(std)


def kl_loss(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1).mean()


class ConditionalVAE(nn.Module):
    """Conditional VAE: x_s + Δθ → x̂_t.

    Identity latent z_id is shared across views; rotation latent z_rot encodes Δθ.
    """

    def __init__(self) -> None:
        super().__init__()
        self.encoder = IdentityEncoder()
        self.rot_emb  = RotationEmbedder()
        self.decoder  = Decoder()

    def forward(self, x_s: torch.Tensor, delta_theta: torch.Tensor):
        mu, logvar = self.encoder(x_s)
        z_id  = reparameterize(mu, logvar) if self.training else mu
        z_rot = self.rot_emb(delta_theta)
        return self.decoder(z_id, z_rot), mu, logvar

    @torch.no_grad()
    def reconstruct(self, x_s: torch.Tensor,
                    delta_theta: torch.Tensor) -> torch.Tensor:
        mu, _ = self.encoder(x_s)
        return self.decoder(mu, self.rot_emb(delta_theta))
