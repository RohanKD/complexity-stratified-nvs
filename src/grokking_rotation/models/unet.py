"""Conditional U-Net for DDPM-based rotational novel-view synthesis."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freq = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device) / half
        )
        args = t[:, None].float() * freq[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, emb_dim: int) -> None:
        super().__init__()
        self.norm1   = nn.GroupNorm(8, in_ch)
        self.conv1   = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2   = nn.GroupNorm(8, out_ch)
        self.conv2   = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, out_ch * 2)
        self.skip    = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act     = nn.SiLU()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(x))
        h = self.conv1(h)
        scale, shift = self.emb_proj(self.act(emb)).chunk(2, dim=-1)
        h = self.norm2(h) * (1 + scale[..., None, None]) + shift[..., None, None]
        h = self.act(h)
        h = self.conv2(h)
        return h + self.skip(x)


class Attention(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.qkv  = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x)
        q, k, v = self.qkv(h).reshape(B, 3, C, H * W).unbind(1)
        scale = C ** -0.5
        attn  = torch.softmax((q.transpose(-1, -2) @ k) * scale, dim=-1)
        out   = (attn @ v.transpose(-1, -2)).transpose(-1, -2).reshape(B, C, H, W)
        return x + self.proj(out)


class ConditionalUNet(nn.Module):
    """3-level conditional U-Net for DDPM.

    Input: 6-channel (noisy target ‖ source image), 64×64.
    Conditioning: diffusion timestep t + rotation delta Δθ via AdaGN.
    ~4.4M parameters with base_ch=32.
    """

    def __init__(self, base_ch: int = 32, time_emb_dim: int = 256) -> None:
        super().__init__()
        c0, c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8

        self.time_emb = nn.Sequential(
            SinusoidalEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )
        self.rot_proj = nn.Sequential(
            nn.Linear(2, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        self.conv_in = nn.Conv2d(6, c0, 3, padding=1)

        # Encoder: 64→32→16→8
        self.e0 = ResBlock(c0, c0, time_emb_dim)
        self.d0 = nn.Conv2d(c0, c0, 3, stride=2, padding=1)
        self.e1 = ResBlock(c0, c1, time_emb_dim)
        self.d1 = nn.Conv2d(c1, c1, 3, stride=2, padding=1)
        self.e2 = ResBlock(c1, c2, time_emb_dim)
        self.d2 = nn.Conv2d(c2, c2, 3, stride=2, padding=1)

        # Bottleneck at 8×8
        self.mid1 = ResBlock(c2, c3, time_emb_dim)
        self.attn  = Attention(c3)
        self.mid2  = ResBlock(c3, c3, time_emb_dim)

        # Decoder: 8→16→32→64
        self.u2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.r2 = ResBlock(c2 + c2, c2, time_emb_dim)
        self.u1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.r1 = ResBlock(c1 + c1, c1, time_emb_dim)
        self.u0 = nn.ConvTranspose2d(c1, c0, 2, stride=2)
        self.r0 = ResBlock(c0 + c0, c0, time_emb_dim)

        self.conv_out = nn.Sequential(
            nn.GroupNorm(8, c0),
            nn.SiLU(),
            nn.Conv2d(c0, 3, 3, padding=1),
        )

    def forward(
        self,
        x_noisy: torch.Tensor,
        x_src: torch.Tensor,
        delta_theta: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        rot = torch.stack([delta_theta.sin(), delta_theta.cos()], dim=-1).float()
        emb = self.time_emb(t) + self.rot_proj(rot)

        x  = self.conv_in(torch.cat([x_noisy, x_src], dim=1))
        s0 = self.e0(x,  emb);  x = self.d0(s0)
        s1 = self.e1(x,  emb);  x = self.d1(s1)
        s2 = self.e2(x,  emb);  x = self.d2(s2)
        x = self.mid1(x, emb)
        x = self.attn(x)
        x = self.mid2(x, emb)
        x = self.r2(torch.cat([self.u2(x), s2], 1), emb)
        x = self.r1(torch.cat([self.u1(x), s1], 1), emb)
        x = self.r0(torch.cat([self.u0(x), s0], 1), emb)
        return self.conv_out(x)
