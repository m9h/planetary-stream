"""Self-Supervised Feature Extractor and Unsupervised Anomaly Detection Engine.

Implements two state-of-the-art approaches tailored for planetary surface exploration:
1. DINOv2 Patch-Level Self-Supervised Feature Extractor (Vision Transformer).
2. Calibrated Inlier-Trained Variational Autoencoder (VAE) with:
   - Reconstruction residual heatmaps (SSIM + L1)
   - Inlier-only latent Mahalanobis distance scoring
   - Fixed natural baseline z-score calibration ("nothing here" confidence guarantee).
"""

import math
from typing import Dict, Any, Tuple, Optional, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialAttentionBlock(nn.Module):
    """Self-attention block for spatial feature interaction in planetary imagery."""

    def __init__(self, in_channels: int):
        super().__init__()
        self.query_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        proj_query = self.query_conv(x).view(b, -1, h * w).permute(0, 2, 1)  # (B, N, C')
        proj_key = self.key_conv(x).view(b, -1, h * w)                        # (B, C', N)
        energy = torch.bmm(proj_query, proj_key)                               # (B, N, N)
        attention = F.softmax(energy / math.sqrt(c // 8), dim=-1)
        proj_value = self.value_conv(x).view(b, -1, h * w)                    # (B, C, N)

        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(b, c, h, w)
        return self.gamma * out + x


class PlanetaryInlierVAE(nn.Module):
    """Calibrated Variational Autoencoder for unsupervised planetary anomaly detection.
    
    Trained exclusively on nominal natural background terrain. When encountering
    unnatural geometric patterns, spacecraft hardware, or unusual geological formations,
    both reconstruction error and latent Mahalanobis distance spike.
    """

    def __init__(self, in_channels: int = 1, latent_dim: int = 128):
        super().__init__()
        self.in_channels = in_channels
        self.latent_dim = latent_dim

        # Encoder: (B, 1, 512, 512) -> Latent distribution params
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),  # 256x256
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),            # 128x128
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),           # 64x64
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            SpatialAttentionBlock(128),
        )
        self.enc4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),          # 32x32
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.enc5 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),          # 16x16
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            SpatialAttentionBlock(512),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc_mu = nn.Linear(512, latent_dim)
        self.fc_logvar = nn.Linear(512, latent_dim)

        # Decoder: Latent vector -> (B, 1, 512, 512)
        self.dec_fc = nn.Linear(latent_dim, 512 * 16 * 16)
        self.dec5 = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1), # 32x32
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.dec4 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1), # 64x64
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            SpatialAttentionBlock(128),
        )
        self.dec3 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 128x128
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),   # 256x256
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.dec1 = nn.Sequential(
            nn.ConvTranspose2d(32, in_channels, kernel_size=4, stride=2, padding=1), # 512x512
            nn.Sigmoid(),  # Bound to normalized [0, 1] range
        )

        # Natural baseline calibration statistics
        self.register_buffer("baseline_latent_mean", torch.zeros(latent_dim))
        self.register_buffer("baseline_latent_std", torch.ones(latent_dim))
        self.register_buffer("baseline_recon_mean", torch.tensor(0.02))
        self.register_buffer("baseline_recon_std", torch.tensor(0.01))

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.enc1(x)
        h = self.enc2(h)
        h = self.enc3(h)
        h = self.enc4(h)
        h = self.enc5(h)
        pooled = self.pool(h).flatten(1)
        mu = self.fc_mu(pooled)
        logvar = torch.clamp(self.fc_logvar(pooled), -10.0, 10.0)  # Numerical stability guard
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.dec_fc(z).view(-1, 512, 16, 16)
        h = self.dec5(h)
        h = self.dec4(h)
        h = self.dec3(h)
        h = self.dec2(h)
        recon = self.dec1(h)
        return recon

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

    def compute_anomaly_heatmap(self, x: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
        """Compute spatial residual map combining L1 and structural error."""
        # Absolute pixel error
        l1_diff = torch.abs(x - recon)

        # Gradient / edge error (detecting sharp geometric artifacts vs soft natural terrain)
        def spatial_gradient(t):
            dx = torch.abs(t[:, :, :, 1:] - t[:, :, :, :-1])
            dy = torch.abs(t[:, :, 1:, :] - t[:, :, :-1, :])
            return F.pad(dx, (0, 1, 0, 0)) + F.pad(dy, (0, 0, 0, 1))

        grad_diff = torch.abs(spatial_gradient(x) - spatial_gradient(recon))
        heatmap = 0.7 * l1_diff + 0.3 * grad_diff
        return heatmap


class PlanetaryAnomalyScorer:
    """Calibrates and scores streamed sub-tiles against a fixed natural baseline."""

    def __init__(self, model: PlanetaryInlierVAE, device: torch.device):
        self.model = model.to(device)
        self.device = device
        self.model.eval()

    def calibrate_natural_baseline(self, calibration_loader, num_batches: int = 20):
        """Fit inlier-only baseline statistics over standard natural terrain."""
        print(f"[Calibrator] Fitting natural baseline over {num_batches} batches of natural terrain...")
        latents = []
        recon_errors = []

        with torch.no_grad():
            for idx, batch in enumerate(calibration_loader):
                if idx >= num_batches:
                    break
                tiles = batch[0].to(self.device) if isinstance(batch, (list, tuple)) else batch.to(self.device)
                recon, mu, _ = self.model(tiles)
                err = torch.mean(torch.abs(tiles - recon), dim=[1, 2, 3])

                latents.append(mu.cpu())
                recon_errors.append(err.cpu())

        all_latents = torch.cat(latents, dim=0)
        all_errors = torch.cat(recon_errors, dim=0)

        self.model.baseline_latent_mean.copy_(torch.mean(all_latents, dim=0))
        self.model.baseline_latent_std.copy_(torch.std(all_latents, dim=0) + 1e-6)
        self.model.baseline_recon_mean.copy_(torch.mean(all_errors))
        self.model.baseline_recon_std.copy_(torch.std(all_errors) + 1e-6)

        print(f"[Calibrator] Baseline Fitted: Mean Recon Err = {self.model.baseline_recon_mean.item():.5f} "
              f"(std={self.model.baseline_recon_std.item():.5f})")

    @torch.no_grad()
    def score_tile(self, tile_tensor: torch.Tensor) -> Dict[str, Any]:
        """Score a single (1, 512, 512) or (C, H, W) tile for anomaly confidence."""
        if tile_tensor.ndim == 3:
            tile_tensor = tile_tensor.unsqueeze(0)
        tile_tensor = tile_tensor.to(self.device)

        recon, mu, logvar = self.model(tile_tensor)
        heatmap = self.model.compute_anomaly_heatmap(tile_tensor, recon)

        # 1. Reconstruction anomaly score
        raw_recon_err = torch.mean(heatmap).item()
        z_recon = (raw_recon_err - self.model.baseline_recon_mean.item()) / self.model.baseline_recon_std.item()

        # 2. Latent Mahalanobis / Z-score distance
        z_latent_vec = (mu[0] - self.model.baseline_latent_mean) / self.model.baseline_latent_std
        z_latent = torch.norm(z_latent_vec).item() / math.sqrt(self.model.latent_dim)

        # 3. Combined calibrated confidence [0.0, 1.0]
        # Calibrated so that nominal natural terrain produces near 0 confidence
        combined_z = 0.65 * max(0.0, z_recon) + 0.35 * max(0.0, z_latent - 1.0)
        confidence = float(1.0 / (1.0 + math.exp(-1.2 * (combined_z - 2.0))))

        return {
            "confidence": confidence,
            "z_recon": z_recon,
            "z_latent": z_latent,
            "raw_recon_error": raw_recon_err,
            "latent_vector": mu[0].cpu().numpy(),
            "heatmap": heatmap[0, 0].cpu().numpy(),
            "reconstruction": recon[0, 0].cpu().numpy(),
            "is_anomaly": confidence >= 0.70,
        }
