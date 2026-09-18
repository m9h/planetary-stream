"""Neural network architectures optimized for planetary surface feature learning.

Includes a lightweight Self-Supervised Convolutional Autoencoder and a UNet
crater/feature segmentation model suitable for single-channel (e.g. HiRISE RED / LOLA DEM)
or multi-channel planetary sensor streams.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PlanetaryAutoencoder(nn.Module):
    """Self-supervised autoencoder for learning surface feature representations.
    
    Can be trained directly on unannotated planetary streaming tiles to learn
    geological feature representations (dunes, craters, boulder fields, gullies).
    """

    def __init__(self, in_channels: int = 1, latent_dim: int = 256):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder: (B, 1, 512, 512) -> (B, latent_dim)
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),  # -> 256x256
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # -> 128x128
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),  # -> 64x64
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),  # -> 32x32
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),  # -> 16x16
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),

            nn.AdaptiveAvgPool2d((1, 1)),  # -> (B, 512, 1, 1)
            nn.Flatten(),
            nn.Linear(512, latent_dim),
        )

        # Decoder: (B, latent_dim) -> (B, 1, 512, 512)
        self.decoder_dense = nn.Linear(latent_dim, 512 * 16 * 16)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),  # -> 32x32
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),  # -> 64x64
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),   # -> 128x128
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),    # -> 256x256
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(32, in_channels, kernel_size=4, stride=2, padding=1),  # -> 512x512
            nn.Sigmoid(),  # Output in [0, 1] range matching normalized tiles
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.decoder_dense(z).view(-1, 512, 16, 16)
        return self.decoder(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        recon = self.decode(z)
        return recon
