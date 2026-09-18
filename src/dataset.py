"""PyTorch Dataset & DataLoader for streaming planetary Cloud-Optimized GeoTIFFs (COGs).

Streams sub-tiles on-the-fly over HTTP/S3 range requests without downloading full strips.
Engineered for Google Colab Pro / Pro+ GPU acceleration and multi-worker prefetching.
"""

import os
import random
import threading
from typing import List, Tuple, Optional, Callable, Dict, Any

import numpy as np
import rasterio
from rasterio.windows import Window
import torch
from torch.utils.data import Dataset, DataLoader

from .config import apply_gdal_env, GDAL_ENV_CONFIG


class PlanetaryCOGDataset(Dataset):
    """PyTorch Dataset that streams sub-tiles directly from planetary COGs on cloud storage.

    Attributes:
        cog_urls: List of remote COG URLs (e.g. AWS S3 or USGS HTTPS endpoints).
        tile_size: Pixel dimensions for the square sub-tile window (e.g., 512 for 512x512).
        samples_per_cog: Number of virtual samples to draw per COG in an epoch.
        transform: Optional torchvision or albumentations transform.
        percentile_norm: Tuple of (low_percentile, high_percentile) for contrast stretching.
        max_nodata_ratio: Maximum allowable fraction of nodata/zero pixels before retrying crop.
    """

    def __init__(
        self,
        cog_urls: List[str],
        tile_size: int = 512,
        samples_per_cog: int = 100,
        transform: Optional[Callable] = None,
        percentile_norm: Tuple[float, float] = (1.0, 99.0),
        max_nodata_ratio: float = 0.25,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.cog_urls = list(cog_urls)
        self.tile_size = tile_size
        self.samples_per_cog = samples_per_cog
        self.transform = transform
        self.percentile_norm = percentile_norm
        self.max_nodata_ratio = max_nodata_ratio

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # Apply GDAL configuration in the parent process
        apply_gdal_env()

        # Metadata cache: inspect image dimensions without reading pixel data
        self.cog_metadata: Dict[str, Dict[str, Any]] = {}
        self._init_metadata()

        # Per-worker reader cache (to prevent multi-process GDAL handle conflicts)
        self._local = threading.local()

    def _init_metadata(self):
        """Probe image dimensions and metadata using fast range headers."""
        with rasterio.Env(**GDAL_ENV_CONFIG):
            for url in self.cog_urls:
                try:
                    with rasterio.open(url) as src:
                        self.cog_metadata[url] = {
                            "width": src.width,
                            "height": src.height,
                            "count": src.count,
                            "dtype": src.dtypes[0],
                            "nodata": src.nodata,
                        }
                except Exception as e:
                    print(f"[Warning] Failed to inspect COG {url}: {e}")

        # Keep only successfully probed URLs
        self.valid_urls = [u for u in self.cog_urls if u in self.cog_metadata]
        if not self.valid_urls:
            raise RuntimeError("No valid COG URLs could be opened.")

    def __len__(self) -> int:
        return len(self.valid_urls) * self.samples_per_cog

    def _get_reader(self, url: str) -> rasterio.DatasetReader:
        """Get or initialize a thread-local rasterio reader."""
        if not hasattr(self._local, "readers"):
            self._local.readers = {}
        if url not in self._local.readers:
            self._local.readers[url] = rasterio.open(url)
        return self._local.readers[url]

    def _read_window_with_retry(self, url: str, max_attempts: int = 5) -> np.ndarray:
        """Randomly sample a sub-window, retrying if the tile falls in an empty/nodata border."""
        meta = self.cog_metadata[url]
        width, height = meta["width"], meta["height"]
        nodata_val = meta["nodata"]

        # Ensure window fits within the image
        max_col = max(0, width - self.tile_size)
        max_row = max(0, height - self.tile_size)

        reader = self._get_reader(url)

        for _ in range(max_attempts):
            col_off = random.randint(0, max_col) if max_col > 0 else 0
            row_off = random.randint(0, max_row) if max_row > 0 else 0

            win = Window(col_off=col_off, row_off=row_off, width=self.tile_size, height=self.tile_size)
            # Read first band or all bands
            tile = reader.read(window=win)  # Shape: (C, H, W)

            # Check nodata or black border ratio
            if nodata_val is not None:
                invalid_mask = (tile == nodata_val) | (tile == 0)
            else:
                invalid_mask = (tile == 0)

            nodata_ratio = np.mean(invalid_mask)
            if nodata_ratio <= self.max_nodata_ratio:
                return tile

        # If retries exhausted, return the last sampled tile
        return tile

    def _normalize_planetary_tile(self, tile: np.ndarray) -> np.ndarray:
        """Normalize planetary 16-bit / float imagery to [0, 1] float32 via percentile stretch."""
        tile = tile.astype(np.float32)
        p_low, p_high = self.percentile_norm

        # Normalize per band
        for c in range(tile.shape[0]):
            band = tile[c]
            valid_mask = band > 0  # Ignore non-imaged borders
            if np.any(valid_mask):
                val_min = np.percentile(band[valid_mask], p_low)
                val_max = np.percentile(band[valid_mask], p_high)
            else:
                val_min, val_max = 0.0, 1.0

            if val_max > val_min:
                band = np.clip(band, val_min, val_max)
                tile[c] = (band - val_min) / (val_max - val_min)
            else:
                tile[c] = np.zeros_like(band)

        return tile

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        cog_idx = idx % len(self.valid_urls)
        url = self.valid_urls[cog_idx]

        # Read sub-tile from cloud COG
        tile_np = self._read_window_with_retry(url)

        # Normalize high-dynamic-range planetary sensor data
        tile_norm = self._normalize_planetary_tile(tile_np)

        # Optional user augmentations
        if self.transform:
            # If transform expects HWC numpy array
            tile_hwc = np.transpose(tile_norm, (1, 2, 0))
            augmented = self.transform(tile_hwc)
            if isinstance(augmented, np.ndarray):
                tile_tensor = torch.from_numpy(np.transpose(augmented, (2, 0, 1))).float()
            else:
                tile_tensor = augmented
        else:
            tile_tensor = torch.from_numpy(tile_norm).float()

        metadata = {
            "url": url,
            "index": idx,
            "channels": tile_tensor.shape[0],
            "tile_size": self.tile_size,
        }

        return tile_tensor, metadata


def worker_init_fn(worker_id: int):
    """PyTorch worker initialization function.

    Applies GDAL cloud environment variables in each worker process to ensure
    high-throughput streaming and prevent connection locking.
    """
    apply_gdal_env()


def create_planetary_dataloader(
    cog_urls: List[str],
    batch_size: int = 16,
    tile_size: int = 512,
    samples_per_cog: int = 100,
    num_workers: int = 4,
    pin_memory: bool = True,
    transform: Optional[Callable] = None,
) -> DataLoader:
    """Factory function for creating an optimized planetary streaming DataLoader."""
    dataset = PlanetaryCOGDataset(
        cog_urls=cog_urls,
        tile_size=tile_size,
        samples_per_cog=samples_per_cog,
        transform=transform,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=worker_init_fn,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=True if num_workers > 0 else False,
    )
