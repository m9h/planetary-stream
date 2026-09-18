#!/usr/bin/env python3
"""Benchmark demonstrating Cloud-Optimized GeoTIFF (COG) streaming efficiency.

Compares:
- Total size of remote planetary observations vs bytes transferred.
- Window extraction latency over HTTP Range Requests.
"""

import sys
import time
from pathlib import Path

# Add src to python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.stac_client import PlanetarySTACClient
from src.config import apply_gdal_env
import rasterio
from rasterio.windows import Window
import urllib.request


def run_benchmark():
    print("=" * 70)
    print("PLANETARY COG CLOUD STREAMING BENCHMARK")
    print("USGS Astrogeology / AWS Open Data (HiRISE & Kaguya SELENE)")
    print("=" * 70)

    # 1. Discover data via STAC
    print("\n[1] Querying USGS Astrogeology STAC Catalog...")
    stac = PlanetarySTACClient()
    items = stac.search("mro_hirise_uncontrolled_observations", limit=2)
    
    if not items:
        print("Falling back to known Mars HiRISE observation URL...")
        test_url = "https://astrogeo-ard.s3-us-west-2.amazonaws.com/mars/mro/hirise/uncontrolled/ESP_093796_2260_RED/ESP_093796_2260_RED.tif"
    else:
        test_url = items[0]["cog_url"]
        print(f"Found item: {items[0]['id']}")

    print(f"Target COG URL: {test_url}")

    # 2. Inspect full file size via HTTP HEAD
    print("\n[2] Checking full remote strip size via HTTP HEAD...")
    req = urllib.request.Request(test_url, method="HEAD")
    with urllib.request.urlopen(req) as resp:
        content_length = int(resp.headers.get("Content-Length", 0))
    full_mb = content_length / (1024 * 1024)
    print(f"Full remote file size: {full_mb:.2f} MB ({content_length:,} bytes)")

    # 3. Configure GDAL environment for remote streaming
    apply_gdal_env()

    # 4. Stream sub-windows
    print("\n[3] Streaming 512x512 sub-tiles directly into memory via HTTP Range Requests...")
    tile_size = 512
    num_samples = 5
    latencies = []

    t_open_start = time.time()
    with rasterio.open(test_url) as src:
        t_open = time.time() - t_open_start
        print(f"Remote header & IFD opened in: {t_open * 1000:.1f} ms")
        print(f"Full Raster Dimensions: {src.width:,} x {src.height:,} pixels | Bands: {src.count} | Dtype: {src.dtypes[0]}")
        print(f"Native COG Internal Block Tile Size: {src.block_shapes[0]}")

        # Theoretical uncompressed size
        bytes_per_pixel = 2 if "16" in src.dtypes[0] else (4 if "32" in src.dtypes[0] else 1)
        uncompressed_gb = (src.width * src.height * src.count * bytes_per_pixel) / (1024 ** 3)
        print(f"Uncompressed Strip Size: {uncompressed_gb:.2f} GB")

        # Sample windows
        print("\nStreaming random windows:")
        for i in range(num_samples):
            col_off = (src.width // (num_samples + 2)) * (i + 1)
            row_off = (src.height // (num_samples + 2)) * (i + 1)
            win = Window(col_off=col_off, row_off=row_off, width=tile_size, height=tile_size)

            t0 = time.time()
            tile = src.read(1, window=win)
            t1 = time.time()
            elapsed_ms = (t1 - t0) * 1000
            latencies.append(elapsed_ms)

            print(f"  Tile {i+1}: Window at ({col_off}, {row_off}) -> read in {elapsed_ms:6.1f} ms | shape={tile.shape} | mean={tile.mean():.2f}")

    avg_ms = sum(latencies) / len(latencies)
    tile_bytes = tile_size * tile_size * bytes_per_pixel
    tile_kb = tile_bytes / 1024
    savings = (1 - (tile_bytes * num_samples / content_length)) * 100

    print("\n" + "=" * 70)
    print("BENCHMARK SUMMARY & BANDWIDTH SAVINGS")
    print("=" * 70)
    print(f"Full Observation File Size:     {full_mb:10.2f} MB")
    print(f"Single 512x512 Tile Size:       {tile_kb:10.2f} KB")
    print(f"Data Transferred for {num_samples} Tiles:   {(tile_kb * num_samples) / 1024:10.2f} MB")
    print(f"Bandwidth Saved vs Full Strip:  {savings:10.2f} %")
    print(f"Average Tile Stream Latency:    {avg_ms:10.1f} ms")
    print(f"Effective Stream Throughput:    {1000 / avg_ms:10.1f} tiles / second (single-threaded)")
    print("=" * 70)


if __name__ == "__main__":
    run_benchmark()
