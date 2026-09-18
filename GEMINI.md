# Planetary Cloud-Optimized GeoTIFF (COG) Streamer - Agent Guidelines

## System Overview
This project provides high-performance, in-memory streaming of planetary Cloud-Optimized GeoTIFFs (COGs) from the USGS Astrogeology Science Center and AWS Open Data (`s3://astrogeo-ard/`) directly into PyTorch/JAX GPU runtimes (Google Colab Pro/Pro+, local NVIDIA GPUs, DGX Spark).

## Key Principles
1. **Never Download Petabytes of Raw Strips**:
   - Always use windowed reads via `rasterio` or `rioxarray` with HTTP Range Requests (`Range: bytes=start-end`).
   - Never run bulk `wget`/`curl` downloads of multi-gigabyte PDS `.IMG` or `.cub` strips.

2. **Strict GDAL Cloud Configuration**:
   All GDAL/rasterio operations MUST include these environment settings:
   - `GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR` (skips remote directory listings)
   - `CPL_VSIL_CURL_ALLOWED_EXTENSIONS=.tif,.tiff` (avoids sidecar XML/OVR probes)
   - `VSI_CACHE=TRUE` & `VSI_CACHE_SIZE=536870912` (512MB RAM cache)
   - `GDAL_HTTP_MERGE_CONSECUTIVE_RANGES=YES`
   - `GDAL_HTTP_MULTIPLEX=YES`
   - `AWS_NO_SIGN_REQUEST=YES`

3. **Planetary Dynamic Range**:
   - HiRISE RED/COLOR and LOLA/Kaguya DTMs are 16-bit uint or 32-bit float DN/elevation values.
   - Do NOT divide by 255. Use percentile contrast stretching (e.g. 2nd-98th percentile of valid non-zero pixels) before tensor conversion.

4. **Multi-Worker Safety**:
   - `rasterio` dataset handles must be initialized lazily per-process or per-thread inside `DataLoader` workers (`worker_init_fn`) to avoid GDAL lock contention.

5. **Colab & Google Cloud Storage**:
   - Google Drive Mount: `/content/drive/MyDrive/PlanetaryStream/`
   - Models and latent embeddings save to the 30TB Drive storage.
   - Colab compute credits should target NVIDIA A100 (high batch size training) or NVIDIA L4 (cost-effective streaming inference).
