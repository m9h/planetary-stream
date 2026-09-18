"""Cloud-Optimized GDAL configuration and environmental settings."""

import os

GDAL_ENV_CONFIG = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",  # Skip remote directory listing
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff",  # Skip sidecar file probes (.aux.xml)
    "VSI_CACHE": "TRUE",                          # Enable memory caching for headers/IFD
    "VSI_CACHE_SIZE": "536870912",               # 512 MB memory cache
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",  # Merge contiguous range requests
    "GDAL_HTTP_MULTIPLEX": "YES",                 # Multiplex HTTP/2 transfers
    "AWS_NO_SIGN_REQUEST": "YES",                 # Anonymous access to open AWS S3 buckets
    "GDAL_HTTP_TIMEOUT": "30",                    # 30 second timeout
    "GDAL_HTTP_MAX_RETRY": "5",                   # Retry on transient network blips
    "GDAL_HTTP_RETRY_DELAY": "1",                 # 1 second backoff
}


def apply_gdal_env():
    """Apply cloud-optimized GDAL environment variables to current process."""
    for k, v in GDAL_ENV_CONFIG.items():
        os.environ[k] = v
