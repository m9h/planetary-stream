"""USGS Astrogeology STAC client for discovering planetary Cloud-Optimized GeoTIFFs (COGs).

Interacts with the USGS Astrogeology Science Center SpatioTemporal Asset Catalog (STAC) API:
https://stac.astrogeology.usgs.gov/api
"""

import json
import urllib.request
import urllib.parse
from typing import Dict, List, Optional, Any


class PlanetarySTACClient:
    """Client for discovering planetary COG assets via the USGS STAC API."""

    BASE_URL = "https://stac.astrogeology.usgs.gov/api"

    # Known popular collections on AWS Open Data
    COLLECTIONS = {
        "hirise_rdr": "mro_hirise_uncontrolled_observations",
        "hirise_dtm": "mro_hirise_socet_dtms",
        "ctx_dtm": "mro_ctx_controlled_usgs_dtms",
        "kaguya_dtm": "kaguya_terrain_camera_usgs_dtms_v2",
        "kaguya_equi": "kaguya_terrain_camera_usgs_dtms_v2_equi",
        "lola": "lunar_orbiter_laser_altimeter",
        "galileo": "galileo_usgs_photogrammetrically_controlled_observations",
    }

    def __init__(self, base_url: Optional[str] = None):
        self.base_url = (base_url or self.BASE_URL).rstrip("/")

    def list_collections(self) -> List[Dict[str, Any]]:
        """List all available planetary collections in the STAC catalog."""
        url = f"{self.base_url}/collections"
        req = urllib.request.Request(url, headers={"User-Agent": "PlanetaryStreamer/1.0"})
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode())
        return data.get("collections", [])

    def search(
        self,
        collection_id: str,
        bbox: Optional[List[float]] = None,
        limit: int = 10,
        asset_key: str = "image",
    ) -> List[Dict[str, Any]]:
        """Search items in a collection and extract COG URLs.
        
        Args:
            collection_id: STAC collection ID (e.g. 'mro_hirise_uncontrolled_observations')
            bbox: Optional bounding box [min_lon, min_lat, max_lon, max_lat]
            limit: Maximum items to return
            asset_key: Key for target asset ('image', 'dtm', 'orthoimage_left', etc.)
            
        Returns:
            List of dicts with item metadata and COG URL.
        """
        params = {"limit": str(limit)}
        if bbox:
            params["bbox"] = ",".join(str(x) for x in bbox)

        query_str = urllib.parse.urlencode(params)
        url = f"{self.base_url}/collections/{collection_id}/items?{query_str}"
        req = urllib.request.Request(url, headers={"User-Agent": "PlanetaryStreamer/1.0"})

        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode())

        results = []
        for feature in data.get("features", []):
            item_id = feature.get("id")
            assets = feature.get("assets", {})

            # Locate the requested asset or fallback to first COG
            cog_url = None
            if asset_key in assets:
                cog_url = assets[asset_key].get("href")
            else:
                for k, v in assets.items():
                    if "cloud-optimized" in v.get("type", "") or v.get("href", "").endswith((".tif", ".tiff")):
                        cog_url = v.get("href")
                        asset_key = k
                        break

            if cog_url:
                results.append({
                    "id": item_id,
                    "collection": collection_id,
                    "cog_url": cog_url,
                    "asset_key": asset_key,
                    "properties": feature.get("properties", {}),
                    "bbox": feature.get("bbox", []),
                })

        return results
