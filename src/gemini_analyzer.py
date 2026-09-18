"""Gemini Multimodal Analyzer for Streamed Planetary Sub-Tiles.

Pairs zero-download Cloud-Optimized GeoTIFF streaming with Gemini Multimodal
to perform zero-shot planetary geological classification, boulder hazard scoring,
and terrain feature description.
"""

import io
import os
import json
import argparse
from typing import Dict, Any, Optional

import numpy as np
import rasterio
from rasterio.windows import Window
from PIL import Image

from .config import apply_gdal_env
from .stac_client import PlanetarySTACClient


class PlanetaryGeminiAnalyzer:
    """Analyze streamed planetary tiles directly in memory using Gemini Multimodal."""

    def __init__(self, api_key: Optional[str] = None, model_name: str = "gemini-1.5-pro"):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.model_name = model_name
        self.client = None
        self._init_client()

    def _init_client(self):
        """Initialize Google GenAI client if library and key are available."""
        if not self.api_key:
            print("[Notice] No GEMINI_API_KEY or GOOGLE_API_KEY found in environment. Analyzer will run in dry-run mode.")
            return

        try:
            # Check modern google-genai or google-generativeai
            try:
                from google import genai
                self.client = genai.Client(api_key=self.api_key)
                self.client_type = "google-genai"
            except ImportError:
                import google.generativeai as gai
                gai.configure(api_key=self.api_key)
                self.client = gai.GenerativeModel(self.model_name)
                self.client_type = "google-generativeai"
            print(f"✓ Initialized Gemini client ({self.client_type}) using model '{self.model_name}'")
        except Exception as e:
            print(f"[Warning] Failed to initialize Gemini client: {e}")
            self.client = None

    def tile_to_pil(self, tile_np: np.ndarray, percentile_norm=(2.0, 98.0)) -> Image.Image:
        """Convert a 16-bit or float planetary tile into an 8-bit PIL image for Gemini."""
        if tile_np.ndim == 3 and tile_np.shape[0] == 1:
            tile_np = tile_np[0]

        valid = tile_np[tile_np > 0]
        if len(valid) > 0:
            p_lo, p_hi = np.percentile(valid, percentile_norm)
            stretched = np.clip((tile_np - p_lo) / (p_hi - p_lo + 1e-6) * 255.0, 0, 255).astype(np.uint8)
        else:
            stretched = np.zeros_like(tile_np, dtype=np.uint8)

        return Image.fromarray(stretched, mode="L")

    def analyze_streamed_tile(
        self,
        cog_url: str,
        col_off: int,
        row_off: int,
        tile_size: int = 512,
    ) -> Dict[str, Any]:
        """Window-reads a tile from the remote COG and sends it directly to Gemini."""
        apply_gdal_env()

        with rasterio.open(cog_url) as src:
            win = Window(col_off=col_off, row_off=row_off, width=tile_size, height=tile_size)
            tile = src.read(1, window=win)

        pil_img = self.tile_to_pil(tile)

        prompt = (
            "You are an expert planetary geologist and mission scientist analyzing high-resolution "
            "spacecraft imagery (Mars MRO HiRISE / Lunar LROC NAC, ~0.25 to 0.50 m/pixel).\n\n"
            "Analyze the attached sub-tile and provide a structured JSON response with:\n"
            "1. 'terrain_classification': primary geological classification (e.g. Transverse Aeolian Ridges, "
            "Impact Crater Interior, Ejecta Blanket, Layered Sedimentary Bedrock, Talus Slope, Smooth Plains).\n"
            "2. 'rover_traverse_hazard': rover hazard level ('LOW', 'MODERATE', 'HIGH', 'IMPASSABLE') with rationale.\n"
            "3. 'boulder_distribution': estimate of visible boulders, spatial density, and maximum visible boulder size.\n"
            "4. 'geomorphology_notes': detailed scientific observations (e.g. dune wavelengths, degradation state, erosion).\n"
            "5. 'scientific_priority': score from 1 (common background) to 10 (high priority anomaly/sampling target)."
        )

        if self.client is None:
            # Mock / Dry-run response
            return {
                "status": "dry_run (set GEMINI_API_KEY to run live)",
                "tile_info": {
                    "source": cog_url,
                    "offset": [col_off, row_off],
                    "size": [tile_size, tile_size],
                    "mean_dn": float(tile.mean()),
                },
                "simulated_geological_analysis": {
                    "terrain_classification": "Martian Aeolian Dune Field & Ripples",
                    "rover_traverse_hazard": "MODERATE",
                    "boulder_distribution": "Sparse (<5 boulders/100m²)",
                    "geomorphology_notes": "Well-defined transverse bedforms showing active wind transport direction.",
                    "scientific_priority": 7,
                }
            }

        # Live inference
        img_bytes = io.BytesIO()
        pil_img.save(img_bytes, format="PNG")
        img_bytes.seek(0)

        if self.client_type == "google-genai":
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=[prompt, pil_img],
            )
            text = response.text
        else:
            response = self.client.generate_content([prompt, pil_img])
            text = response.text

        return {
            "source": cog_url,
            "offset": [col_off, row_off],
            "analysis": text,
        }


def main():
    parser = argparse.ArgumentParser(description="Stream planetary COG tile and analyze with Gemini Multimodal")
    parser.add_argument("--collection", default="mro_hirise_uncontrolled_observations", help="STAC collection ID")
    parser.add_argument("--tile-size", type=int, default=512, help="Sub-window size in pixels")
    args = parser.parse_args()

    stac = PlanetarySTACClient()
    items = stac.search(args.collection, limit=1)
    if not items:
        print("No items found.")
        return

    item = items[0]
    cog_url = item["cog_url"]
    print(f"Streaming from: {cog_url}")

    analyzer = PlanetaryGeminiAnalyzer()
    # Read from image center
    with rasterio.open(cog_url) as src:
        col = src.width // 2
        row = src.height // 2

    res = analyzer.analyze_streamed_tile(cog_url, col_off=col, row_off=row, tile_size=args.tile_size)
    print("\nResult:")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
