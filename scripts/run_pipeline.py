#!/usr/bin/env python3
"""Unified CLI runner uniting USGS COG streaming, GPU SSL Anomaly Detection, 30TB Drive, and Gemini."""

import os
import sys
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import PlanetaryOrchestrator


def main():
    parser = argparse.ArgumentParser(
        description="Unified Planetary Stream & SSL Anomaly Pipeline (USGS COGs + GPU SSL + 30TB Drive + Gemini)"
    )
    parser.add_argument(
        "--collection",
        default="mro_hirise_uncontrolled_observations",
        help="STAC collection ID (e.g. mro_hirise_uncontrolled_observations, kaguya_terrain_camera_usgs_dtms_v2)",
    )
    parser.add_argument("--num-scenes", type=int, default=1, help="Number of planetary scenes to scan")
    parser.add_argument("--tiles-per-scene", type=int, default=16, help="Number of 512x512 sub-tiles to stream per scene")
    parser.add_argument("--threshold", type=float, default=0.65, help="Anomaly confidence threshold [0.0 - 1.0]")
    parser.add_argument("--output-dir", type=str, default="artifacts/pipeline_runs", help="Output directory for embeddings & reports")
    parser.add_argument("--no-gemini", action="store_true", help="Disable Gemini Multimodal triage")
    parser.add_argument("--gemini-api-key", type=str, default=None, help="Gemini API Key (or set via GEMINI_API_KEY env var)")

    args = parser.parse_args()

    orchestrator = PlanetaryOrchestrator(
        output_dir=args.output_dir,
        use_gemini=not args.no_gemini,
        gemini_api_key=args.gemini_api_key,
    )

    orchestrator.run_full_pipeline(
        collection=args.collection,
        num_scenes=args.num_scenes,
        tiles_per_scene=args.tiles_per_scene,
        anomaly_threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
