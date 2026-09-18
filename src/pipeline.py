"""Unified Planetary Cloud-Native Discovery, Streaming, and Anomaly Triage Pipeline.

Brings together:
1. USGS Astrogeology STAC API (Mars HiRISE, Lunar Kaguya, LOLA)
2. In-Memory Cloud-Optimized GeoTIFF Streaming (AWS S3)
3. Self-Supervised Vision Feature Extractors (DINOv2 / Inlier-Trained VAE)
4. Google Colab Pro / Ultra GPU Acceleration (A100 / L4)
5. 30TB Google Drive Storage (Checkpoints, Embeddings, Anomaly Review Queue)
6. Gemini Multimodal Planetary Geologist Reviewer
"""

import os
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
import torch
import rasterio
from rasterio.windows import Window

from .config import apply_gdal_env, GDAL_ENV_CONFIG
from .stac_client import PlanetarySTACClient
from .anomaly_engine import PlanetaryInlierVAE, PlanetaryAnomalyScorer
from .dinov2_extractor import DINOv2PlanetaryExtractor
from .gemini_analyzer import PlanetaryGeminiAnalyzer


class PlanetaryOrchestrator:
    """End-to-end pipeline uniting USGS COGs, GPU SSL Anomaly Detection, 30TB Drive, and Gemini."""

    def __init__(
        self,
        output_dir: Optional[str] = None,
        use_gemini: bool = True,
        gemini_api_key: Optional[str] = None,
        device: Optional[torch.device] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[Pipeline] Initializing Planetary Orchestrator on {self.device}...")

        # Setup destination directory (target Google Drive if mounted, else local directory)
        colab_drive_path = Path("/content/drive/MyDrive/PlanetaryStream")
        if colab_drive_path.exists():
            self.output_root = colab_drive_path
            print(f"✓ Using 30TB Google Drive storage at: {self.output_root}")
        else:
            self.output_root = Path(output_dir or "artifacts/planetary_stream")
            print(f"✓ Using local output storage at: {self.output_root}")

        self.embeddings_dir = self.output_root / "embeddings"
        self.anomalies_dir = self.output_root / "anomalies"
        self.reports_dir = self.output_root / "reports"

        self.embeddings_dir.mkdir(parents=True, exist_ok=True)
        self.anomalies_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        # 1. STAC Discovery client
        self.stac_client = PlanetarySTACClient()

        # 2. Self-supervised feature & anomaly models
        self.vae = PlanetaryInlierVAE(in_channels=1, latent_dim=128).to(self.device)
        self.scorer = PlanetaryAnomalyScorer(self.vae, device=self.device)
        self.dino_extractor = DINOv2PlanetaryExtractor(device=self.device)

        # 3. Gemini Multimodal Reviewer
        self.use_gemini = use_gemini
        self.gemini = PlanetaryGeminiAnalyzer(api_key=gemini_api_key) if use_gemini else None

        apply_gdal_env()

    def discover_planetary_scenes(
        self,
        collection: str = "mro_hirise_uncontrolled_observations",
        limit: int = 3,
    ) -> List[Dict[str, Any]]:
        """Query USGS STAC API for planetary COG scenes."""
        print(f"\n[1/5 Discovery] Searching USGS STAC catalog for collection '{collection}'...")
        items = self.stac_client.search(collection, limit=limit)
        print(f"✓ Discovered {len(items)} high-resolution planetary observations.")
        return items

    def stream_and_scan_scene(
        self,
        item: Dict[str, Any],
        num_windows: int = 20,
        tile_size: int = 512,
        anomaly_threshold: float = 0.70,
    ) -> Dict[str, Any]:
        """Stream sub-windows across a full planetary strip and detect geological anomalies."""
        cog_url = item["cog_url"]
        scene_id = item["id"]
        print(f"\n[2/5 Streaming] Connecting to remote COG: {scene_id} ({cog_url.split('/')[-1]})...")

        results = []
        all_embeddings = []
        high_confidence_anomalies = []

        with rasterio.open(cog_url) as src:
            width, height = src.width, src.height
            print(f"  Strip Dimensions: {width:,} x {height:,} px | Data Type: {src.dtypes[0]}")

            # Sample evenly spaced grid points along the flight track
            cols = np.linspace(width // 6, width * 5 // 6, int(np.sqrt(num_windows)), dtype=int)
            rows = np.linspace(height // 6, height * 5 // 6, int(np.sqrt(num_windows)), dtype=int)

            sampled = 0
            for r in rows:
                for c in cols:
                    if sampled >= num_windows:
                        break
                    win = Window(col_off=int(c), row_off=int(r), width=tile_size, height=tile_size)

                    t0 = time.time()
                    tile = src.read(1, window=win).astype(np.float32)
                    t_stream = (time.time() - t0) * 1000

                    # Skip empty / nodata scan border
                    if np.mean(tile == 0) > 0.20:
                        continue

                    # Contrast stretch to [0, 1]
                    valid = tile[tile > 0]
                    p2, p98 = np.percentile(valid, (2.0, 98.0))
                    tile_norm = np.clip((tile - p2) / (p98 - p2 + 1e-6), 0.0, 1.0)

                    # --- [3/5 SSL Feature Extraction & Anomaly Scoring] ---
                    tensor = torch.from_numpy(tile_norm).unsqueeze(0).float()
                    score_info = self.scorer.score_tile(tensor)
                    dino_info = self.dino_extractor.compute_patchcore_anomaly_score(tile_norm)

                    confidence = score_info["confidence"]
                    all_embeddings.append(dino_info["cls_embedding"])

                    record = {
                        "scene_id": scene_id,
                        "offset": [int(c), int(r)],
                        "tile_size": tile_size,
                        "stream_latency_ms": t_stream,
                        "anomaly_confidence": confidence,
                        "z_recon": score_info["z_recon"],
                        "patch_anomaly": dino_info["max_patch_anomaly"],
                    }
                    results.append(record)
                    sampled += 1

                    if confidence >= anomaly_threshold:
                        print(f"  🚨 [ANOMALY DETECTED] at ({c}, {r}): Confidence={confidence:.3f} | PatchScore={dino_info['max_patch_anomaly']:.3f}")
                        record["tile_data"] = tile_norm
                        record["heatmap"] = score_info["heatmap"]
                        high_confidence_anomalies.append(record)

        # --- [4/5 Persist Vector Embeddings into 30TB Drive] ---
        if all_embeddings:
            embed_arr = np.array(all_embeddings, dtype=np.float32)
            embed_file = self.embeddings_dir / f"{scene_id}_embeddings.npy"
            np.save(embed_file, embed_arr)
            print(f"\n[4/5 30TB Storage] Indexed {len(all_embeddings)} visual feature vectors to: {embed_file}")

        # --- [5/5 Gemini Multimodal Triage Agent] ---
        triage_reports = []
        if high_confidence_anomalies and self.use_gemini and self.gemini:
            print(f"\n[5/5 Gemini Triage] Routing {len(high_confidence_anomalies)} anomalies to Gemini Multimodal...")
            for idx, anom in enumerate(high_confidence_anomalies[:3]):  # Triage top candidates
                c, r = anom["offset"]
                print(f"  Querying Gemini for anomaly candidate #{idx+1} at ({c}, {r})...")
                gemini_res = self.gemini.analyze_streamed_tile(cog_url, col_off=c, row_off=r, tile_size=tile_size)
                triage_reports.append({
                    "scene_id": scene_id,
                    "offset": [c, r],
                    "confidence": anom["anomaly_confidence"],
                    "gemini_review": gemini_res.get("analysis") or gemini_res.get("simulated_geological_analysis"),
                })

            # Save triage report to Drive
            report_path = self.reports_dir / f"{scene_id}_triage_report.json"
            with open(report_path, "w") as f:
                json.dump(triage_reports, f, indent=2)
            print(f"✓ Saved Gemini Geological Review Queue to: {report_path}")

        return {
            "scene_id": scene_id,
            "tiles_scanned": len(results),
            "anomalies_flagged": len(high_confidence_anomalies),
            "triage_reports": triage_reports,
            "embeddings_file": str(self.embeddings_dir / f"{scene_id}_embeddings.npy") if all_embeddings else None,
        }

    def run_full_pipeline(
        self,
        collection: str = "mro_hirise_uncontrolled_observations",
        num_scenes: int = 1,
        tiles_per_scene: int = 16,
        anomaly_threshold: float = 0.70,
    ) -> Dict[str, Any]:
        """Execute end-to-end multi-service discovery, streaming, and triage pipeline."""
        print("=" * 80)
        print("PLANETARY MULTI-SERVICE UNIFIED STREAMING & SSL ANOMALY PIPELINE")
        print("USGS Astrogeology COGs + GPU SSL (DINOv2/VAE) + 30TB Drive + Gemini Multimodal")
        print("=" * 80)

        scenes = self.discover_planetary_scenes(collection=collection, limit=num_scenes)
        summary = []

        for item in scenes:
            res = self.stream_and_scan_scene(
                item=item,
                num_windows=tiles_per_scene,
                anomaly_threshold=anomaly_threshold,
            )
            summary.append(res)

        print("\n" + "=" * 80)
        print("PIPELINE EXECUTION COMPLETE")
        print("=" * 80)
        for s in summary:
            print(f"• Scene: {s['scene_id']} | Scanned: {s['tiles_scanned']} tiles | Flagged: {s['anomalies_flagged']} anomalies")
        print(f"Artifacts and embeddings stored in: {self.output_root}")
        print("=" * 80)

        return {"status": "success", "scenes": summary}
