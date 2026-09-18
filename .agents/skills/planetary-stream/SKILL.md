---
name: planetary-stream
description: Unified planetary pipeline streaming Cloud-Optimized GeoTIFFs (COGs) from USGS Astrogeology & AWS Open Data, running self-supervised anomaly models (DINOv2 / Inlier VAE), saving embeddings to 30TB Google Drive, and triaging with Gemini Multimodal.
---

# Planetary COG Streaming & Anomaly Engine Skill for `agy`

Use this skill to run end-to-end cloud-native planetary science workflows directly from the Antigravity CLI (`agy`).

## 1. Unified Multi-Service Pipeline

Execute the full discovery, streaming, SSL feature extraction, 30TB Drive indexing, and Gemini triage pipeline:
```bash
python scripts/run_pipeline.py --collection mro_hirise_uncontrolled_observations --tiles-per-scene 16 --threshold 0.65
```

## 2. Component Commands

### Live Streaming Benchmark
Test connection speeds and verify >99.3% byte savings against USGS Mars HiRISE:
```bash
python scripts/demo_stream_benchmark.py
```

### Self-Supervised Anomaly Engine (DINOv2 & Inlier VAE)
Run dense patch feature extraction and spatial residual heatmaps:
```bash
python -c "
from src.anomaly_engine import PlanetaryInlierVAE, PlanetaryAnomalyScorer
import torch
vae = PlanetaryInlierVAE()
scorer = PlanetaryAnomalyScorer(vae, device=torch.device('cpu'))
print('✓ SSL Anomaly Scorer Ready')
"
```

### Gemini Multimodal Geological Triage
Stream a sub-tile directly into memory and prompt Gemini for terrain hazard scoring:
```bash
python src/gemini_analyzer.py --collection mro_hirise_uncontrolled_observations --tile-size 512
```

### Colab Pro 2,500 Compute Credit Budget
```bash
python scripts/colab_runner.py --budget
```

### 30TB Google Drive Synchronizer
```bash
python scripts/gdrive_sync.py --info
python scripts/gdrive_sync.py --sync --src checkpoints/ --dest /content/drive/MyDrive/PlanetaryStream/checkpoints/
```
