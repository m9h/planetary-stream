---
name: planetary-stream
description: Stream Cloud-Optimized GeoTIFFs (COGs) from USGS Astrogeology and AWS Open Data, train PyTorch/JAX models in Colab Pro, analyze terrain with Gemini Multimodal, and sync with 30TB Google Drive storage.
---

# Planetary COG Streaming & Colab Skill for `agy`

Use this skill to orchestrate end-to-end cloud-native planetary science workflows directly from the Antigravity CLI (`agy`).

## 1. Quick CLI Workflows

### Benchmark Stream Latency
To test connection speeds and byte savings against USGS Mars HiRISE:
```bash
python scripts/demo_stream_benchmark.py
```

### Run STAC Query
Discover planetary COGs for Mars or the Moon:
```bash
python -c "
from src.stac_client import PlanetarySTACClient
client = PlanetarySTACClient()
results = client.search('mro_hirise_uncontrolled_observations', limit=3)
for r in results:
    print(r['id'], r['cog_url'])
"
```

### Analyze Tiles with Gemini Multimodal
Stream a tile into memory and have Gemini classify its geological features:
```bash
python src/gemini_analyzer.py --collection mro_hirise_uncontrolled_observations --limit 1
```

### Sync Trained Weights to 30TB Google Drive
```bash
python scripts/gdrive_sync.py --action push --src checkpoints/ --dest PlanetaryStream/checkpoints/
```

## 2. Resource Allocation Guidelines (Ultra AI Account)

- **2,500 Colab Compute Credits**:
  - **A100 (40/80GB)**: ~13 credits/hr. Best for large batch training and self-supervised learning (DINO, MAE). Total capacity: ~190 hours.
  - **L4 (24GB Ada Lovelace)**: ~5.5 credits/hr. Best for streaming inference, tile segmentation, and contrastive pre-training. Total capacity: ~450 hours.
  - **V100 (16GB)**: ~5.0 credits/hr. Good fallback.

- **30TB Google Drive Storage**:
  - Mount inside Colab:
    ```python
    from google.colab import drive
    drive.mount('/content/drive')
    CHECKPOINT_DIR = '/content/drive/MyDrive/PlanetaryStream/checkpoints'
    ```
  - Store model checkpoints (`.safetensors`), high-dimensional latent vectors (FAISS indexes), and full-scene inference GeoTIFFs.
