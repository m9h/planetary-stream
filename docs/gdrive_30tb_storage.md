# Leveraging 30TB Google Drive Storage for Planetary Machine Learning

Your **Ultra AI account provides 30 Terabytes of Google Drive cloud storage**. 

Because Cloud-Optimized GeoTIFFs (COGs) are streamed directly over HTTP Range requests into RAM and GPU VRAM, you **never waste your 30TB storing raw, uncompressed petabyte-scale image cubes**.

Instead, this high-capacity storage is used for high-value machine learning assets.

---

## 1. Directory Structure on Google Drive

Mount Drive in Google Colab:
```python
from google.colab import drive
drive.mount('/content/drive')
```

Target storage tree:
```
/content/drive/MyDrive/PlanetaryStream/
├── checkpoints/              # Model weights (.safetensors, .pt)
│   ├── autoencoder_mars_epoch50.pt
│   └── unet_crater_detector.safetensors
├── embeddings/               # Latent vectors & FAISS indexes (~5-10 TB)
│   ├── hirise_latents_128d.npy
│   └── mars_surface_index.faiss
├── inference_maps/           # Full-resolution georeferenced output rasters (~10-15 TB)
│   └── ESP_093796_crater_hazard_map.tif
└── gemini_annotations/       # Geological classifications & metadata (~50 GB)
    └── mars_hirise_terrain_labels.json
```

---

## 2. Syncing Checkpoints Between Colab and Local Workstations

### From Colab to Google Drive (Automatic):
Models saved directly to `/content/drive/MyDrive/PlanetaryStream/checkpoints/` are automatically synced to Google Cloud storage in real time.

### From Local Workstation to Google Drive:
Use the provided sync utility:
```bash
python scripts/gdrive_sync.py --sync --src checkpoints/ --dest /content/drive/MyDrive/PlanetaryStream/checkpoints/
```

Or configure `rclone` / `gdrive-cli`:
```bash
# Example rclone config pointing to your Google Drive:
rclone copy ./checkpoints gdrive:PlanetaryStream/checkpoints --progress
```
