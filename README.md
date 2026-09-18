# 🪐 Planetary Cloud-Native Streamer & Self-Supervised Anomaly Engine

[![CI](https://github.com/m9h/planetary-stream/actions/workflows/ci.yml/badge.svg)](https://github.com/m9h/planetary-stream/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/m9h/planetary-stream/blob/main/notebooks/planetary_cog_streaming_colab.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end cloud-native planetary science pipeline that **streams Cloud-Optimized GeoTIFFs (COGs)** from the **USGS Astrogeology Center** and **AWS Open Data**, runs **state-of-the-art self-supervised feature extractors & unsupervised anomaly detection models** on **Google Colab Pro GPUs (NVIDIA A100 / L4)**, persists vector embeddings into **30TB Google Drive storage**, and uses **Gemini Multimodal** as an automated planetary geologist triage reviewer.

---

## 🛰️ Architecture: Five Services Pulled Together

```
                  USGS Astrogeology / AWS Open Data
                        [ s3://astrogeo-ard/ ]
                     (Mars HiRISE, Kaguya, LOLA)
                                  │
                    HTTP Range Requests (RFC 7233)
                     (Streams ~500 KB per tile)
                                  │
                                  ▼
                Google Colab Pro GPU Runtime (A100 / L4)
       ┌─────────────────────────────────────────────────────────┐
       │ 1. In-Memory GDAL VSI Streamer (512 MB RAM Cache)       │
       │ 2. Self-Supervised Feature & Anomaly Models:             │
       │    • DINOv2 (ViT) Dense Patch Embeddings (14x14)        │
       │    • Calibrated Inlier VAE (SSIM + L1 Residual Heatmaps)│
       │    • Z-Score Calibrated "Nothing Here" Confidence       │
       └──────────────────────────┬──────────────────────────────┘
                                  │
                 ┌────────────────┴────────────────┐
                 ▼                                 ▼
      30TB Google Drive Mount            Gemini Multimodal Agent
   /PlanetaryStream/embeddings/         (Zero-Shot Terrain Reviewer)
   • FAISS Visual Vector Index          • Geological Classification
   • Calibrated Anomaly Catalogs        • Rover Traversal Hazards
   • Trained Model Checkpoints          • Scientific Priority Triage
```

---

## 🧠 Self-Supervised & Anomaly Models

1. **Meta DINOv2 (Vision Transformer)**:
   - Dense patch tokens ($14 \times 14$ pixels) for self-supervised representation learning.
   - PatchCore nearest-neighbor distance scoring against natural terrain memory banks.
   - Global class tokens for vector similarity search across planetary bodies.

2. **Calibrated Inlier VAE (`PlanetaryInlierVAE`)**:
   - Trained strictly on nominal natural planetary terrain.
   - Dual-head spatial anomaly heatmaps: $0.7 \cdot L_1(x, \hat{x}) + 0.3 \cdot \nabla(x, \hat{x})$ combining pixel intensity and sharp geometric gradient anomalies.
   - Z-score normalization against a fixed natural baseline so ordinary regolith reports uniformly low confidence ("nothing here" guarantee).

3. **Gemini Multimodal Geologist Reviewer**:
   - High-confidence anomaly chips ($confidence \ge 0.70$) are dispatched in-memory to Gemini 1.5 Pro / Flash.
   - Outputs structured JSON assessing geological classification, rover traversal hazard, boulder density, and candidate anomaly cause.

---

## 🚀 Running the Unified Pipeline

### Via CLI:
```bash
python scripts/run_pipeline.py \
  --collection mro_hirise_uncontrolled_observations \
  --num-scenes 1 \
  --tiles-per-scene 16 \
  --threshold 0.65
```

### Via `agy` (Antigravity CLI):
```bash
agy "Run the unified planetary pipeline scanning 2 Mars HiRISE scenes for anomalies with Gemini triage."
```

### Via Google Colab Pro / Ultra:
Open [`notebooks/planetary_cog_streaming_colab.ipynb`](notebooks/planetary_cog_streaming_colab.ipynb) directly in Colab Pro with an **A100 or L4 GPU**.

---

## 💳 2,500 Colab Compute Credits Budget

| Accelerator Tier | Burn Rate | Total Hours with 2,500 CU | Recommended Workload |
| :--- | :--- | :--- | :--- |
| **NVIDIA L4 (24GB Ada Lovelace)** | ~5.46 CU/hr | **~457.8 Hours** | **Optimal Sweet Spot**: High-throughput streaming, FP8/BF16, DINOv2 patch extraction. |
| **NVIDIA A100 SXM4 (80GB)** | ~13.08 CU/hr | **~191.1 Hours** | Large-batch foundation model training (DINO, MAE) with batch size $\ge 64$. |
| **NVIDIA A100 PCIe (40GB)** | ~11.77 CU/hr | **~212.4 Hours** | Dense autoencoder training and multi-spectral planetary feature fusion. |

Check allocation anytime:
```bash
python scripts/colab_runner.py --budget
```

---

## 📦 Publishing to GitHub

```bash
cd /home/mhough/Workspace/planetary-stream
git add .
git commit -m "feat: add DINOv2 and calibrated inlier VAE anomaly engine with unified pipeline"
gh repo create m9h/planetary-stream --public --source=. --remote=origin --push
```
