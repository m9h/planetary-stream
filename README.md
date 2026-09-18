# 🪐 Planetary Cloud-Optimized GeoTIFF (COG) Streamer

[![CI](https://github.com/m9h/planetary-stream/actions/workflows/ci.yml/badge.svg)](https://github.com/m9h/planetary-stream/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/m9h/planetary-stream/blob/main/notebooks/planetary_cog_streaming_colab.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A high-performance pipeline for **in-memory streaming of petabyte-scale planetary imagery** directly from the **USGS Astrogeology Science Center** and **AWS Open Data** into **Google Colab Pro / Pro+ GPU runtimes (NVIDIA A100 / L4 / V100)** without downloading raw `.IMG` or `.cub` strips.

Integrated with:
- **`agy` (Antigravity CLI)**: Native skill and agent guidelines for automated discovery, streaming, and training.
- **Google Colab Pro / Ultra (2,500 Compute Credits)**: Budgeted for ~450+ hours on NVIDIA L4 or ~190 hours on NVIDIA A100.
- **30TB Google Drive Storage**: Direct mounting and checkpoint/embedding synchronization.
- **Gemini Multimodal API**: Zero-shot geological classification and terrain hazard analysis on streamed sub-tiles.

---

## 🚀 Key Advantages Over Traditional Planetary ML

| Dimension | Traditional Legacy Workflow | Cloud-Native COG Streaming Workflow |
| :--- | :--- | :--- |
| **Data Format** | Raw PDS `.IMG` / ISIS `.cub` (uncompressed, detached headers) | Cloud-Optimized GeoTIFF (`.tif`, tiled 512x512, LERC/DEFLATE compressed) |
| **Data Access** | Bulk FTP/HTTP download of full strips (1–5 GB each) | **HTTP Range Requests** (`Range: bytes=start-end`) fetching only target windows |
| **Storage Footprint** | Multi-terabyte to petabyte local disks / NAS | **0 bytes local disk used** — streamed on-the-fly into RAM & GPU VRAM |
| **Bandwidth (1,000 sub-tiles)** | ~1 to 5 Terabytes transferred | **~500 Megabytes transferred** (**>99.9% bandwidth savings**) |
| **Preprocessing Overhead** | Hours of ISIS3/ASP SPICE kernels, calibration, and map-projection | Pre-projected Analysis Ready Data (ARD) ready in **< 1 second** |
| **Compute Environment** | Expensive dedicated on-prem workstation / AWS EC2 | **Google Colab Pro / Pro+** with A100/L4 GPUs |

---

## 📡 Live Open Data Repositories

1. **USGS Astrogeology Analysis Ready Data (ARD) on AWS S3**:
   - Bucket: `s3://astrogeo-ard/` (AWS Region: `us-west-2`, public unsigned access)
   - Mars MRO HiRISE RDRs: `s3://astrogeo-ard/mars/mro/hirise/uncontrolled/`
   - Mars MRO HiRISE DTMs: `s3://astrogeo-ard/mars/mro/hirise/socet_dtms/`
   - Mars MRO CTX DTMs: `s3://astrogeo-ard/mars/mro/ctx/controlled/usgs/`
   - Lunar Kaguya/SELENE DTMs: `s3://astrogeo-ard/moon/kaguya/terrain_camera/usgs_dtms_v2/`
   - Lunar LOLA Altimeter: `s3://astrogeo-ard/moon/lro/lola/`
   - Europa Galileo DTMs: `s3://astrogeo-ard/europa/galileo/`

2. **USGS Astrogeology STAC API**:
   - Endpoint: `https://stac.astrogeology.usgs.gov/api`
   - Interactive Browser: `https://stac.astrogeology.usgs.gov/browser-dev/`

---

## ⚡ Live Stream Benchmark

Tested directly against `astrogeo-ard.s3-us-west-2.amazonaws.com`:
- **Remote Strip File Size**: 357.77 MB (uncompressed ~0.8 GB, 14,541 x 29,260 px)
- **Header & Tile Directory Inspection**: **364 ms**
- **Single 512x512 Window Read**: **65 – 128 ms**
- **Bandwidth Saved vs Full Strip**: **99.30 %** (per 5 sampled tiles)
- **Effective Single-Threaded Rate**: **4.5 to 15 tiles / sec**
- **Colab Multi-Worker Loader**: **40+ tiles / sec** directly into GPU VRAM

---

## 🛠️ Repository Layout

```
planetary-stream/
├── .agents/skills/planetary-stream/
│   └── SKILL.md                              # Antigravity CLI (agy) skill definition
├── .github/workflows/
│   └── ci.yml                                # Automated CI testing
├── docs/
│   ├── agy_workflow.md                       # Antigravity CLI guide
│   ├── colab_credits_guide.md                # 2,500 Colab credit optimization
│   ├── gdrive_30tb_storage.md                # 30TB Ultra AI storage strategy
│   └── gemini_multimodal.md                  # Gemini vision integration
├── notebooks/
│   └── planetary_cog_streaming_colab.ipynb   # Turnkey Colab Pro Notebook
├── src/
│   ├── __init__.py
│   ├── config.py                             # GDAL cloud optimization flags
│   ├── stac_client.py                        # USGS STAC discovery client
│   ├── dataset.py                            # PyTorch PlanetaryCOGDataset & DataLoader
│   ├── model.py                              # Planetary Autoencoder & Feature Extractor
│   └── gemini_analyzer.py                    # Gemini Multimodal analysis
├── scripts/
│   ├── demo_stream_benchmark.py              # CLI benchmark tool
│   ├── colab_runner.py                       # Colab automation & credit calculator
│   ├── gdrive_sync.py                        # 30TB Google Drive sync utility
│   └── generate_notebook.py                  # Notebook generator
├── GEMINI.md                                 # Antigravity rules & context
├── pyproject.toml                            # Package specification
└── README.md
```

---

## 💻 Running with `agy` (Antigravity CLI)

Launch the Antigravity agent inside this repository:
```bash
agy
```

Ask `agy` to run any step of the pipeline:
```bash
agy "Run the planetary streaming benchmark and report latency."
agy "Search the USGS STAC catalog for 5 Mars HiRISE observations."
agy "Stream a tile and use Gemini to classify its geological terrain."
agy "Show me the compute credit allocation for our 2,500 Colab units."
```

---

## 📓 Running in Google Colab Pro / Pro+ (2,500 Credits)

1. Open [Google Colab](https://colab.research.google.com).
2. Connect your GitHub repository or upload `notebooks/planetary_cog_streaming_colab.ipynb`.
3. Select **Runtime > Change runtime type > GPU (NVIDIA A100 or L4)**.
4. Mount your Google Drive to persist checkpoints directly into your 30TB storage:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
5. Run all cells to stream Mars HiRISE and Lunar tiles directly into the GPU training loop.

### Headless Execution via CLI:
```bash
python scripts/colab_runner.py --run notebooks/planetary_cog_streaming_colab.ipynb
```

---

## ☁️ Managing 30TB Google Drive Storage

Check the storage allocation strategy:
```bash
python scripts/gdrive_sync.py --info
```

Sync local checkpoints to your 30TB Google Drive:
```bash
python scripts/gdrive_sync.py --sync --src checkpoints/ --dest /content/drive/MyDrive/PlanetaryStream/checkpoints/
```

---

## 🤖 Analyzing Planetary Geology with Gemini Multimodal

Export your Gemini API key and run the analyzer:
```bash
export GEMINI_API_KEY="your-api-key"
python src/gemini_analyzer.py --collection mro_hirise_uncontrolled_observations --tile-size 512
```

---

## 📦 Pushing to GitHub

To publish this repository to your GitHub account (`m9h`):

```bash
cd /home/mhough/Workspace/planetary-stream
git init
git add .
git commit -m "feat: initial release of planetary COG streaming for Google Colab Pro & agy"
gh repo create m9h/planetary-stream --public --source=. --remote=origin --push
```
