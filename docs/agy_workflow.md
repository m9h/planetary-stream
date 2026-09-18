# Running Planetary Workflows with Antigravity CLI (`agy`)

The Antigravity CLI (`agy`) is a conversational, terminal-driven AI agent capable of discovering planetary datasets, streaming sub-tiles, executing benchmarks, and managing Colab jobs.

---

## 1. Quick Start with `agy`

From inside the `planetary-stream` directory:

```bash
agy
```

Or pass direct prompt instructions:

```bash
# 1. Benchmark stream latency from USGS AWS S3
agy "Run the planetary streaming benchmark and report average tile latency."

# 2. Query USGS STAC for recent Mars HiRISE observations
agy "Search the USGS STAC catalog for 5 Mars HiRISE observations and extract their COG URLs."

# 3. Stream and inspect a tile using Gemini
agy "Stream the center 512x512 tile from the first HiRISE observation and use Gemini to classify the geological terrain."

# 4. Check Colab compute credit allocation
agy "Show me the compute credit allocation for our 2,500 Colab units across A100 and L4 GPUs."
```

---

## 2. Integrated Skill: `planetary-stream`

This repository includes a native Antigravity skill located at:
[`.agents/skills/planetary-stream/SKILL.md`](../.agents/skills/planetary-stream/SKILL.md)

When `agy` starts in this workspace, it automatically mounts this skill and the guidelines in [`GEMINI.md`](../GEMINI.md), ensuring:
- All GDAL operations respect cloud streaming settings (`EMPTY_DIR`, `VSI_CACHE`, `AWS_NO_SIGN_REQUEST`).
- High dynamic range 16-bit planetary sensors are properly contrast-stretched.
- Storage targets the 30TB Google Drive mount without downloading raw petabyte strips.

---

## 3. Pairing `agy` with Colab & Google Drive

You can use `agy` to orchestrate tasks across your local machine and Google Colab:
1. **Develop locally**: Use `agy` to prototype new PyTorch architectures and test tile streaming over HTTP range requests.
2. **Push to Colab**: Run `scripts/colab_runner.py` or commit changes to GitHub.
3. **Train in Colab Pro**: Open the notebook in Colab Pro with an NVIDIA A100 or L4 runtime.
4. **Sync with 30TB Drive**: Automatically persist weights and embeddings into `/content/drive/MyDrive/PlanetaryStream/`.
