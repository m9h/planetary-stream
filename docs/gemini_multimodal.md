# Gemini Multimodal Integration for Planetary Imagery

With Gemini access included in your Ultra AI account, you can pair **zero-download COG streaming** with Gemini's vision-language models (`gemini-1.5-pro`, `gemini-1.5-flash`, or `gemini-2.0-flash`).

---

## 1. Capabilities

1. **Zero-Shot Geological Feature Recognition**:
   - Accurately classifies aeolian bedforms (barchans, star dunes, ripples), impact morphologies, bedrock strata, and channels.
2. **Rover Traversal Hazard Assessment**:
   - Assesses surface boulder density, slope steepness indicators, and soil trafficability for autonomous planetary navigation.
3. **Automated Dataset Labeling**:
   - Generates high-quality ground-truth annotations without human-in-the-loop bottlenecks, preparing pseudo-labeled datasets for downstream PyTorch training.

---

## 2. Running Live Analysis

Set your API key:
```bash
export GEMINI_API_KEY="your-api-key"
# or
export GOOGLE_API_KEY="your-api-key"
```

Stream a tile from USGS AWS S3 directly to Gemini:
```bash
python src/gemini_analyzer.py --collection mro_hirise_uncontrolled_observations --tile-size 512
```

### Example Structured Output
```json
{
  "terrain_classification": "Martian Aeolian Dune Field & Ripples",
  "rover_traverse_hazard": "MODERATE",
  "boulder_distribution": "Sparse (<5 boulders/100m²)",
  "geomorphology_notes": "Well-defined transverse bedforms showing active wind transport direction.",
  "scientific_priority": 7
}
```
