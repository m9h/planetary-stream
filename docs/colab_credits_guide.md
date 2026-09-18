# Maximizing 2,500 Google Colab Compute Credits

With an Ultra AI plan and 2,500 Colab compute credits, you have access to substantial high-performance GPU compute. This guide outlines how to allocate credits across training and streaming workloads.

---

## 1. Colab GPU Acceleration Tiers & Burn Rates

| GPU Tier | Compute Units (CU) / hr | Total Hours with 2,500 CU | Recommended Workload |
| :--- | :--- | :--- | :--- |
| **NVIDIA L4 (24GB Ada Lovelace)** | ~5.46 CU/hr | **~457.8 Hours** | **Best All-Around Workload**: High-throughput streaming, FP8/BF16 mixed precision, CNN/UNet training. |
| **NVIDIA A100 PCIe (40GB)** | ~11.77 CU/hr | **~212.4 Hours** | Heavy convolutional models, large spatial receptive fields (1024x1024 crops). |
| **NVIDIA A100 SXM4 (80GB High-RAM)** | ~13.08 CU/hr | **~191.1 Hours** | Foundation models, Vision Transformers (ViT), Self-Supervised pretraining (DINO, MAE) with large batch size (>=64). |
| **NVIDIA V100 (16GB)** | ~5.08 CU/hr | **~492.1 Hours** | Baseline prototyping and light inference sweeps. |
| **Google TPU v5e** | ~14.50 CU/hr | **~172.4 Hours** | JAX / Flax distributed planetary feature modeling. |

---

## 2. Optimization Strategies

### A. Prefetching over High-Bandwidth Google Cloud Peering
Colab runtimes reside in Google Cloud data centers (`us-central1`, `us-west1`, `us-east4`), which enjoy direct 10–100 Gbps network peering with AWS US West (`us-west-2` where `s3://astrogeo-ard/` is hosted).
- Configure PyTorch DataLoader with `num_workers=4` and `pin_memory=True`.
- Network range requests complete in ~20–40 ms, fully saturating the GPU compute pipeline without GPU starvation.

### B. Mixed Precision Training (`torch.cuda.amp.autocast`)
Always enable Bfloat16 or Float16 mixed precision on A100/L4:
```python
scaler = torch.cuda.amp.GradScaler()

with torch.cuda.amp.autocast(dtype=torch.bfloat16):
    outputs = model(batch_tiles)
    loss = criterion(outputs, targets)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```
This cuts VRAM usage in half and doubles tensor core throughput on L4 and A100.

### C. Headless / Non-Interactive Runs via `colab-cli` & `papermill`
To run parameterized experiments without keeping a browser tab open:
```bash
python scripts/colab_runner.py --run notebooks/planetary_cog_streaming_colab.ipynb
```
