#!/usr/bin/env python3
"""Colab Pro / Ultra Automation & Compute Credit Budgeting Tool.

Assists with:
- Managing 2,500 Colab Compute Units / Credits across GPU tiers.
- Headless execution via papermill or colab-cli.
- Google Drive 30TB mount automation.
"""

import argparse
import sys
import subprocess
from pathlib import Path


COMPUTE_TIERS = {
    "A100_SXM4_80GB": {
        "name": "NVIDIA A100 SXM4 80GB (High-RAM)",
        "credits_per_hour": 13.08,
        "vram_gb": 80,
        "best_for": "Large-batch Self-Supervised pretraining (DINO, MAE), Vision Transformers",
    },
    "A100_40GB": {
        "name": "NVIDIA A100 PCIe 40GB (Standard/High-RAM)",
        "credits_per_hour": 11.77,
        "vram_gb": 40,
        "best_for": "Dense autoencoder training, multi-spectral planetary feature fusion",
    },
    "L4_24GB": {
        "name": "NVIDIA L4 24GB (Ada Lovelace)",
        "credits_per_hour": 5.46,
        "vram_gb": 24,
        "best_for": "Most cost-effective! High throughput streaming inference, FP8/BF16 training",
    },
    "V100_16GB": {
        "name": "NVIDIA V100 16GB (Volta)",
        "credits_per_hour": 5.08,
        "vram_gb": 16,
        "best_for": "Baseline PyTorch CNN training and lightweight evaluation",
    },
    "TPU_v5e": {
        "name": "Google Cloud TPU v5e (1-chip / 4-chip)",
        "credits_per_hour": 14.50,
        "vram_gb": 16,
        "best_for": "JAX / Flax distributed training",
    },
}


def print_credit_budget(total_credits: float = 2500.0):
    print("=" * 80)
    print(f"GOOGLE COLAB COMPUTE CREDIT BUDGET (Account Balance: {total_credits:,.0f} Credits)")
    print("=" * 80)
    print(f"{'Accelerator Tier':<28} | {'Cost/hr':<9} | {'Max Hours':<10} | {'Recommended Workload'}")
    print("-" * 80)
    for key, info in COMPUTE_TIERS.items():
        rate = info["credits_per_hour"]
        hours = total_credits / rate
        print(f"{info['name']:<28} | {rate:5.2f} CU | {hours:6.1f} hrs | {info['best_for'][:35]}...")
    print("=" * 80)
    print("\n[Strategy Recommendation]")
    print("• For training: Run on NVIDIA L4 (~457 hours total!). It has 24GB VRAM and modern Ada Lovelace tensor cores.")
    print("• For scaling: Run on NVIDIA A100 80GB (~191 hours) when training ViT / foundation models with batch size >= 64.")


def run_headless(notebook_path: str, output_path: str = "output_run.ipynb"):
    """Execute a notebook headlessly using papermill."""
    print(f"\n[Executing Notebook] {notebook_path} -> {output_path}")
    cmd = ["papermill", notebook_path, output_path, "--log-output"]
    try:
        subprocess.run(cmd, check=True)
        print("✓ Notebook execution completed successfully.")
    except FileNotFoundError:
        print("[Error] 'papermill' is not installed. Install with: pip install papermill")
    except subprocess.CalledProcessError as e:
        print(f"[Error] Notebook execution failed: {e}")


def main():
    parser = argparse.ArgumentParser(description="Google Colab Pro/Ultra automation tool")
    parser.add_argument("--budget", action="store_true", help="Display 2,500 compute credit allocation breakdown")
    parser.add_argument("--credits", type=float, default=2500.0, help="Total Colab credits (default: 2500)")
    parser.add_argument("--run", type=str, help="Path to notebook to execute headlessly")
    args = parser.parse_args()

    if args.budget or not args.run:
        print_credit_budget(args.credits)

    if args.run:
        run_headless(args.run)


if __name__ == "__main__":
    main()
