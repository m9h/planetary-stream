"""DINOv2 Self-Supervised Dense Patch Feature Extractor & Anomaly Scorer.

Leverages Meta's DINOv2 Vision Transformer (ViT) to extract dense patch-level
representations directly from streamed planetary tiles, enabling zero-shot
semantic clustering, vector search, and PatchCore nearest-neighbor anomaly detection.
"""

from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DINOv2PlanetaryExtractor:
    """Self-supervised feature extractor using DINOv2 ViT backbones."""

    def __init__(
        self,
        model_name: str = "dinov2_vits14",  # 'dinov2_vits14', 'dinov2_vitb14', 'dinov2_vitl14'
        device: Optional[torch.device] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.model = None
        self._init_model()

        # Coreset memory bank for PatchCore nearest-neighbor anomaly scoring
        self.memory_bank: Optional[torch.Tensor] = None

    def _init_model(self):
        """Load DINOv2 via torch.hub or initialize fallback ViT architecture."""
        try:
            print(f"[DINOv2] Loading {self.model_name} from torch.hub...")
            self.model = torch.hub.load("facebookresearch/dinov2", self.model_name)
            self.model = self.model.to(self.device).eval()
            self.embed_dim = self.model.embed_dim
            self.patch_size = self.model.patch_size
            print(f"✓ Initialized DINOv2 ({self.model_name}): Embed Dim = {self.embed_dim}, Patch Size = {self.patch_size}x{self.patch_size}")
        except Exception as e:
            print(f"[Warning] Failed to load remote DINOv2 ({e}). Falling back to local lightweight feature extractor.")
            self._init_fallback_extractor()

    def _init_fallback_extractor(self):
        """Lightweight local convolutional patch feature extractor when offline."""
        class FallbackPatchNet(nn.Module):
            def __init__(self, embed_dim=384):
                super().__init__()
                self.embed_dim = embed_dim
                self.patch_size = 14
                self.conv = nn.Sequential(
                    nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
                    nn.BatchNorm2d(64),
                    nn.GELU(),
                    nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
                    nn.BatchNorm2d(128),
                    nn.GELU(),
                    nn.Conv2d(128, embed_dim, kernel_size=3, stride=2, padding=1),
                    nn.AdaptiveAvgPool2d((36, 36)),  # 36x36 patches for 504x504
                )

            def forward_features(self, x):
                feats = self.conv(x)  # (B, C, 36, 36)
                b, c, h, w = feats.shape
                patch_tokens = feats.permute(0, 2, 3, 1).reshape(b, h * w, c)
                cls_token = torch.mean(patch_tokens, dim=1)
                return {"x_norm_clstoken": cls_token, "x_norm_patchtokens": patch_tokens}

        self.model = FallbackPatchNet().to(self.device).eval()
        self.embed_dim = 384
        self.patch_size = 14

    def preprocess_tile(self, tile_np: np.ndarray) -> torch.Tensor:
        """Prepare a 1-channel or multi-channel planetary tile for DINOv2.
        
        DINOv2 expects RGB inputs with spatial dimensions divisible by patch_size (14).
        512x512 is resized to 518x518 (37 x 14 = 518).
        """
        # Ensure 3-channel
        if tile_np.ndim == 2:
            tile_rgb = np.repeat(tile_np[np.newaxis, :, :], 3, axis=0)
        elif tile_np.ndim == 3 and tile_np.shape[0] == 1:
            tile_rgb = np.repeat(tile_np, 3, axis=0)
        else:
            tile_rgb = tile_np[:3]

        tensor = torch.from_numpy(tile_rgb).float().unsqueeze(0).to(self.device)

        # Standard ImageNet normalization expected by DINOv2
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        tensor = (tensor - mean) / std

        # Resize to 518x518 (multiple of 14)
        tensor = F.interpolate(tensor, size=(518, 518), mode="bilinear", align_corners=False)
        return tensor

    @torch.no_grad()
    def extract_features(self, tile_tensor: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Extract global scene token and dense spatial patch tokens."""
        if hasattr(self.model, "forward_features"):
            out = self.model.forward_features(tile_tensor)
            cls_token = out["x_norm_clstoken"]
            patch_tokens = out["x_norm_patchtokens"]
        else:
            # Standard torch.hub DINOv2 forward
            cls_token = self.model(tile_tensor)
            # Patch tokens via get_intermediate_layers
            layers = self.model.get_intermediate_layers(tile_tensor, n=1, return_class_token=True)
            patch_tokens, _ = layers[0]

        return {
            "cls_token": cls_token,      # (B, embed_dim) - global tile embedding
            "patch_tokens": patch_tokens, # (B, 37*37, embed_dim) - local patch embeddings
        }

    def build_memory_bank(self, normal_tiles_loader, max_patches: int = 5000):
        """Build coreset memory bank of natural background patches for nearest-neighbor anomaly scoring."""
        print(f"[DINOv2] Building baseline natural patch memory bank (target = {max_patches} patches)...")
        patches_list = []

        with torch.no_grad():
            for batch in normal_tiles_loader:
                tiles = batch[0] if isinstance(batch, (list, tuple)) else batch
                for i in range(tiles.shape[0]):
                    inp = self.preprocess_tile(tiles[i].cpu().numpy())
                    feats = self.extract_features(inp)
                    # Downsample patches per tile (e.g. 50 random patches)
                    pts = feats["patch_tokens"][0]  # (1369, D)
                    idx = torch.randperm(pts.shape[0])[:40]
                    patches_list.append(pts[idx])
                    if sum(p.shape[0] for p in patches_list) >= max_patches:
                        break
                if sum(p.shape[0] for p in patches_list) >= max_patches:
                    break

        all_patches = torch.cat(patches_list, dim=0)
        # Normalize for cosine similarity
        self.memory_bank = F.normalize(all_patches, p=2, dim=-1)
        print(f"✓ Memory bank built with {self.memory_bank.shape[0]} baseline natural patch vectors.")

    @torch.no_grad()
    def compute_patchcore_anomaly_score(self, tile_np: np.ndarray) -> Dict[str, Any]:
        """Compute nearest-neighbor distance anomaly map against natural terrain memory bank."""
        inp = self.preprocess_tile(tile_np)
        feats = self.extract_features(inp)
        query_patches = F.normalize(feats["patch_tokens"][0], p=2, dim=-1)  # (1369, D)

        if self.memory_bank is None:
            # Fallback self-similarity anomaly scoring
            centroid = torch.mean(query_patches, dim=0, keepdim=True)
            dists = 1.0 - torch.mm(query_patches, centroid.t()).squeeze()
        else:
            # Max cosine similarity to nearest neighbor in memory bank
            # Anomaly score = 1.0 - max_similarity (distance to closest normal patch)
            sim_matrix = torch.mm(query_patches, self.memory_bank.t())  # (1369, N_bank)
            max_sim, _ = torch.max(sim_matrix, dim=-1)
            dists = 1.0 - max_sim

        # Reshape to spatial grid 37x37
        patch_map = dists.view(37, 37).unsqueeze(0).unsqueeze(0)
        # Upsample to full 512x512 heatmap
        heatmap = F.interpolate(patch_map, size=(512, 512), mode="bicubic", align_corners=False)[0, 0]

        anomaly_score = float(torch.max(dists).cpu().item())
        mean_score = float(torch.mean(dists).cpu().item())

        return {
            "max_patch_anomaly": anomaly_score,
            "mean_patch_anomaly": mean_score,
            "cls_embedding": feats["cls_token"][0].cpu().numpy(),
            "heatmap": heatmap.cpu().numpy(),
        }
