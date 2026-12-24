"""Step 2 - Extract features with frozen pre-trained backbones and cache them.

Each backbone runs ONCE over all images; features are saved to
<base folder>/outputs/features/<backbone>.npz and reused by every classifier.

Usage:
    python extract_features.py                    # all backbones in config.BACKBONES
    python extract_features.py --backbones vit_b_16
    python extract_features.py --force            # re-extract even if cached

Pre-trained weights download automatically on first run (internet needed once).
"""
import os

# Let unsupported ops fall back to CPU on Apple Silicon instead of crashing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from tqdm import tqdm

import config


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")      # Apple Silicon GPU (M1 Pro)
    if torch.cuda.is_available():
        return torch.device("cuda")     # external GPU fallback (e.g. Colab)
    return torch.device("cpu")


def build_backbone(name: str):
    """Return (frozen model with the classification head removed, preprocessing)."""
    if name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        model = models.resnet50(weights=weights)
        model.fc = nn.Identity()                    # 2048-d global-average-pooled
    elif name == "densenet121":
        weights = models.DenseNet121_Weights.IMAGENET1K_V1
        model = models.densenet121(weights=weights)
        model.classifier = nn.Identity()            # 1024-d
    elif name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        model = models.efficientnet_b0(weights=weights)
        model.classifier = nn.Identity()            # 1280-d
    elif name == "vit_b_16":
        weights = models.ViT_B_16_Weights.IMAGENET1K_V1
        model = models.vit_b_16(weights=weights)
        model.heads = nn.Identity()                 # 768-d CLS token
    else:
        raise ValueError(f"Unknown backbone: {name}")

    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    # Official preprocessing for these weights: resize, centre-crop to 224, ImageNet normalise.
    return model, weights.transforms()


class ImageDataset(Dataset):
    def __init__(self, paths, transform):
        self.paths = list(paths)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")  # respect phone rotation
            return self.transform(img)


@torch.inference_mode()
def extract(name: str, df: pd.DataFrame, device: torch.device) -> tuple[np.ndarray, float]:
    model, transform = build_backbone(name)
    model.to(device)
    loader = DataLoader(ImageDataset(df["path"], transform), batch_size=config.BATCH_SIZE,
                        shuffle=False, num_workers=config.NUM_WORKERS)

    chunks = []
    start = time.perf_counter()
    for batch in tqdm(loader, desc=name, unit="batch"):
        out = model(batch.to(device))
        chunks.append(out.float().cpu().numpy())    # .cpu() also waits for the GPU
    seconds = time.perf_counter() - start
    return np.concatenate(chunks, axis=0), seconds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbones", nargs="+", default=config.BACKBONES)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config.require_output_dir()

    if not config.SPLITS_CSV.exists():
        raise FileNotFoundError("Run prepare_data.py first.")
    df = pd.read_csv(config.SPLITS_CSV)

    device = get_device()
    print(f"Device: {device} | images: {len(df)}")
    config.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    timing_path = config.FEATURES_DIR / "extraction_times.json"
    timings = json.loads(timing_path.read_text()) if timing_path.exists() else {}

    for name in args.backbones:
        out_path = config.FEATURES_DIR / f"{name}.npz"
        if out_path.exists() and not args.force:
            print(f"{name}: cached at {out_path}, skipping (use --force to redo)")
            continue

        feats, seconds = extract(name, df, device)
        np.savez_compressed(
            out_path,
            features=feats.astype(np.float32),
            paths=df["path"].to_numpy(dtype=str),
            labels=df["label"].to_numpy(dtype=str),
            splits=df["split"].to_numpy(dtype=str),
        )
        timings[name] = {
            "device": str(device),
            "total_seconds": round(seconds, 2),
            "ms_per_image": round(1000 * seconds / len(df), 2),
            "feature_dim": int(feats.shape[1]),
        }
        timing_path.write_text(json.dumps(timings, indent=2))
        print(f"{name}: {feats.shape} in {seconds:.1f}s -> {out_path}")

        del feats
        if device.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
