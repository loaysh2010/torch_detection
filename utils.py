"""
utils.py — Shared utilities for the detection framework
========================================================

Provides:
    • collate_fn          — DataLoader collation for detection
    • save_checkpoint     — save model + optimizer + scheduler + metadata
    • load_checkpoint     — load model from checkpoint (auto-rebuilds architecture)
    • load_model_weights  — load just the state_dict into an existing model
    • print_training_summary — formatted training configuration printout
"""

import os
import json
import torch
from datetime import datetime
from pathlib import Path


# ─────────────────────────────────────────────────
#  DataLoader collation
# ─────────────────────────────────────────────────
def collate_fn(batch):
    """
    Custom collate for detection: returns a tuple of
    (list_of_images, list_of_targets) rather than stacking tensors.
    """
    return tuple(zip(*batch))


# ─────────────────────────────────────────────────
#  Checkpoint save / load
# ─────────────────────────────────────────────────
def save_checkpoint(
    path: str,
    model,
    optimizer=None,
    scheduler=None,
    epoch: int = 0,
    best_mAP: float = 0.0,
    model_name: str = "",
    num_classes: int = 0,
    id2name: dict = None,
    extra: dict = None,
):
    """
    Save a training checkpoint.

    Args:
        path       : file path (e.g. 'output/checkpoint_epoch_10.pt')
        model      : nn.Module
        optimizer  : optional optimizer
        scheduler  : optional LR scheduler
        epoch      : current epoch
        best_mAP   : best mAP achieved so far
        model_name : string key used in build_model()
        num_classes: total classes (incl. background)
        id2name    : dict {int: str}
        extra      : any additional metadata dict to save
    """
    ckpt = {
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "best_mAP": best_mAP,
        "model_name": model_name,
        "num_classes": num_classes,
        "id2name": id2name or {},
        "timestamp": datetime.now().isoformat(),
    }
    if optimizer is not None:
        ckpt["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        ckpt["scheduler_state_dict"] = scheduler.state_dict()
    if extra is not None:
        ckpt["extra"] = extra

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(ckpt, path)
    print(f"  💾 Checkpoint saved → {path}")


def load_checkpoint(path: str, device=None):
    """
    Load a checkpoint and rebuild the model architecture.

    Args:
        path   : path to .pt checkpoint
        device : torch.device (default: auto)

    Returns:
        model : nn.Module (loaded with weights, on device)
        info  : dict with keys:
            epoch, best_mAP, model_name, num_classes, id2name,
            optimizer_state_dict (if present), scheduler_state_dict (if present)
    """
    from .models import build_model

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(path, map_location=device, weights_only=False)

    model_name = ckpt.get("model_name", "")
    num_classes = ckpt.get("num_classes", 91)

    # Build a fresh model identical to training (pretrained=True),
    # otherwise some models (like SSDLite) initialize with a different
    # backbone channel size (960 instead of 480).
    model, display_name = build_model(model_name, num_classes, pretrained=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    info = {
        "epoch": ckpt.get("epoch", 0),
        "best_mAP": ckpt.get("best_mAP", 0.0),
        "model_name": model_name,
        "display_name": display_name,
        "num_classes": num_classes,
        "id2name": ckpt.get("id2name", {}),
    }
    if "optimizer_state_dict" in ckpt:
        info["optimizer_state_dict"] = ckpt["optimizer_state_dict"]
    if "scheduler_state_dict" in ckpt:
        info["scheduler_state_dict"] = ckpt["scheduler_state_dict"]
    if "extra" in ckpt:
        info["extra"] = ckpt["extra"]

    print(f"  ✅ Loaded checkpoint from {path}")
    print(f"     Model: {display_name}  |  Classes: {num_classes}  |  Epoch: {info['epoch']}")
    return model, info


def load_model_weights(model, path: str, device=None):
    """
    Load just the state_dict from a checkpoint into an existing model.
    Handles both raw state_dicts and full checkpoint dicts.

    Args:
        model  : nn.Module (already constructed)
        path   : .pt checkpoint path
        device : torch.device

    Returns:
        model with loaded weights
    """
    if device is None:
        device = next(model.parameters()).device

    state_dict = torch.load(path, map_location=device, weights_only=True)

    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]

    model.load_state_dict(state_dict)
    print(f"  ✅ Weights loaded from {path}")
    return model


# ─────────────────────────────────────────────────
#  Training summary printer
# ─────────────────────────────────────────────────
def print_training_summary(
    config: dict,
    id2name: dict,
    num_classes: int,
    train_size: int,
    val_size: int,
    model_display_name: str,
):
    """Pretty-print the training configuration."""
    print("\n" + "=" * 62)
    print("   Detection Framework — Training Configuration")
    print("=" * 62)
    print(f"  Model          : {model_display_name}")
    print(f"  Pretrained     : {config.get('pretrained', True)}")
    print(f"  Num classes    : {num_classes} (incl. background)")
    classes = [id2name.get(i, "?") for i in range(1, num_classes)]
    print(f"  Classes        : {classes}")
    print(f"  Format         : {config.get('format', 'coco').upper()}")
    print(f"  Train images   : {train_size}")
    print(f"  Val images     : {val_size}")
    print(f"  Batch size     : {config.get('batch_size', 16)}")
    print(f"  Epochs         : {config.get('num_epochs', 50)}")
    print(f"  Learning rate  : {config.get('learning_rate', 0.001)}")
    print(f"  LR scheduler   : {config.get('lr_scheduler', 'multistep')}")
    print(f"  Augmentation   : {config.get('augment', True)}")
    print(f"  Output dir     : {config.get('output_dir', 'output')}")
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device         : {device_str}")
    if torch.cuda.is_available():
        print(f"  GPU            : {torch.cuda.get_device_name(0)}")
        mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  GPU Memory     : {mem:.1f} GB")
    print("=" * 62 + "\n")
