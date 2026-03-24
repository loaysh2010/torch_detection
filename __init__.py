"""
torch_detection — Modular Object Detection with PyTorch / torchvision
=========================================================================
Supports five detection architectures:
    • Faster R-CNN  (ResNet50-FPN, ResNet50-FPN-v2, MobileNetV3-Large-FPN)
    • FCOS          (ResNet50-FPN)
    • RetinaNet     (ResNet50-FPN, ResNet50-FPN-v2)
    • SSD300        (VGG16)
    • SSDLite320    (MobileNetV3-Large)

Annotation formats:
    • COCO     — single annotations.json per split
    • YOLO     — one .txt per image  (class cx cy w h — normalized)
    • VOC      — one .xml per image  (Pascal VOC / ImageNet style)
    • abs_xywh — one .txt per image  (x_min y_min w h class_id — absolute pixels)

Modules:
    datasets    — Dataset classes for COCO, YOLO, VOC, and abs_xywh formats
    models      — Model factory to build / adapt any supported detector
    engine      — Training loop, validation, evaluation (mAP)
    inference   — Single-image, batch, and webcam inference
    utils       — Collation, config I/O, visualization helpers
"""

__version__ = "1.0.0"

from .models import build_model, list_available_models
from .datasets import (
    CocoDetectionDataset,
    YoloDetectionDataset,
    VocDetectionDataset,
    AbsXYWHDetectionDataset,
    DetectionAugmentation,
)
from .engine import train_one_epoch, evaluate
from .inference import detect_image, detect_batch, detect_webcam
from .utils import collate_fn, load_checkpoint, save_checkpoint

__all__ = [
    # Models
    "build_model",
    "list_available_models",
    # Datasets
    "CocoDetectionDataset",
    "YoloDetectionDataset",
    "VocDetectionDataset",
    "AbsXYWHDetectionDataset",
    "DetectionAugmentation",
    # Engine
    "train_one_epoch",
    "evaluate",
    # Inference
    "detect_image",
    "detect_batch",
    "detect_webcam",
    # Utils
    "collate_fn",
    "load_checkpoint",
    "save_checkpoint",
]
