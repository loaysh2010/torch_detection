"""
models.py — Model factory for torchvision object detection architectures
========================================================================

Supported architectures (model_name → description):
    ┌─────────────────────────────┬─────────────────────────────────────────┐
    │ fasterrcnn_resnet50_fpn     │ Faster R-CNN  — ResNet-50 + FPN         │
    │ fasterrcnn_resnet50_fpn_v2  │ Faster R-CNN  — ResNet-50 + FPN v2      │
    │ fasterrcnn_mobilenet_v3     │ Faster R-CNN  — MobileNetV3-Large + FPN │
    │ fcos_resnet50_fpn           │ FCOS          — ResNet-50 + FPN         │
    │ retinanet_resnet50_fpn      │ RetinaNet     — ResNet-50 + FPN         │
    │ retinanet_resnet50_fpn_v2   │ RetinaNet     — ResNet-50 + FPN v2      │
    │ ssd300                      │ SSD300        — VGG16                   │
    │ ssdlite320                  │ SSDLite320    — MobileNetV3-Large       │
    └─────────────────────────────┴─────────────────────────────────────────┘

All models follow the torchvision detection API:
    Training mode  → model(images, targets) → dict of losses
    Eval mode      → model(images)          → list of {boxes, labels, scores}

Usage:
    from torch_detection.models import build_model, list_available_models

    model = build_model("fasterrcnn_resnet50_fpn_v2", num_classes=5, pretrained=True)
    print(list_available_models())
"""

import torch.nn as nn
from functools import partial

# ── torchvision detection imports ──
from torchvision.models.detection import (
    # Faster R-CNN
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn_v2,
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    # FCOS
    fcos_resnet50_fpn,
    FCOS_ResNet50_FPN_Weights,
    # RetinaNet
    retinanet_resnet50_fpn,
    RetinaNet_ResNet50_FPN_Weights,
    retinanet_resnet50_fpn_v2,
    RetinaNet_ResNet50_FPN_V2_Weights,
    # SSD / SSDLite
    ssd300_vgg16,
    SSD300_VGG16_Weights,
    ssdlite320_mobilenet_v3_large,
    SSDLite320_MobileNet_V3_Large_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.ssd import SSDHead
from torchvision.models.detection.ssdlite import SSDLiteHead


# ─────────────────────────────────────────────────
#  Registry of all supported models
# ─────────────────────────────────────────────────
MODEL_REGISTRY = {
    # ─── Faster R-CNN ───
    "fasterrcnn_resnet50_fpn": {
        "family": "fasterrcnn",
        "display_name": "Faster R-CNN (ResNet50-FPN)",
        "builder": fasterrcnn_resnet50_fpn,
        "weights": FasterRCNN_ResNet50_FPN_Weights.COCO_V1,
    },
    "fasterrcnn_resnet50_fpn_v2": {
        "family": "fasterrcnn",
        "display_name": "Faster R-CNN (ResNet50-FPN v2)",
        "builder": fasterrcnn_resnet50_fpn_v2,
        "weights": FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1,
    },
    "fasterrcnn_mobilenet_v3": {
        "family": "fasterrcnn",
        "display_name": "Faster R-CNN (MobileNetV3-Large-FPN)",
        "builder": fasterrcnn_mobilenet_v3_large_fpn,
        "weights": FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1,
    },
    # ─── FCOS ───
    "fcos_resnet50_fpn": {
        "family": "fcos",
        "display_name": "FCOS (ResNet50-FPN)",
        "builder": fcos_resnet50_fpn,
        "weights": FCOS_ResNet50_FPN_Weights.COCO_V1,
    },
    # ─── RetinaNet ───
    "retinanet_resnet50_fpn": {
        "family": "retinanet",
        "display_name": "RetinaNet (ResNet50-FPN)",
        "builder": retinanet_resnet50_fpn,
        "weights": RetinaNet_ResNet50_FPN_Weights.COCO_V1,
    },
    "retinanet_resnet50_fpn_v2": {
        "family": "retinanet",
        "display_name": "RetinaNet (ResNet50-FPN v2)",
        "builder": retinanet_resnet50_fpn_v2,
        "weights": RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1,
    },
    # ─── SSD ───
    "ssd300": {
        "family": "ssd",
        "display_name": "SSD300 (VGG16)",
        "builder": ssd300_vgg16,
        "weights": SSD300_VGG16_Weights.COCO_V1,
    },
    # ─── SSDLite ───
    "ssdlite320": {
        "family": "ssdlite",
        "display_name": "SSDLite320 (MobileNetV3-Large)",
        "builder": ssdlite320_mobilenet_v3_large,
        "weights": SSDLite320_MobileNet_V3_Large_Weights.COCO_V1,
    },
}


def list_available_models() -> list:
    """Return a list of all supported model names."""
    return list(MODEL_REGISTRY.keys())


# ─────────────────────────────────────────────────
#  Head replacement helpers
# ─────────────────────────────────────────────────
def _replace_fasterrcnn_head(model, num_classes: int):
    """
    Replace the box predictor in Faster R-CNN for a new number of classes.
    Faster R-CNN uses a FastRCNNPredictor as its box_predictor.
    """
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)


def _replace_fcos_head(model, num_classes: int):
    """
    Replace the classification head in FCOS for a new number of classes.
    FCOS head has `classification_head.cls_logits` — a Conv2d layer.
    """
    # Get conv params from the existing cls_logits layer
    old_cls = model.head.classification_head.cls_logits
    in_channels = old_cls.in_channels
    num_anchors = old_cls.out_channels // model.head.classification_head.num_classes

    model.head.classification_head.num_classes = num_classes
    model.head.classification_head.cls_logits = nn.Conv2d(
        in_channels, num_anchors * num_classes, kernel_size=3, stride=1, padding=1
    )
    # Initialize with bias from the prior probability
    nn.init.normal_(model.head.classification_head.cls_logits.weight, std=0.01)
    nn.init.constant_(model.head.classification_head.cls_logits.bias, -2.0)


def _replace_retinanet_head(model, num_classes: int):
    """
    Replace the classification head in RetinaNet for a new number of classes.
    RetinaNet head has `classification_head.cls_logits` — a Conv2d layer.
    """
    old_cls = model.head.classification_head.cls_logits
    in_channels = old_cls.in_channels
    num_anchors = old_cls.out_channels // model.head.classification_head.num_classes

    model.head.classification_head.num_classes = num_classes
    model.head.classification_head.cls_logits = nn.Conv2d(
        in_channels, num_anchors * num_classes, kernel_size=3, stride=1, padding=1
    )
    nn.init.normal_(model.head.classification_head.cls_logits.weight, std=0.01)
    nn.init.constant_(model.head.classification_head.cls_logits.bias, -2.0)


def _replace_ssd_head(model, num_classes: int):
    """Replace the SSD classification + regression head."""
    in_channels = [
        cls.in_channels for cls in model.head.classification_head.module_list
    ]
    num_anchors = model.anchor_generator.num_anchors_per_location()
    model.head = SSDHead(in_channels, num_anchors, num_classes)


def _replace_ssdlite_head(model, num_classes: int):
    """Replace the SSDLite classification + regression head."""
    in_channels = [
        cls[0][0].in_channels for cls in model.head.classification_head.module_list
    ]
    num_anchors = model.anchor_generator.num_anchors_per_location()
    norm_layer = partial(nn.BatchNorm2d, eps=0.001, momentum=0.03)
    model.head = SSDLiteHead(in_channels, num_anchors, num_classes, norm_layer)


# Map each family to its head replacement function
_HEAD_REPLACER = {
    "fasterrcnn": _replace_fasterrcnn_head,
    "fcos": _replace_fcos_head,
    "retinanet": _replace_retinanet_head,
    "ssd": _replace_ssd_head,
    "ssdlite": _replace_ssdlite_head,
}


# ─────────────────────────────────────────────────
#  Public build function
# ─────────────────────────────────────────────────
def build_model(
    model_name: str,
    num_classes: int,
    pretrained: bool = True,
):
    """
    Build a detection model with a custom number of classes.

    The pretrained COCO weights are loaded first, then the classification
    head is replaced to match `num_classes`. This is the standard approach
    for fine-tuning detection models.

    Args:
        model_name  : one of list_available_models()
        num_classes : total classes **including** background
                      (e.g. 1 object class → num_classes = 2)
        pretrained  : whether to load COCO pretrained weights

    Returns:
        model        : nn.Module     — the detection model
        display_name : str           — human-readable model name
    """
    if model_name not in MODEL_REGISTRY:
        available = ", ".join(MODEL_REGISTRY.keys())
        raise ValueError(
            f"Unknown model: '{model_name}'. Available models: {available}"
        )

    entry = MODEL_REGISTRY[model_name]
    family = entry["family"]
    display_name = entry["display_name"]

    # ── Instantiate model ──
    weights = entry["weights"] if pretrained else None

    # Faster R-CNN has a special `num_classes` kwarg, but we always replace
    # the head manually for consistency across all architectures.
    model = entry["builder"](weights=weights)

    # ── Replace classification head ──
    # If using COCO pretrained weights and keeping 91 classes, skip head
    # replacement. Otherwise, replace head with random initialization.
    if not (pretrained and num_classes == 91):
        head_replacer = _HEAD_REPLACER[family]
        head_replacer(model, num_classes)

    # ── Print summary ──
    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  ✅ Built {display_name}")
    print(f"     Classes   : {num_classes} (incl. background)")
    print(f"     Pretrained: {pretrained}")
    print(f"     Params    : {total_params:,} total  |  {trainable:,} trainable")

    return model, display_name
