"""
inference.py — Inference utilities for object detection
========================================================

Provides three inference modes:
    1. detect_image   — run on a single image file or PIL image
    2. detect_batch   — run on a directory / list of images
    3. detect_webcam  — live webcam detection with OpenCV

Each function returns detections as a list of dicts:
    {
        "boxes"  : ndarray (N, 4)  — (x1, y1, x2, y2)
        "scores" : ndarray (N,)
        "labels" : ndarray (N,)      — numeric class ids
        "names"  : list[str]         — class name per detection
    }

Usage:
    from torch_detection.inference import detect_image, detect_webcam
    from torch_detection.models import build_model
    from torch_detection.utils import load_checkpoint

    model, info = load_checkpoint("output/best_model.pt")
    dets = detect_image(model, "photo.jpg", info["id2name"])
"""

import torch
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import torchvision.transforms.functional as F
from torchvision.ops import nms


# ────────────────────────────────────────────
#  Core detection function
# ────────────────────────────────────────────
@torch.no_grad()
def _run_inference(model, image_tensor, device, score_threshold, nms_threshold, id2name):
    """
    Run model inference on a single image tensor.

    Args:
        image_tensor  : Tensor [3, H, W]  (float32 in [0, 1])
        device        : torch.device
        score_threshold : minimum confidence
        nms_threshold   : NMS IoU overlap threshold
        id2name       : dict {int: str}  — class id → name mapping

    Returns:
        dict with keys: boxes, scores, labels, names
    """
    model.eval()
    input_batch = [image_tensor.to(device)]
    outputs = model(input_batch)[0]

    pred_boxes = outputs["boxes"].cpu()
    pred_scores = outputs["scores"].cpu()
    pred_labels = outputs["labels"].cpu()

    # Score filter
    keep = pred_scores > score_threshold
    pred_boxes = pred_boxes[keep]
    pred_scores = pred_scores[keep]
    pred_labels = pred_labels[keep]

    # NMS
    if len(pred_boxes) > 0:
        nms_keep = nms(pred_boxes, pred_scores, iou_threshold=nms_threshold)
        pred_boxes = pred_boxes[nms_keep]
        pred_scores = pred_scores[nms_keep]
        pred_labels = pred_labels[nms_keep]

    boxes = pred_boxes.numpy()
    scores = pred_scores.numpy()
    labels = pred_labels.numpy()
    names = [id2name.get(int(l), f"class_{l}") for l in labels]

    return {
        "boxes": boxes,
        "scores": scores,
        "labels": labels,
        "names": names,
    }


# ────────────────────────────────────────────
#  Visualization helper
# ────────────────────────────────────────────
_COLORS = [
    "#FF3838", "#FF9D97", "#FF701F", "#FFB21D", "#CFD231",
    "#48F90A", "#92CC17", "#3DDB86", "#1A9334", "#00D4BB",
    "#2C99A8", "#00C2FF", "#344593", "#6473FF", "#0018EC",
    "#8438FF", "#520085", "#CB38FF", "#FF95C8", "#FF37C7",
]


def draw_detections(image, detections, line_width=3):
    """
    Draw bounding boxes and labels on a PIL Image (in-place).

    Args:
        image      : PIL.Image (RGB)
        detections : dict from _run_inference
        line_width : box border width

    Returns:
        image : PIL.Image with drawn boxes
    """
    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except (OSError, IOError):
        font = ImageFont.load_default()

    for box, score, name in zip(
        detections["boxes"], detections["scores"], detections["names"]
    ):
        x1, y1, x2, y2 = box
        label_id = detections["labels"][
            list(detections["names"]).index(name)
        ] if isinstance(detections["labels"], np.ndarray) else 0
        color = _COLORS[int(label_id) % len(_COLORS)]

        # Draw box
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)

        # Label background
        text = f"{name}: {score:.2f}"
        bbox = font.getbbox(text)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        draw.rectangle(
            [x1, y1 - text_h - 6, x1 + text_w + 6, y1],
            fill=color,
        )
        draw.text((x1 + 3, y1 - text_h - 4), text, fill="white", font=font)

    return image


# ────────────────────────────────────────────
#  1.  Single-image detection
# ────────────────────────────────────────────
def detect_image(
    model,
    image_source,
    id2name: dict,
    device=None,
    score_threshold: float = 0.5,
    nms_threshold: float = 0.45,
    save_path: str = None,
    show: bool = False,
):
    """
    Run detection on a single image.

    Args:
        model         : detection model (nn.Module), already on device
        image_source  : str/Path to image *or* PIL.Image
        id2name       : dict {int: str}  mapping class id → name
        device        : torch.device  (auto-detected from model if None)
        score_threshold : min confidence
        nms_threshold   : NMS IoU threshold
        save_path     : optional path to save visualised image
        show          : if True, display the image

    Returns:
        detections : dict  {boxes, scores, labels, names}
        image      : PIL.Image with drawn boxes
    """
    if device is None:
        device = next(model.parameters()).device

    if isinstance(image_source, (str, Path)):
        image = Image.open(image_source).convert("RGB")
    else:
        image = image_source.convert("RGB")

    image_tensor = F.to_tensor(image)

    detections = _run_inference(
        model, image_tensor, device, score_threshold, nms_threshold, id2name
    )

    vis_image = image.copy()
    draw_detections(vis_image, detections)

    if save_path:
        vis_image.save(save_path)
        print(f"  💾 Saved detection result to {save_path}")

    if show:
        vis_image.show()

    return detections, vis_image


# ────────────────────────────────────────────
#  2.  Batch detection (directory of images)
# ────────────────────────────────────────────
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def detect_batch(
    model,
    source,
    id2name: dict,
    device=None,
    score_threshold: float = 0.5,
    nms_threshold: float = 0.45,
    output_dir: str = None,
):
    """
    Run detection on a directory of images or a list of paths.

    Args:
        model      : detection model
        source     : str/Path to a dir *or* list of image paths
        id2name    : class mapping
        device     : torch.device
        score_threshold, nms_threshold : thresholds for post-processing
        output_dir : if given, save visualised images here

    Returns:
        results : list of (image_path, detections_dict)
    """
    if device is None:
        device = next(model.parameters()).device

    if isinstance(source, (str, Path)):
        source = Path(source)
        image_paths = sorted(
            f for f in source.iterdir()
            if f.suffix.lower() in IMAGE_EXTENSIONS
        )
    else:
        image_paths = [Path(p) for p in source]

    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    results = []
    from tqdm import tqdm

    for img_path in tqdm(image_paths, desc="Detecting"):
        save_path = str(Path(output_dir) / img_path.name) if output_dir else None
        dets, _ = detect_image(
            model, img_path, id2name, device,
            score_threshold, nms_threshold, save_path=save_path,
        )
        results.append((str(img_path), dets))

    print(f"  ✅ Processed {len(results)} images.")
    return results


# ────────────────────────────────────────────
#  3.  Webcam / video detection
# ────────────────────────────────────────────
def detect_webcam(
    model,
    id2name: dict,
    device=None,
    camera_id: int = 0,
    score_threshold: float = 0.5,
    nms_threshold: float = 0.45,
    window_name: str = "Live Detection",
):
    """
    Run live detection from a webcam using OpenCV.

    Press 'q' to quit.
    """
    import os
    import time
    import torchvision.transforms as T

    # Set display backend explicitly for Linux (must be BEFORE importing cv2)
    os.environ["QT_API"] = "GTK"
    os.environ["QT_QPA_PLATFORM"] = "xcb"

    import cv2

    if device is None:
        device = next(model.parameters()).device

    model.eval()
    cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        print(f"❌ Could not open camera {camera_id}")
        return

    print(f"📹 Webcam stream started (camera {camera_id}). Press 'q' to quit.")

    transform = T.Compose([T.ToTensor()])
    prev_time = 0

    # Build colour LUT for OpenCV (BGR)
    colors_bgr = []
    for hex_c in _COLORS:
        r = int(hex_c[1:3], 16)
        g = int(hex_c[3:5], 16)
        b = int(hex_c[5:7], 16)
        colors_bgr.append((b, g, r))

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        current_time = time.time()

        # BGR → RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Exact transform from your working script
        input_tensor = transform(rgb_frame).unsqueeze(0).to(device)

        # 5. Perform detection
        with torch.no_grad():
            predictions = model(input_tensor)[0]

        pred_boxes = predictions["boxes"].cpu()
        pred_scores = predictions["scores"].cpu()
        pred_labels = predictions["labels"].cpu()

        # Score filter
        keep = pred_scores > score_threshold
        pred_boxes = pred_boxes[keep]
        pred_scores = pred_scores[keep]
        pred_labels = pred_labels[keep]

        # NMS
        if len(pred_boxes) > 0:
            nms_keep = nms(pred_boxes, pred_scores, iou_threshold=nms_threshold)
            pred_boxes = pred_boxes[nms_keep]
            pred_scores = pred_scores[nms_keep]
            pred_labels = pred_labels[nms_keep]

        boxes = pred_boxes.numpy()
        scores = pred_scores.numpy()
        labels = pred_labels.numpy()

        # 6. Draw bounding boxes
        for box, score, label in zip(boxes, scores, labels):
            x_min, y_min, x_max, y_max = map(int, box)
            
            # Map index to class name
            name = id2name.get(int(label), f"class_{label}")
            color = colors_bgr[int(label) % len(colors_bgr)]

            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)

            text = f"{name}: {score:.2f}"
            (tw, th), baseline = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(
                frame, (x_min, y_min - th - baseline - 4), (x_min + tw + 4, y_min), color, -1
            )
            cv2.putText(
                frame, text, (x_min + 2, y_min - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
            )

        # FPS calculation
        fps = 1.0 / (current_time - prev_time) if prev_time else 0
        prev_time = current_time
        cv2.putText(
            frame, f"FPS: {fps:.1f}", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2,
        )

        cv2.imshow(window_name, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("📹 Webcam stream stopped.")
