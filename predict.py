"""
predict.py — Main inference entry point for the Detection Framework
=====================================================================

Usage examples:
    # Detect on a single image
    python -m torch_detection.predict \\
        --checkpoint output/best_model.pt \\
        --source photo.jpg \\
        --save_path result.jpg

    # Detect on an entire folder
    python -m torch_detection.predict \\
        --checkpoint output/best_model.pt \\
        --source ./test_images/ \\
        --output_dir ./detections/

    # Live webcam detection
    python -m torch_detection.predict \\
        --checkpoint output/best_model.pt \\
        --webcam --camera_id 0

    # Use COCO pretrained model (no fine-tuning checkpoint needed)
    python -m torch_detection.predict \\
        --model fasterrcnn_resnet50_fpn_v2 \\
        --coco_pretrained \\
        --source photo.jpg --save_path result.jpg
"""

import os
os.environ["QT_API"] = "GTK"
os.environ["QT_QPA_PLATFORM"] = "xcb"

import argparse
import torch
from pathlib import Path

from .models import build_model, list_available_models
from .inference import detect_image, detect_batch, detect_webcam
from .utils import load_checkpoint


# COCO class names  (91 classes, 0 = background)
COCO_ID2NAME = {
    0: "__background__", 1: "person", 2: "bicycle", 3: "car", 4: "motorcycle",
    5: "airplane", 6: "bus", 7: "train", 8: "truck", 9: "boat",
    10: "traffic light", 11: "fire hydrant", 13: "stop sign", 14: "parking meter",
    15: "bench", 16: "bird", 17: "cat", 18: "dog", 19: "horse",
    20: "sheep", 21: "cow", 22: "elephant", 23: "bear", 24: "zebra",
    25: "giraffe", 27: "backpack", 28: "umbrella", 31: "handbag",
    32: "tie", 33: "suitcase", 34: "frisbee", 35: "skis",
    36: "snowboard", 37: "sports ball", 38: "kite", 39: "baseball bat",
    40: "baseball glove", 41: "skateboard", 42: "surfboard",
    43: "tennis racket", 44: "bottle", 46: "wine glass", 47: "cup",
    48: "fork", 49: "knife", 50: "spoon", 51: "bowl", 52: "banana",
    53: "apple", 54: "sandwich", 55: "orange", 56: "broccoli",
    57: "carrot", 58: "hot dog", 59: "pizza", 60: "donut", 61: "cake",
    62: "chair", 63: "couch", 64: "potted plant", 65: "bed",
    67: "dining table", 70: "toilet", 72: "tv", 73: "laptop",
    74: "mouse", 75: "remote", 76: "keyboard", 77: "cell phone",
    78: "microwave", 79: "oven", 80: "toaster", 81: "sink",
    82: "refrigerator", 84: "book", 85: "clock", 86: "vase",
    87: "scissors", 88: "teddy bear", 89: "hair drier", 90: "toothbrush",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Detection Framework — Inference / Prediction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ── Source ──
    group_src = parser.add_mutually_exclusive_group()
    group_src.add_argument("--source", type=str, help="Image path or directory of images")
    group_src.add_argument("--webcam", action="store_true", help="Use webcam for live detection")

    # ── Model loading ──
    parser.add_argument("--checkpoint", type=str, help="Path to .pt checkpoint")
    parser.add_argument(
        "--model", type=str, choices=list_available_models(),
        help="Model name (required if using --coco_pretrained)",
    )
    parser.add_argument(
        "--coco_pretrained", action="store_true",
        help="Use COCO pretrained model directly (no custom checkpoint)",
    )

    # ── Detection params ──
    parser.add_argument("--score_threshold", type=float, default=0.5)
    parser.add_argument("--nms_threshold", type=float, default=0.45)
    parser.add_argument("--camera_id", type=int, default=0)

    # ── Output ──
    parser.add_argument("--save_path", type=str, help="Save path for single image")
    parser.add_argument("--output_dir", type=str, help="Output dir for batch detection")
    parser.add_argument("--show", action="store_true", help="Display the result")

    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ─── Load model ───
    if args.coco_pretrained:
        if not args.model:
            args.model = "fasterrcnn_resnet50_fpn_v2"
            print(f"  ℹ No model specified, using default: {args.model}")
        model, display_name = build_model(args.model, num_classes=91, pretrained=True)
        model.to(device)
        id2name = COCO_ID2NAME
        print(f"  Using COCO-pretrained {display_name}\n")

    elif args.checkpoint:
        model, info = load_checkpoint(args.checkpoint, device)
        id2name = info["id2name"]
        # Convert string keys back to int if needed (JSON serialisation artifact)
        id2name = {int(k): v for k, v in id2name.items()}
        print()

    else:
        print("❌ Provide either --checkpoint or --coco_pretrained")
        return

    model.eval()

    # ─── Detect ───
    if args.webcam:
        detect_webcam(
            model, id2name, device,
            camera_id=args.camera_id,
            score_threshold=args.score_threshold,
            nms_threshold=args.nms_threshold,
        )

    elif args.source:
        source_path = Path(args.source)

        if source_path.is_dir():
            # Batch detection
            detect_batch(
                model, source_path, id2name, device,
                score_threshold=args.score_threshold,
                nms_threshold=args.nms_threshold,
                output_dir=args.output_dir,
            )

        elif source_path.is_file():
            # Single image
            dets, vis_image = detect_image(
                model, source_path, id2name, device,
                score_threshold=args.score_threshold,
                nms_threshold=args.nms_threshold,
                save_path=args.save_path,
                show=args.show,
            )
            # Print detections
            print(f"\n  📋 Detections ({len(dets['boxes'])}):")
            for box, score, name in zip(dets["boxes"], dets["scores"], dets["names"]):
                x1, y1, x2, y2 = box
                print(f"     {name:15s}  conf={score:.3f}  "
                      f"box=[{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]")

        else:
            print(f"❌ Source not found: {args.source}")
    else:
        print("❌ Provide --source <image/dir> or --webcam")


if __name__ == "__main__":
    main()
