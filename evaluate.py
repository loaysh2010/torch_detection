"""
evaluate.py — Standalone evaluation script for trained torch_detection models
===============================================================================

Loads a trained checkpoint, runs it on a validation split, and prints a full
detection metrics report:
    - mAP@0.5  (mean Average Precision)
    - Per-class AP, Precision, Recall, F1
    - Macro-averaged Precision, Recall, F1

Usage examples:
    # Evaluate on a COCO-format dataset
    python -m torch_detection.evaluate \\
        --checkpoint output/fasterrcnn_resnet50_fpn_v2_best_model.pt \\
        --dataset_path ./my_dataset --format coco

    # Evaluate on a YOLO-format dataset with custom thresholds
    python -m torch_detection.evaluate \\
        --checkpoint output/ssdlite320_best_model.pt \\
        --dataset_path ./my_dataset --format yolo \\
        --score_threshold 0.4 --iou_threshold 0.5

    # Evaluate on a Pascal VOC dataset
    python -m torch_detection.evaluate \\
        --checkpoint output/fcos_best_model.pt \\
        --dataset_path ./my_voc_dataset --format voc

    # Evaluate on WiderFace / abs_xywh dataset
    python -m torch_detection.evaluate \\
        --checkpoint output/ssdlite320_best_model.pt \\
        --dataset_path ./DATA/WiderFace --format abs_xywh \\
        --labels_dir Annotation --class_names face \\
        --save_json output/eval_results.json
"""

import os
import json
import argparse
import torch
from torch.utils.data import DataLoader

from .utils import load_checkpoint, collate_fn
from .engine import evaluate
from .datasets import (
    CocoDetectionDataset,
    YoloDetectionDataset,
    VocDetectionDataset,
    AbsXYWHDetectionDataset,
    DetectionAugmentation,
    load_yolo_config,
    load_coco_class_names,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained torch_detection checkpoint",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # -- Checkpoint --
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the trained model checkpoint (.pt file)",
    )

    # -- Dataset --
    g = parser.add_argument_group("Dataset")
    g.add_argument(
        "--dataset_path",
        type=str,
        required=True,
        help="Root path to the dataset",
    )
    g.add_argument(
        "--format",
        type=str,
        default="coco",
        choices=["coco", "yolo", "voc", "abs_xywh"],
        help="Annotation format (default: coco)",
    )
    g.add_argument("--val_dir", type=str, default="val", help="Validation split folder")
    g.add_argument(
        "--images_dir", type=str, default="images", help="Images folder name"
    )
    g.add_argument(
        "--labels_dir",
        type=str,
        default="labels",
        help="Labels folder (YOLO/VOC/abs_xywh)",
    )
    g.add_argument(
        "--annotations_file",
        type=str,
        default="annotations.json",
        help="COCO annotation filename",
    )
    g.add_argument(
        "--data_yaml", type=str, default="data.yaml", help="YOLO data.yaml path"
    )
    g.add_argument(
        "--class_names",
        type=str,
        nargs="+",
        default=None,
        help="Class names (required for abs_xywh)",
    )

    # -- Inference settings --
    g2 = parser.add_argument_group("Inference")
    g2.add_argument(
        "--score_threshold",
        type=float,
        default=0.5,
        help="Minimum detection confidence (default: 0.5)",
    )
    g2.add_argument(
        "--iou_threshold",
        type=float,
        default=0.5,
        help="IoU threshold for TP matching (default: 0.5)",
    )
    g2.add_argument(
        "--nms_threshold",
        type=float,
        default=0.5,
        help="NMS IoU threshold (default: 0.5)",
    )
    g2.add_argument(
        "--batch_size", type=int, default=4, help="DataLoader batch size (default: 4)"
    )
    g2.add_argument(
        "--num_workers", type=int, default=1, help="DataLoader workers (default: 1)"
    )

    # -- Output --
    g3 = parser.add_argument_group("Output")
    g3.add_argument(
        "--save_json",
        type=str,
        default=None,
        help="Optional: save the evaluation results to a JSON file",
    )

    return parser.parse_args()


def print_metrics_table(mAP, class_aps, metrics, id2name):
    """Pretty-print the full evaluation results table."""
    w = 62
    print("\n" + "=" * w)
    print("  EVALUATION RESULTS")
    print("=" * w)
    print(f"  {'Metric':<20}  {'Value':>10}")
    print(f"  {'-' * 20}  {'-' * 10}")
    print(f"  {'mAP@0.5':<20}  {mAP:>10.4f}")
    print(f"  {'Mean Precision':<20}  {metrics['mean_precision']:>10.4f}")
    print(f"  {'Mean Recall':<20}  {metrics['mean_recall']:>10.4f}")
    print(f"  {'Mean F1-Score':<20}  {metrics['mean_f1']:>10.4f}")
    print("=" * w)
    print(f"\n  {'Class':<16} {'AP':>8} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print(f"  {'-' * 16} {'-' * 8} {'-' * 10} {'-' * 8} {'-' * 8}")

    for cls_id in sorted(class_aps.keys()):
        name = id2name.get(cls_id, f"class_{cls_id}")
        ap = class_aps[cls_id]
        prec = metrics["precision"].get(cls_id, 0.0)
        rec = metrics["recall"].get(cls_id, 0.0)
        f1 = metrics["f1"].get(cls_id, 0.0)
        print(f"  {name:<16} {ap:>8.4f} {prec:>10.4f} {rec:>8.4f} {f1:>8.4f}")

    print("=" * w + "\n")


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    # ── Load model from checkpoint ──
    print(f"\nLoading checkpoint: {args.checkpoint}")
    model, info = load_checkpoint(args.checkpoint, device=device)
    id2name = info.get("id2name", {})
    model.eval()

    # ── Build validation dataset ──
    print(f"\nLoading '{args.format}' dataset from: {args.dataset_path}")
    val_aug = DetectionAugmentation(train=False)

    if args.format == "coco":
        val_img_dir = os.path.join(args.dataset_path, args.val_dir, args.images_dir)
        val_ann = os.path.join(args.dataset_path, args.val_dir, args.annotations_file)
        assert os.path.exists(val_img_dir), f"Val images not found: {val_img_dir}"
        assert os.path.exists(val_ann), f"Val annotations not found: {val_ann}"

        val_dataset = CocoDetectionDataset(val_img_dir, val_ann, augmentation=val_aug)
        if not id2name:
            class_names = load_coco_class_names(val_ann)
            id2name = {0: "__background__"}
            for i, n in enumerate(class_names):
                id2name[i + 1] = n

    elif args.format == "yolo":
        val_img_dir = os.path.join(args.dataset_path, args.val_dir, args.images_dir)
        val_lbl_dir = os.path.join(args.dataset_path, args.val_dir, args.labels_dir)
        yaml_path = os.path.join(args.dataset_path, args.data_yaml)
        assert os.path.exists(val_img_dir), f"Val images not found: {val_img_dir}"
        assert os.path.exists(val_lbl_dir), f"Val labels not found: {val_lbl_dir}"

        class_names = args.class_names or load_yolo_config(yaml_path)
        val_dataset = YoloDetectionDataset(
            val_img_dir, val_lbl_dir, class_names, augmentation=val_aug
        )
        if not id2name:
            id2name = {
                0: "__background__",
                **{i + 1: n for i, n in enumerate(class_names)},
            }

    elif args.format == "voc":
        val_img_dir = os.path.join(args.dataset_path, args.val_dir, args.images_dir)
        val_ann_dir = os.path.join(args.dataset_path, args.val_dir, args.labels_dir)
        assert os.path.exists(val_img_dir), f"Val images not found: {val_img_dir}"
        assert os.path.exists(val_ann_dir), f"Val annotations not found: {val_ann_dir}"

        val_dataset = VocDetectionDataset(
            val_img_dir, val_ann_dir, class_names=args.class_names, augmentation=val_aug
        )
        if not id2name:
            id2name = val_dataset.id2name

    elif args.format == "abs_xywh":
        val_img_dir = os.path.join(args.dataset_path, args.val_dir, args.images_dir)
        val_lbl_dir = os.path.join(args.dataset_path, args.val_dir, args.labels_dir)
        assert os.path.exists(val_img_dir), f"Val images not found: {val_img_dir}"
        assert os.path.exists(val_lbl_dir), f"Val labels not found: {val_lbl_dir}"
        assert args.class_names, "ERROR: --class_names is required for abs_xywh format"

        val_dataset = AbsXYWHDetectionDataset(
            val_img_dir, val_lbl_dir, args.class_names, augmentation=val_aug
        )
        if not id2name:
            id2name = val_dataset.id2name

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # ── Run evaluation ──
    print(f"\nRunning evaluation on {len(val_dataset)} images...")
    print(f"  score_threshold = {args.score_threshold}")
    print(f"  iou_threshold   = {args.iou_threshold}")
    print(f"  nms_threshold   = {args.nms_threshold}\n")

    mAP, class_aps, metrics = evaluate(
        model,
        val_loader,
        device,
        iou_threshold=args.iou_threshold,
        score_threshold=args.score_threshold,
        nms_threshold=args.nms_threshold,
    )

    # ── Print results ──
    print_metrics_table(mAP, class_aps, metrics, id2name)

    # ── Optionally save to JSON ──
    if args.save_json:
        results = {
            "checkpoint": args.checkpoint,
            "dataset_path": args.dataset_path,
            "format": args.format,
            "score_threshold": args.score_threshold,
            "iou_threshold": args.iou_threshold,
            "nms_threshold": args.nms_threshold,
            "num_images": len(val_dataset),
            "mAP": mAP,
            "mean_precision": metrics["mean_precision"],
            "mean_recall": metrics["mean_recall"],
            "mean_f1": metrics["mean_f1"],
            "per_class": {
                id2name.get(cls_id, f"class_{cls_id}"): {
                    "AP": class_aps[cls_id],
                    "precision": metrics["precision"].get(cls_id, 0.0),
                    "recall": metrics["recall"].get(cls_id, 0.0),
                    "f1": metrics["f1"].get(cls_id, 0.0),
                }
                for cls_id in sorted(class_aps.keys())
            },
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.save_json)), exist_ok=True)
        with open(args.save_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  Results saved to: {args.save_json}\n")


if __name__ == "__main__":
    main()
