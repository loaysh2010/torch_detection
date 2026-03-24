"""
train.py — Main training entry point for the Detection Framework
==================================================================

Usage examples:
    # Train Faster R-CNN v2 on COCO-format data
    python -m torch_detection.train \\
        --dataset_path ./my_dataset --format coco \\
        --model fasterrcnn_resnet50_fpn_v2 --num_epochs 50

    # Train FCOS on YOLO-format data
    python -m torch_detection.train \\
        --dataset_path ./my_dataset --format yolo \\
        --model fcos_resnet50_fpn --num_epochs 80

    # Train SSD300 (classic)
    python -m torch_detection.train \\
        --dataset_path ./my_dataset --format yolo \\
        --model ssd300 --num_epochs 100

    # Train RetinaNet v2 with cosine LR
    python -m torch_detection.train \\
        --dataset_path ./my_dataset --format coco \\
        --model retinanet_resnet50_fpn_v2 \\
        --lr_scheduler cosine --num_epochs 60

    # Train SSDLite (lightweight, mobile-friendly)
    python -m torch_detection.train \\
        --dataset_path ./my_dataset --format yolo \\
        --model ssdlite320 --batch_size 32

    # Resume training from a checkpoint
    python -m torch_detection.train \\
        --dataset_path ./my_dataset --format yolo \\
        --model fasterrcnn_resnet50_fpn \\
        --resume_from output/checkpoint_epoch_25.pt

Supported models (see `--model`):
    fasterrcnn_resnet50_fpn
    fasterrcnn_resnet50_fpn_v2
    fasterrcnn_mobilenet_v3
    fcos_resnet50_fpn
    retinanet_resnet50_fpn
    retinanet_resnet50_fpn_v2
    ssd300
    ssdlite320

Supported annotation formats (see `--format`):
    coco   — annotations.json per split
    yolo   — .txt labels + data.yaml
"""

import os
import json
import argparse
import torch
from datetime import datetime
from torch.utils.data import DataLoader

from .models import build_model, list_available_models
from .datasets import (
    CocoDetectionDataset,
    YoloDetectionDataset,
    VocDetectionDataset,
    AbsXYWHDetectionDataset,
    DetectionAugmentation,
    load_yolo_config,
    load_coco_class_names,
)
from .engine import train_one_epoch, evaluate, compute_val_loss
from .utils import collate_fn, save_checkpoint, print_training_summary


# ─────────────────────────────────────────────────
#  Argument Parser
# ─────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Detection Framework — Train any torchvision detector on your dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ── Dataset ──
    g_data = parser.add_argument_group("Dataset")
    g_data.add_argument(
        "--dataset_path", type=str, required=True, help="Root path to the dataset"
    )
    g_data.add_argument(
        "--format",
        type=str,
        default="coco",
        choices=["coco", "yolo", "voc", "abs_xywh"],
        help="Annotation format (default: coco)",
    )
    g_data.add_argument(
        "--train_dir", type=str, default="train", help="Train split dir"
    )
    g_data.add_argument("--val_dir", type=str, default="val", help="Val split dir")
    g_data.add_argument(
        "--images_dir", type=str, default="images", help="Images folder name"
    )
    g_data.add_argument(
        "--labels_dir",
        type=str,
        default="labels",
        help="YOLO/VOC labels folder name (default: labels). Use 'Annotation' for abs_xywh/WiderFace.",
    )
    g_data.add_argument(
        "--annotations_file",
        type=str,
        default="annotations.json",
        help="COCO annotation filename",
    )
    g_data.add_argument(
        "--data_yaml", type=str, default="data.yaml", help="YOLO data.yaml"
    )
    g_data.add_argument(
        "--class_names",
        type=str,
        nargs="+",
        default=None,
        help="Class names list (required for YOLO and abs_xywh formats; optional for VOC which can auto-detect).",
    )

    # ── Model ──
    g_model = parser.add_argument_group("Model")
    g_model.add_argument(
        "--model",
        type=str,
        default="fasterrcnn_resnet50_fpn_v2",
        choices=list_available_models(),
        help="Detection architecture (default: fasterrcnn_resnet50_fpn_v2)",
    )
    g_model.add_argument(
        "--num_classes",
        type=int,
        default=None,
        help="Num object classes (auto-detected). Background is added automatically.",
    )
    g_model.add_argument("--pretrained", action="store_true", default=True)
    g_model.add_argument("--no_pretrained", action="store_true", default=False)

    # ── Training ──
    g_train = parser.add_argument_group("Training")
    g_train.add_argument("--num_epochs", type=int, default=50)
    g_train.add_argument("--batch_size", type=int, default=8)
    g_train.add_argument("--learning_rate", type=float, default=0.005)
    g_train.add_argument("--momentum", type=float, default=0.9)
    g_train.add_argument("--weight_decay", type=float, default=5e-4)
    g_train.add_argument(
        "--lr_scheduler",
        type=str,
        default="multistep",
        choices=["multistep", "cosine", "step"],
    )
    g_train.add_argument(
        "--lr_steps",
        type=int,
        nargs="+",
        default=[30, 40],
        help="Epochs to reduce LR (multistep)",
    )
    g_train.add_argument("--lr_gamma", type=float, default=0.1)
    g_train.add_argument("--gradient_clip", type=float, default=1.0)
    g_train.add_argument("--num_workers", type=int, default=1)
    g_train.add_argument("--augment", action="store_true", default=True)
    g_train.add_argument("--no_augment", action="store_true", default=False)

    # ── Output ──
    g_out = parser.add_argument_group("Output")
    g_out.add_argument("--output_dir", type=str, default="output")
    g_out.add_argument(
        "--save_every", type=int, default=5, help="Save checkpoint every N epochs"
    )
    g_out.add_argument(
        "--eval_every", type=int, default=5, help="Evaluate every N epochs"
    )
    g_out.add_argument(
        "--resume_from", type=str, default=None, help="Checkpoint path to resume"
    )

    args = parser.parse_args()
    if args.no_pretrained:
        args.pretrained = False
    if args.no_augment:
        args.augment = False
    return args


# ─────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ============================================
    #  1. Load dataset info
    # ============================================
    if args.format == "coco":
        train_img_dir = os.path.join(args.dataset_path, args.train_dir, args.images_dir)
        train_ann = os.path.join(
            args.dataset_path, args.train_dir, args.annotations_file
        )
        val_img_dir = os.path.join(args.dataset_path, args.val_dir, args.images_dir)
        val_ann = os.path.join(args.dataset_path, args.val_dir, args.annotations_file)

        for p, desc in [
            (train_img_dir, "Train images"),
            (train_ann, "Train annotations"),
            (val_img_dir, "Val images"),
            (val_ann, "Val annotations"),
        ]:
            assert os.path.exists(p), f"❌ {desc} not found: {p}"

        class_names = load_coco_class_names(train_ann)

    elif args.format == "yolo":
        train_img_dir = os.path.join(args.dataset_path, args.train_dir, args.images_dir)
        train_lbl_dir = os.path.join(args.dataset_path, args.train_dir, args.labels_dir)
        val_img_dir = os.path.join(args.dataset_path, args.val_dir, args.images_dir)
        val_lbl_dir = os.path.join(args.dataset_path, args.val_dir, args.labels_dir)
        yaml_path = os.path.join(args.dataset_path, args.data_yaml)

        for p, desc in [
            (train_img_dir, "Train images"),
            (train_lbl_dir, "Train labels"),
            (val_img_dir, "Val images"),
            (val_lbl_dir, "Val labels"),
            (yaml_path, "data.yaml"),
        ]:
            assert os.path.exists(p), f"❌ {desc} not found: {p}"

        class_names = args.class_names if args.class_names else load_yolo_config(yaml_path)

    elif args.format == "voc":
        train_img_dir = os.path.join(args.dataset_path, args.train_dir, args.images_dir)
        train_ann_dir = os.path.join(args.dataset_path, args.train_dir, args.labels_dir)
        val_img_dir   = os.path.join(args.dataset_path, args.val_dir, args.images_dir)
        val_ann_dir   = os.path.join(args.dataset_path, args.val_dir, args.labels_dir)

        for p, desc in [
            (train_img_dir, "Train images"),
            (train_ann_dir, "Train VOC annotations"),
            (val_img_dir, "Val images"),
            (val_ann_dir, "Val VOC annotations"),
        ]:
            assert os.path.exists(p), f"❌ {desc} not found: {p}"

        # class_names are auto-detected by VocDetectionDataset; use --class_names to override
        class_names = args.class_names  # may be None — auto-detect inside dataset

    elif args.format == "abs_xywh":
        train_img_dir = os.path.join(args.dataset_path, args.train_dir, args.images_dir)
        train_lbl_dir = os.path.join(args.dataset_path, args.train_dir, args.labels_dir)
        val_img_dir   = os.path.join(args.dataset_path, args.val_dir, args.images_dir)
        val_lbl_dir   = os.path.join(args.dataset_path, args.val_dir, args.labels_dir)

        for p, desc in [
            (train_img_dir, "Train images"),
            (train_lbl_dir, "Train abs_xywh labels"),
            (val_img_dir, "Val images"),
            (val_lbl_dir, "Val abs_xywh labels"),
        ]:
            assert os.path.exists(p), f"❌ {desc} not found: {p}"

        assert args.class_names, (
            "❌ --class_names is required for abs_xywh format (e.g. --class_names face)"
        )
        class_names = args.class_names

    num_classes = args.num_classes if args.num_classes else len(class_names) + 1

    # Build id2name
    id2name = {0: "__background__"}
    for idx, name in enumerate(class_names):
        id2name[idx + 1] = name

    # ============================================
    #  2. Build model
    # ============================================
    print("\n📦 Building model...")
    model, display_name = build_model(
        args.model, num_classes, pretrained=args.pretrained
    )
    model.to(device)

    # ============================================
    #  3. Build datasets & dataloaders
    # ============================================
    print("\n📂 Loading datasets...")
    train_aug = DetectionAugmentation(train=True) if args.augment else None
    val_aug = DetectionAugmentation(train=False)

    if args.format == "coco":
        train_dataset = CocoDetectionDataset(
            train_img_dir, train_ann, augmentation=train_aug
        )
        val_dataset = CocoDetectionDataset(val_img_dir, val_ann, augmentation=val_aug)
    elif args.format == "yolo":
        train_dataset = YoloDetectionDataset(
            train_img_dir, train_lbl_dir, class_names, augmentation=train_aug
        )
        val_dataset = YoloDetectionDataset(
            val_img_dir, val_lbl_dir, class_names, augmentation=val_aug
        )
    elif args.format == "voc":
        train_dataset = VocDetectionDataset(
            train_img_dir, train_ann_dir, class_names=class_names, augmentation=train_aug
        )
        val_dataset = VocDetectionDataset(
            val_img_dir, val_ann_dir,
            class_names=train_dataset.class_names,  # reuse auto-detected names
            augmentation=val_aug,
        )
        class_names = train_dataset.class_names  # update for num_classes computation below
    elif args.format == "abs_xywh":
        train_dataset = AbsXYWHDetectionDataset(
            train_img_dir, train_lbl_dir, class_names, augmentation=train_aug
        )
        val_dataset = AbsXYWHDetectionDataset(
            val_img_dir, val_lbl_dir, class_names, augmentation=val_aug
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # ============================================
    #  4. Print training summary
    # ============================================
    print_training_summary(
        vars(args),
        id2name,
        num_classes,
        len(train_dataset),
        len(val_dataset),
        display_name,
    )

    # ============================================
    #  5. Optimiser & scheduler
    # ============================================
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params,
        lr=args.learning_rate,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    if args.lr_scheduler == "multistep":
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=args.lr_steps, gamma=args.lr_gamma
        )
    elif args.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.num_epochs
        )
    elif args.lr_scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=args.lr_steps[0] if args.lr_steps else 10,
            gamma=args.lr_gamma,
        )

    # ============================================
    #  6. Resume from checkpoint
    # ============================================
    start_epoch = 0
    best_mAP = 0.0

    if args.resume_from and os.path.exists(args.resume_from):
        print(f"\n🔄 Resuming from: {args.resume_from}")
        ckpt = torch.load(args.resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_mAP = ckpt.get("best_mAP", 0.0)
        print(f"  Resuming from epoch {start_epoch}, best mAP={best_mAP:.4f}")

    # ============================================
    #  7. Output directory & logging
    # ============================================
    os.makedirs(args.output_dir, exist_ok=True)

    config = vars(args).copy()
    config["id2name"] = id2name
    config["num_classes"] = num_classes
    config["model_display_name"] = display_name
    config["start_time"] = datetime.now().isoformat()
    with open(
        os.path.join(args.output_dir, f"{args.model}_training_config.json"), "w"
    ) as f:
        json.dump(config, f, indent=2)

    log_file = os.path.join(args.output_dir, f"{args.model}_training_log.csv")
    if start_epoch == 0:
        with open(log_file, "w") as f:
            f.write("epoch,train_loss,loss_cls,loss_reg,val_loss,mAP,lr\n")

    # ============================================
    #  8. Training loop
    # ============================================
    print("🚀 Starting training...\n")

    for epoch in range(start_epoch, args.num_epochs):
        # ── Train ──
        metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            epoch=epoch,
            num_epochs=args.num_epochs,
            gradient_clip=args.gradient_clip,
        )

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"\n  📊 Epoch {epoch + 1} Summary:")
        print(f"     Train Loss : {metrics['avg_loss']:.4f}")
        # Print every loss component (works for all architectures)
        if metrics.get("loss_components"):
            parts = []
            for key, val in metrics["loss_components"].items():
                short = key.replace("loss_", "").replace("bbox_", "")
                parts.append(f"{short}={val:.4f}")
            print(f"     Components : {' | '.join(parts)}")
        print(f"     LR         : {current_lr:.2e}")

        # ── Validation loss ──
        avg_val_loss = compute_val_loss(model, val_loader, device)
        print(f"     Val Loss   : {avg_val_loss:.4f}")

        # -- mAP + Precision / Recall / F1 --
        mAP = 0.0
        class_aps = {}
        print("\n  Searching mAP@0.5, Precision, Recall, F1...")
        mAP, class_aps, eval_metrics = evaluate(model, val_loader, device)
        print(f"     mAP@0.5         : {mAP:.4f}")
        print(f"     Mean Precision  : {eval_metrics['mean_precision']:.4f}")
        print(f"     Mean Recall     : {eval_metrics['mean_recall']:.4f}")
        print(f"     Mean F1-Score   : {eval_metrics['mean_f1']:.4f}")
        for cls_id, ap in sorted(class_aps.items()):
            cls_name = id2name.get(cls_id, f"class_{cls_id}")
            prec = eval_metrics["precision"].get(cls_id, 0.0)
            rec  = eval_metrics["recall"].get(cls_id, 0.0)
            f1   = eval_metrics["f1"].get(cls_id, 0.0)
            print(f"       {cls_name:12s} : AP={ap:.4f}  P={prec:.4f}  R={rec:.4f}  F1={f1:.4f}")

        # Free GPU cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # ── Log ──
        with open(log_file, "a") as f:
            f.write(
                f"{epoch + 1},{metrics['avg_loss']:.6f},"
                f"{metrics['avg_loss_cls']:.6f},{metrics['avg_loss_reg']:.6f},"
                f"{avg_val_loss:.6f},{mAP:.6f},{current_lr:.8f}\n"
            )

        # ── Save best ──
        if mAP > best_mAP and mAP > 0:
            best_mAP = mAP
            save_checkpoint(
                os.path.join(args.output_dir, f"{args.model}_best_model.pt"),
                model,
                model_name=args.model,
                num_classes=num_classes,
                id2name=id2name,
                epoch=epoch,
                best_mAP=best_mAP,
            )
            print(f"  ✅ New best model! mAP@0.5={best_mAP:.4f}")

        # ── Periodic checkpoint ──
        if (epoch + 1) % args.save_every == 0:
            save_checkpoint(
                os.path.join(
                    args.output_dir, f"{args.model}_checkpoint_epoch_{epoch + 1}.pt"
                ),
                model,
                optimizer=optimizer,
                scheduler=scheduler,
                model_name=args.model,
                num_classes=num_classes,
                id2name=id2name,
                epoch=epoch,
                best_mAP=best_mAP,
                extra={"train_loss": metrics["avg_loss"], "val_loss": avg_val_loss},
            )

        print("-" * 62)

    # ── Final model ──
    save_checkpoint(
        os.path.join(args.output_dir, f"{args.model}_final_model.pt"),
        model,
        model_name=args.model,
        num_classes=num_classes,
        id2name=id2name,
        epoch=args.num_epochs - 1,
        best_mAP=best_mAP,
    )

    print("\n🏁 Training complete!")
    print(f"   Best mAP@0.5 : {best_mAP:.4f}")
    print(f"   Output dir   : {args.output_dir}")

    # ── Quick-start snippet ──
    print("\n" + "=" * 62)
    print("  To load the trained model for inference:")
    print("=" * 62)
    final_path = os.path.join(args.output_dir, "final_model.pt")
    print(f"""
    from torch_detection.utils import load_checkpoint
    from torch_detection.inference import detect_image

    model, info = load_checkpoint("{final_path}")
    dets, image = detect_image(
        model, "path/to/image.jpg",
        info["id2name"],
        score_threshold=0.5,
        save_path="result.jpg",
    )
    """)


if __name__ == "__main__":
    main()
