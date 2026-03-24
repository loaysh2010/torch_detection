"""
engine.py — Training loop, validation, and evaluation
==========================================================

Provides a clean, reusable training / evaluation API:

    train_one_epoch(model, dataloader, optimizer, device, ...)
    evaluate(model, dataloader, device, ...)

Both functions return structured metrics for logging.

Usage:
    from torch_detection.engine import train_one_epoch, evaluate

    metrics = train_one_epoch(model, train_loader, optimizer, device, epoch=0)
    mAP, class_aps, extra = evaluate(model, val_loader, device)
"""

import torch
import numpy as np
from tqdm import tqdm
from torchvision.ops import box_iou, nms


# -------------------------------------------------
#  Loss key extraction  (architecture-agnostic)
# -------------------------------------------------
# Different torchvision detectors return different loss key names:
#   Faster R-CNN -> loss_classifier, loss_box_reg, loss_objectness, loss_rpn_box_reg
#   SSD/SSDLite  -> classification, bbox_regression
#   RetinaNet    -> classification, bbox_regression
#   FCOS         -> classification, bbox_regression, bbox_ctr

# Classification loss keys  (checked in order, first match wins)
_CLS_KEYS = ["classification", "loss_classifier"]
# Regression loss keys
_REG_KEYS = ["bbox_regression", "loss_box_reg"]


def _extract_loss(loss_dict: dict, candidate_keys: list) -> float:
    """Return the loss value for the first matching key, or 0.0."""
    for key in candidate_keys:
        if key in loss_dict:
            return loss_dict[key].item()
    return 0.0


def _loss_details_str(loss_dict: dict) -> str:
    """Build a compact string showing every loss component."""
    parts = []
    for key, val in loss_dict.items():
        # Shorten common prefixes for readability
        short = key.replace("loss_", "").replace("bbox_", "")
        parts.append(f"{short}={val.item():.4f}")
    return "  ".join(parts)


# -------------------------------------------------
#  Training — one epoch
# -------------------------------------------------
def train_one_epoch(
    model,
    dataloader,
    optimizer,
    device,
    epoch: int = 0,
    num_epochs: int = 1,
    gradient_clip: float = 1.0,
    print_freq: int = 0,
):
    """
    Train the detection model for one epoch.

    Args:
        model         : detection model (nn.Module)
        dataloader    : training DataLoader
        optimizer     : optimiser
        device        : torch.device
        epoch         : current epoch index (0-based)
        num_epochs    : total number of epochs (for display)
        gradient_clip : max gradient norm for clipping
        print_freq    : log every N batches (0 = only tqdm bar)

    Returns:
        dict with keys:
            avg_loss, avg_loss_cls, avg_loss_reg,
            loss_components (dict of all individual loss averages),
            valid_batches, nan_batches
    """
    model.train()

    epoch_loss = 0.0
    epoch_loss_cls = 0.0
    epoch_loss_reg = 0.0
    epoch_loss_components = {}  # accumulate every loss key
    valid_batches = 0
    nan_count = 0

    pbar = tqdm(
        dataloader,
        desc=f"Epoch {epoch + 1}/{num_epochs} [Train]",
        leave=True,
    )

    for batch_idx, (images, targets) in enumerate(pbar):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # Skip batches with no valid boxes
        if not any(t["boxes"].numel() > 0 for t in targets):
            continue

        # Forward pass  (training mode -> loss dict)
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        # NaN / Inf guard
        if torch.isnan(losses) or torch.isinf(losses):
            nan_count += 1
            if nan_count <= 3:
                print(f"  NaN/Inf loss at batch {batch_idx}, skipping...")
            if nan_count > 10:
                print(
                    f"  Too many NaN batches ({nan_count}). "
                    "Try lowering the learning rate."
                )
                break
            optimizer.zero_grad()
            continue

        # Backward pass
        optimizer.zero_grad()
        losses.backward()

        # Gradient clipping
        if gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)

        optimizer.step()

        # Accumulate metrics  (architecture-agnostic)
        batch_loss = losses.item()
        epoch_loss += batch_loss
        epoch_loss_cls += _extract_loss(loss_dict, _CLS_KEYS)
        epoch_loss_reg += _extract_loss(loss_dict, _REG_KEYS)
        valid_batches += 1

        # Accumulate every individual loss component
        for key, val in loss_dict.items():
            epoch_loss_components[key] = (
                epoch_loss_components.get(key, 0.0) + val.item()
            )

        # Progress bar — show all loss components
        postfix = {"loss": f"{batch_loss:.4f}"}
        for key, val in loss_dict.items():
            short = key.replace("loss_", "").replace("bbox_", "")
            postfix[short] = f"{val.item():.4f}"
        postfix["lr"] = f"{optimizer.param_groups[0]['lr']:.2e}"
        pbar.set_postfix(postfix)

        if print_freq > 0 and (batch_idx + 1) % print_freq == 0:
            print(
                f"    batch {batch_idx + 1:>5d}  |  "
                f"loss={batch_loss:.4f}  lr={optimizer.param_groups[0]['lr']:.2e}"
            )

    # Epoch averages
    n_batches = max(valid_batches, 1)
    avg_components = {k: v / n_batches for k, v in epoch_loss_components.items()}

    return {
        "avg_loss": epoch_loss / n_batches,
        "avg_loss_cls": epoch_loss_cls / n_batches,
        "avg_loss_reg": epoch_loss_reg / n_batches,
        "loss_components": avg_components,
        "valid_batches": valid_batches,
        "nan_batches": nan_count,
    }


# -------------------------------------------------
#  Validation loss  (training mode with no_grad)
# -------------------------------------------------
@torch.no_grad()
def compute_val_loss(model, dataloader, device):
    """
    Compute average validation loss (model kept in train mode so that
    the forward pass returns the loss dict rather than predictions).
    """
    model.train()
    val_loss = 0.0
    num_batches = 0

    for images, targets in tqdm(dataloader, desc="  Val Loss", leave=False):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss_dict = model(images, targets)
        val_loss += sum(loss.item() for loss in loss_dict.values())
        num_batches += 1

    return val_loss / max(num_batches, 1)


# -------------------------------------------------
#  Evaluation — mAP, Precision, Recall, F1
# -------------------------------------------------
def _compute_ap(recalls, precisions):
    """Average Precision using the 11-point interpolation."""
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        precs_above = precisions[recalls >= t]
        p = precs_above.max() if len(precs_above) > 0 else 0
        ap += p / 11.0
    return ap


@torch.no_grad()
def evaluate(
    model,
    dataloader,
    device,
    iou_threshold: float = 0.5,
    score_threshold: float = 0.3,
    nms_threshold: float = 0.45,
):
    """
    Evaluate the detection model and compute per-class detection metrics.

    Args:
        model           : detection model (nn.Module)
        dataloader      : validation DataLoader
        device          : torch.device
        iou_threshold   : IoU threshold for matching predictions to GT (default: 0.5)
        score_threshold : minimum confidence to keep a prediction (default: 0.3)
        nms_threshold   : NMS IoU threshold (default: 0.45)

    Returns:
        mAP        : float  -- mean Average Precision across all classes
        class_aps  : dict {class_id: float}  -- per-class AP
        metrics    : dict with keys:
                       'precision'      -- dict {class_id: float}  at best-F1 threshold
                       'recall'         -- dict {class_id: float}  at best-F1 threshold
                       'f1'             -- dict {class_id: float}
                       'mean_precision' -- float (macro average)
                       'mean_recall'    -- float (macro average)
                       'mean_f1'        -- float (macro average)
    """
    model.eval()

    all_predictions = []
    all_ground_truths = []

    for images, targets in tqdm(dataloader, desc="  Evaluating", leave=False):
        images = [img.to(device) for img in images]
        outputs = model(images)

        for i, output in enumerate(outputs):
            image_id = targets[i]["image_id"].item()
            pred_boxes  = output["boxes"].cpu()
            pred_scores = output["scores"].cpu()
            pred_labels = output["labels"].cpu()

            # Filter by score threshold
            keep = pred_scores > score_threshold
            pred_boxes  = pred_boxes[keep]
            pred_scores = pred_scores[keep]
            pred_labels = pred_labels[keep]

            # Per-class NMS
            if len(pred_boxes) > 0:
                nms_keep = nms(pred_boxes, pred_scores, iou_threshold=nms_threshold)
                pred_boxes  = pred_boxes[nms_keep]
                pred_scores = pred_scores[nms_keep]
                pred_labels = pred_labels[nms_keep]

            all_predictions.append((image_id, pred_boxes, pred_scores, pred_labels))
            all_ground_truths.append(
                (image_id, targets[i]["boxes"], targets[i]["labels"])
            )

    # Collect unique classes (skip background = 0)
    all_classes = set()
    for _, _, labels in all_ground_truths:
        all_classes.update(labels.numpy().tolist())
    for _, _, _, labels in all_predictions:
        all_classes.update(labels.numpy().tolist())
    all_classes.discard(0)
    all_classes = sorted(all_classes)

    class_aps       = {}
    class_precision = {}
    class_recall    = {}
    class_f1        = {}

    for cls in all_classes:
        # Ground-truth boxes for this class
        gt_by_image = {}
        total_gt = 0
        for img_id, gt_boxes, gt_labels in all_ground_truths:
            mask = gt_labels == cls
            gt_by_image[img_id] = {
                "boxes":   gt_boxes[mask],
                "matched": torch.zeros(mask.sum(), dtype=torch.bool),
            }
            total_gt += mask.sum().item()

        if total_gt == 0:
            continue

        # Predictions for this class, sorted by confidence descending
        pred_list = []
        for img_id, pred_boxes, pred_scores, pred_labels in all_predictions:
            mask = pred_labels == cls
            for box, score in zip(pred_boxes[mask], pred_scores[mask]):
                pred_list.append((img_id, score.item(), box))

        pred_list.sort(key=lambda x: x[1], reverse=True)

        tp = np.zeros(len(pred_list))
        fp = np.zeros(len(pred_list))

        for i, (img_id, score, pred_box) in enumerate(pred_list):
            gt_entry = gt_by_image.get(img_id)
            if gt_entry is None or len(gt_entry["boxes"]) == 0:
                fp[i] = 1
                continue

            ious = box_iou(pred_box.unsqueeze(0), gt_entry["boxes"]).squeeze(0)
            if ious.numel() == 0:
                fp[i] = 1
                continue

            max_iou, max_idx = ious.max(dim=0)

            if max_iou >= iou_threshold and not gt_entry["matched"][max_idx]:
                tp[i] = 1
                gt_entry["matched"][max_idx] = True
            else:
                fp[i] = 1

        tp_cumsum  = np.cumsum(tp)
        fp_cumsum  = np.cumsum(fp)
        recalls    = tp_cumsum / (total_gt + 1e-9)
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-9)

        # AP (11-point interpolation)
        class_aps[cls] = _compute_ap(recalls, precisions)

        # Precision / Recall / F1 at the operating point that maximises F1
        f1_curve = 2 * precisions * recalls / (precisions + recalls + 1e-9)
        if len(f1_curve) > 0:
            best_idx = int(np.argmax(f1_curve))
            class_precision[cls] = float(precisions[best_idx])
            class_recall[cls]    = float(recalls[best_idx])
            class_f1[cls]        = float(f1_curve[best_idx])
        else:
            class_precision[cls] = 0.0
            class_recall[cls]    = 0.0
            class_f1[cls]        = 0.0

    mAP         = float(np.mean(list(class_aps.values()))) if class_aps else 0.0
    mean_prec   = float(np.mean(list(class_precision.values()))) if class_precision else 0.0
    mean_recall = float(np.mean(list(class_recall.values()))) if class_recall else 0.0
    mean_f1     = float(np.mean(list(class_f1.values()))) if class_f1 else 0.0

    extra_metrics = {
        "precision":      class_precision,
        "recall":         class_recall,
        "f1":             class_f1,
        "mean_precision": mean_prec,
        "mean_recall":    mean_recall,
        "mean_f1":        mean_f1,
    }

    return mAP, class_aps, extra_metrics
