# Torch Detection — User Guide

A modular, educational object detection framework built on top of **PyTorch** and **torchvision**. Supports **4 architectures** (8 model variants), **4 dataset formats** (COCO & YOLO & VOC & abs_xywh), and provides clean separation of concerns for learning.

---

## Architecture

```
torch_detection/
├── __init__.py      # Package init — exports public API
├── __main__.py      # `python -m torch_detection` entry point
├── datasets.py      # COCO, YOLO, VOC, and abs_xywh dataset loaders + augmentation
├── models.py        # Model factory for all 8 detector variants
├── engine.py        # Training loop, validation loss, mAP/Precision/Recall/F1 evaluation
├── inference.py     # Single-image, batch, and webcam detection
├── utils.py         # Collation, checkpoint I/O, pretty-print helpers
├── train.py         # CLI training entry point
├── predict.py       # CLI inference entry point
├── evaluate.py      # CLI evaluation entry point (mAP, Precision, Recall, F1)
└── convert_annotations.py # Universal dataset format converter
```

> [!TIP]
> Each module is fully standalone and can be imported independently in notebooks or scripts.

---

## Supported Models

| Model Name                   | Architecture | Backbone                | Pre-trained MAP |
| ---------------------------- | ------------ | ----------------------- | --------------- |
| `fasterrcnn_resnet50_fpn`    | Faster R-CNN | ResNet-50 + FPN         | 37.0            |
| `fasterrcnn_resnet50_fpn_v2` | Faster R-CNN | ResNet-50 + FPN v2      | **46.7**        |
| `fasterrcnn_mobilenet_v3`    | Faster R-CNN | MobileNetV3-Large + FPN | 32.8            |
| `fcos_resnet50_fpn`          | FCOS         | ResNet-50 + FPN         | 39.2            |
| `retinanet_resnet50_fpn`     | RetinaNet    | ResNet-50 + FPN         | 36.4            |
| `retinanet_resnet50_fpn_v2`  | RetinaNet    | ResNet-50 + FPN v2      | 41.5            |
| `ssd300`                     | SSD          | VGG16                   | 25.1            |
| `ssdlite320`                 | SSDLite      | MobileNetV3-Large       | 21.3            |

---

## Dataset Formats

### COCO Format

```
dataset/
├── train/
│   ├── images/
│   │   ├── img_001.jpg
│   │   └── ...
│   └── annotations.json
└── val/
    ├── images/
    └── annotations.json
```

### YOLO Format

```
dataset/
├── train/
│   ├── images/
│   └── labels/        # class_id cx cy w h (normalized)
├── val/
│   ├── images/
│   └── labels/
└── data.yaml          # nc: N, names: [...]
```

### Pascal VOC Format

```
dataset/
├── train/
│   ├── images/        # .jpg / .png images
│   └── labels/        # one .xml per image (xmin, ymin, xmax, ymax + class name)
└── val/
    ├── images/
    └── labels/
```

> [!TIP]
> Class names are **auto-detected** from the XML files. You can override them with `--class_names`.

### abs_xywh Format

```
dataset/
├── train/
│   ├── images/
│   └── Annotation/    # one .txt per image: x_min y_min w h class_id  (absolute pixels)
└── val/
    ├── images/
    └── Annotation/
```

> [!IMPORTANT]
> `--class_names` is **required** for this format since class names are not stored in the label files.

---

## CLI Usage

### Data Conversion

```bash
# Convert YOLO to COCO format
python -m torch_detection.convert_annotations \
    -sf yolo -tf coco --dataset_path ./my_dataset --class_names person car

# Convert (abs_xywh) to COCO
python -m torch_detection.convert_annotations \
    -sf abs_xywh -tf coco --dataset_path ./my_dataset \
    --class_names face --source_labels_dir Annotation
```

### Training

```bash
# Train Faster R-CNN v2 on COCO-format data
python -m torch_detection.train \
    --dataset_path ./my_dataset --format coco \
    --model fasterrcnn_resnet50_fpn_v2 --num_epochs 50

# Train FCOS on YOLO-format data with cosine LR
python -m torch_detection.train \
    --dataset_path ./my_dataset --format yolo \
    --model fcos_resnet50_fpn \
    --lr_scheduler cosine --num_epochs 80

# Train SSD300
python -m torch_detection.train \
    --dataset_path ./my_dataset --format yolo \
    --model ssd300 --num_epochs 100

# Train lightweight SSDLite
python -m torch_detection.train \
    --dataset_path ./my_dataset --format yolo \
    --model ssdlite320 --batch_size 32 --num_workers 1

# Train on Pascal VOC (class names auto-detected from XMLs)
python -m torch_detection.train \
    --dataset_path ./my_voc_dataset --format voc \
    --model fasterrcnn_resnet50_fpn_v2 --num_epochs 50

# Train on WiderFace / abs_xywh dataset
python -m torch_detection.train \
    --dataset_path ./DATA/WiderFace --format abs_xywh \
    --labels_dir Annotation --class_names face \
    --model ssdlite320 --batch_size 8 --num_workers 1

# Resume training
python -m torch_detection.train \
    --dataset_path ./my_dataset --format yolo \
    --model fasterrcnn_resnet50_fpn \
    --resume_from output/checkpoint_epoch_25.pt
```

### Inference

```bash
# Detect on a single image using a trained model
python -m torch_detection.predict \
    --checkpoint output/best_model.pt \
    --source photo.jpg --save_path result.jpg

# Detect on a folder of images
python -m torch_detection.predict \
    --checkpoint output/best_model.pt \
    --source ./test_images/ --output_dir ./detections/

# Live webcam detection
python -m torch_detection.predict \
    --checkpoint output/best_model.pt \
    --webcam --camera_id 0

# Use COCO pretrained model (no fine-tuning needed!)
python -m torch_detection.predict \
    --coco_pretrained --model retinanet_resnet50_fpn_v2 \
    --source photo.jpg --save_path result.jpg
```

### Evaluation

Evaluate a trained model on a validation split to get a full metrics report: **mAP, Precision, Recall, and F1-score**.

```bash
# Evaluate on COCO-format dataset
python -m torch_detection.evaluate \
    --checkpoint output/fasterrcnn_resnet50_fpn_v2_best_model.pt \
    --dataset_path ./my_dataset --format coco

# Evaluate on YOLO-format dataset with custom thresholds
python -m torch_detection.evaluate \
    --checkpoint output/ssdlite320_best_model.pt \
    --dataset_path ./my_dataset --format yolo \
    --score_threshold 0.4 --iou_threshold 0.5

# Evaluate on Pascal VOC dataset
python -m torch_detection.evaluate \
    --checkpoint output/fcos_best_model.pt \
    --dataset_path ./my_voc_dataset --format voc

# Evaluate on WiderFace / abs_xywh dataset
python -m torch_detection.evaluate \
    --checkpoint output/ssdlite320_best_model.pt \
    --dataset_path ./DATA/WiderFace --format abs_xywh \
    --labels_dir Annotation --class_names face

# Save results to JSON
python -m torch_detection.evaluate \
    --checkpoint output/best_model.pt \
    --dataset_path ./my_dataset --format coco \
    --save_json output/eval_results.json
```

**Sample output:**

```
==============================================================
  EVALUATION RESULTS
==============================================================
  Metric                    Value
  --------------------  ----------
  mAP@0.5                  0.7312
  Mean Precision           0.8211
  Mean Recall              0.7490
  Mean F1-Score            0.7834
==============================================================

  Class             AP  Precision   Recall       F1
  ---------------- --------  ---------- -------- --------
  person           0.7312     0.8211     0.7490   0.7834
==============================================================
```

> [!NOTE]
> Precision, Recall, and F1 are reported at the confidence threshold that **maximises F1** per class. mAP uses 11-point interpolation at IoU=0.5.

| Argument            | Default  | Description                              |
| ------------------- | -------- | ---------------------------------------- |
| `--checkpoint`      | required | Path to trained `.pt` checkpoint         |
| `--dataset_path`    | required | Root path of the dataset                 |
| `--format`          | `coco`   | One of `coco`, `yolo`, `voc`, `abs_xywh` |
| `--score_threshold` | `0.5`    | Minimum detection confidence             |
| `--iou_threshold`   | `0.5`    | IoU threshold for TP/FP matching         |
| `--nms_threshold`   | `0.5`    | NMS IoU threshold                        |
| `--save_json`       | `None`   | Optional path to save results as JSON    |

## Python API Usage

### Building a Model

```python
from torch_detection.models import build_model, list_available_models

# See all available architectures
print(list_available_models())

# Build a Faster R-CNN with 3 classes + background = 4
model, name = build_model("fasterrcnn_resnet50_fpn_v2", num_classes=4, pretrained=True)
```

### Loading Datasets

```python
from torch_detection.datasets import (
    CocoDetectionDataset, YoloDetectionDataset,
    DetectionAugmentation, load_yolo_config,
)

# COCO format
train_ds = CocoDetectionDataset(
    image_dir="dataset/train/images",
    annotation_file="dataset/train/annotations.json",
    augmentation=DetectionAugmentation(train=True),
)

# YOLO format
class_names = load_yolo_config("dataset/data.yaml")
train_ds = YoloDetectionDataset(
    image_dir="dataset/train/images",
    labels_dir="dataset/train/labels",
    class_names=class_names,
    augmentation=DetectionAugmentation(train=True),
)
```

### Training Loop

```python
from torch_detection.engine import train_one_epoch, evaluate, compute_val_loss
from torch_detection.utils import collate_fn, save_checkpoint
from torch.utils.data import DataLoader

loader = DataLoader(train_ds, batch_size=8, collate_fn=collate_fn, shuffle=True)

optimizer = torch.optim.SGD(model.parameters(), lr=0.005, momentum=0.9)

for epoch in range(50):
    metrics = train_one_epoch(model, loader, optimizer, device, epoch=epoch, num_epochs=50)
    print(f"Epoch {epoch+1} loss: {metrics['avg_loss']:.4f}")

    # Evaluate
    mAP, class_aps = evaluate(model, val_loader, device)
    print(f"mAP@0.5: {mAP:.4f}")

    # Save checkpoint
    save_checkpoint(
        "output/checkpoint.pt", model,
        optimizer=optimizer, epoch=epoch,
        model_name="fasterrcnn_resnet50_fpn_v2",
        num_classes=4, id2name=train_ds.id2name,
    )
```

### Inference

```python
from torch_detection.utils import load_checkpoint
from torch_detection.inference import detect_image, detect_batch, detect_webcam

# Load trained model
model, info = load_checkpoint("output/best_model.pt")

# Single image
detections, vis_image = detect_image(
    model, "test.jpg", info["id2name"],
    score_threshold=0.5, save_path="result.jpg",
)

# Batch detection
results = detect_batch(
    model, "./test_images/", info["id2name"],
    output_dir="./results/",
)

# Live webcam
detect_webcam(model, info["id2name"], camera_id=0)
```

---

## Module Dependency Graph

```mermaid
graph TD
    A[train.py / predict.py] --> B[models.py]
    A --> C[datasets.py]
    A --> D[engine.py]
    A --> E[inference.py]
    A --> F[utils.py]
    D --> F
    E --> F
```

---

## Key Design Decisions

> [!IMPORTANT]
>
> - **Background class**: All models use `0 = __background__`, with user classes starting at `1`. So `num_classes = n_object_classes + 1`.
> - **Head replacement**: Each architecture family has its own head replacement logic in [models.py](file:///HD_1TB/00_Loay/01_Deep%20Learning/ComputerVision/Detection/models.py). This is necessary because Faster R-CNN uses a `FastRCNNPredictor`, while SSD/SSDLite use `SSDHead`/`SSDLiteHead`, and FCOS/RetinaNet modify `cls_logits` Conv2d layers.
> - **Checkpoint format**: Checkpoints store the `model_name` and `num_classes`, so [load_checkpoint()](file:///HD_1TB/00_Loay/01_Deep%20Learning/ComputerVision/Detection/torch_detection/utils.py#82-129) can automatically rebuild the correct architecture.

## Requirements

```bash
pip install torch torchvision pycocotools pyyaml tqdm
# For webcam inference:
pip install opencv-python
```
