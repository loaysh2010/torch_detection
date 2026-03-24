"""
datasets.py — Dataset loaders and augmentation for object detection
====================================================================

Provides dataset classes that output detections in the torchvision
format expected by Faster R-CNN, FCOS, RetinaNet, SSD, and SSDLite:

    image : Tensor[3, H, W]   (float, 0-1)
    target: dict with keys:
        boxes     — Tensor[N, 4]  (x1, y1, x2, y2)  absolute pixel coords
        labels    — Tensor[N]     (int64, 1-indexed; 0 = background)
        image_id  — Tensor[1]
        area      — Tensor[N]
        iscrowd   — Tensor[N]

Supported annotation formats:
    • COCO      — a single annotations.json per split
    • YOLO      — one .txt per image  (class_id cx cy w h — normalized)
    • VOC       — one .xml per image  (Pascal VOC / ImageNet style)
    • abs_xywh  — one .txt per image  (x_min y_min w h class_id — absolute pixels)

Usage:
    from torch_detection.datasets import (
        CocoDetectionDataset, YoloDetectionDataset,
        VocDetectionDataset, AbsXYWHDetectionDataset,
        DetectionAugmentation,
    )
"""

import torch
import json
import yaml
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as F
from xml.etree import ElementTree as ET


# ─────────────────────────────────────────────────
#  Data Augmentation
# ─────────────────────────────────────────────────
class DetectionAugmentation:
    """
    Geometry + photometric augmentation for bounding-box detection.
    Keeps boxes in sync with image transforms.

    Args:
        train (bool): If True, apply random augmentations; otherwise only
                      convert the image to a tensor.
    """

    def __init__(self, train: bool = True):
        self.train = train

    def __call__(self, image: Image.Image, target: dict):
        """
        Args:
            image  : PIL.Image (RGB)
            target : dict {'boxes': Tensor[N,4], 'labels': Tensor[N], ...}
        Returns:
            image  : Tensor[3, H, W]
            target : dict  (boxes updated if flipped)
        """
        if self.train:
            # ─── Random horizontal flip ───
            if torch.rand(1) < 0.5:
                image = F.hflip(image)
                boxes = target["boxes"]
                w = image.width if isinstance(image, Image.Image) else image.shape[-1]
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
                target["boxes"] = boxes

            # ─── Random photometric distortion ───
            image = T.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05
            )(image)

        # Convert to tensor (float32 [0, 1])
        image = F.to_tensor(image)
        return image, target


# ─────────────────────────────────────────────────
#  COCO-Format Dataset
# ─────────────────────────────────────────────────
class CocoDetectionDataset(Dataset):
    """
    Dataset for **COCO-format** annotations.

    Expected layout:
        split_dir/
        ├── images/
        │   ├── img_001.jpg
        │   └── ...
        └── annotations.json

    Args:
        image_dir       : path to the `images/` folder
        annotation_file : path to the `annotations.json`
        augmentation    : optional DetectionAugmentation instance
    """

    def __init__(self, image_dir: str, annotation_file: str, augmentation=None):
        from pycocotools.coco import COCO

        self.image_dir = Path(image_dir)
        self.augmentation = augmentation

        self.coco = COCO(annotation_file)
        self.image_ids = sorted(self.coco.getImgIds())

        # Contiguous label mapping  (0 = background, classes start at 1)
        all_cat_ids = sorted(self.coco.getCatIds())
        self.cat_id_to_label = {cid: idx + 1 for idx, cid in enumerate(all_cat_ids)}
        self.num_classes = len(all_cat_ids) + 1  # +1 for background

        cats = self.coco.loadCats(all_cat_ids)
        self.id2name = {self.cat_id_to_label[c["id"]]: c["name"] for c in cats}
        self.id2name[0] = "__background__"

        print(
            f"  [COCO] {len(self.image_ids)} images | "
            f"{len(all_cat_ids)} classes | from {annotation_file}"
        )

    # ─── public helpers ───
    def get_class_names(self) -> list:
        """Return class names as a list (1-indexed), not including background."""
        return [self.id2name[i] for i in range(1, self.num_classes)]

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_info = self.coco.loadImgs(image_id)[0]
        image_path = self.image_dir / image_info["file_name"]
        image = Image.open(image_path).convert("RGB")

        ann_ids = self.coco.getAnnIds(imgIds=image_id, iscrowd=False)
        annotations = self.coco.loadAnns(ann_ids)

        boxes, labels, areas, iscrowd = [], [], [], []
        for ann in annotations:
            x, y, w, h = ann["bbox"]
            if w <= 0 or h <= 0:
                continue
            # COCO [x, y, w, h] → [x1, y1, x2, y2]
            boxes.append([x, y, x + w, y + h])
            labels.append(self.cat_id_to_label[ann["category_id"]])
            areas.append(ann.get("area", w * h))
            iscrowd.append(ann.get("iscrowd", 0))

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            areas = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
            areas = torch.as_tensor(areas, dtype=torch.float32)
            iscrowd = torch.as_tensor(iscrowd, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([image_id]),
            "area": areas,
            "iscrowd": iscrowd,
        }

        if self.augmentation:
            image, target = self.augmentation(image, target)
        else:
            image = F.to_tensor(image)

        return image, target


# ─────────────────────────────────────────────────
#  YOLO-Format Dataset
# ─────────────────────────────────────────────────
class YoloDetectionDataset(Dataset):
    """
    Dataset for **YOLO-format** annotations.

    Expected layout:
        split_dir/
        ├── images/
        │   ├── img_001.jpg
        │   └── ...
        └── labels/
            ├── img_001.txt
            └── ...

    Each .txt label file has one line per object:
        class_id  center_x  center_y  width  height   (all normalized 0-1)

    Class names are loaded from `data.yaml`:
        nc: 3
        names: ['cat', 'dog', 'bird']

    Args:
        image_dir    : path to the `images/` folder
        labels_dir   : path to the `labels/` folder
        class_names  : list of class name strings
        augmentation : optional DetectionAugmentation instance
    """

    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

    def __init__(
        self,
        image_dir: str,
        labels_dir: str,
        class_names: list,
        augmentation=None,
    ):
        self.image_dir = Path(image_dir)
        self.labels_dir = Path(labels_dir)
        self.class_names = class_names
        self.num_classes = len(class_names) + 1  # +1 for background
        self.augmentation = augmentation

        # id2name  (0 = background, 1.. = user classes)
        self.id2name = {0: "__background__"}
        for idx, name in enumerate(class_names):
            self.id2name[idx + 1] = name

        # Gather image files
        self.image_files = sorted(
            f for f in self.image_dir.iterdir()
            if f.suffix.lower() in self.IMAGE_EXTENSIONS
        )

        print(
            f"  [YOLO] {len(self.image_files)} images | "
            f"{len(class_names)} classes | from {labels_dir}"
        )

    # ─── public helpers ───
    def get_class_names(self) -> list:
        return list(self.class_names)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image_path = self.image_files[idx]
        image = Image.open(image_path).convert("RGB")
        img_w, img_h = image.size

        label_path = self.labels_dir / (image_path.stem + ".txt")

        boxes, labels = [], []
        if label_path.exists():
            with open(label_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    class_id = int(parts[0])
                    cx = float(parts[1])
                    cy = float(parts[2])
                    w = float(parts[3])
                    h = float(parts[4])

                    # YOLO normalized (cx, cy, w, h) → absolute (x1, y1, x2, y2)
                    x1 = max(0, (cx - w / 2) * img_w)
                    y1 = max(0, (cy - h / 2) * img_h)
                    x2 = min(img_w, (cx + w / 2) * img_w)
                    y2 = min(img_h, (cy + h / 2) * img_h)

                    if x2 > x1 and y2 > y1:
                        boxes.append([x1, y1, x2, y2])
                        labels.append(class_id + 1)  # +1 because 0 = background

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)

        areas = (
            (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            if len(boxes) > 0
            else torch.zeros((0,), dtype=torch.float32)
        )

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx]),
            "area": areas,
            "iscrowd": torch.zeros(len(boxes), dtype=torch.int64),
        }

        if self.augmentation:
            image, target = self.augmentation(image, target)
        else:
            image = F.to_tensor(image)

        return image, target


# ─────────────────────────────────────────────────
#  Pascal VOC-Format Dataset
# ─────────────────────────────────────────────────
class VocDetectionDataset(Dataset):
    """
    Dataset for **Pascal VOC-format** annotations (one XML file per image).

    Expected layout:
        split_dir/
        ├── images/          (or JPEGImages/)
        │   ├── img_001.jpg
        │   └── ...
        └── labels/          (or Annotations/)  ← XML files
            ├── img_001.xml
            └── ...

    Args:
        image_dir       : path to the images folder
        annotations_dir : path to the folder containing .xml files
        class_names     : list of class name strings (auto-detected if None)
        augmentation    : optional DetectionAugmentation instance
    """

    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

    def __init__(
        self,
        image_dir: str,
        annotations_dir: str,
        class_names: list = None,
        augmentation=None,
    ):
        self.image_dir = Path(image_dir)
        self.annotations_dir = Path(annotations_dir)
        self.augmentation = augmentation

        # Collect all XML annotation files
        self.xml_files = sorted(
            f for f in self.annotations_dir.iterdir() if f.suffix.lower() == ".xml"
        )

        # Auto-detect class names from all XMLs if not provided
        if class_names is None:
            class_names_set = set()
            for xml_file in self.xml_files:
                try:
                    tree = ET.parse(xml_file)
                    for obj in tree.getroot().findall("object"):
                        name_el = obj.find("name")
                        if name_el is not None:
                            class_names_set.add(name_el.text)
                except ET.ParseError:
                    pass
            class_names = sorted(class_names_set)

        self.class_names = class_names
        self.num_classes = len(class_names) + 1  # +1 for background
        self.name_to_label = {name: idx + 1 for idx, name in enumerate(class_names)}
        self.id2name = {0: "__background__"}
        for idx, name in enumerate(class_names):
            self.id2name[idx + 1] = name

        print(
            f"  [VOC] {len(self.xml_files)} images | "
            f"{len(class_names)} classes | from {annotations_dir}"
        )

    def get_class_names(self) -> list:
        return list(self.class_names)

    def __len__(self):
        return len(self.xml_files)

    def __getitem__(self, idx):
        xml_file = self.xml_files[idx]
        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()
        except ET.ParseError as e:
            raise RuntimeError(f"Error parsing {xml_file}: {e}")

        # Image filename
        filename_el = root.find("filename")
        filename = (
            filename_el.text if filename_el is not None else xml_file.stem + ".jpg"
        )
        image_path = self.image_dir / filename
        if not image_path.exists():
            # Try matching by stem with any extension
            candidates = list(self.image_dir.glob(xml_file.stem + ".*"))
            candidates = [c for c in candidates if c.suffix.lower() in self.IMAGE_EXTENSIONS]
            if candidates:
                image_path = candidates[0]
            else:
                raise FileNotFoundError(f"Image not found for annotation: {xml_file}")

        image = Image.open(image_path).convert("RGB")
        img_w, img_h = image.size

        boxes, labels = [], []
        for obj in root.findall("object"):
            name_el = obj.find("name")
            if name_el is None:
                continue
            class_name = name_el.text
            label = self.name_to_label.get(class_name)
            if label is None:
                continue  # skip unknown classes

            bndbox = obj.find("bndbox")
            if bndbox is None:
                continue
            xmin = float(bndbox.find("xmin").text)
            ymin = float(bndbox.find("ymin").text)
            xmax = float(bndbox.find("xmax").text)
            ymax = float(bndbox.find("ymax").text)

            # Clamp and validate
            xmin = max(0.0, xmin)
            ymin = max(0.0, ymin)
            xmax = min(img_w, xmax)
            ymax = min(img_h, ymax)
            if xmax > xmin and ymax > ymin:
                boxes.append([xmin, ymin, xmax, ymax])
                labels.append(label)

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)

        areas = (
            (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            if len(boxes) > 0
            else torch.zeros((0,), dtype=torch.float32)
        )

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx]),
            "area": areas,
            "iscrowd": torch.zeros(len(boxes), dtype=torch.int64),
        }

        if self.augmentation:
            image, target = self.augmentation(image, target)
        else:
            image = F.to_tensor(image)

        return image, target


# ─────────────────────────────────────────────────
#  abs_xywh-Format Dataset  (WiderFace / pixel coords)
# ─────────────────────────────────────────────────
class AbsXYWHDetectionDataset(Dataset):
    """
    Dataset for **abs_xywh-format** annotations (WiderFace-style).

    Each .txt label file has one line per object:
        x_min  y_min  width  height  class_id   (all in absolute pixels)

    Expected layout:
        split_dir/
        ├── images/
        │   ├── img_001.jpg
        │   └── ...
        └── Annotation/       ← .txt files with pixel coordinates
            ├── img_001.txt
            └── ...

    Args:
        image_dir    : path to the images folder
        labels_dir   : path to the labels folder (default: Annotation)
        class_names  : list of class name strings
        augmentation : optional DetectionAugmentation instance
    """

    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

    def __init__(
        self,
        image_dir: str,
        labels_dir: str,
        class_names: list,
        augmentation=None,
    ):
        self.image_dir = Path(image_dir)
        self.labels_dir = Path(labels_dir)
        self.class_names = class_names
        self.num_classes = len(class_names) + 1  # +1 for background
        self.augmentation = augmentation

        self.id2name = {0: "__background__"}
        for idx, name in enumerate(class_names):
            self.id2name[idx + 1] = name

        self.image_files = sorted(
            f for f in self.image_dir.iterdir()
            if f.suffix.lower() in self.IMAGE_EXTENSIONS
        )

        print(
            f"  [abs_xywh] {len(self.image_files)} images | "
            f"{len(class_names)} classes | from {labels_dir}"
        )

    def get_class_names(self) -> list:
        return list(self.class_names)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image_path = self.image_files[idx]
        image = Image.open(image_path).convert("RGB")
        img_w, img_h = image.size

        label_path = self.labels_dir / (image_path.stem + ".txt")

        boxes, labels = [], []
        if label_path.exists():
            with open(label_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    x_min  = float(parts[0])
                    y_min  = float(parts[1])
                    w      = float(parts[2])
                    h      = float(parts[3])
                    cls_id = int(parts[4])

                    # Clamp to image bounds, then convert to x1y1x2y2
                    x_min = max(0.0, x_min)
                    y_min = max(0.0, y_min)
                    w = min(w, img_w - x_min)
                    h = min(h, img_h - y_min)

                    if w > 0 and h > 0:
                        boxes.append([x_min, y_min, x_min + w, y_min + h])
                        labels.append(cls_id + 1)  # +1 because 0 = background

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)

        areas = (
            (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            if len(boxes) > 0
            else torch.zeros((0,), dtype=torch.float32)
        )

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx]),
            "area": areas,
            "iscrowd": torch.zeros(len(boxes), dtype=torch.int64),
        }

        if self.augmentation:
            image, target = self.augmentation(image, target)
        else:
            image = F.to_tensor(image)

        return image, target


# ─────────────────────────────────────────────────
#  Config loaders
# ─────────────────────────────────────────────────
def load_yolo_config(yaml_path: str) -> list:
    """Load class names from a YOLO `data.yaml` file."""
    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)
    class_names = cfg.get("names", [])
    nc = cfg.get("nc", len(class_names))
    assert len(class_names) == nc, (
        f"Mismatch: nc={nc} but {len(class_names)} names in {yaml_path}"
    )
    return class_names


def load_coco_class_names(annotation_file: str) -> list:
    """Load class names from a COCO annotations.json."""
    with open(annotation_file, "r") as f:
        data = json.load(f)
    categories = sorted(data.get("categories", []), key=lambda c: c["id"])
    return [c["name"] for c in categories]
