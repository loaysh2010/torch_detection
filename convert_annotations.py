"""
Universal Detection Annotation Format Converter
=================================================
Converts between any pair of these annotation formats:
    • YOLO        — class_id  cx  cy  w  h   (normalized, one .txt per image)
    • COCO        — annotations.json          (one JSON per split)
    • Pascal VOC  — per-image XML files       (PASCAL VOC / ImageNet style)
    • Label Studio — tasks JSON               (for import into Label Studio)
    • abs_xywh    — x_min  y_min  w  h  class_id  (absolute pixels, one .txt per image) Also known as WiderFace format

Architecture:
    ┌──────────┐       ┌──────────────────┐       ┌──────────┐
    │  Reader   │ ───▶  │  Internal Repr.  │ ───▶  │  Writer  │
    │ (source)  │       │  (ImageRecord)   │       │ (target) │
    └──────────┘       └──────────────────┘       └──────────┘
    All conversions pass through a unified internal representation.

Expected directory layouts per format:
─── YOLO ───
    split/
    ├── images/
    └── labels/            (+ data.yaml with class names)

─── COCO ───
    split/
    ├── images/
    └── annotations.json

─── Pascal VOC ───
    split/
    ├── images/   (or JPEGImages/)
    └── labels/   (or Annotations/)   ← XML files

─── Label Studio ───
    split/
    ├── images/
    └── tasks.json

─── abs_xywh (WiderFace) ───
    split/
    ├── images/
    └── Annotation/         ← .txt files:  x_min  y_min  w  h  class_id

Usage examples:
    # YOLO  →  COCO
    python convert_annotations.py \\
        --source_format yolo --target_format coco \\
        --dataset_path ./DATA/WiderFace \\
        --splits Train Val \\
        --class_names face

    # COCO  →  YOLO
    python convert_annotations.py \\
        --source_format coco --target_format yolo \\
        --dataset_path ./DATA/WiderFace \\
        --splits Train Val

    # YOLO  →  Label Studio
    python convert_annotations.py \\
        --source_format yolo --target_format labelstudio \\
        --dataset_path ./DATA/WiderFace \\
        --splits Train \\
        --class_names face \\
        --ls_image_prefix "/data/local-files/?d=images/"

    # Pascal VOC  →  COCO
    python convert_annotations.py \\
        --source_format voc --target_format coco \\
        --dataset_path ./my_dataset \\
        --splits train val

    # COCO  →  Pascal VOC
    python convert_annotations.py \\
        --source_format coco --target_format voc \\
        --dataset_path ./my_dataset \\
        --splits train val

    # abs_xywh (WiderFace Annotation/)  →  COCO
    python convert_annotations.py \\
        --source_format abs_xywh --target_format coco \\
        --dataset_path ./DATA/WiderFace \\
        --splits Train Val \\
        --class_names face \\
        --source_labels_dir Annotation

    # COCO  →  abs_xywh
    python convert_annotations.py \\
        --source_format coco --target_format abs_xywh \\
        --dataset_path ./my_dataset \\
        --splits train val

    # Using data.yaml for class names (YOLO source)
    python convert_annotations.py \\
        --source_format yolo --target_format coco \\
        --dataset_path ./DATA/egg_detection \\
        --splits train val \\
        --data_yaml data.yaml

Requirements:
    pip install Pillow pyyaml tqdm
"""

import os
import json
import yaml
import uuid
import argparse
from PIL import Image
from tqdm import tqdm
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Tuple
from xml.etree import ElementTree as ET
from xml.dom import minidom

# =================================================================#
#                 Internal Representation
# =================================================================#
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


@dataclass
class BBox:
    """Single bounding box in absolute pixels: (x_min, y_min, width, height)."""

    class_name: str
    x_min: float
    y_min: float
    width: float
    height: float

    @property
    def x_max(self):
        return self.x_min + self.width

    @property
    def y_max(self):
        return self.y_min + self.height

    @property
    def area(self):
        return self.width * self.height

    @property
    def cx(self):
        return self.x_min + self.width / 2.0

    @property
    def cy(self):
        return self.y_min + self.height / 2.0


@dataclass
class ImageRecord:
    """All annotations for a single image."""

    file_name: str
    width: int
    height: int
    bboxes: List[BBox] = field(default_factory=list)


# =================================================================#
#                        READERS
# =================================================================#
class YOLOReader:
    """Read YOLO-format labels (class_id cx cy w h — normalized)."""

    def __init__(self, images_dir, labels_dir, class_names):
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.class_names = class_names

    def read(self) -> List[ImageRecord]:
        records = []
        image_files = sorted(
            [
                f
                for f in self.images_dir.iterdir()
                if f.suffix.lower() in IMAGE_EXTENSIONS
            ]
        )

        for img_file in tqdm(image_files, desc="  Reading YOLO", leave=False):
            try:
                img = Image.open(img_file)
                img_w, img_h = img.size
            except Exception as e:
                print(f"  ⚠ Skipping {img_file.name}: {e}")
                continue

            record = ImageRecord(file_name=img_file.name, width=img_w, height=img_h)

            label_file = self.labels_dir / (img_file.stem + ".txt")
            if label_file.exists():
                with open(label_file, "r") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        parts = line.split()
                        if len(parts) < 5:
                            continue

                        class_id = int(parts[0])
                        cx = float(parts[1]) * img_w
                        cy = float(parts[2]) * img_h
                        w = float(parts[3]) * img_w
                        h = float(parts[4]) * img_h

                        x_min = max(0.0, cx - w / 2.0)
                        y_min = max(0.0, cy - h / 2.0)
                        w = min(w, img_w - x_min)
                        h = min(h, img_h - y_min)

                        if w > 0 and h > 0:
                            name = (
                                self.class_names[class_id]
                                if class_id < len(self.class_names)
                                else f"class_{class_id}"
                            )
                            record.bboxes.append(BBox(name, x_min, y_min, w, h))

            records.append(record)
        return records


class COCOReader:
    """Read COCO annotations.json."""

    def __init__(self, images_dir, annotation_file):
        self.images_dir = Path(images_dir)
        self.annotation_file = annotation_file

    def read(self) -> Tuple[List[ImageRecord], List[str]]:
        with open(self.annotation_file, "r") as f:
            data = json.load(f)

        # Build lookup maps
        cat_map = {c["id"]: c["name"] for c in data.get("categories", [])}
        class_names = [cat_map[cid] for cid in sorted(cat_map.keys())]

        img_map = {}
        for img_info in data.get("images", []):
            img_map[img_info["id"]] = ImageRecord(
                file_name=img_info["file_name"],
                width=img_info["width"],
                height=img_info["height"],
            )

        for ann in data.get("annotations", []):
            img_id = ann["image_id"]
            if img_id not in img_map:
                continue
            x, y, w, h = ann["bbox"]
            cat_name = cat_map.get(ann["category_id"], f"class_{ann['category_id']}")

            if w > 0 and h > 0:
                img_map[img_id].bboxes.append(BBox(cat_name, x, y, w, h))

        records = sorted(img_map.values(), key=lambda r: r.file_name)
        return records, class_names


class VOCReader:
    """Read Pascal VOC XML annotations."""

    def __init__(self, images_dir, annotations_dir):
        self.images_dir = Path(images_dir)
        self.annotations_dir = Path(annotations_dir)

    def read(self) -> Tuple[List[ImageRecord], List[str]]:
        records = []
        class_names_set = set()

        xml_files = sorted(
            [f for f in self.annotations_dir.iterdir() if f.suffix.lower() == ".xml"]
        )

        for xml_file in tqdm(xml_files, desc="  Reading VOC", leave=False):
            try:
                tree = ET.parse(xml_file)
                root = tree.getroot()
            except ET.ParseError as e:
                print(f"  ⚠ Skipping {xml_file.name}: {e}")
                continue

            filename_el = root.find("filename")
            filename = (
                filename_el.text if filename_el is not None else xml_file.stem + ".jpg"
            )

            size = root.find("size")
            if size is not None:
                w = int(size.find("width").text)
                h = int(size.find("height").text)
            else:
                # Fallback: read from actual image
                img_path = self.images_dir / filename
                if img_path.exists():
                    img = Image.open(img_path)
                    w, h = img.size
                else:
                    print(f"  ⚠ No size info and image not found: {filename}")
                    continue

            record = ImageRecord(file_name=filename, width=w, height=h)

            for obj in root.findall("object"):
                name_el = obj.find("name")
                if name_el is None:
                    continue
                class_name = name_el.text
                class_names_set.add(class_name)

                bndbox = obj.find("bndbox")
                if bndbox is None:
                    continue

                xmin = float(bndbox.find("xmin").text)
                ymin = float(bndbox.find("ymin").text)
                xmax = float(bndbox.find("xmax").text)
                ymax = float(bndbox.find("ymax").text)

                bw = xmax - xmin
                bh = ymax - ymin
                if bw > 0 and bh > 0:
                    record.bboxes.append(BBox(class_name, xmin, ymin, bw, bh))

            records.append(record)

        class_names = sorted(class_names_set)
        return records, class_names


class LabelStudioReader:
    """Read Label Studio JSON tasks."""

    def __init__(self, images_dir, json_file):
        self.images_dir = Path(images_dir)
        self.json_file = json_file

    def read(self) -> Tuple[List[ImageRecord], List[str]]:
        with open(self.json_file, "r") as f:
            tasks = json.load(f)

        records = []
        class_names_set = set()

        for task in tqdm(tasks, desc="  Reading Label Studio", leave=False):
            # Extract image path from data
            data = task.get("data", {})
            # Try common keys: "image", "img", or first URL-like value
            image_url = data.get("image") or data.get("img") or ""
            file_name = Path(image_url).name if image_url else ""

            # Get annotations (could be "annotations" or "predictions")
            ann_list = task.get("annotations", task.get("predictions", []))
            if not ann_list:
                continue

            # Use the first annotation set
            results = ann_list[0].get("result", [])

            # Get image dimensions from first result or from actual image
            img_w, img_h = None, None
            for r in results:
                if "original_width" in r and "original_height" in r:
                    img_w = r["original_width"]
                    img_h = r["original_height"]
                    break

            if img_w is None or img_h is None:
                img_path = self.images_dir / file_name
                if img_path.exists():
                    img = Image.open(img_path)
                    img_w, img_h = img.size
                else:
                    print(f"  ⚠ Cannot determine dimensions for: {file_name}")
                    continue

            record = ImageRecord(file_name=file_name, width=img_w, height=img_h)

            for r in results:
                if r.get("type") != "rectanglelabels":
                    continue
                value = r.get("value", {})
                labels = value.get("rectanglelabels", [])
                if not labels:
                    continue

                class_name = labels[0]
                class_names_set.add(class_name)

                # Label Studio uses percentages (0-100)
                x_pct = value.get("x", 0)
                y_pct = value.get("y", 0)
                w_pct = value.get("width", 0)
                h_pct = value.get("height", 0)

                x_min = x_pct / 100.0 * img_w
                y_min = y_pct / 100.0 * img_h
                bw = w_pct / 100.0 * img_w
                bh = h_pct / 100.0 * img_h

                if bw > 0 and bh > 0:
                    record.bboxes.append(BBox(class_name, x_min, y_min, bw, bh))

            records.append(record)

        class_names = sorted(class_names_set)
        return records, class_names


class AbsXYWHReader:
    """
    Read absolute-pixel xywh labels (WiderFace Annotation/ format).
    Each line:  x_min  y_min  w  h  class_id  (values in pixels)
    """

    def __init__(self, images_dir, labels_dir, class_names):
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.class_names = class_names

    def read(self) -> List[ImageRecord]:
        records = []
        image_files = sorted(
            [
                f
                for f in self.images_dir.iterdir()
                if f.suffix.lower() in IMAGE_EXTENSIONS
            ]
        )

        for img_file in tqdm(image_files, desc="  Reading abs_xywh", leave=False):
            try:
                img = Image.open(img_file)
                img_w, img_h = img.size
            except Exception as e:
                print(f"  ⚠ Skipping {img_file.name}: {e}")
                continue

            record = ImageRecord(file_name=img_file.name, width=img_w, height=img_h)

            label_file = self.labels_dir / (img_file.stem + ".txt")
            if label_file.exists():
                with open(label_file, "r") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        parts = line.split()
                        if len(parts) < 5:
                            continue

                        x_min = float(parts[0])
                        y_min = float(parts[1])
                        w = float(parts[2])
                        h = float(parts[3])
                        class_id = int(parts[4])

                        # Clamp to image bounds
                        x_min = max(0.0, x_min)
                        y_min = max(0.0, y_min)
                        w = min(w, img_w - x_min)
                        h = min(h, img_h - y_min)

                        if w > 0 and h > 0:
                            name = (
                                self.class_names[class_id]
                                if class_id < len(self.class_names)
                                else f"class_{class_id}"
                            )
                            record.bboxes.append(BBox(name, x_min, y_min, w, h))

            records.append(record)
        return records


# =================================================================#
#                        WRITERS
# =================================================================#
class YOLOWriter:
    """Write YOLO-format labels."""

    def __init__(self, output_dir, class_names):
        self.output_dir = Path(output_dir)
        self.class_names = class_names
        self.class_to_id = {name: idx for idx, name in enumerate(class_names)}

    def write(self, records: List[ImageRecord]):
        self.output_dir.mkdir(parents=True, exist_ok=True)

        for record in tqdm(records, desc="  Writing YOLO", leave=False):
            label_file = self.output_dir / (Path(record.file_name).stem + ".txt")
            with open(label_file, "w") as f:
                for bbox in record.bboxes:
                    class_id = self.class_to_id.get(bbox.class_name, 0)
                    cx = bbox.cx / record.width
                    cy = bbox.cy / record.height
                    w = bbox.width / record.width
                    h = bbox.height / record.height
                    f.write(f"{class_id} {cx:.8f} {cy:.8f} {w:.8f} {h:.8f}\n")

        # Also write a classes.txt for reference
        classes_file = self.output_dir / "classes.txt"
        with open(classes_file, "w") as f:
            for name in self.class_names:
                f.write(f"{name}\n")

        print(f"  📝 YOLO labels written to: {self.output_dir}")
        print(f"     classes.txt: {', '.join(self.class_names)}")


class COCOWriter:
    """Write COCO annotations.json."""

    def __init__(self, output_path, class_names):
        self.output_path = Path(output_path)
        self.class_names = class_names

    def write(self, records: List[ImageRecord]):
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # Build categories (1-indexed)
        categories = []
        name_to_id = {}
        for idx, name in enumerate(self.class_names):
            cat_id = idx + 1
            categories.append(
                {
                    "id": cat_id,
                    "name": name,
                    "supercategory": name,
                }
            )
            name_to_id[name] = cat_id

        images = []
        annotations = []
        ann_id = 1

        for img_id, record in enumerate(records, start=1):
            images.append(
                {
                    "id": img_id,
                    "file_name": record.file_name,
                    "width": record.width,
                    "height": record.height,
                }
            )

            for bbox in record.bboxes:
                cat_id = name_to_id.get(bbox.class_name, 1)
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": cat_id,
                        "bbox": [
                            round(bbox.x_min, 2),
                            round(bbox.y_min, 2),
                            round(bbox.width, 2),
                            round(bbox.height, 2),
                        ],
                        "area": round(bbox.area, 2),
                        "iscrowd": 0,
                        "segmentation": [],
                    }
                )
                ann_id += 1

        coco_json = {
            "info": {
                "description": "Converted by convert_annotations.py",
                "version": "1.0",
                "year": datetime.now().year,
                "date_created": datetime.now().isoformat(),
            },
            "licenses": [],
            "images": images,
            "annotations": annotations,
            "categories": categories,
        }

        with open(self.output_path, "w") as f:
            json.dump(coco_json, f, indent=2)

        print(f"  📝 COCO JSON written to: {self.output_path}")
        print(
            f"     {len(images)} images | {len(annotations)} annotations | "
            f"{len(categories)} categories"
        )


class VOCWriter:
    """Write Pascal VOC XML annotations."""

    def __init__(self, output_dir, folder_name="images"):
        self.output_dir = Path(output_dir)
        self.folder_name = folder_name

    def write(self, records: List[ImageRecord]):
        self.output_dir.mkdir(parents=True, exist_ok=True)

        for record in tqdm(records, desc="  Writing VOC", leave=False):
            root = ET.Element("annotation")

            ET.SubElement(root, "folder").text = self.folder_name
            ET.SubElement(root, "filename").text = record.file_name

            source = ET.SubElement(root, "source")
            ET.SubElement(source, "database").text = "Unknown"

            size = ET.SubElement(root, "size")
            ET.SubElement(size, "width").text = str(record.width)
            ET.SubElement(size, "height").text = str(record.height)
            ET.SubElement(size, "depth").text = "3"

            ET.SubElement(root, "segmented").text = "0"

            for bbox in record.bboxes:
                obj = ET.SubElement(root, "object")
                ET.SubElement(obj, "name").text = bbox.class_name
                ET.SubElement(obj, "pose").text = "Unspecified"
                ET.SubElement(obj, "truncated").text = "0"
                ET.SubElement(obj, "difficult").text = "0"

                bndbox = ET.SubElement(obj, "bndbox")
                ET.SubElement(bndbox, "xmin").text = str(int(round(bbox.x_min)))
                ET.SubElement(bndbox, "ymin").text = str(int(round(bbox.y_min)))
                ET.SubElement(bndbox, "xmax").text = str(int(round(bbox.x_max)))
                ET.SubElement(bndbox, "ymax").text = str(int(round(bbox.y_max)))

            # Pretty-print XML
            xml_str = minidom.parseString(
                ET.tostring(root, encoding="unicode")
            ).toprettyxml(indent="  ")

            # Remove the XML declaration line that minidom adds
            xml_lines = xml_str.split("\n")
            xml_str = "\n".join(xml_lines[1:])

            xml_file = self.output_dir / (Path(record.file_name).stem + ".xml")
            with open(xml_file, "w") as f:
                f.write(xml_str)

        print(f"  📝 VOC XMLs written to: {self.output_dir}")
        print(f"     {len(records)} annotation files")


class LabelStudioWriter:
    """Write Label Studio JSON tasks for import."""

    def __init__(
        self,
        output_path,
        image_prefix="/data/local-files/?d=",
        from_name="label",
        to_name="image",
    ):
        self.output_path = Path(output_path)
        self.image_prefix = image_prefix
        self.from_name = from_name
        self.to_name = to_name

    def write(self, records: List[ImageRecord]):
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        tasks = []
        for record in tqdm(records, desc="  Writing Label Studio", leave=False):
            # Build the image URL/path
            image_url = self.image_prefix + record.file_name

            results = []
            for bbox in record.bboxes:
                # Label Studio uses percentages (0-100)
                x_pct = (bbox.x_min / record.width) * 100.0
                y_pct = (bbox.y_min / record.height) * 100.0
                w_pct = (bbox.width / record.width) * 100.0
                h_pct = (bbox.height / record.height) * 100.0

                result = {
                    "id": str(uuid.uuid4())[:8],
                    "type": "rectanglelabels",
                    "from_name": self.from_name,
                    "to_name": self.to_name,
                    "original_width": record.width,
                    "original_height": record.height,
                    "image_rotation": 0,
                    "value": {
                        "x": round(x_pct, 4),
                        "y": round(y_pct, 4),
                        "width": round(w_pct, 4),
                        "height": round(h_pct, 4),
                        "rotation": 0,
                        "rectanglelabels": [bbox.class_name],
                    },
                }
                results.append(result)

            task = {
                "data": {
                    "image": image_url,
                },
                "annotations": [
                    {
                        "result": results,
                    }
                ]
                if results
                else [],
            }
            tasks.append(task)

        with open(self.output_path, "w") as f:
            json.dump(tasks, f, indent=2)

        total_anns = sum(len(r.bboxes) for r in records)
        print(f"  📝 Label Studio JSON written to: {self.output_path}")
        print(f"     {len(tasks)} tasks | {total_anns} annotations")
        print(f"     Image prefix: {self.image_prefix}")


class AbsXYWHWriter:
    """
    Write absolute-pixel xywh labels (WiderFace Annotation/ format).
    Each line:  x_min  y_min  w  h  class_id  (values in pixels)
    """

    def __init__(self, output_dir, class_names):
        self.output_dir = Path(output_dir)
        self.class_names = class_names
        self.class_to_id = {name: idx for idx, name in enumerate(class_names)}

    def write(self, records: List[ImageRecord]):
        self.output_dir.mkdir(parents=True, exist_ok=True)

        for record in tqdm(records, desc="  Writing abs_xywh", leave=False):
            label_file = self.output_dir / (Path(record.file_name).stem + ".txt")
            with open(label_file, "w") as f:
                for bbox in record.bboxes:
                    class_id = self.class_to_id.get(bbox.class_name, 0)
                    x = int(round(bbox.x_min))
                    y = int(round(bbox.y_min))
                    w = int(round(bbox.width))
                    h = int(round(bbox.height))
                    f.write(f"{x} {y} {w} {h} {class_id}\n")

        print(f"  📝 abs_xywh labels written to: {self.output_dir}")
        print(f"     {len(records)} annotation files")


# =================================================================#
#               Summary & Verification
# =================================================================#
def print_conversion_summary(records: List[ImageRecord], class_names: List[str]):
    """Print statistics about the converted annotations."""
    total_images = len(records)
    total_bboxes = sum(len(r.bboxes) for r in records)
    images_with_ann = sum(1 for r in records if len(r.bboxes) > 0)
    images_without = total_images - images_with_ann

    # Class distribution
    class_counts = {}
    all_widths, all_heights, all_areas = [], [], []
    for r in records:
        for b in r.bboxes:
            class_counts[b.class_name] = class_counts.get(b.class_name, 0) + 1
            all_widths.append(b.width)
            all_heights.append(b.height)
            all_areas.append(b.area)

    print("\n  📊 Annotation Statistics:")
    print(f"     Total images          : {total_images}")
    print(f"     Images with boxes     : {images_with_ann}")
    print(f"     Images without boxes  : {images_without}")
    print(f"     Total bounding boxes  : {total_bboxes}")

    if total_bboxes > 0:
        avg_per_img = total_bboxes / total_images
        max_per_img = max(len(r.bboxes) for r in records)
        print(f"     Avg boxes/image       : {avg_per_img:.1f}")
        print(f"     Max boxes/image       : {max_per_img}")

        print("\n     Per-class distribution:")
        for name in class_names:
            count = class_counts.get(name, 0)
            pct = (count / total_bboxes) * 100
            bar = "█" * int(pct / 2)
            print(f"       {name:20s} : {count:6d}  ({pct:5.1f}%) {bar}")

        print("\n     Bbox size statistics (pixels):")
        print(
            f"       Width  — min: {min(all_widths):7.1f}  max: {max(all_widths):7.1f}  "
            f"mean: {sum(all_widths) / len(all_widths):7.1f}"
        )
        print(
            f"       Height — min: {min(all_heights):7.1f}  max: {max(all_heights):7.1f}  "
            f"mean: {sum(all_heights) / len(all_heights):7.1f}"
        )
        print(
            f"       Area   — min: {min(all_areas):7.1f}  max: {max(all_areas):7.1f}  "
            f"mean: {sum(all_areas) / len(all_areas):7.1f}"
        )


# =================================================================#
#               CLI Arguments
# =================================================================#
def parse_args():
    parser = argparse.ArgumentParser(
        description="Universal detection annotation converter: "
        "YOLO ↔ COCO ↔ Pascal VOC ↔ Label Studio ↔ abs_xywh",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # YOLO → COCO
  python convert_annotations.py \\
      -sf yolo -tf coco --dataset_path ./data --class_names face

  # COCO → YOLO
  python convert_annotations.py \\
      -sf coco -tf yolo --dataset_path ./data

  # YOLO → Label Studio
  python convert_annotations.py \\
      -sf yolo -tf labelstudio --dataset_path ./data --class_names face \\
      --ls_image_prefix "/data/local-files/?d=images/"

  # Pascal VOC → COCO
  python convert_annotations.py \\
      -sf voc -tf coco --dataset_path ./data

  # COCO → Pascal VOC
  python convert_annotations.py \\
      -sf coco -tf voc --dataset_path ./data

  # abs_xywh (WiderFace) → COCO
  python convert_annotations.py \\
      -sf abs_xywh -tf coco --dataset_path ./data --class_names face \\
      --source_labels_dir Annotation
        """,
    )

    # ---- Format ----
    parser.add_argument(
        "-sf",
        "--source_format",
        type=str,
        required=True,
        choices=["yolo", "coco", "voc", "labelstudio", "abs_xywh"],
        help="Source annotation format",
    )
    parser.add_argument(
        "-tf",
        "--target_format",
        type=str,
        required=True,
        choices=["yolo", "coco", "voc", "labelstudio", "abs_xywh"],
        help="Target annotation format",
    )

    # ---- Dataset ----
    parser.add_argument(
        "--dataset_path", type=str, required=True, help="Root path to the dataset"
    )
    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=["train", "val"],
        help="Sub-directories to convert (default: train val)",
    )
    parser.add_argument(
        "--images_dir",
        type=str,
        default="images",
        help="Images folder name (default: images)",
    )

    # ---- Source directories (override defaults) ----
    parser.add_argument(
        "--source_labels_dir",
        type=str,
        default=None,
        help="Source labels dir name. Defaults: YOLO='labels', VOC='labels', LS=n/a",
    )
    parser.add_argument(
        "--source_ann_file",
        type=str,
        default=None,
        help="Source annotation filename. Defaults: "
        "COCO='annotations.json', LS='tasks.json'",
    )

    # ---- Target directories (override defaults) ----
    parser.add_argument(
        "--target_labels_dir",
        type=str,
        default=None,
        help="Target labels dir name. Defaults: YOLO='labels_yolo', VOC='labels_voc'",
    )
    parser.add_argument(
        "--target_ann_file",
        type=str,
        default=None,
        help="Target annotation filename. Defaults: "
        "COCO='annotations.json', LS='tasks.json'",
    )

    # ---- Class info ----
    parser.add_argument(
        "--class_names",
        type=str,
        nargs="+",
        default=None,
        help="Class names (required for YOLO source). "
        "Auto-detected from COCO, VOC, and Label Studio.",
    )
    parser.add_argument(
        "--data_yaml",
        type=str,
        default=None,
        help="YOLO data.yaml filename (to read class names)",
    )

    # ---- Label Studio specific ----
    parser.add_argument(
        "--ls_image_prefix",
        type=str,
        default="/data/local-files/?d=",
        help="Label Studio image URL prefix (default: /data/local-files/?d=)",
    )
    parser.add_argument(
        "--ls_from_name",
        type=str,
        default="label",
        help="Label Studio from_name attribute (default: label)",
    )
    parser.add_argument(
        "--ls_to_name",
        type=str,
        default="image",
        help="Label Studio to_name attribute (default: image)",
    )

    return parser.parse_args()


# =================================================================#
#                   Default Paths
# =================================================================#
def get_source_labels_dir(fmt):
    """Default source labels directory name by format."""
    return {"yolo": "labels", "voc": "labels", "abs_xywh": "Annotation"}.get(fmt)


def get_source_ann_file(fmt):
    """Default source annotation filename by format."""
    return {"coco": "annotations.json", "labelstudio": "tasks.json"}.get(fmt)


def get_target_labels_dir(fmt):
    """Default target labels directory name by format."""
    return {
        "yolo": "labels_yolo",
        "voc": "labels_voc",
        "abs_xywh": "labels_abs_xywh",
    }.get(fmt)


def get_target_ann_file(fmt):
    """Default target annotation filename by format."""
    return {"coco": "annotations.json", "labelstudio": "tasks.json"}.get(fmt)


# =================================================================#
#                      Main
# =================================================================#
def main():
    args = parse_args()

    if args.source_format == args.target_format:
        print("❌ Source and target format are the same. Nothing to convert.")
        return

    # ---- Resolve class names for YOLO source (required) ----
    class_names = args.class_names
    if class_names is None and args.data_yaml:
        yaml_path = os.path.join(args.dataset_path, args.data_yaml)
        if os.path.exists(yaml_path):
            with open(yaml_path, "r") as f:
                cfg = yaml.safe_load(f)
            class_names = cfg.get("names", [])
            print(
                f"  Loaded {len(class_names)} classes from {yaml_path}: {class_names}"
            )
        else:
            print(f"  ⚠ data.yaml not found at {yaml_path}")

    if args.source_format in ("yolo", "abs_xywh") and not class_names:
        raise ValueError(
            "❌ --class_names or --data_yaml required when source format is YOLO or abs_xywh"
        )

    # ---- Resolve default directory/file names ----
    src_labels_dir = args.source_labels_dir or get_source_labels_dir(args.source_format)
    src_ann_file = args.source_ann_file or get_source_ann_file(args.source_format)
    tgt_labels_dir = args.target_labels_dir or get_target_labels_dir(args.target_format)
    tgt_ann_file = args.target_ann_file or get_target_ann_file(args.target_format)

    # ---- Header ----
    print("\n" + "=" * 60)
    print("   Universal Annotation Converter")
    print("=" * 60)
    print(f"  Source format  : {args.source_format.upper()}")
    print(f"  Target format  : {args.target_format.upper()}")
    print(f"  Dataset        : {args.dataset_path}")
    print(f"  Splits         : {args.splits}")
    if class_names:
        print(f"  Classes        : {class_names}")
    print("=" * 60)

    # ---- Process each split ----
    for split in args.splits:
        split_path = os.path.join(args.dataset_path, split)
        if not os.path.exists(split_path):
            print(f"\n  ⚠ Split not found, skipping: {split_path}")
            continue

        images_dir = os.path.join(split_path, args.images_dir)
        if not os.path.exists(images_dir):
            print(f"  ⚠ Images dir not found: {images_dir}")
            continue

        print(f"\n{'─' * 60}")
        print(f"  📂 Processing split: {split}")
        print(f"{'─' * 60}")

        # =============== READ ===============
        records = []
        detected_classes = class_names or []

        if args.source_format == "yolo":
            lbl_dir = os.path.join(split_path, src_labels_dir)
            assert os.path.exists(lbl_dir), f"❌ Labels dir not found: {lbl_dir}"
            reader = YOLOReader(images_dir, lbl_dir, class_names)
            records = reader.read()

        elif args.source_format == "coco":
            ann_path = os.path.join(split_path, src_ann_file)
            assert os.path.exists(ann_path), f"❌ Annotation file not found: {ann_path}"
            reader = COCOReader(images_dir, ann_path)
            records, detected_classes = reader.read()

        elif args.source_format == "voc":
            lbl_dir = os.path.join(split_path, src_labels_dir)
            assert os.path.exists(lbl_dir), f"❌ Annotations dir not found: {lbl_dir}"
            reader = VOCReader(images_dir, lbl_dir)
            records, detected_classes = reader.read()

        elif args.source_format == "labelstudio":
            ann_path = os.path.join(split_path, src_ann_file)
            assert os.path.exists(ann_path), f"❌ Tasks file not found: {ann_path}"
            reader = LabelStudioReader(images_dir, ann_path)
            records, detected_classes = reader.read()

        elif args.source_format == "abs_xywh":
            lbl_dir = os.path.join(split_path, src_labels_dir)
            assert os.path.exists(lbl_dir), f"❌ Labels dir not found: {lbl_dir}"
            reader = AbsXYWHReader(images_dir, lbl_dir, class_names)
            records = reader.read()

        # Use detected classes if not provided
        if not class_names:
            class_names = detected_classes
        # Merge: ensure all classes from records are in the list
        all_class_names_in_records = set()
        for r in records:
            for b in r.bboxes:
                all_class_names_in_records.add(b.class_name)
        for cn in sorted(all_class_names_in_records):
            if cn not in class_names:
                class_names.append(cn)

        print(
            f"  ✅ Read {len(records)} images with "
            f"{sum(len(r.bboxes) for r in records)} annotations"
        )
        print(f"     Classes: {class_names}")

        # =============== WRITE ===============
        if args.target_format == "yolo":
            out_dir = os.path.join(split_path, tgt_labels_dir)
            writer = YOLOWriter(out_dir, class_names)
            writer.write(records)

        elif args.target_format == "coco":
            out_path = os.path.join(split_path, tgt_ann_file)
            writer = COCOWriter(out_path, class_names)
            writer.write(records)

        elif args.target_format == "voc":
            out_dir = os.path.join(split_path, tgt_labels_dir)
            writer = VOCWriter(out_dir, folder_name=args.images_dir)
            writer.write(records)

        elif args.target_format == "labelstudio":
            out_path = os.path.join(split_path, tgt_ann_file)
            writer = LabelStudioWriter(
                out_path,
                image_prefix=args.ls_image_prefix,
                from_name=args.ls_from_name,
                to_name=args.ls_to_name,
            )
            writer.write(records)

        elif args.target_format == "abs_xywh":
            out_dir = os.path.join(split_path, tgt_labels_dir)
            writer = AbsXYWHWriter(out_dir, class_names)
            writer.write(records)

        # ---- Print stats ----
        print_conversion_summary(records, class_names)

    # ---- Done ----
    print("\n" + "=" * 60)
    print("  ✅ Conversion complete!")
    print("=" * 60)

    # Print Label Studio config hint if relevant
    if args.target_format == "labelstudio":
        print(f"""
  📌 Label Studio XML labeling config for your project:

  <View>
    <Image name="{args.ls_to_name}" value="$image"/>
    <RectangleLabels name="{args.ls_from_name}" toName="{args.ls_to_name}">
{chr(10).join(f'      <Label value="{cn}"/>' for cn in class_names)}
    </RectangleLabels>
  </View>
""")

    print()


# =================================================================#
if __name__ == "__main__":
    main()
