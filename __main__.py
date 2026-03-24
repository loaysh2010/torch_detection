"""
__main__.py — Entry point for `python -m torch_detection`
=============================================================

When invoked without sub-commands, prints usage information.
Use `python -m torch_detection.train` or
    `python -m torch_detection.predict` directly.
"""

from .models import list_available_models


def main():
    models = list_available_models()

    print("""
╔══════════════════════════════════════════════════════════════╗
║          Detection Framework — PyTorch / torchvision        ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  Sub-commands:                                               ║
║    python -m torch_detection.train    — Train a model    ║
║    python -m torch_detection.predict  — Run inference    ║
║                                                              ║
║  Quick help:                                                 ║
║    python -m torch_detection.train   --help              ║
║    python -m torch_detection.predict --help              ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
""")

    print("  Available models:")
    for name in models:
        print(f"    • {name}")
    print()

    print("  Dataset formats:")
    print("    • coco  — annotations.json per split")
    print("    • yolo  — .txt labels + data.yaml")
    print()

    print("  Example — Train Faster R-CNN v2 on COCO-format data:")
    print("    python -m torch_detection.train \\")
    print("        --dataset_path ./my_dataset --format coco \\")
    print("        --model fasterrcnn_resnet50_fpn_v2 --num_epochs 50")
    print()

    print("  Example — Inference with a trained checkpoint:")
    print("    python -m torch_detection.predict \\")
    print("        --checkpoint output/best_model.pt \\")
    print("        --source photo.jpg --save_path result.jpg")
    print()

    print("  Example — Live webcam with COCO pretrained model:")
    print("    python -m torch_detection.predict \\")
    print("        --coco_pretrained --model retinanet_resnet50_fpn_v2 \\")
    print("        --webcam")
    print()


if __name__ == "__main__":
    main()
