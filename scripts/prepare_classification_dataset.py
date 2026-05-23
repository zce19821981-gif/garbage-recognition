from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from garbage_recognition.constants import CLASS_NAMES
from garbage_recognition.utils import clear_and_create_dir, ensure_dir, parse_yolo_label_file, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="根据检测标签裁剪分类训练样本。")
    parser.add_argument("--detect-root", type=Path, default=PROJECT_ROOT / "datasets" / "garbage_detect")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "datasets" / "garbage_cls")
    parser.add_argument("--padding", type=float, default=0.04, help="在框外额外保留的比例边距。")
    parser.add_argument("--min-size", type=int, default=24)
    parser.add_argument("--clear", action="store_true", help="重新生成前清空输出目录。")
    return parser.parse_args()


def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(value, high))


def main() -> None:
    args = parse_args()
    detect_root = args.detect_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    if args.clear or not output_root.exists():
        clear_and_create_dir(output_root)

    counters: dict[str, Counter[str]] = {split: Counter() for split in ("train", "val", "test")}
    total_crops = 0

    for split in ("train", "val", "test"):
        for class_name in CLASS_NAMES:
            ensure_dir(output_root / split / class_name)

        image_paths = sorted((detect_root / "images" / split).glob("*"))
        for image_path in image_paths:
            label_path = detect_root / "labels" / split / f"{image_path.stem}.txt"
            if not label_path.exists():
                continue

            image = cv2.imread(str(image_path))
            if image is None:
                continue
            height, width = image.shape[:2]

            for box_index, (cls_id, xc, yc, bw, bh) in enumerate(parse_yolo_label_file(label_path), start=1):
                box_w = bw * width
                box_h = bh * height
                pad_x = box_w * args.padding
                pad_y = box_h * args.padding
                x1 = clamp(int((xc * width) - (box_w / 2) - pad_x), 0, width - 1)
                y1 = clamp(int((yc * height) - (box_h / 2) - pad_y), 0, height - 1)
                x2 = clamp(int((xc * width) + (box_w / 2) + pad_x), 1, width)
                y2 = clamp(int((yc * height) + (box_h / 2) + pad_y), 1, height)

                if x2 - x1 < args.min_size or y2 - y1 < args.min_size:
                    continue

                crop = image[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                class_name = CLASS_NAMES[cls_id]
                counters[split][class_name] += 1
                total_crops += 1
                crop_name = f"{image_path.stem}_obj{box_index:02d}.jpg"
                crop_path = output_root / split / class_name / crop_name
                cv2.imwrite(str(crop_path), crop)

    summary = {
        "detect_root": str(detect_root),
        "output_root": str(output_root),
        "class_names": CLASS_NAMES,
        "num_crops": total_crops,
        "split_counts": {split: dict(counter) for split, counter in counters.items()},
    }
    write_json(output_root / "summary.json", summary)

    print("分类裁剪数据集生成完成。")
    print(f"输出目录: {output_root}")
    print(f"总裁剪数量: {total_crops}")
    print(f"分类分布: {summary['split_counts']}")


if __name__ == "__main__":
    main()
