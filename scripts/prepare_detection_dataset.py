from __future__ import annotations

import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from garbage_recognition.constants import CLASS_NAMES, RAW_DATA_ROOT
from garbage_recognition.utils import (
    choose_split,
    clear_and_create_dir,
    count_label_objects,
    discover_source_pairs,
    ensure_dir,
    find_matching_image,
    label_image_stem,
    parse_yolo_label_file,
    safe_stem,
    shuffled_items,
    split_counts,
    write_json,
    write_yaml,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="整理生活垃圾 YOLO 检测数据集。")
    parser.add_argument("--source-root", type=Path, default=RAW_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "datasets" / "garbage_detect")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--clear", action="store_true", help="重新生成前清空输出目录。")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = args.output_root.expanduser().resolve()
    if args.clear or not output_root.exists():
        clear_and_create_dir(output_root)

    for split in ("train", "val", "test"):
        ensure_dir(output_root / "images" / split)
        ensure_dir(output_root / "labels" / split)

    pairs = discover_source_pairs(args.source_root.expanduser().resolve())
    manifest: list[dict[str, object]] = []
    split_file_counter: Counter[str] = Counter()
    split_object_counter: dict[str, Counter[str]] = {split: Counter() for split in ("train", "val", "test")}

    for pair_index, pair in enumerate(pairs):
        label_files = sorted(
            path
            for path in Path(pair["label_dir"]).iterdir()
            if path.is_file() and path.name != "classes.txt" and not path.name.startswith(".")
        )
        shuffled = shuffled_items(label_files, args.seed + pair_index)
        train_count, val_count, test_count = split_counts(len(shuffled), args.train_ratio, args.val_ratio)
        print(
            f"{pair['scene_id']} | {Path(pair['photo_dir']).name} -> "
            f"train={train_count}, val={val_count}, test={test_count}"
        )

        for item_index, label_path in enumerate(tqdm(shuffled, desc=str(pair["scene_id"]), leave=False), start=1):
            split = choose_split(item_index - 1, train_count, val_count)
            stem = label_image_stem(label_path.name)
            image_path = find_matching_image(Path(pair["photo_dir"]), stem)
            label_rows = parse_yolo_label_file(label_path)
            if not label_rows:
                continue

            dest_stem = f"{pair['scene_id']}_{item_index:03d}_{safe_stem(stem)}"
            image_dest = output_root / "images" / split / f"{dest_stem}{image_path.suffix.lower()}"
            label_dest = output_root / "labels" / split / f"{dest_stem}.txt"

            shutil.copy2(image_path, image_dest)
            label_dest.write_text(
                "\n".join(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for cls, xc, yc, w, h in label_rows) + "\n",
                encoding="utf-8",
            )

            split_file_counter[split] += 1
            for cls_id, *_ in label_rows:
                split_object_counter[split][CLASS_NAMES[cls_id]] += 1

            manifest.append(
                {
                    "split": split,
                    "scene_id": pair["scene_id"],
                    "scene_name": Path(pair["photo_dir"]).name,
                    "source_image": str(image_path),
                    "source_label": str(label_path),
                    "image": str(image_dest),
                    "label": str(label_dest),
                }
            )

    dataset_yaml = {
        "path": str(output_root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {idx: name for idx, name in enumerate(CLASS_NAMES)},
    }
    write_yaml(PROJECT_ROOT / "configs" / "data" / "garbage_detect.yaml", dataset_yaml)

    label_counts = {
        split: count_label_objects(sorted((output_root / "labels" / split).glob("*.txt")))
        for split in ("train", "val", "test")
    }
    summary = {
        "source_root": str(args.source_root),
        "output_root": str(output_root),
        "class_names": CLASS_NAMES,
        "num_images": dict(split_file_counter),
        "num_objects": {split: dict(counter) for split, counter in split_object_counter.items()},
        "label_counts": label_counts,
        "num_pairs": len(pairs),
    }
    write_json(output_root / "summary.json", summary)
    write_json(output_root / "manifest.json", {"items": manifest})

    print("\n检测数据集整理完成。")
    print(f"输出目录: {output_root}")
    print(f"图片数量: {dict(split_file_counter)}")
    print(f"目标数量: {summary['num_objects']}")


if __name__ == "__main__":
    main()
