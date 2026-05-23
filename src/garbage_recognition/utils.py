from __future__ import annotations

import json
import random
import re
import shutil
from collections import Counter
from pathlib import Path

import yaml

from .constants import CLASS_NAMES


def default_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def normalize_dir_name(name: str) -> str:
    value = name.strip()
    value = value.replace("--副本", "")
    value = value.replace("- 副本", "")
    value = value.replace("副本", "")
    value = value.replace("，", "")
    value = value.replace(",", "")
    value = value.replace(" ", "")
    value = value.replace("-", "")
    value = value.replace("_", "")
    return value


def safe_stem(name: str) -> str:
    value = name.strip()
    value = re.sub(r"\.xml$", "", value, flags=re.IGNORECASE)
    value = re.sub(r"[^A-Za-z0-9]+", "_", value)
    value = value.strip("_")
    return value or "sample"


def label_image_stem(label_name: str) -> str:
    if label_name.endswith(".xml.txt"):
        return label_name[: -len(".xml.txt")]
    if label_name.endswith(".txt"):
        return label_name[: -len(".txt")]
    return Path(label_name).stem


def discover_source_pairs(source_root: Path) -> list[dict[str, Path | str]]:
    photo_root = source_root / "photo"
    label_root = source_root / "label"
    photo_dirs = {
        normalize_dir_name(path.name): path
        for path in photo_root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    }
    label_dirs = {
        normalize_dir_name(path.name): path
        for path in label_root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    }

    common_keys = sorted(set(photo_dirs) & set(label_dirs))
    if not common_keys:
        raise FileNotFoundError("未发现可配对的 photo/ 与 label/ 目录。")

    pairs = []
    for index, key in enumerate(common_keys, start=1):
        pairs.append(
            {
                "scene_id": f"scene{index:02d}",
                "scene_key": key,
                "photo_dir": photo_dirs[key],
                "label_dir": label_dirs[key],
            }
        )
    return pairs


def find_matching_image(photo_dir: Path, stem: str) -> Path:
    candidates = sorted(photo_dir.glob(f"{stem}.*"))
    for path in candidates:
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            return path
    raise FileNotFoundError(f"未找到与标注 `{stem}` 对应的图片: {photo_dir}")


def parse_yolo_label_file(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    raw = label_path.read_text(encoding="utf-8", errors="ignore")
    rows: list[tuple[int, float, float, float, float]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        if cls_id < 0 or cls_id >= len(CLASS_NAMES):
            continue
        rows.append((cls_id, float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
    return rows


def clear_and_create_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_yaml(path: Path, data: dict) -> None:
    ensure_dir(path.parent)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def write_json(path: Path, data: dict) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def split_counts(total: int, train_ratio: float, val_ratio: float) -> tuple[int, int, int]:
    train_count = max(1, int(round(total * train_ratio)))
    val_count = max(1, int(round(total * val_ratio))) if total >= 3 else 0
    if train_count + val_count >= total:
        val_count = max(1, total - train_count - 1) if total >= 3 else 0
    test_count = total - train_count - val_count
    if total >= 3 and test_count <= 0:
        test_count = 1
        if train_count > val_count and train_count > 1:
            train_count -= 1
        elif val_count > 1:
            val_count -= 1
    return train_count, val_count, total - train_count - val_count


def choose_split(index: int, train_count: int, val_count: int) -> str:
    if index < train_count:
        return "train"
    if index < train_count + val_count:
        return "val"
    return "test"


def shuffled_items(items: list, seed: int) -> list:
    rng = random.Random(seed)
    cloned = list(items)
    rng.shuffle(cloned)
    return cloned


def count_label_objects(label_paths: list[Path]) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for path in label_paths:
        for cls_id, *_ in parse_yolo_label_file(path):
            counter[CLASS_NAMES[cls_id]] += 1
    return dict(sorted(counter.items()))
