from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .constants import CLASS_NAMES_ZH
from .utils import default_device


def latest_weights(project_root: Path) -> Path:
    runs_root = project_root / "runs" / "detect"
    candidates = sorted(runs_root.glob("*/weights/*.pt"), key=lambda path: path.stat().st_mtime, reverse=True)
    for candidate in candidates:
        if candidate.name in {"best.pt", "last.pt"}:
            return candidate
    raise FileNotFoundError("没有找到检测权重，请先训练 YOLOv8 模型。")


@lru_cache(maxsize=4)
def load_model(weights: str):
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("缺少 ultralytics，请先安装 `pip install -r requirements.txt`。") from exc
    return YOLO(weights)


def color_for_class(class_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(class_id + 2026)
    bgr = rng.integers(70, 255, size=3)
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def run_detection(
    image_bgr: np.ndarray,
    weights: Path,
    imgsz: int = 640,
    conf: float = 0.25,
    iou: float = 0.5,
    device: str | None = None,
) -> dict[str, object]:
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("没有收到有效图像。")

    weights = weights.expanduser().resolve()
    if not weights.exists():
        raise FileNotFoundError(f"模型权重不存在: {weights}")

    model = load_model(str(weights))
    result = model.predict(
        source=image_bgr,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device or default_device(),
        save=False,
        verbose=False,
    )[0]

    canvas = image_bgr.copy()
    detections: list[dict[str, object]] = []
    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        labels = result.boxes.cls.cpu().numpy().astype(np.int32)
        names = result.names

        for box, score, class_id in zip(boxes, scores, labels):
            x1, y1, x2, y2 = box.astype(int).tolist()
            class_name = names.get(int(class_id), str(class_id))
            color = color_for_class(int(class_id))
            # Use ASCII-only labels on the rendered image to avoid missing-font garbling.
            text = f"{class_name} {score:.2f}"
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            cv2.putText(canvas, text, (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
            detections.append(
                {
                    "class_id": int(class_id),
                    "class_name": class_name,
                    "class_name_zh": CLASS_NAMES_ZH.get(class_name, class_name),
                    "confidence": float(score),
                    "bbox_xyxy": [float(v) for v in box.tolist()],
                }
            )

    summary = "未检测到垃圾目标。"
    if detections:
        top = max(detections, key=lambda item: item["confidence"])
        summary = f"检测到 {len(detections)} 个目标，最高置信度为 {top['class_name_zh']} {top['confidence']:.3f}。"

    return {
        "image": canvas,
        "detections": detections,
        "summary": summary,
    }
