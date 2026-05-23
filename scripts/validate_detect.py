from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from garbage_recognition.detect_inference import latest_weights
from garbage_recognition.utils import default_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="验证生活垃圾 YOLOv8 检测模型。")
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "configs" / "data" / "garbage_detect.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default=default_device())
    return parser.parse_args()


def main() -> None:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("缺少 ultralytics，请先执行 `pip install -r requirements.txt`。") from exc

    args = parse_args()
    weights = args.weights.expanduser().resolve() if args.weights else latest_weights(PROJECT_ROOT)
    model = YOLO(str(weights))
    metrics = model.val(data=str(args.data), imgsz=args.imgsz, device=args.device)
    print(metrics)


if __name__ == "__main__":
    main()
