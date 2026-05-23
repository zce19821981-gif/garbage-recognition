from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from garbage_recognition.detect_inference import latest_weights, run_detection
from garbage_recognition.utils import default_device, ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="对单张图片执行垃圾检测推理。")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--device", type=str, default=default_device())
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "runs" / "predict")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = args.weights.expanduser().resolve() if args.weights else latest_weights(PROJECT_ROOT)
    image_path = args.image.expanduser().resolve()
    image = cv2.imread(str(image_path))
    if image is None:
        raise SystemExit(f"无法读取图片: {image_path}")

    result = run_detection(
        image_bgr=image,
        weights=weights,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
    )

    ensure_dir(args.output)
    output_path = args.output / f"{image_path.stem}_pred.jpg"
    cv2.imwrite(str(output_path), result["image"])
    print(result["summary"])
    print(f"预测图已保存: {output_path}")


if __name__ == "__main__":
    main()
