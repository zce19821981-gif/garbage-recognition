from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from garbage_recognition.detect_inference import latest_weights, run_detection
from garbage_recognition.utils import default_device, ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生活垃圾摄像头实时检测。")
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--source", type=str, default="0", help="摄像头编号、视频路径或视频流地址。")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--device", type=str, default=default_device())
    parser.add_argument("--skip-frames", type=int, default=0)
    parser.add_argument("--snapshot", action="store_true")
    parser.add_argument("--warmup-frames", type=int, default=8)
    return parser.parse_args()


def normalize_source(raw_source: str) -> int | str:
    source = raw_source.strip()
    return int(source) if source.isdigit() else source


def overlay_status(frame, summary: str, fps: float, source_text: str, paused: bool) -> None:
    lines = [
        f"Source: {source_text}",
        f"FPS: {fps:.1f}",
        summary,
        "Keys: q/ESC quit, p pause, s save",
    ]
    if paused:
        lines.insert(2, "Paused")

    y = 28
    for line in lines:
        cv2.putText(frame, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 4, cv2.LINE_AA)
        cv2.putText(frame, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        y += 30


def save_snapshot_frame(save_dir: Path, display_frame, source_text: str) -> Path:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    safe_source = str(source_text).replace("/", "_").replace(":", "_")
    output_path = save_dir / f"snapshot_{safe_source}_{timestamp}.jpg"
    cv2.imwrite(str(output_path), display_frame)
    return output_path


def main() -> None:
    args = parse_args()
    weights = args.weights.expanduser().resolve() if args.weights else latest_weights(PROJECT_ROOT)
    source = normalize_source(args.source)
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit(f"无法打开视频源: {args.source}")

    window_name = "Garbage Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    paused = False
    frame_index = 0
    last_result_frame = None
    last_summary = "等待画面..."
    last_timestamp = time.perf_counter()
    save_dir = PROJECT_ROOT / "runs" / "camera_capture"
    ensure_dir(save_dir)

    try:
        while True:
            if not paused:
                ok, frame = capture.read()
                if not ok or frame is None:
                    print("视频流读取失败，检测已停止。")
                    break

                should_infer = args.skip_frames <= 0 or frame_index % (args.skip_frames + 1) == 0
                if should_infer:
                    try:
                        result = run_detection(
                            image_bgr=frame,
                            weights=weights,
                            imgsz=args.imgsz,
                            conf=args.conf,
                            iou=args.iou,
                            device=args.device,
                        )
                        last_result_frame = result["image"]
                        last_summary = str(result["summary"])
                    except Exception as exc:
                        last_result_frame = frame.copy()
                        last_summary = f"预测失败: {exc}"
                else:
                    last_result_frame = frame.copy() if last_result_frame is None else last_result_frame

                frame_index += 1

            display_frame = last_result_frame.copy() if last_result_frame is not None else None
            if display_frame is None:
                continue

            now = time.perf_counter()
            elapsed = max(now - last_timestamp, 1e-6)
            fps = 1.0 / elapsed
            last_timestamp = now
            overlay_status(display_frame, last_summary, fps, str(args.source), paused)

            if args.snapshot and frame_index >= max(args.warmup_frames, 1):
                output_path = save_snapshot_frame(save_dir, display_frame, str(args.source))
                print(f"已保存预测结果图: {output_path}")
                break

            cv2.imshow(window_name, display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key in {27, ord("q")}:
                break
            if key == ord("p"):
                paused = not paused
            if key == ord("s"):
                output_path = save_snapshot_frame(save_dir, display_frame, str(args.source))
                print(f"已保存当前结果帧: {output_path}")
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
