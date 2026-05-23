from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gradio as gr
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from garbage_recognition.detect_inference import latest_weights, run_detection
from garbage_recognition.utils import default_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch a local UI for garbage detection.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--share", action="store_true")
    return parser.parse_args()


def predict_from_ui(
    image_rgb: np.ndarray | None,
    weights_path: str,
    device: str,
    imgsz: int,
    conf: float,
    iou: float,
):
    if image_rgb is None:
        raise gr.Error("请先上传一张垃圾图片。")

    image_bgr = image_rgb[:, :, ::-1].copy()
    result = run_detection(
        image_bgr=image_bgr,
        weights=Path(weights_path),
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device.strip() or default_device(),
    )

    rows = []
    for item in result["detections"]:
        rows.append(
            [
                item["class_id"],
                item["class_name_zh"],
                item["class_name"],
                round(float(item["confidence"]), 4),
                str([round(float(v), 1) for v in item["bbox_xyxy"]]),
            ]
        )

    return result["image"][:, :, ::-1], rows, str(result["summary"])


def build_demo() -> gr.Blocks:
    default_weights = str(latest_weights(PROJECT_ROOT))
    examples_dir = PROJECT_ROOT / "datasets" / "garbage_detect" / "images" / "test"
    examples = [[str(path)] for path in sorted(examples_dir.glob("*"))[:6]]

    with gr.Blocks(title="生活垃圾识别演示") as demo:
        gr.Markdown(
            """
            # 生活垃圾识别演示
            上传一张图片，系统会直接用当前训练好的模型进行检测，并在结果图上绘制标注框。
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(type="numpy", label="上传待检测图片")
                weights_path = gr.Textbox(value=default_weights, label="模型权重路径")
                device = gr.Textbox(value=default_device(), label="推理设备")
                imgsz = gr.Slider(minimum=320, maximum=960, step=32, value=640, label="推理尺寸")
                conf = gr.Slider(minimum=0.05, maximum=0.9, step=0.05, value=0.25, label="置信度阈值")
                iou = gr.Slider(minimum=0.1, maximum=0.9, step=0.05, value=0.5, label="IoU 阈值")
                run_button = gr.Button("开始检测", variant="primary")

            with gr.Column(scale=1):
                output_image = gr.Image(type="numpy", label="带标注框的预测结果")
                output_table = gr.Dataframe(
                    headers=["类别ID", "中文名称", "英文名称", "置信度", "边界框 xyxy"],
                    datatype=["number", "str", "str", "number", "str"],
                    row_count=(0, "dynamic"),
                    col_count=(5, "fixed"),
                    label="检测明细",
                )
                output_summary = gr.Textbox(label="结果摘要")

        if examples:
            gr.Examples(examples=examples, inputs=input_image, label="测试集示例")

        run_button.click(
            fn=predict_from_ui,
            inputs=[input_image, weights_path, device, imgsz, conf, iou],
            outputs=[output_image, output_table, output_summary],
        )

    return demo


def main() -> None:
    args = parse_args()
    demo = build_demo()
    demo.launch(server_name=args.host, server_port=args.port, share=args.share, inbrowser=False)


if __name__ == "__main__":
    main()
