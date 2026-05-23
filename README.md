# Garbage Recognition

基于开题报告《基于深度学习的生活垃圾图像分类系统研究》和任务书要求整理的独立训练工程。

这个目录同时支持两条训练路线：

- `ResNet` 分类训练：对应开题报告中“以 ResNet 卷积神经网络为核心模型”的要求。
- `YOLOv8` 检测训练：直接利用现有 YOLO 标注，完成任务书中“完成对垃圾图像的目标检测”的要求。

当前项目统一使用 4 个类别：

- `metal` / 金属
- `paper` / 纸张
- `plastic` / 塑料
- `glass` / 玻璃

## 目录说明

- `scripts/prepare_detection_dataset.py`
  - 从桌面原始数据中整理 YOLO 检测数据集。
- `scripts/prepare_classification_dataset.py`
  - 根据检测标签自动裁剪目标，生成 ResNet 分类数据集。
- `scripts/train_detect.py`
  - 训练 YOLOv8 检测模型。
- `scripts/train_resnet.py`
  - 训练 ResNet 分类模型。
- `scripts/predict_detect.py`
  - 对单张图片执行检测推理。
- `scripts/camera_detect.py`
  - 摄像头实时检测。
- `scripts/web_ui.py`
  - 本地网页 UI，可直接上传图片查看检测框。
- `scripts/desktop_ui.py`
  - 本地桌面 UI，可直接上传图片查看检测框。

## 推荐流程

1. 创建并安装虚拟环境

```bash
cd /Users/mac/Cn11/garbage
python3 -m venv .venv
.venv/bin/pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org -r requirements.txt
```

2. 整理检测数据集

```bash
.venv/bin/python scripts/prepare_detection_dataset.py
```

3. 生成分类裁剪数据集

```bash
.venv/bin/python scripts/prepare_classification_dataset.py
```

4. 训练 YOLOv8 检测模型

```bash
.venv/bin/python scripts/train_detect.py --device mps
```

5. 训练 ResNet 分类模型

```bash
.venv/bin/python scripts/train_resnet.py --device mps
```

6. 摄像头实时检测

```bash
.venv/bin/python scripts/camera_detect.py \
  --weights runs/detect/garbage_yolov8n/weights/best.pt \
  --source 0
```

7. 启动本地网页 UI

```bash
.venv/bin/python scripts/web_ui.py --host 127.0.0.1 --port 7862
```

8. 启动本地桌面 UI

```bash
.venv/bin/python scripts/desktop_ui.py
```

## 数据来源

默认原始数据目录：

`/Users/mac/Desktop/垃圾识别/data/生活垃圾`

其中：

- `photo/` 存放原图
- `label/` 存放 YOLO 标注

脚本会自动处理命名中的：

- `- 副本`
- `--副本`
- `.xml.txt`
- 中文逗号、空格差异

## 输出位置

- 检测数据集：`datasets/garbage_detect`
- 分类数据集：`datasets/garbage_cls`
- 检测训练结果：`runs/detect`
- 分类训练结果：`runs/classify`

## 设计对齐说明

- 对齐开题报告：使用 ResNet 作为分类主线，并加入数据增强降低小样本过拟合。
- 对齐任务书：保留 YOLOv8 目标检测训练与摄像头推理，方便做系统展示。
- 对齐现有数据：直接复用你的 YOLO 标注，不需要重新标注。
