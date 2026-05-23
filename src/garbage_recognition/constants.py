from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_ROOT = Path("/Users/mac/Desktop/垃圾识别/data/生活垃圾")

CLASS_NAMES = ["metal", "paper", "plastic", "glass"]
CLASS_NAMES_ZH = {
    "metal": "金属",
    "paper": "纸张",
    "plastic": "塑料",
    "glass": "玻璃",
}

CLASS_ID_TO_ZH = {idx: CLASS_NAMES_ZH[name] for idx, name in enumerate(CLASS_NAMES)}
