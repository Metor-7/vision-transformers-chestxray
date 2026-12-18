import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# overridable so the same code runs on Google Colab (see colab/ViT_ChestXray_Colab.ipynb)
DATA_DIR = Path(os.environ.get("VT_DATA_DIR", ROOT / "AI"))
CACHE_DIR = Path(os.environ.get("VT_CACHE_DIR", ROOT / "cache"))
RESULTS_DIR = Path(os.environ.get("VT_RESULTS_DIR", ROOT / "results"))

IMG_SIZE = 224
CACHE_FILE = CACHE_DIR / f"images_{IMG_SIZE}.u8"   # raw uint8 memmap, N x IMG_SIZE x IMG_SIZE
INDEX_FILE = CACHE_DIR / "index.csv"               # row order of the memmap + labels + split

LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
    "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema",
    "Fibrosis", "Pleural_Thickening", "Hernia",
]

SEED = 42
VAL_FRACTION = 0.1   # fraction of train_val patients held out for validation / threshold tuning
