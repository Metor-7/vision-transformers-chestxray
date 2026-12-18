"""Resize every NIH ChestX-ray14 image to IMG_SIZE x IMG_SIZE grayscale and store
them in one uint8 memmap, plus an index CSV with labels and a patient-wise split."""
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from config import CACHE_DIR, CACHE_FILE, DATA_DIR, IMG_SIZE, INDEX_FILE, LABELS, SEED, VAL_FRACTION


def load(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def build_index():
    df = pd.read_csv(DATA_DIR / "Data_Entry_2017.csv").iloc[:, :7]
    df.columns = ["image", "labels", "followup", "patient", "age", "gender", "view"]
    paths = {p.name: str(p) for p in DATA_DIR.glob("images_*/images/*.png")}
    df["path"] = df["image"].map(paths)
    missing = df["path"].isna().sum()
    if missing:
        print(f"WARNING: {missing} images listed in CSV not found; dropping them")
        df = df.dropna(subset=["path"])

    for lab in LABELS:
        df[lab] = df["labels"].str.split("|").apply(lambda ls: int(lab in ls))

    # Official patient-wise test split; carve validation patients out of train_val.
    test = set(open(DATA_DIR / "test_list.txt").read().split())
    df["split"] = np.where(df["image"].isin(test), "test", "train")
    rng = np.random.default_rng(SEED)
    train_patients = df.loc[df.split == "train", "patient"].unique()
    val_patients = set(rng.choice(train_patients, int(len(train_patients) * VAL_FRACTION), replace=False))
    df.loc[(df.split == "train") & df.patient.isin(val_patients), "split"] = "val"
    return df.reset_index(drop=True)


def main():
    CACHE_DIR.mkdir(exist_ok=True)
    df = build_index()
    print(df.split.value_counts().to_string())
    mm = np.memmap(CACHE_FILE, dtype=np.uint8, mode="w+", shape=(len(df), IMG_SIZE, IMG_SIZE))
    with Pool(10) as pool:
        for i, img in enumerate(tqdm(pool.imap(load, df.path, chunksize=64), total=len(df), mininterval=30)):
            mm[i] = img
    mm.flush()
    df.drop(columns="path").to_csv(INDEX_FILE, index=False)
    print("done", CACHE_FILE)


if __name__ == "__main__":
    main()
