"""Build the uint8 image cache on Google Colab straight from the official NIH download
links, one archive at a time (download -> extract -> resize -> delete), so the 42 GB
of raw PNGs never sit on disk at once. Rows follow cache/index.csv exactly, giving the
same patient-wise split as the local experiments."""
import os
import shutil
import tarfile
import urllib.request
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from config import CACHE_FILE, IMG_SIZE, INDEX_FILE

# official links from NIH's batch_download_zips.py (images_001 ... images_012)
LINKS = [
    "vfk49d74nhbxq3nqjg0900w5nvkorp5c", "i28rlmbvmfjbl8p2n3ril0pptcmcu9d1", "f1t00wrtdk94satdfb9olcolqx20z2jp",
    "0aowwzs5lhjrceb3qp67ahp0rd1l1etg", "v5e3goj22zr6h8tzualxfsqlqaygfbsn", "asi7ikud9jwnkrnkj99jnpfkjdes7l6l",
    "jn1b4mw4n6lnh74ovmcjb8y48h8xj07n", "tvpxmn7qyrgl0w8wfh9kqfjskv6nmm1j", "upyy3ml7qdumlgk2rfcvlb9k6gvqq2pj",
    "l6nilvfa9cg3s28tqv1qc1olm3gnz54p", "hhq8fkdgvcari67vfhs7ppg2w6ni4jze", "ioqwiy20ihqwyr8pf4c24eazhh281pbu",
]
RAW = Path(os.environ.get("VT_RAW_DIR", "/content/raw"))


def load(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def main():
    df = pd.read_csv(INDEX_FILE)
    row_of = dict(zip(df.image, df.index))
    mm = np.memmap(CACHE_FILE, dtype=np.uint8, mode="w+", shape=(len(df), IMG_SIZE, IMG_SIZE))
    filled = np.zeros(len(df), bool)
    RAW.mkdir(parents=True, exist_ok=True)
    for i, key in enumerate(LINKS, 1):
        gz = RAW / f"images_{i:03d}.tar.gz"
        print(f"[{i}/12] downloading", flush=True)
        urllib.request.urlretrieve(f"https://nihcc.box.com/shared/static/{key}.gz", gz)
        with tarfile.open(gz) as tar:
            tar.extractall(RAW / "x")
        gz.unlink()
        paths = [p for p in (RAW / "x").rglob("*.png") if p.name in row_of]
        with Pool(os.cpu_count()) as pool:
            for p, img in zip(paths, pool.imap(load, paths, chunksize=64)):
                r = row_of[p.name]
                mm[r], filled[r] = img, True
        shutil.rmtree(RAW / "x")
        print(f"[{i}/12] {len(paths)} images, {filled.sum()}/{len(df)} total", flush=True)
    mm.flush()
    assert filled.all(), f"{(~filled).sum()} images missing"
    print("cache ready:", CACHE_FILE)


if __name__ == "__main__":
    main()
