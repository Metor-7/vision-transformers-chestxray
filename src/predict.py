"""Score chest X-ray images with a trained fine-tuned model (CPU is fine). For research only.

usage: python src/predict.py path/to/xray.png [--model densenet121]
"""
import argparse

import cv2
import numpy as np
import pandas as pd
import timm
import torch

from config import IMG_SIZE, LABELS, RESULTS_DIR
from data import to_tensor
from train_end2end import CustomCNN

# name -> (timm id, results folder)
MODELS = {
    "densenet121": ("densenet121.tv_in1k", "DenseNet-121 (fine-tuned)"),
    "mobilenetv2": ("mobilenetv2_100.ra_in1k", "MobileNetV2 (fine-tuned)"),
    "vit_s": ("vit_small_patch14_dinov2.lvd142m", "ViT-S-14 (DINOv2, fine-tuned)"),
    "custom_cnn": (None, "Custom CNN (GPU, 224px)"),
}


def load_model(name):
    timm_id, folder = MODELS[name]
    if name == "custom_cnn":
        model = CustomCNN()
    else:
        kw = {"img_size": IMG_SIZE} if name.startswith("vit") else {}
        model = timm.create_model(timm_id, pretrained=False, num_classes=len(LABELS), **kw)
    model.load_state_dict(torch.load(RESULTS_DIR / folder / "best.pt", map_location="cpu"))
    return model.eval(), RESULTS_DIR / folder


def load_image(path):
    """Same steps as src/preprocess.py: grayscale, then area-resize to IMG_SIZE."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"could not read an image at: {path}")
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


@torch.no_grad()
def score(model, img):
    """Probability per finding, averaged over the image and its mirror (as in training)."""
    x = to_tensor(img[None])
    return ((torch.sigmoid(model(x)) + torch.sigmoid(model(x.flip(-1)))) / 2)[0].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default="densenet121", choices=list(MODELS))
    args = ap.parse_args()

    model, folder = load_model(args.model)
    thresholds = pd.read_csv(folder / "test_metrics.csv", index_col=0)["threshold"]
    probs = score(model, load_image(args.image))
    table = pd.DataFrame({"score": probs, "threshold": thresholds[LABELS].values}, index=LABELS)
    table["flagged"] = np.where(table.score >= table.threshold, "YES", "")
    print(table.sort_values("score", ascending=False).round(3).to_string())
    print("\nResearch model only, not a medical diagnosis.")


if __name__ == "__main__":
    main()
