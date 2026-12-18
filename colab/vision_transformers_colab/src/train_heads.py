"""Train an MLP classification head on frozen backbone features.

usage: python src/train_heads.py {densenet121|mobilenetv2|vit}
"""
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from config import CACHE_DIR, LABELS, RESULTS_DIR, SEED
from data import load_index
from metrics import mean_auc, save_predictions

DISPLAY = {"densenet121": "DenseNet-121", "mobilenetv2": "MobileNetV2", "vit": "ViT-S-14 (DINOv2)"}


def head(dim, hidden, dropout):
    return nn.Sequential(nn.Dropout(0.2), nn.Linear(dim, hidden), nn.BatchNorm1d(hidden), nn.GELU(),
                         nn.Dropout(dropout), nn.Linear(hidden, len(LABELS)))


def predict(model, x, bs=4096):
    model.eval()
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(model(x[i:i + bs])).numpy() for i in range(0, len(x), bs)])


def fit(xtr, ytr, xva, yva, hidden=1024, dropout=0.5, lr=1e-3, wd=1e-2, epochs=40, patience=6):
    torch.manual_seed(SEED)
    model = head(xtr.shape[1], hidden, dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lossf = nn.BCEWithLogitsLoss()
    best, best_state, bad = -1, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), 512):
            b = perm[i:i + 512]
            opt.zero_grad()
            lossf(model(xtr[b]), ytr[b]).backward()
            opt.step()
        sched.step()
        auc = mean_auc(yva.numpy(), predict(model, xva))
        if auc > best:
            best, best_state, bad = auc, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, best, ep + 1


def main(key):
    torch.set_num_threads(8)
    df = load_index()
    dim = int((CACHE_DIR / f"feat_{key}.dim").read_text())
    feats = np.memmap(CACHE_DIR / f"feat_{key}.f16", dtype=np.float16, mode="r", shape=(len(df), dim))
    y = df[LABELS].values.astype(np.float32)
    split = {s: np.where(df.split == s)[0] for s in ("train", "val", "test")}

    xtr = feats[split["train"]].astype(np.float32)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    X = {s: torch.from_numpy((feats[idx].astype(np.float32) - mu) / sd) for s, idx in split.items()}
    Y = {s: torch.from_numpy(y[idx]) for s, idx in split.items()}

    # small grid search on the validation split
    best = None
    for hidden, dropout, lr in [(512, 0.5, 1e-3), (1024, 0.5, 1e-3), (1024, 0.6, 5e-4), (2048, 0.6, 3e-4)]:
        t = time.time()
        model, auc, eps = fit(X["train"], Y["train"], X["val"], Y["val"], hidden, dropout, lr)
        print(f"{key} hidden={hidden} dropout={dropout} lr={lr}: val AUC {auc:.4f} ({eps} ep, {time.time() - t:.0f}s)", flush=True)
        if best is None or auc > best[1]:
            best = (model, auc, dict(hidden=hidden, dropout=dropout, lr=lr))

    model, _, cfg = best
    save_predictions(DISPLAY[key], Y["val"].numpy(), predict(model, X["val"]), Y["test"].numpy(),
                     predict(model, X["test"]), extra={"method": "frozen backbone + MLP head", "head": cfg})
    torch.save({"state": model.state_dict(), "dim": dim, "mu": torch.from_numpy(mu), "sd": torch.from_numpy(sd), **cfg},
               RESULTS_DIR / DISPLAY[key] / "head.pt")


if __name__ == "__main__":
    main(sys.argv[1])
