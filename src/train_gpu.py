"""End-to-end fine-tuning on a GPU (Google Colab). Data stays in RAM as uint8 and is
augmented on the GPU, so Colab's 2 CPU cores are not a bottleneck. Mixed precision,
EMA weights, layer-wise LR decay for ViTs, flip TTA, and a checkpoint every epoch
(resumes automatically after a Colab disconnect).

usage: python src/train_gpu.py --model vit_s [--epochs 10]
"""
import argparse
import math
import queue
import threading
import time

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.optim import create_optimizer_v2
from timm.utils import ModelEmaV3

from config import CACHE_FILE, IMG_SIZE, LABELS, RESULTS_DIR, SEED
from data import load_index
from metrics import mean_auc, save_predictions
from train_end2end import CustomCNN

# name -> (timm id, display name, lr, batch, epochs, layer_decay)
MODELS = {
    # Reported ViT runs used a uniform lr of 1e-4 (layer decay was silently ignored before the
    # per-group scheduler below) and reached test AUC ~0.764. An unfinished ViT-B run at 5e-5 led
    # at epoch 3 (val 0.785 vs 0.738), so these untested settings lower the lr.
    "vit_s": ("vit_small_patch14_dinov2.lvd142m", "ViT-S-14 (DINOv2, fine-tuned)", 5e-5, 128, 15, 0.85),
    "vit_b": ("vit_base_patch14_dinov2.lvd142m", "ViT-B-14 (DINOv2, fine-tuned)", 5e-5, 64, 10, 0.85),
    "densenet121": ("densenet121.tv_in1k", "DenseNet-121 (fine-tuned)", 3e-4, 128, 10, None),
    "mobilenetv2": ("mobilenetv2_100.ra_in1k", "MobileNetV2 (fine-tuned)", 5e-4, 128, 10, None),
    "custom_cnn": (None, "Custom CNN (GPU, 224px)", 1e-3, 128, 15, None),
}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build(name):
    timm_id, *_ = MODELS[name]
    if name == "custom_cnn":
        return CustomCNN()
    kw = {"img_size": IMG_SIZE, "drop_path_rate": 0.1} if name.startswith("vit") else {}
    return timm.create_model(timm_id, pretrained=True, num_classes=len(LABELS), **kw)


def load_images():
    n = len(load_index())
    print("loading image cache into RAM ...", flush=True)
    return np.fromfile(CACHE_FILE, dtype=np.uint8).reshape(n, IMG_SIZE, IMG_SIZE)


def batches(images, y, rows, bs, shuffle, seed=0):
    """Background thread that slices uint8 batches out of RAM into pinned tensors."""
    order = np.random.default_rng(seed).permutation(rows) if shuffle else rows
    q = queue.Queue(maxsize=6)

    pin = (lambda t: t.pin_memory()) if torch.cuda.is_available() else (lambda t: t)

    def work():
        try:
            stop = len(order) - (len(order) % bs if shuffle else 0)
            for i in range(0, stop, bs):
                idx = np.sort(order[i:i + bs])
                q.put((pin(torch.from_numpy(images[idx])), pin(torch.from_numpy(y[idx]))))
            q.put(None)
        except Exception as e:  # surface loader errors instead of hanging the training loop
            q.put(e)

    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not None:
        if isinstance(item, Exception):
            raise item
        yield item


def gpu_prepare(x_u8, train):
    """uint8 (B,H,W) on GPU -> normalised (B,3,H,W) float, with augmentation if train."""
    x = x_u8.float().div_(255).unsqueeze(1)
    if train:
        B, dev = x.shape[0], x.device
        ang = torch.empty(B, device=dev).uniform_(-10, 10).deg2rad()
        scale = torch.empty(B, device=dev).uniform_(0.85, 1.15)
        flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
        tx, ty = (torch.empty(B, device=dev).uniform_(-0.06, 0.06) for _ in range(2))
        theta = torch.stack([torch.stack([ang.cos() / scale * flip, -ang.sin() / scale, tx], 1),
                             torch.stack([ang.sin() / scale * flip, ang.cos() / scale, ty], 1)], 1)
        x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="border", align_corners=False)
        c = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.8, 1.2)
        b = torch.empty(B, 1, 1, 1, device=dev).uniform_(-0.08, 0.08)
        m = x.mean((2, 3), keepdim=True)
        x = ((x - m) * c + m + b).clamp_(0, 1)
    return (x.expand(-1, 3, -1, -1) - MEAN.to(x.device)) / STD.to(x.device)


@torch.no_grad()
def predict(model, images, y, rows, bs=256):
    model.eval()
    ps = []
    for xb, _ in batches(images, y, rows, bs, shuffle=False):
        x = gpu_prepare(xb.cuda(non_blocking=True), train=False)
        with torch.autocast("cuda", dtype=torch.float16):
            p = (torch.sigmoid(model(x)) + torch.sigmoid(model(x.flip(-1)))) / 2
        ps.append(p.float().cpu().numpy())
    return y[rows], np.concatenate(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vit_s", choices=list(MODELS))
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--bs", type=int, default=None)
    args = ap.parse_args()

    timm_id, display, lr, bs, epochs, layer_decay = MODELS[args.model]
    lr, bs, epochs = args.lr or lr, args.bs or bs, args.epochs or epochs
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = True

    df = load_index()
    y = df[LABELS].values.astype(np.float32)
    split = {s: np.where(df.split == s)[0] for s in ("train", "val", "test")}
    images = load_images()

    model = build(args.model).cuda()
    if not args.model.startswith("vit"):
        model = model.to(memory_format=torch.channels_last)
    opt = create_optimizer_v2(model, "adamw", lr=lr, weight_decay=0.05, layer_decay=layer_decay)
    steps_per_epoch = len(split["train"]) // bs
    total, warmup = epochs * steps_per_epoch, steps_per_epoch
    shape = lambda s: s / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / (total - warmup)))
    # timm stores layer decay as a per-group "lr_scale" that only timm's own schedulers apply,
    # so apply it here; without this every layer trains at the full lr
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, [lambda s, k=g.get("lr_scale", 1.0): k * shape(s) for g in opt.param_groups])
    scaler = torch.amp.GradScaler()
    ema = ModelEmaV3(model, decay=0.9995)
    lossf = nn.BCEWithLogitsLoss()

    out = RESULTS_DIR / display
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path, best_path = out / "last.pt", out / "best.pt"
    start, best, history = 0, -1.0, []
    recipe = {"lr": lr, "bs": bs, "epochs": epochs, "layer_decay": layer_decay}
    if ckpt_path.exists() and torch.load(ckpt_path, map_location="cpu", weights_only=False).get("recipe") != recipe:
        print("found a checkpoint from different training settings - starting fresh", flush=True)
        ckpt_path.unlink()
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cuda", weights_only=False)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
        print(f"resumed after epoch {start}", flush=True)
    print(f"{display}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, lr={lr}, bs={bs}, epochs={epochs}", flush=True)

    for ep in range(start, epochs):
        model.train()
        t, tot, n = time.time(), 0.0, 0
        for xb, yb in batches(images, y, split["train"], bs, shuffle=True, seed=SEED + ep):
            x = gpu_prepare(xb.cuda(non_blocking=True), train=True)
            if not args.model.startswith("vit"):
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(model(x), yb.cuda(non_blocking=True))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)
            tot, n = tot + loss.item(), n + 1
            if n % 100 == 0:
                print(f"  ep {ep + 1} step {n}/{steps_per_epoch} loss {tot / n:.4f} ({n * bs / (time.time() - t):.0f} img/s)", flush=True)
        yv, pv = predict(ema.module, images, y, split["val"])
        auc = mean_auc(yv, pv)
        history.append({"epoch": ep + 1, "train_loss": tot / n, "val_auc": auc})
        print(f"epoch {ep + 1}/{epochs}: loss {tot / n:.4f}  val AUC (EMA) {auc:.4f}  {(time.time() - t) / 60:.1f} min", flush=True)
        if auc > best:
            best = auc
            torch.save(ema.module.state_dict(), best_path)
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(), "epoch": ep, "best": best,
                    "history": history, "recipe": recipe}, ckpt_path)

    model.load_state_dict(torch.load(best_path, map_location="cuda"))
    yv, pv = predict(model, images, y, split["val"])
    yt, pt = predict(model, images, y, split["test"])
    save_predictions(display, yv, pv, yt, pt, extra={"method": "end-to-end fine-tuning (GPU)", "size": IMG_SIZE,
                                                      "epochs": epochs, "lr": lr, "layer_decay": layer_decay,
                                                      "history": history})
    ckpt_path.unlink()  # keep only best.pt to save Drive space


if __name__ == "__main__":
    main()
