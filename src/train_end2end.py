"""End-to-end training: the custom CNN baseline (from scratch), or full fine-tuning
of any pretrained backbone (recommended on a GPU, e.g. Google Colab).

usage:
  python src/train_end2end.py --model custom_cnn --size 128 --epochs 8
  python src/train_end2end.py --model vit --size 224 --epochs 8 --lr 5e-5   # GPU
"""
import argparse
import time

import numpy as np
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import LABELS, RESULTS_DIR, SEED
from data import ChestXray, load_index
from metrics import mean_auc, save_predictions

PRETRAINED = {
    "densenet121": ("densenet121.tv_in1k", "DenseNet-121 (fine-tuned)"),
    "mobilenetv2": ("mobilenetv2_100.ra_in1k", "MobileNetV2 (fine-tuned)"),
    "vit": ("vit_small_patch14_dinov2.lvd142m", "ViT-S-14 (DINOv2, fine-tuned)"),
}


def conv_bn(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.body = nn.Sequential(conv_bn(cin, cout, stride), nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))
        self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)) if stride != 1 or cin != cout else nn.Identity()
        self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(cout, cout // 8, 1), nn.ReLU(inplace=True), nn.Conv2d(cout // 8, cout, 1), nn.Sigmoid())

    def forward(self, x):
        y = self.body(x)
        return torch.relu(y * self.se(y) + self.skip(x))


class CustomCNN(nn.Module):
    """Compact residual CNN with squeeze-excitation, trained from scratch (~2.3M params)."""

    def __init__(self, n_classes=len(LABELS), widths=(24, 48, 96, 192, 320)):
        super().__init__()
        layers, cin = [conv_bn(3, widths[0], 2)], widths[0]
        for w in widths:
            layers += [ResBlock(cin, w, 2 if w != widths[0] else 1)]
            cin = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * cin, n_classes))

    def forward(self, x):
        f = self.features(x)
        return self.head(torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1))


def build(name, size):
    if name == "custom_cnn":
        return CustomCNN(), "Custom CNN (baseline)"
    timm_name, display = PRETRAINED[name]
    kw = {"img_size": size} if name == "vit" else {}
    return timm.create_model(timm_name, pretrained=True, num_classes=len(LABELS), **kw), display


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ps, ys = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            p = (torch.sigmoid(model(x)) + torch.sigmoid(model(x.flip(-1)))) / 2   # flip TTA
        ps.append(p.float().cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="custom_cnn")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, display = build(args.model, args.size)
    model = model.to(device)
    lr = args.lr or (1e-3 if args.model == "custom_cnn" else 1e-4)
    print(f"{display}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params, device={device}, lr={lr}", flush=True)

    df = load_index()
    split = {s: np.where(df.split == s)[0] for s in ("train", "val", "test")}
    mk = lambda s, train: DataLoader(ChestXray(split[s], args.size, train), batch_size=args.bs, shuffle=train,
                                     num_workers=args.workers, persistent_workers=True, drop_last=train)
    train_dl, val_dl, test_dl = mk("train", True), mk("val", False), mk("test", False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=args.epochs * len(train_dl), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    lossf = nn.BCEWithLogitsLoss()

    out = RESULTS_DIR / display
    out.mkdir(parents=True, exist_ok=True)
    ckpt, best_path = out / "last.pt", out / "best.pt"
    start, best, history = 0, -1, []
    if ckpt.exists():
        s = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        start, best, history = s["epoch"] + 1, s["best"], s["history"]
        print(f"resumed from epoch {start}", flush=True)

    for ep in range(start, args.epochs):
        model.train()
        t, tot = time.time(), 0.0
        for i, (x, y) in enumerate(train_dl):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = lossf(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
            if i % 200 == 0:
                print(f"  ep {ep + 1} it {i}/{len(train_dl)} loss {tot / (i + 1):.4f} ({(i + 1) * args.bs / (time.time() - t):.0f} img/s)", flush=True)
        yv, pv = predict(model, val_dl, device)
        auc = mean_auc(yv, pv)
        history.append({"epoch": ep + 1, "train_loss": tot / len(train_dl), "val_auc": auc})
        print(f"epoch {ep + 1}: train loss {tot / len(train_dl):.4f}  val AUC {auc:.4f}  ({(time.time() - t) / 60:.1f} min)", flush=True)
        if auc > best:
            best = auc
            torch.save(model.state_dict(), best_path)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep, "best": best, "history": history}, ckpt)

    model.load_state_dict(torch.load(best_path, map_location=device))
    yv, pv = predict(model, val_dl, device)
    yt, pt = predict(model, test_dl, device)
    save_predictions(display, yv, pv, yt, pt, extra={"method": "end-to-end training", "size": args.size,
                                                      "epochs": args.epochs, "history": history})


if __name__ == "__main__":
    main()
