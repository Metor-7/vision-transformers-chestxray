"""ViT explainability: overlay the last-layer [CLS] self-attention of the ViT backbone on
test X-rays that have radiologist bounding boxes (BBox_List_2017.csv)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F

from config import DATA_DIR, IMG_SIZE, LABELS, RESULTS_DIR
from data import load_index, open_images, to_tensor
from extract_features import BACKBONES
from train_heads import head

VIT_RESULTS = RESULTS_DIR / "ViT-S-14 (DINOv2)"


@torch.no_grad()
def cls_attention(model, x):
    """Head-averaged attention from [CLS] to every patch in the final block."""
    store = {}
    handle = model.blocks[-1].attn.register_forward_hook(lambda m, inp, out: store.setdefault("x", inp[0]))
    with torch.no_grad():
        model(x)
    handle.remove()
    attn, t = model.blocks[-1].attn, store["x"]
    B, N, C = t.shape
    qkv = attn.qkv(t).reshape(B, N, 3, attn.num_heads, C // attn.num_heads).permute(2, 0, 3, 1, 4)
    q, k = attn.q_norm(qkv[0]), attn.k_norm(qkv[1])
    a = ((q * attn.scale) @ k.transpose(-2, -1)).softmax(-1)
    a = a[:, :, 0, model.num_prefix_tokens:].mean(1)
    g = int(a.shape[-1] ** 0.5)
    a = F.interpolate(a.reshape(B, 1, g, g), size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[:, 0]
    a = a - a.amin((1, 2), keepdim=True)
    return (a / a.amax((1, 2), keepdim=True)).numpy()


def grad_cam(model, head, mu, sd, x, classes):
    """Class-specific Grad-CAM on the patch tokens entering the last 4 blocks (the
    features the MLP head reads), driven by the trained head's logit for each class."""
    store = {}

    def keep(module, inp, out):
        out.retain_grad()
        store["t"] = out

    handle = model.blocks[-4].register_forward_hook(keep)
    feats = []
    for patch, cls in model.get_intermediate_layers(x, n=4, return_prefix_tokens=True, norm=True):
        feats += [cls[:, 0], patch.mean(1), patch.amax(1)]
    logits = head((torch.cat(feats, 1) - mu) / sd)
    handle.remove()
    logits[torch.arange(len(x)), torch.tensor(classes)].sum().backward()
    t, grad = (v[:, model.num_prefix_tokens:] for v in (store["t"], store["t"].grad))
    cam = torch.relu((grad.mean(1, keepdim=True) * t).sum(-1)).detach()
    g = int(cam.shape[-1] ** 0.5)
    cam = F.interpolate(cam.reshape(len(x), 1, g, g), size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[:, 0]
    cam = cam - cam.amin((1, 2), keepdim=True)
    return (cam / (cam.amax((1, 2), keepdim=True) + 1e-8)).numpy()


def load_head():
    path = VIT_RESULTS / "head.pt"
    if not path.exists():
        return None
    ck = torch.load(path, weights_only=False)
    h = head(ck["dim"], ck["hidden"], ck["dropout"])
    h.load_state_dict(ck["state"])
    return h.eval(), ck["mu"], ck["sd"]


def main():
    df = load_index()
    test_rows = np.where(df.split == "test")[0]
    pos_in_test = {r: i for i, r in enumerate(test_rows)}
    probs = np.load(VIT_RESULTS / "predictions.npz")["p_test"] if (VIT_RESULTS / "predictions.npz").exists() else None

    bb = pd.read_csv(DATA_DIR / "BBox_List_2017.csv").iloc[:, :6]
    bb.columns = ["image", "label", "x", "y", "w", "h"]
    bb["label"] = bb["label"].replace({"Infiltrate": "Infiltration"})
    row_of = dict(zip(df.image, df.index))
    bb["row"] = bb.image.map(row_of)
    bb = bb[bb.row.isin(pos_in_test)]

    # one example per finding: the box image where the model is most confident
    picks = []
    for lab, g in bb.groupby("label"):
        k = LABELS.index(lab)
        g = g.assign(p=[probs[pos_in_test[r], k] if probs is not None else 0 for r in g.row])
        picks.append(g.sort_values("p", ascending=False).iloc[0])

    model = timm.create_model(BACKBONES["vit"], pretrained=True, num_classes=0, img_size=IMG_SIZE).eval()
    images = open_images()
    x = to_tensor(np.stack([images[int(p.row)] for p in picks]))
    maps = [("ViT attention", cls_attention(model, x))]
    trained = load_head()
    if trained:
        maps.append(("Class Grad-CAM", grad_cam(model, *trained, x, [LABELS.index(p.label) for p in picks])))

    fig, axes = plt.subplots(1 + len(maps), len(picks), figsize=(2.6 * len(picks), 2.8 * (1 + len(maps))))
    s = IMG_SIZE / 1024
    for j, p in enumerate(picks):
        img = images[int(p.row)]
        for i, ax in enumerate(axes[:, j]):
            ax.imshow(img, cmap="gray")
            if i > 0:
                ax.imshow(maps[i - 1][1][j], cmap="inferno", alpha=0.5)
            ax.add_patch(plt.Rectangle((p.x * s, p.y * s), p.w * s, p.h * s, fill=False, ec="#1baf7a", lw=2))
            ax.axis("off")
        title = p.label.replace("_", " ") + (f"\nP={p.p:.2f}" if probs is not None else "")
        axes[0, j].set_title(title, fontsize=9)
    axes[0, 0].text(-10, IMG_SIZE / 2, "X-ray + box", rotation=90, va="center", ha="right", fontsize=9)
    for i, (name, _) in enumerate(maps, 1):
        axes[i, 0].text(-10, IMG_SIZE / 2, name, rotation=90, va="center", ha="right", fontsize=9)
    fig.suptitle("ViT explanations vs. radiologist bounding boxes (green), test split", fontsize=11)
    fig.tight_layout()
    out = RESULTS_DIR / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "vit_attention.png", dpi=150)
    print("saved", out / "vit_attention.png")


if __name__ == "__main__":
    main()
