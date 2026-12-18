"""Collect every model's results into comparison tables, figures and results/RESULTS.md."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_curve

from config import LABELS, RESULTS_DIR

# Two experiments. Colour follows the architecture (validated categorical palette, fixed order).
EXPERIMENTS = {
    "gpu": ("Experiment 2: end-to-end fine-tuning on GPU (Google Colab, 224 px)",
            ["ViT-S-14 (DINOv2, fine-tuned)", "ViT-B-14 (DINOv2, fine-tuned)", "DenseNet-121 (fine-tuned)",
             "MobileNetV2 (fine-tuned)", "Custom CNN (GPU, 224px)", "Ensemble (fine-tuned)"]),
    "cpu": ("Experiment 1: frozen pretrained backbones + MLP head (laptop CPU)",
            ["ViT-S-14 (DINOv2)", "DenseNet-121", "MobileNetV2", "Custom CNN (baseline)"]),
}
FAMILY_COLORS = [("ViT-S", "#2a78d6"), ("DenseNet", "#eb6834"), ("MobileNet", "#1baf7a"),
                 ("Custom CNN", "#eda100"), ("ViT-B", "#e87ba4"), ("Ensemble", "#6250d6")]
NIH_BASELINE_AUC = 0.7451  # Wang et al., ChestX-ray8 paper (arXiv v5, Table 17), ResNet-50, same official split
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
METRICS = ["auc", "accuracy", "precision", "recall", "f1"]
FIG = RESULTS_DIR / "figures"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8, "font.size": 10,
})


def load(names):
    models = {}
    for name in names:
        d = RESULTS_DIR / name
        if (d / "summary.json").exists():
            models[name] = {"summary": json.loads((d / "summary.json").read_text()),
                            "per_class": pd.read_csv(d / "test_metrics.csv", index_col=0),
                            "pred": np.load(d / "predictions.npz")}
    return models


def color(name):
    return next(c for key, c in FAMILY_COLORS if name.startswith(key))


def short(name):
    return name.replace(" (baseline)", "").replace("ViT-S-14 ", "ViT ")


def metric_bars(models, tag, title):
    fig, axes = plt.subplots(1, len(METRICS), figsize=(16, 4.2), sharey=False)
    names = list(models)
    for ax, m in zip(axes, METRICS):
        vals = [models[n]["summary"][m] for n in names]
        bars = ax.bar(range(len(names)), vals, color=[color(n) for n in names], width=0.7,
                      edgecolor=SURFACE, linewidth=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_title(m.upper() if m == "auc" else m.capitalize(), color=INK, fontsize=11)
        ax.set_xticks([])
        ax.set_ylim(0, max(vals) * 1.15)
        ax.grid(axis="x", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color(n)) for n in names]
    fig.legend(handles, names, loc="lower center", ncol=len(names), frameon=False)
    fig.suptitle(f"{title}: test-set macro-averaged metrics (14 findings, official split)", color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(FIG / f"{tag}_metrics.png", dpi=150)
    plt.close(fig)


def auc_heatmap(models, tag, title):
    names = list(models)
    mat = np.array([[models[n]["per_class"].loc[l, "auc"] for l in LABELS] for n in names])
    fig, ax = plt.subplots(figsize=(15, 1.2 + 0.6 * len(names)))
    im = ax.imshow(mat, cmap=BLUES, vmin=0.5, vmax=1.0, aspect="auto")
    for i in range(len(names)):
        for j in range(len(LABELS)):
            ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=8.5,
                    color="white" if mat[i, j] > 0.8 else INK)
    ax.set_xticks(range(len(LABELS)), [l.replace("_", " ") for l in LABELS], rotation=35, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="ROC-AUC", fraction=0.02)
    ax.set_title(f"{title}: per-finding test ROC-AUC", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / f"{tag}_per_class_auc.png", dpi=150)
    plt.close(fig)


def roc_grid(models, tag, title):
    fig, axes = plt.subplots(3, 5, figsize=(18, 11))
    for k, ax in enumerate(axes.flat):
        if k == len(LABELS):
            ax.axis("off")
            handles = [plt.Line2D([], [], color=color(n), lw=2) for n in models]
            ax.legend(handles, [short(n) for n in models], loc="center", frameon=False, fontsize=10)
            continue
        for n, d in models.items():
            fpr, tpr, _ = roc_curve(d["pred"]["y_test"][:, k], d["pred"]["p_test"][:, k])
            ax.plot(fpr, tpr, color=color(n), lw=2,
                    label=f"{d['per_class'].loc[LABELS[k], 'auc']:.3f}")
        ax.plot([0, 1], [0, 1], color=GRID, lw=1, ls="--")
        ax.set_title(LABELS[k].replace("_", " "), color=INK)
        ax.legend(title="AUC", fontsize=8, title_fontsize=8, loc="lower right", frameon=False)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        if k % 5 == 0: ax.set_ylabel("True positive rate")
        if k >= 10: ax.set_xlabel("False positive rate")
    fig.suptitle(f"{title}: test-set ROC curves per finding", color=INK, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIG / f"{tag}_roc_curves.png", dpi=130)
    plt.close(fig)


def training_curves(models, tag, title):
    hist = {n: d["summary"]["history"] for n, d in models.items() if "history" in d["summary"]}
    if not hist:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    for n, h in hist.items():
        ep = [r["epoch"] for r in h]
        a1.plot(ep, [r["train_loss"] for r in h], color=color(n), lw=2, marker="o", ms=5, label=n)
        a2.plot(ep, [r["val_auc"] for r in h], color=color(n), lw=2, marker="o", ms=5, label=n)
    a1.set(title="Training loss (BCE)", xlabel="Epoch")
    a2.set(title="Validation macro ROC-AUC", xlabel="Epoch")
    a2.legend(frameon=False, fontsize=8)
    fig.suptitle(title, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / f"{tag}_training_curves.png", dpi=150)
    plt.close(fig)


def summary_table(models):
    rows = []
    for n, d in models.items():
        s = d["summary"]
        rows.append({"Model": n, "Method": s.get("method", ""), "Val AUC": s["val_auc"],
                     **{m.upper() if m == "auc" else m.capitalize(): s[m] for m in METRICS}})
    return pd.DataFrame(rows).sort_values("AUC", ascending=False).set_index("Model")


def write_markdown(groups):
    fmt = lambda df: df.to_markdown(floatfmt=".4f")
    md = ["# Results: Vision Transformers for Early Disease Detection (NIH ChestX-ray14)", "",
          "Official patient-wise test split (25,596 images, 14 findings). Accuracy, precision, recall and F1 use a",
          "per-finding threshold tuned on the validation split (max F1) and applied unchanged to the test split.",
          f"Reference: the dataset authors' ResNet-50 reports a mean test ROC-AUC of {NIH_BASELINE_AUC:.4f} on the same split.", ""]
    for tag, (title, models) in groups.items():
        table = summary_table(models)
        auc = pd.DataFrame({n: d["per_class"].loc[LABELS, "auc"] for n, d in models.items()})
        table.to_csv(RESULTS_DIR / f"{tag}_comparison.csv", float_format="%.4f")
        auc.to_csv(RESULTS_DIR / f"{tag}_per_class_auc.csv", float_format="%.4f")
        md += [f"## {title}", "", "### Macro-averaged test metrics", "", fmt(table), "",
               "### Per-finding test ROC-AUC", "", fmt(auc), "",
               f"![metrics](figures/{tag}_metrics.png)", "", f"![per-class AUC](figures/{tag}_per_class_auc.png)", "",
               f"![ROC](figures/{tag}_roc_curves.png)", ""]
        if (FIG / f"{tag}_training_curves.png").exists():
            md += [f"![training](figures/{tag}_training_curves.png)", ""]
        print(f"\n{title}\n" + table.drop(columns="Method").round(4).to_string())
    if (FIG / "vit_attention.png").exists():
        md += ["## Explainability", "", "![attention](figures/vit_attention.png)", ""]
    (RESULTS_DIR / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    groups = {}
    for tag, (title, names) in EXPERIMENTS.items():
        models = load(names)
        if not models:
            continue
        groups[tag] = (title, models)
        metric_bars(models, tag, title)
        auc_heatmap(models, tag, title)
        roc_grid(models, tag, title)
        training_curves(models, tag, title)
    write_markdown(groups)


if __name__ == "__main__":
    main()
