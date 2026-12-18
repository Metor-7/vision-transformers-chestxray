"""Local web demo: upload a chest X-ray, see a score per finding and a Grad-CAM heatmap.
Research and teaching only. Runs on this computer; images are not sent anywhere.

usage: python src/app.py   (then open http://127.0.0.1:7860)
"""
from functools import lru_cache

import cv2
import gradio as gr
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from config import IMG_SIZE, INDEX_FILE, LABELS, ROOT
from data import to_tensor
from predict import MODELS, load_image, load_model, score

CHOICES = {"DenseNet-121 (best, test AUC 82.1%)": "densenet121",
           "MobileNetV2 (test AUC 79.6%)": "mobilenetv2",
           "ViT-S/14 (under-trained, test AUC 76.3%)": "vit_s",
           "Custom CNN (test AUC 76.0%)": "custom_cnn"}
HIGHEST = "Highest-scoring finding"
WARNING = ("**Research demo only. Not a medical device and not a diagnosis.** Even the best model finds only "
           "about 46% of cases, and about 32% of its alerts are correct. Use frontal chest X-rays only: "
           "any other picture still gets scores, and they mean nothing.")
EXAMPLES = sorted(str(p) for p in (ROOT / "examples").glob("*.png"))
KNOWN = pd.read_csv(INDEX_FILE, usecols=["image", "labels", "split"]).set_index("image")


@lru_cache(maxsize=None)
def get_model(name):
    model, folder = load_model(name)
    return model, pd.read_csv(folder / "test_metrics.csv", index_col=0)["threshold"][LABELS].values


def cam_layer(model, name):
    """Last layer whose spatial layout affects the score (the ViT reads only its CLS token after the final block)."""
    return {"densenet121": lambda: model.features, "mobilenetv2": lambda: model.blocks,
            "vit_s": lambda: model.blocks[-2], "custom_cnn": lambda: model.features}[name]()


def grad_cam(model, name, img, k):
    """Heatmap (values 0-1) of the image regions that raised the score of finding k."""
    store = {}

    def keep(module, inp, out):
        out.retain_grad()
        store["t"] = out

    handle = cam_layer(model, name).register_forward_hook(keep)
    model.zero_grad()
    model(to_tensor(img[None]))[0, k].backward()
    handle.remove()
    t, grad = store["t"], store["t"].grad
    if t.dim() == 3:  # ViT tokens (B, N, C) -> grid (B, C, H, W)
        t, grad = (v[:, model.num_prefix_tokens:] for v in (t, grad))
        g = int(t.shape[1] ** 0.5)
        t, grad = (v.transpose(1, 2).reshape(1, -1, g, g) for v in (t, grad))
    cam = F.relu((grad.mean((2, 3), keepdim=True) * t).sum(1, keepdim=True)).detach()
    cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[0, 0].numpy()
    return cam / cam.max() if cam.max() > 0 else cam


def overlay(img, cam):
    """Colour the X-ray only where the heatmap is strong, so the anatomy stays readable."""
    colour = cv2.cvtColor(cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    grey = np.stack([img] * 3, -1)
    alpha = (0.65 * np.clip((cam - 0.25) / 0.5, 0, 1))[..., None]
    return (grey * (1 - alpha) + colour * alpha).astype(np.uint8)


def analyse(path, choice, finding):
    if not path:
        raise gr.Error("Please upload a chest X-ray image first.")
    name = CHOICES[choice]
    model, thresholds = get_model(name)
    img = load_image(path)
    probs = score(model, img)
    k = int(probs.argmax()) if finding == HIGHEST else LABELS.index(finding)
    table = pd.DataFrame({"Finding": [l.replace("_", " ") for l in LABELS], "Score": probs.round(3),
                          "Threshold": thresholds.round(3),
                          "Flagged": np.where(probs >= thresholds, "YES", "")}).sort_values("Score", ascending=False)
    flagged = table.Finding[table.Flagged == "YES"].tolist()
    lines = [f"**Flagged by the model:** {', '.join(flagged) if flagged else 'nothing'}",
             f"**Heatmap shows:** {LABELS[k].replace('_', ' ')} (score {probs[k]:.3f})"]
    stem = path.replace("\\", "/").split("/")[-1]
    if stem in KNOWN.index:
        lines.append(f"**Dataset label for this image ({KNOWN.split[stem]} split):** {KNOWN.labels[stem].replace('|', ', ')}")
    return overlay(img, grad_cam(model, name, img, k)), "\n\n".join(lines), table


with gr.Blocks(title="Chest X-ray Research Demo") as demo:
    gr.Markdown("# Chest X-ray Research Demo\nVision Transformers vs CNNs on NIH ChestX-ray14, Group 1")
    gr.Markdown(WARNING)
    with gr.Row():
        with gr.Column():
            image = gr.Image(type="filepath", label="Frontal chest X-ray", height=340)
            model_choice = gr.Dropdown(list(CHOICES), value=next(iter(CHOICES)), label="Model")
            finding_choice = gr.Dropdown([HIGHEST] + LABELS, value=HIGHEST, label="Heatmap for")
            run = gr.Button("Analyse", variant="primary")
            if EXAMPLES:
                gr.Examples(EXAMPLES, inputs=image, label="Example test images")
        with gr.Column():
            heatmap = gr.Image(label="Grad-CAM heatmap", height=340, interactive=False)
            gr.Markdown("Bright areas raised the score. They show where the model looked, not where disease is.")
            summary = gr.Markdown()
            results = gr.Dataframe(headers=["Finding", "Score", "Threshold", "Flagged"], label="Scores, highest first", interactive=False)
    run.click(analyse, [image, model_choice, finding_choice], [heatmap, summary, results], api_name="analyse")

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, allowed_paths=[str(ROOT / "examples")])
