# Vision Transformers for Early Disease Detection (NIH ChestX-ray14)

Compares a ViT-S/14 (DINOv2) with DenseNet-121, MobileNetV2 and a custom CNN on 14 chest X-ray
findings, using the official patient-wise test split (25,596 images).

## Main results (end-to-end fine-tuning, mean over 14 findings)

| Model | ROC-AUC | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| DenseNet-121 | 0.8212 | 0.8734 | 0.3213 | 0.4623 | 0.3577 |
| Ensemble (DenseNet-121 + MobileNetV2) | 0.8191 | 0.8678 | 0.3071 | 0.4605 | 0.3510 |
| MobileNetV2 | 0.7955 | 0.8705 | 0.2809 | 0.4088 | 0.3180 |
| ViT-B/14 | 0.7650 | 0.8133 | 0.2085 | 0.4546 | 0.2529 |
| ViT-S/14 | 0.7633 | 0.8236 | 0.2071 | 0.4389 | 0.2585 |
| Custom CNN | 0.7596 | 0.8280 | 0.1909 | 0.4215 | 0.2480 |

Both ViTs trained every layer at lr 1e-4 for 10 epochs: layer decay was set but the scheduler
ignored it. Their validation AUC was still rising when training stopped. `src/train_gpu.py` now
applies layer decay and uses lr 5e-5 for the ViTs. These settings are untested and did not produce
these numbers.

Full tables and figures: `results/RESULTS.md`.

## Layout

- `src/preprocess.py`, `src/data.py`, `src/config.py`: image cache, data loading, paths
- `src/extract_features.py`, `src/train_heads.py`: Experiment 1, frozen backbones plus a trained head (CPU)
- `src/train_end2end.py`: custom CNN and end-to-end CPU trainer
- `src/train_gpu.py`: Experiment 2, end-to-end fine-tuning (GPU)
- `src/ensemble.py`, `src/metrics.py`, `src/report.py`, `src/explain.py`: ensemble, metrics, report, explanation maps
- `colab/`: Google Colab notebook and upload package

## How to run

Put the NIH dataset in `AI/`, then use the virtual environment in `.venv`.

```bash
bash run_all.sh                     # Experiment 1 (several hours on a CPU)
python src/train_gpu.py --model densenet121   # Experiment 2, needs a GPU; see colab/ for Colab
python src/ensemble.py              # pick the ensemble on validation, score it on test
python src/report.py                # rebuild tables, figures and results/RESULTS.md
python src/predict.py path/to/xray.png --model densenet121   # score one X-ray (research use only)
```

## Web demo (research use only)

```bash
.venv/Scripts/python.exe -m pip install gradio   # first time only
.venv/Scripts/python.exe src/app.py              # then open http://127.0.0.1:7860
```

Upload a frontal chest X-ray to see each model's scores and a Grad-CAM heatmap. It runs on this computer only.
`examples/` holds four test images picked at random by label, so some predictions are wrong.
