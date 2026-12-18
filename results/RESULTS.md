# Results: Vision Transformers for Early Disease Detection (NIH ChestX-ray14)

Official patient-wise test split (25,596 images, 14 findings). Accuracy, precision, recall and F1 use a
per-finding threshold tuned on the validation split (max F1) and applied unchanged to the test split.
Reference: the dataset authors' ResNet-50 reports a mean test ROC-AUC of 0.7451 on the same split.

## Experiment 2: end-to-end fine-tuning on GPU (Google Colab, 224 px)

### Macro-averaged test metrics

| Model                         | Method                                   |   Val AUC |    AUC |   Accuracy |   Precision |   Recall |     F1 |
|:------------------------------|:-----------------------------------------|----------:|-------:|-----------:|------------:|---------:|-------:|
| DenseNet-121 (fine-tuned)     | end-to-end fine-tuning (GPU)             |    0.8593 | 0.8212 |     0.8734 |      0.3213 |   0.4623 | 0.3577 |
| Ensemble (fine-tuned)         | probability average of fine-tuned models |    0.8571 | 0.8191 |     0.8678 |      0.3071 |   0.4605 | 0.3510 |
| MobileNetV2 (fine-tuned)      | end-to-end fine-tuning (GPU)             |    0.8338 | 0.7955 |     0.8705 |      0.2809 |   0.4088 | 0.3180 |
| ViT-B-14 (DINOv2, fine-tuned) | end-to-end fine-tuning (GPU)             |    0.7992 | 0.7650 |     0.8133 |      0.2085 |   0.4546 | 0.2529 |
| ViT-S-14 (DINOv2, fine-tuned) | end-to-end fine-tuning (GPU)             |    0.7948 | 0.7633 |     0.8236 |      0.2071 |   0.4389 | 0.2585 |
| Custom CNN (GPU, 224px)       | end-to-end fine-tuning (GPU)             |    0.8018 | 0.7596 |     0.8280 |      0.1909 |   0.4215 | 0.2480 |

### Per-finding test ROC-AUC

| label              |   ViT-S-14 (DINOv2, fine-tuned) |   ViT-B-14 (DINOv2, fine-tuned) |   DenseNet-121 (fine-tuned) |   MobileNetV2 (fine-tuned) |   Custom CNN (GPU, 224px) |   Ensemble (fine-tuned) |
|:-------------------|--------------------------------:|--------------------------------:|----------------------------:|---------------------------:|--------------------------:|------------------------:|
| Atelectasis        |                          0.7471 |                          0.7438 |                      0.7861 |                     0.7619 |                    0.7424 |                  0.7838 |
| Cardiomegaly       |                          0.8550 |                          0.8554 |                      0.8962 |                     0.8705 |                    0.8636 |                  0.8948 |
| Effusion           |                          0.8146 |                          0.8117 |                      0.8386 |                     0.8226 |                    0.8093 |                  0.8375 |
| Infiltration       |                          0.6933 |                          0.6902 |                      0.7029 |                     0.6935 |                    0.6889 |                  0.7042 |
| Mass               |                          0.7400 |                          0.7528 |                      0.8342 |                     0.7893 |                    0.7439 |                  0.8284 |
| Nodule             |                          0.6849 |                          0.6881 |                      0.7702 |                     0.7117 |                    0.6861 |                  0.7652 |
| Pneumonia          |                          0.7023 |                          0.7011 |                      0.7282 |                     0.6913 |                    0.6655 |                  0.7207 |
| Pneumothorax       |                          0.8155 |                          0.8174 |                      0.8691 |                     0.8517 |                    0.7997 |                  0.8693 |
| Consolidation      |                          0.7277 |                          0.7313 |                      0.7599 |                     0.7357 |                    0.7162 |                  0.7566 |
| Edema              |                          0.8384 |                          0.8388 |                      0.8587 |                     0.8404 |                    0.8309 |                  0.8596 |
| Emphysema          |                          0.7999 |                          0.7820 |                      0.9188 |                     0.8990 |                    0.7617 |                  0.9173 |
| Fibrosis           |                          0.7582 |                          0.7594 |                      0.8361 |                     0.8247 |                    0.7594 |                  0.8381 |
| Pleural_Thickening |                          0.7312 |                          0.7276 |                      0.7909 |                     0.7738 |                    0.7292 |                  0.7896 |
| Hernia             |                          0.7773 |                          0.8099 |                      0.9065 |                     0.8702 |                    0.8380 |                  0.9025 |

![metrics](figures/gpu_metrics.png)

![per-class AUC](figures/gpu_per_class_auc.png)

![ROC](figures/gpu_roc_curves.png)

![training](figures/gpu_training_curves.png)

## Experiment 1: frozen pretrained backbones + MLP head (laptop CPU)

### Macro-averaged test metrics

| Model                 | Method                     |   Val AUC |    AUC |   Accuracy |   Precision |   Recall |     F1 |
|:----------------------|:---------------------------|----------:|-------:|-----------:|------------:|---------:|-------:|
| ViT-S-14 (DINOv2)     | frozen backbone + MLP head |    0.7924 | 0.7534 |     0.8334 |      0.2045 |   0.3994 | 0.2588 |
| DenseNet-121          | frozen backbone + MLP head |    0.7901 | 0.7473 |     0.8358 |      0.1917 |   0.4025 | 0.2443 |
| Custom CNN (baseline) | end-to-end training        |    0.7960 | 0.7467 |     0.8131 |      0.1840 |   0.4308 | 0.2404 |
| MobileNetV2           | frozen backbone + MLP head |    0.7772 | 0.7355 |     0.8140 |      0.1868 |   0.4078 | 0.2343 |

### Per-finding test ROC-AUC

| label              |   ViT-S-14 (DINOv2) |   DenseNet-121 |   MobileNetV2 |   Custom CNN (baseline) |
|:-------------------|--------------------:|---------------:|--------------:|------------------------:|
| Atelectasis        |              0.7120 |         0.7063 |        0.6929 |                  0.7260 |
| Cardiomegaly       |              0.8023 |         0.8050 |        0.7803 |                  0.8582 |
| Effusion           |              0.7844 |         0.7784 |        0.7596 |                  0.8019 |
| Infiltration       |              0.6538 |         0.6643 |        0.6594 |                  0.6769 |
| Mass               |              0.6890 |         0.6937 |        0.6786 |                  0.7256 |
| Nodule             |              0.6780 |         0.6717 |        0.6631 |                  0.6562 |
| Pneumonia          |              0.6457 |         0.6540 |        0.6331 |                  0.6558 |
| Pneumothorax       |              0.8297 |         0.8187 |        0.8103 |                  0.7963 |
| Consolidation      |              0.7001 |         0.6830 |        0.6868 |                  0.7170 |
| Edema              |              0.8167 |         0.8090 |        0.8011 |                  0.8262 |
| Emphysema          |              0.8586 |         0.8301 |        0.8109 |                  0.7390 |
| Fibrosis           |              0.7797 |         0.7714 |        0.7679 |                  0.7473 |
| Pleural_Thickening |              0.7265 |         0.7155 |        0.7042 |                  0.7201 |
| Hernia             |              0.8712 |         0.8615 |        0.8495 |                  0.8079 |

![metrics](figures/cpu_metrics.png)

![per-class AUC](figures/cpu_per_class_auc.png)

![ROC](figures/cpu_roc_curves.png)

![training](figures/cpu_training_curves.png)

## Explainability

![attention](figures/vit_attention.png)
