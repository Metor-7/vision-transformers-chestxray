"""Average the probabilities of the fine-tuned models. The member set is chosen on the
validation split only (best mean val AUC over all subsets of 2+ models), then scored
once on the test split."""
from itertools import combinations

import numpy as np

from config import RESULTS_DIR
from metrics import mean_auc, save_predictions

CANDIDATES = ["ViT-S-14 (DINOv2, fine-tuned)", "ViT-B-14 (DINOv2, fine-tuned)", "DenseNet-121 (fine-tuned)",
              "MobileNetV2 (fine-tuned)", "Custom CNN (GPU, 224px)"]
NAME = "Ensemble (fine-tuned)"


def main():
    preds = {n: np.load(RESULTS_DIR / n / "predictions.npz") for n in CANDIDATES
             if (RESULTS_DIR / n / "predictions.npz").exists()}
    y_val, y_test = next(iter(preds.values()))["y_val"], next(iter(preds.values()))["y_test"]
    best = max((mean_auc(y_val, np.mean([preds[n]["p_val"] for n in combo], 0)), combo)
               for k in range(2, len(preds) + 1) for combo in combinations(preds, k))
    auc, members = best
    print(f"best ensemble on validation (AUC {auc:.4f}): {', '.join(members)}")
    save_predictions(NAME, y_val, np.mean([preds[n]["p_val"] for n in members], 0),
                     y_test, np.mean([preds[n]["p_test"] for n in members], 0),
                     extra={"method": "probability average of fine-tuned models", "members": list(members)})


if __name__ == "__main__":
    main()
