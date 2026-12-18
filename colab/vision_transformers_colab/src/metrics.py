import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from config import LABELS, RESULTS_DIR


def mean_auc(y, p):
    return float(np.mean([roc_auc_score(y[:, k], p[:, k]) for k in range(y.shape[1])]))


def tune_thresholds(y_val, p_val):
    """Per-class threshold that maximises F1 on the validation set."""
    thr = []
    for k in range(y_val.shape[1]):
        cands = np.unique(np.quantile(p_val[:, k], np.linspace(0.5, 0.999, 400)))
        f1s = [f1_score(y_val[:, k], p_val[:, k] >= t, zero_division=0) for t in cands]
        thr.append(float(cands[int(np.argmax(f1s))]))
    return np.array(thr)


def per_class_metrics(y, p, thr):
    rows = []
    for k, lab in enumerate(LABELS):
        pred = p[:, k] >= thr[k]
        rows.append({
            "label": lab,
            "auc": roc_auc_score(y[:, k], p[:, k]),
            "accuracy": accuracy_score(y[:, k], pred),
            "precision": precision_score(y[:, k], pred, zero_division=0),
            "recall": recall_score(y[:, k], pred, zero_division=0),
            "f1": f1_score(y[:, k], pred, zero_division=0),
            "threshold": thr[k],
        })
    df = pd.DataFrame(rows).set_index("label")
    df.loc["MACRO AVG"] = df.mean()
    return df


def save_predictions(name, y_val, p_val, y_test, p_test, extra=None):
    """Store probabilities and test-set metrics for one model under results/<name>/."""
    out = RESULTS_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "predictions.npz", y_val=y_val, p_val=p_val, y_test=y_test, p_test=p_test)
    thr = tune_thresholds(y_val, p_val)
    df = per_class_metrics(y_test, p_test, thr)
    df.to_csv(out / "test_metrics.csv", float_format="%.4f")
    summary = {"model": name, "val_auc": mean_auc(y_val, p_val), **df.loc["MACRO AVG"].drop("threshold").to_dict()}
    summary.update(extra or {})
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(df.round(4).to_string())
    return summary
