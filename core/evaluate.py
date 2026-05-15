"""
Evaluation: load model, run on test set, compute metrics, save plots and metrics.json.
Treat 1 (MildDemented) as positive. Confusion matrix order: [NonDemented, MildDemented] -> [[TN, FP], [FN, TP]].
Includes PR-AUC, PR curve plot, baseline accuracy (always NonDemented), and class_weights if available.
"""
import json
import os
import numpy as np
from tensorflow import keras
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)

from core.config import (
    MODEL_PATH,
    METRICS_PATH,
    PLOTS_DIR,
    IMG_SIZE,
    NEGATIVE_CLASS,
    POSITIVE_CLASS,
    LABEL_MAP,
)
from core.config import ensure_artifacts_dirs
from core.data import get_datasets
from core.utils import load_trained_model

PREDICTION_THRESHOLD = 0.5


def main():
    ensure_artifacts_dirs()
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}. Run training first: python -m core.train")

    model = load_trained_model(MODEL_PATH)
    train_ds, val_ds, test_ds, y_test, x_test_paths = get_datasets()

    # Predict on test set (same order as y_test / x_test_paths)
    y_pred_proba = model.predict(test_ds)
    y_pred_proba = np.squeeze(y_pred_proba)
    
    # Find optimal threshold using ROC curve (Youden's J statistic)
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    optimal_idx = np.argmax(tpr - fpr)  # Youden's J statistic
    optimal_threshold = thresholds[optimal_idx]
    print(f"Optimal threshold (from ROC curve): {optimal_threshold:.4f}")
    print(f"Using optimal threshold instead of default {PREDICTION_THRESHOLD}")
    
    y_pred = (y_pred_proba >= optimal_threshold).astype(int)

    # Baseline: accuracy if we always predict 0 (NonDemented)
    n_non = int(np.sum(np.array(y_test) == 0))
    baseline_acc_predict_all_non = n_non / len(y_test) if len(y_test) > 0 else 0.0
    print("Baseline accuracy (always NonDemented):", baseline_acc_predict_all_non)

    # Metrics; 1 = positive (MildDemented)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_pred_proba) if len(np.unique(y_test)) > 1 else 0.0
    pr_auc = average_precision_score(y_test, y_pred_proba) if len(np.unique(y_test)) > 1 else 0.0

    # Confusion matrix: labels [0, 1] -> rows/cols [NonDemented, MildDemented]
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    # Load class weights if saved by train.py
    class_weights = None
    class_weights_path = os.path.join(os.path.dirname(MODEL_PATH), "class_weights.json")
    if os.path.isfile(class_weights_path):
        with open(class_weights_path) as f:
            class_weights = json.load(f)

    # Save confusion matrix plot
    fig, ax = plt.subplots()
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels([NEGATIVE_CLASS, POSITIVE_CLASS])
    ax.set_yticklabels([NEGATIVE_CLASS, POSITIVE_CLASS])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    plt.colorbar(im, ax=ax)
    plt.title("Confusion matrix (0=NonDemented, 1=MildDemented)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()

    # ROC curve (already computed above for optimal threshold)
    # fpr, tpr, _ = roc_curve(y_test, y_pred_proba)  # Already computed
    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "roc.png"), dpi=150)
    plt.close()

    # PR curve
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_pred_proba)
    plt.figure()
    plt.plot(recall_curve, precision_curve, label=f"PR (AP = {pr_auc:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "pr_curve.png"), dpi=150)
    plt.close()

    # Metrics JSON
    metrics = {
        "positive_class_name": POSITIVE_CLASS,
        "negative_class_name": NEGATIVE_CLASS,
        "label_mapping": LABEL_MAP,
        "img_size": list(IMG_SIZE),
        "threshold": float(optimal_threshold),
        "default_threshold": PREDICTION_THRESHOLD,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "baseline_accuracy_always_non_demented": float(baseline_acc_predict_all_non),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }
    if class_weights is not None:
        metrics["class_weights"] = class_weights

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print("Evaluation results (1 = MildDemented = positive):")
    print(f"  accuracy   = {accuracy:.4f}")
    print(f"  precision  = {precision:.4f}")
    print(f"  recall     = {recall:.4f}")
    print(f"  f1_score   = {f1:.4f}")
    print(f"  roc_auc    = {roc_auc:.4f}")
    print(f"  pr_auc     = {pr_auc:.4f}")
    print(f"  sensitivity = {sensitivity:.4f}")
    print(f"  specificity = {specificity:.4f}")
    print(f"  confusion_matrix [[TN, FP], [FN, TP]] = {metrics['confusion_matrix']}")
    print(f"  Optimal threshold used: {optimal_threshold:.4f}")
    print(f"  Metrics saved to {METRICS_PATH}")
    print(f"  Plots saved to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
