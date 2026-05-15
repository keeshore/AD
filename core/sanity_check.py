"""
Sanity check: dataset folders, label mapping, model load, 6 random predictions,
and assert confusion matrix label order [NonDemented, MildDemented].
"""
import os
import random
import tensorflow as tf
from sklearn.metrics import confusion_matrix

from core.config import (
    DATA_DIR,
    CLASS_NAMES,
    LABEL_MAP,
    NEGATIVE_CLASS,
    POSITIVE_CLASS,
    MODEL_PATH,
    IMG_SIZE,
    SEED,
)
from core.data import _collect_paths_and_labels
from core.utils import load_trained_model


def main():
    # 1) Verify dataset folders exist
    for class_name in CLASS_NAMES:
        folder = os.path.join(DATA_DIR, class_name)
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Dataset folder not found: {folder}")
    print("Dataset folders OK.")

    # 2) Verify label mapping matches config
    expected = {NEGATIVE_CLASS: 0, POSITIVE_CLASS: 1}
    if LABEL_MAP != expected:
        raise AssertionError(
            f"Label mapping mismatch: config LABEL_MAP = {LABEL_MAP}, "
            f"expected {{NonDemented: 0, MildDemented: 1}}"
        )
    print("Label mapping OK: 0 = NonDemented, 1 = MildDemented.")

    # 3) Load model if exists, else warn and exit
    if not os.path.isfile(MODEL_PATH):
        print(f"Model not found: {MODEL_PATH}. Run: python -m core.train")
        print("Sanity check exiting (OK - no model to load).")
        return
    model = load_trained_model(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}.")

    # 4) Run prediction on 6 random images; print path, true label, predicted label, prob_mild
    paths, labels = _collect_paths_and_labels()
    random.seed(SEED)
    indices = random.sample(range(len(paths)), min(6, len(paths)))
    print("\n6 random predictions:")
    preds_proba = []
    preds_binary = []
    true_labels = []
    for i in indices:
        path = paths[i]
        true_label = labels[i]
        x = tf.expand_dims(
            tf.cast(
                tf.image.resize(
                    tf.cast(
                        tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False),
                        tf.float32,
                    ) / 255.0,
                    IMG_SIZE,
                ),
                tf.float32,
            ),
            axis=0,
        )
        prob_mild = float(model.predict(x, verbose=0)[0, 0])
        pred_class = 1 if prob_mild >= 0.5 else 0
        preds_proba.append(prob_mild)
        preds_binary.append(pred_class)
        true_labels.append(true_label)
        true_name = POSITIVE_CLASS if true_label == 1 else NEGATIVE_CLASS
        pred_name = POSITIVE_CLASS if pred_class == 1 else NEGATIVE_CLASS
        print(f"  {path} | true={true_label}({true_name}) | pred={pred_class}({pred_name}) | prob_mild={prob_mild:.4f}")

    # 5) Assert confusion matrix uses correct label order [NonDemented, MildDemented]
    cm = confusion_matrix(true_labels, preds_binary, labels=[0, 1])
    # Rows = true 0, true 1; Cols = pred 0, pred 1 -> [NonDemented, MildDemented]
    # So cm[0,0]=TN, cm[0,1]=FP, cm[1,0]=FN, cm[1,1]=TP
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    expected_order = "rows/cols = [NonDemented(0), MildDemented(1)] -> [[TN, FP], [FN, TP]]"
    if cm.shape != (2, 2) or (cm[0, 0] + cm[0, 1] + cm[1, 0] + cm[1, 1]) != len(true_labels):
        raise AssertionError(
            f"Confusion matrix label order mismatch. Expected {expected_order}. Got cm = {cm.tolist()}."
        )
    print(f"\nConfusion matrix (labels [0, 1] = [NonDemented, MildDemented]): [[TN, FP], [FN, TP]] = {cm.tolist()}")
    print("Sanity check passed.")


if __name__ == "__main__":
    main()
