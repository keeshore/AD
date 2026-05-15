"""
Training script: set seeds, load data, build model, two-phase training with class weights.
Phase 1: head-only (frozen base). Phase 2: fine-tune last N layers.
Callbacks monitor val_pr_auc. Best model saved to artifacts/model.keras.
"""
import json
import os
import random
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow import keras

from core.config import (
    SEED,
    EPOCHS,
    MODEL_PATH,
    PLOTS_DIR,
    LABEL_MAP,
    NEGATIVE_CLASS,
    POSITIVE_CLASS,
    PHASE1_EPOCHS,
    FINE_TUNE_LAYERS,
    PHASE2_LEARNING_RATE,
    LEARNING_RATE,
)
from core.config import ensure_artifacts_dirs
from core.data import get_datasets, _collect_paths_and_labels
from core.model import build_model


def set_seeds():
    """Set random seeds for Python, NumPy, and TensorFlow."""
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)


def print_label_mapping():
    """Print label mapping: 0=NonDemented, 1=MildDemented."""
    print("Label mapping: 0 = NonDemented, 1 = MildDemented")


def print_class_distribution(paths, labels, split_name: str):
    """Print class counts for a split."""
    n_neg = sum(1 for l in labels if l == 0)
    n_pos = sum(1 for l in labels if l == 1)
    print(f"  {split_name}: total={len(labels)}, NonDemented(0)={n_neg}, MildDemented(1)={n_pos}")


def compute_class_weights(y_train):
    """Compute class weights: N/(2*n_class). Returns {0: w0, 1: w1}."""
    n0 = int(np.sum(np.array(y_train) == 0))
    n1 = int(np.sum(np.array(y_train) == 1))
    N = n0 + n1
    w0 = N / (2 * n0) if n0 > 0 else 1.0
    w1 = N / (2 * n1) if n1 > 0 else 1.0
    return {0: w0, 1: w1}, (n0, n1, w0, w1)


def main():
    set_seeds()
    ensure_artifacts_dirs()
    print_label_mapping()

    # Collect paths/labels for stratified split and distribution stats
    paths, labels = _collect_paths_and_labels()
    from sklearn.model_selection import train_test_split
    x_train, x_temp, y_train, y_temp = train_test_split(
        paths, labels, test_size=0.30, stratify=labels, random_state=SEED
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=SEED
    )
    print("Class distribution per split:")
    print_class_distribution(x_train, y_train, "train")
    print_class_distribution(x_val, y_val, "val")
    print_class_distribution(x_test, y_test, "test")

    # Class weights
    class_weight, (n0, n1, w0, w1) = compute_class_weights(y_train)
    print("Class weight 0 (NonDemented):", w0)
    print("Class weight 1 (MildDemented):", w1)

    # Save class weights for evaluate.py (metrics.json will include if available)
    class_weights_path = os.path.join(os.path.dirname(MODEL_PATH), "class_weights.json")
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(class_weights_path, "w") as f:
        json.dump({"0": w0, "1": w1}, f, indent=2)

    train_ds, val_ds, test_ds, _, _ = get_datasets()

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            MODEL_PATH,
            monitor="val_loss",  # Changed to val_loss for more stable checkpointing
            mode="min",
            save_best_only=True,
            verbose=1,
            save_format='h5',
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",  # Changed to val_loss - more stable metric
            mode="min",
            patience=15,  # Increased patience significantly
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",  # Changed to val_loss
            mode="min",
            factor=0.5,
            patience=5,  # Increased patience before reducing LR
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    # Phase 1: head training (base frozen)
    print("\n--- Phase 1: head training (base frozen) ---")
    model, backbone = build_model(
        freeze_backbone=True,
        learning_rate=LEARNING_RATE,
    )
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=PHASE1_EPOCHS,
        # Removed class_weight - let's try without it first
        callbacks=callbacks,
    )

    # Phase 2: load best weights into same model, unfreeze last FINE_TUNE_LAYERS of backbone, fine-tune
    remaining_epochs = max(0, EPOCHS - PHASE1_EPOCHS)
    if remaining_epochs > 0:
        print("\n--- Phase 2: fine-tuning last", FINE_TUNE_LAYERS, "layers ---")
        model.load_weights(MODEL_PATH)
        backbone.trainable = True

        # Freeze all backbone layers first
        for layer in backbone.layers:
            layer.trainable = False

        # Unfreeze last FINE_TUNE_LAYERS layers, but keep BatchNorm frozen
        for layer in backbone.layers[-FINE_TUNE_LAYERS:]:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
            else:
                layer.trainable = True

        trainable_count = sum(1 for l in backbone.layers if l.trainable)
        print(f"Backbone name: {backbone.name}")
        print(f"Backbone total layers: {len(backbone.layers)} | trainable layers: {trainable_count}")

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="binary_crossentropy",
            metrics=[
                "accuracy",
                tf.keras.metrics.AUC(name="auc"),
                tf.keras.metrics.AUC(name="pr_auc", curve="PR"),
            ],
        )
        history2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=remaining_epochs,
            # Removed class_weight - let's try without it first
            callbacks=callbacks,
        )
        # Merge histories for plotting (phase2 epochs follow phase1)
        for k in history1.history:
            history1.history[k].extend(history2.history.get(k, []))
    history = history1

    # Save training curves
    os.makedirs(PLOTS_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history.history["accuracy"], label="accuracy")
    axes[0].plot(history.history["val_accuracy"], label="val_accuracy")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[1].plot(history.history["loss"], label="loss")
    axes[1].plot(history.history["val_loss"], label="val_loss")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "training_curves.png"), dpi=150)
    plt.close()

    for name, title in [("auc", "AUC"), ("pr_auc", "PR-AUC")]:
        if name in history.history:
            plt.figure()
            plt.plot(history.history[name], label=name)
            plt.plot(history.history["val_" + name], label="val_" + name)
            plt.title(title)
            plt.xlabel("epoch")
            plt.legend()
            plt.savefig(os.path.join(PLOTS_DIR, f"{name}_curves.png"), dpi=150)
            plt.close()

    print(f"Training complete. Best model saved to {MODEL_PATH}")
    print(f"Plots saved to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
