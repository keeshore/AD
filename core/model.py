"""
Binary classifier using transfer learning (EfficientNetB0 or MobileNetV2).
Returns (model, backbone) so train.py can use backbone for Phase-2 fine-tuning.
"""
import tensorflow as tf
from tensorflow import keras

from core.config import (
    IMG_SIZE,
    LEARNING_RATE,
    BASE_MODEL_NAME,
)


def build_model(
    freeze_backbone: bool = True,
    learning_rate=None,
):
    """
    Build binary classifier: pretrained backbone + global pooling + Dense(1, sigmoid).
    Returns (model, backbone). backbone is the EfficientNet/MobileNet used for feature extraction.
    freeze_backbone: if True, backbone.trainable = False; else backbone.trainable = True.
    """
    if learning_rate is None:
        learning_rate = LEARNING_RATE

    if BASE_MODEL_NAME == "EfficientNetB0":
        backbone = tf.keras.applications.EfficientNetB0(
            include_top=False,
            weights="imagenet",
            input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        )
    elif BASE_MODEL_NAME == "MobileNetV2":
        backbone = tf.keras.applications.MobileNetV2(
            include_top=False,
            weights="imagenet",
            input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        )
    else:
        raise ValueError(f"Unknown BASE_MODEL_NAME: {BASE_MODEL_NAME}")

    if freeze_backbone:
        backbone.trainable = False
    else:
        backbone.trainable = True

    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    x = backbone(inputs, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.BatchNormalization()(x)  # Added batch normalization
    x = keras.layers.Dropout(0.5)(x)  # Increased dropout
    x = keras.layers.Dense(128, activation="relu")(x)  # Added hidden layer
    x = keras.layers.Dropout(0.3)(x)
    outputs = keras.layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs=inputs, outputs=outputs)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.AUC(name="auc"),
            keras.metrics.AUC(name="pr_auc", curve="PR"),
        ],
    )
    return model, backbone
