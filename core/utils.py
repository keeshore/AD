"""
Utility functions for the core pipeline.
"""
import os

from tensorflow import keras


def get_image_extensions():
    """Return supported image extensions (lowercase)."""
    return {".jpg", ".jpeg", ".png"}


def is_image_file(path: str) -> bool:
    """Return True if path has a supported image extension."""
    ext = os.path.splitext(path)[1].lower()
    return ext in get_image_extensions()


def load_trained_model(model_path: str, compile_model: bool = False):
    """
    Load the binary classifier from an H5 checkpoint.

    Keras 3 / TensorFlow 2.16+ cannot deserialize older EfficientNet H5 files
    (DepthwiseConv2D 'groups' config). Fall back to rebuilding the architecture
    and loading weights only, which works across versions.
    """
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    try:
        return keras.models.load_model(model_path, compile=compile_model)
    except (TypeError, ValueError, KeyError) as exc:
        msg = str(exc)
        compat_error = (
            "DepthwiseConv2D" in msg
            or "groups" in msg
            or "Unrecognized keyword" in msg
            or "model_config" in msg
        )
        if not compat_error:
            raise

    from core.model import build_model

    model, _ = build_model(freeze_backbone=True)
    model.load_weights(model_path)
    return model
