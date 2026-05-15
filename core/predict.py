"""
Predict script: load model, preprocess image to IMG_SIZE, output class and probabilities.
Usage: python -m core.predict --image "test_images/nonDem1004.jpg"
"""
import argparse
import json
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras

from core.config import MODEL_PATH, METRICS_PATH, IMG_SIZE, NEGATIVE_CLASS, POSITIVE_CLASS
from core.utils import load_trained_model


def preprocess_image(path: str):
    """Load image, resize to IMG_SIZE, scale to [0,1], return batch of 1."""
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    return tf.expand_dims(img, axis=0)


def main():
    parser = argparse.ArgumentParser(description="Predict Alzheimer class from image")
    parser.add_argument("--image", type=str, required=True, help="Path to image file")
    args = parser.parse_args()

    if not os.path.isfile(args.image):
        raise FileNotFoundError(f"Image not found: {args.image}")
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}. Run: python -m core.train")

    model = load_trained_model(MODEL_PATH)
    
    # Load optimal threshold from metrics.json if available
    threshold = 0.5  # default
    if os.path.isfile(METRICS_PATH):
        try:
            with open(METRICS_PATH) as f:
                metrics = json.load(f)
                threshold = metrics.get("threshold", 0.5)
                print(f"Using optimal threshold from evaluation: {threshold:.4f}")
        except:
            pass
    
    x = preprocess_image(args.image)
    prob_mild = float(model.predict(x, verbose=0)[0, 0])
    prob_non = 1.0 - prob_mild
    predicted_class = POSITIVE_CLASS if prob_mild >= threshold else NEGATIVE_CLASS

    print(f"Image: {args.image}")
    print(f"Predicted class: {predicted_class}")
    print(f"prob_mild ({POSITIVE_CLASS}): {prob_mild:.4f}")
    print(f"prob_non ({NEGATIVE_CLASS}): {prob_non:.4f}")
    print(f"Threshold used: {threshold:.4f}")


if __name__ == "__main__":
    main()
