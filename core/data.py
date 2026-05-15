"""
Data loading with stratified train/val/test split.
Returns tf.data.Dataset and test set labels/paths for evaluation.
"""
import os
import tensorflow as tf
from sklearn.model_selection import train_test_split

from core.config import (
    DATA_DIR,
    IMG_SIZE,
    BATCH_SIZE,
    CLASS_NAMES,
    LABEL_MAP,
    SEED,
)
from core.utils import is_image_file


def _collect_paths_and_labels():
    """
    Collect (file_path, label) for all images in DATA_DIR/NonDemented and DATA_DIR/MildDemented.
    Supports .jpg, .jpeg, .png. Raises if folders missing or empty.
    """
    paths = []
    labels = []
    for class_name in CLASS_NAMES:
        folder = os.path.join(DATA_DIR, class_name)
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Dataset folder not found: {folder}")
        files = [f for f in os.listdir(folder) if is_image_file(f)]
        if not files:
            raise ValueError(f"No images found in {folder}. Supported: .jpg, .jpeg, .png")
        for f in files:
            paths.append(os.path.join(folder, f))
            labels.append(LABEL_MAP[class_name])
    return paths, labels


def _decode_and_preprocess(path: str, label: int, augment: bool):
    """Decode image, resize to IMG_SIZE, scale to [0,1]. Optionally augment (train only)."""
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    if augment:
        img = tf.image.random_flip_left_right(img, seed=SEED)
        img = tf.image.random_flip_up_down(img, seed=SEED + 1)
        img = tf.image.random_brightness(img, max_delta=0.1, seed=SEED + 2)
        img = tf.clip_by_value(img, 0.0, 1.0)
    return img, label


def get_datasets():
    """
    Build train/val/test tf.data.Datasets and return test labels + paths.
    Stratified split: 70% train, 15% val, 15% test. Uses SEED for reproducibility.
    Returns:
        train_ds, val_ds, test_ds: tf.data.Dataset
        y_test: 1D array of test labels
        x_test_paths: list of test image paths
    """
    paths, labels = _collect_paths_and_labels()
    x_train, x_temp, y_train, y_temp = train_test_split(
        paths, labels, test_size=0.30, stratify=labels, random_state=SEED
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=SEED
    )

    def _make_ds(paths_in, labels_in, shuffle: bool, augment: bool):
        ds = tf.data.Dataset.from_tensor_slices((paths_in, labels_in))
        if shuffle:
            ds = ds.shuffle(buffer_size=len(paths_in), seed=SEED, reshuffle_each_iteration=True)
        ds = ds.map(
            lambda p, l: _decode_and_preprocess(p, l, augment),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
        return ds

    train_ds = _make_ds(x_train, y_train, shuffle=True, augment=True)
    val_ds = _make_ds(x_val, y_val, shuffle=False, augment=False)
    test_ds = _make_ds(x_test, y_test, shuffle=False, augment=False)

    return train_ds, val_ds, test_ds, y_test, x_test
