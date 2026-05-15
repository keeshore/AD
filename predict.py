'''
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras.models import load_model
import matplotlib.pyplot as plt
from keras.preprocessing import image

model=load_model('alzheimers.h5')

img_path="12.jpg"
img_pred=cv2.imread("12.jpg")

import cv2
 
# Read the image.
img = cv2.imread('12.jpg')
 
# Apply bilateral filter with d = 15,
# sigmaColor = sigmaSpace = 75.
bilateral = cv2.bilateralFilter(img, 15, 75, 75)
 
# Save the output.
cv2.imwrite('271.jpg', bilateral)


def model_prediction(img_path,model):
    img=image.load_img(img_path,target_size=(208,176))
    predicted_data=np.expand_dims(img,axis=0)
    prediction=model.predict(predicted_data)

    i=0

    for i in range(4):
        if prediction[0][i]==1.00:
            if i==0:
                print('Mild Demented')
            elif i==1:
                print('Modearate Demented')
            elif i==2:
                print('No Alzheimer')
            else:
                print('Very Mild Demented')

        i+=1

model_prediction(img_path,model)

plt.imshow(img_pred)
plt.show()
'''

import os
import json
import cv2
import h5py
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt


MODEL_PATH = "alzheimers.h5"
ORIG_IMAGE_PATH = "12.jpg"
FILTERED_IMAGE_PATH = "271.jpg"


def patch_h5_input_shape_if_needed(h5_path: str) -> bool:
    """
    Fixes a common issue where the saved model has a 5D input shape
    like [None, None, 208, 176, 3] instead of [None, 208, 176, 3].

    Returns True if a change was made.
    """
    changed = False

    with h5py.File(h5_path, "r+") as f:
        if "model_config" not in f:
            return False

        cfg_bytes = f["model_config"][()]
        cfg = json.loads(cfg_bytes.decode("utf-8"))

        # Walk through all layers and fix batch_input_shape if needed
        for layer in cfg.get("config", {}).get("layers", []):
            conf = layer.get("config", {})

            # 1) For regular layers with batch_input_shape
            if "batch_input_shape" in conf:
                shp = conf["batch_input_shape"]
                if isinstance(shp, list) and len(shp) == 5:
                    # [batch, time, h, w, c] -> [batch, h, w, c]
                    b, t, h, w, c = shp
                    conf["batch_input_shape"] = [b, h, w, c]
                    changed = True

            # 2) Specifically for InputLayer
            if layer.get("class_name") == "InputLayer":
                shp = conf.get("batch_input_shape")
                if isinstance(shp, list) and len(shp) == 5:
                    b, t, h, w, c = shp
                    conf["batch_input_shape"] = [b, h, w, c]
                    changed = True

        if changed:
            new_bytes = json.dumps(cfg).encode("utf-8")
            del f["model_config"]
            f.create_dataset("model_config", data=new_bytes)

    return changed


def load_alzheimers_model(model_path: str):
    """
    Load the model, and if we hit the 'kernel shape vs input shape' error,
    attempt to patch the H5 and reload.
    """
    try:
        model = load_model(model_path)
        return model
    except ValueError as e:
        # Specifically catch the error you showed:
        msg = str(e)
        if "Kernel shape must have the same length as input" in msg:
            print("\n[INFO] Detected input-shape mismatch in the saved model.")
            print("[INFO] Attempting to patch H5 model_config to remove extra time dimension...\n")
            changed = patch_h5_input_shape_if_needed(model_path)
            if changed:
                print("[INFO] Patch applied. Reloading model...\n")
                model = load_model(model_path)
                return model
            else:
                print("[ERROR] Tried to patch model_config but no 5D input shape was found.")
                raise
        else:
            raise


def preprocess_image_with_bilateral(in_path: str, out_path: str):
    """
    Reads an image, applies bilateral filtering, and saves it.
    """
    img = cv2.imread(in_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image at path: {in_path}")

    # Apply bilateral filter (you can tune parameters if needed)
    bilateral = cv2.bilateralFilter(img, d=15, sigmaColor=75, sigmaSpace=75)
    cv2.imwrite(out_path, bilateral)
    return bilateral


def model_prediction(img_path: str, model):
    """
    Loads the image, preprocesses it to (208, 176, 3),
    runs prediction, and prints the class label.
    """
    # Load image as PIL, resize
    img = image.load_img(img_path, target_size=(208, 176))
    # Convert to array
    img_array = image.img_to_array(img)
    # Normalize (assuming model trained on 0–1 range)
    img_array = img_array / 255.0
    # Add batch dimension: (1, 208, 176, 3)
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    preds = model.predict(img_array)
    preds = preds[0]  # shape (4,)

    class_index = np.argmax(preds)
    classes = [
        "Mild Demented",
        "Moderate Demented",
        "Non Demented / No Alzheimer",
        "Very Mild Demented",
    ]

    confidence = preds[class_index]
    print(f"Predicted class: {classes[class_index]} (confidence: {confidence:.4f})")


def main():
    # 1. Load model (with auto-fix if needed)
    print("[INFO] Loading model...")
    model = load_alzheimers_model(MODEL_PATH)
    print("[INFO] Model loaded successfully.\n")

    # 2. Preprocess image with bilateral filter
    print("[INFO] Applying bilateral filter to image...")
    bilateral_img = preprocess_image_with_bilateral(ORIG_IMAGE_PATH, FILTERED_IMAGE_PATH)
    print(f"[INFO] Filtered image saved to: {FILTERED_IMAGE_PATH}\n")

    # 3. Run prediction on the filtered image
    print("[INFO] Running prediction on filtered image...")
    model_prediction(FILTERED_IMAGE_PATH, model)

    # 4. Show original and filtered image
    orig = cv2.imread(ORIG_IMAGE_PATH)

    if orig is not None:
        plt.figure(figsize=(8, 4))

        plt.subplot(1, 2, 1)
        plt.title("Original")
        plt.imshow(cv2.cvtColor(orig, cv2.COLOR_BGR2RGB))
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.title("Bilateral Filtered")
        plt.imshow(cv2.cvtColor(bilateral_img, cv2.COLOR_BGR2RGB))
        plt.axis("off")

        plt.tight_layout()
        plt.show()
    else:
        print(f"[WARNING] Could not display original image (not found: {ORIG_IMAGE_PATH})")


if __name__ == "__main__":
    main()
