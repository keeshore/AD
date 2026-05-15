"""
Flask Web Application for Alzheimer Disease Detection
"""
import os
import json
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from werkzeug.utils import secure_filename
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import io

from core.config import MODEL_PATH, METRICS_PATH, IMG_SIZE, NEGATIVE_CLASS, POSITIVE_CLASS
from core.utils import load_trained_model

app = Flask(__name__)
app.secret_key = 'alzheimer-detection-secret-key-2024'  # Change this in production
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'gif'}

# Create uploads directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global model variable (loaded once at startup)
model = None
threshold = 0.5


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def load_model_and_threshold():
    """Load the trained model and optimal threshold"""
    global model, threshold
    
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}. Please train the model first.")
    
    print("Loading model...")
    model = load_trained_model(MODEL_PATH)
    print("Model loaded successfully!")
    
    # Load optimal threshold from metrics.json if available
    if os.path.isfile(METRICS_PATH):
        try:
            with open(METRICS_PATH) as f:
                metrics = json.load(f)
                threshold = metrics.get("threshold", 0.5)
                print(f"Using optimal threshold: {threshold:.4f}")
        except Exception as e:
            print(f"Could not load threshold from metrics.json: {e}")
            threshold = 0.5


def preprocess_image(image_file):
    """Preprocess uploaded image for prediction"""
    # Read image file
    image_bytes = image_file.read()
    
    # Convert to PIL Image
    img = Image.open(io.BytesIO(image_bytes))
    
    # Convert to RGB if necessary
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    # Resize to model input size
    img = img.resize(IMG_SIZE)
    
    # Convert to numpy array and normalize
    img_array = np.array(img, dtype=np.float32) / 255.0
    
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array


def predict_image(image_file):
    """Predict Alzheimer class from uploaded image"""
    if model is None:
        raise ValueError("Model not loaded. Please restart the application.")
    
    # Preprocess image
    img_array = preprocess_image(image_file)
    
    # Make prediction
    prob_mild = float(model.predict(img_array, verbose=0)[0, 0])
    prob_non = 1.0 - prob_mild
    
    # Determine predicted class
    predicted_class = POSITIVE_CLASS if prob_mild >= threshold else NEGATIVE_CLASS
    
    # Calculate confidence percentage
    confidence = prob_mild * 100 if predicted_class == POSITIVE_CLASS else prob_non * 100
    
    return {
        'predicted_class': predicted_class,
        'prob_mild': prob_mild,
        'prob_non': prob_non,
        'confidence': confidence,
        'threshold': threshold
    }


@app.route('/')
def home():
    """Home page"""
    return render_template('index.html')


@app.route('/about')
def about():
    """About Us page"""
    return render_template('about.html')


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    """Predict page - handles image upload and prediction"""
    if request.method == 'POST':
        # Check if file was uploaded
        if 'file' not in request.files:
            flash('No file uploaded. Please select an image.', 'error')
            return redirect(request.url)
        
        file = request.files['file']
        
        # Check if file is selected
        if file.filename == '':
            flash('No file selected. Please choose an image.', 'error')
            return redirect(request.url)
        
        # Check if file is allowed
        if not allowed_file(file.filename):
            flash('Invalid file type. Please upload a PNG, JPG, or JPEG image.', 'error')
            return redirect(request.url)
        
        try:
            # Make prediction
            result = predict_image(file)
            
            # Reset file pointer for saving
            file.seek(0)
            
            # Save uploaded file for display
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            return render_template('predict.html', 
                                 result=result, 
                                 uploaded_image=filename,
                                 show_result=True)
        
        except Exception as e:
            flash(f'Error during prediction: {str(e)}', 'error')
            return redirect(request.url)
    
    # GET request - show upload form
    return render_template('predict.html', show_result=False)


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Serve uploaded images"""
    from flask import send_from_directory
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


if __name__ == '__main__':
    # Load model at startup
    load_model_and_threshold()
    
    # Run Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)
