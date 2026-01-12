# Created: 2026-01-12
"""
Flask Web Application for Handwritten Digit Recognition
Provides REST API for digit prediction with browser-based canvas interface.
"""

import base64
import io
import numpy as np
from PIL import Image
from flask import Flask, render_template, request, jsonify

from model import DigitRecognitionModel

app = Flask(__name__)

# Initialize model
model = DigitRecognitionModel()

# Load or train model on startup
if not model.load():
    print("No pre-trained model found. Training new model...")
    model.train()
else:
    print("Model loaded successfully!")


def preprocess_image(image_data):
    """Preprocess base64 image data for prediction."""
    # Decode base64 image
    image_bytes = base64.b64decode(image_data.split(',')[1])
    image = Image.open(io.BytesIO(image_bytes)).convert('L')

    # Resize to 28x28
    img = image.resize((28, 28), Image.Resampling.LANCZOS)

    # Invert colors (canvas is white on black, MNIST is white digit on black background)
    img_array = np.array(img).astype('float32')

    # Find bounding box and center the digit
    bbox = img.getbbox()
    if bbox:
        # Crop to bounding box
        cropped = img.crop(bbox)

        # Calculate new size maintaining aspect ratio
        w, h = cropped.size
        max_dim = max(w, h)

        # Create 20x20 image with the digit centered
        if max_dim > 0:
            scale = 20.0 / max_dim
            new_w = int(w * scale)
            new_h = int(h * scale)
            cropped = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

            # Center in 28x28 image
            img = Image.new('L', (28, 28), 'black')
            paste_x = (28 - new_w) // 2
            paste_y = (28 - new_h) // 2
            img.paste(cropped, (paste_x, paste_y))

    # Convert to numpy array and normalize
    img_array = np.array(img).astype('float32') / 255.0

    return img_array


@app.route('/')
def index():
    """Render main page."""
    return render_template('index.html')


@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict digit from canvas image."""
    try:
        data = request.get_json()
        image_data = data.get('image')

        if not image_data:
            return jsonify({'error': 'No image data provided'}), 400

        # Preprocess image
        img_array = preprocess_image(image_data)

        # Get prediction
        digit, confidence, probs = model.predict(img_array)

        return jsonify({
            'prediction': int(digit),
            'confidence': float(confidence),
            'probabilities': [float(p) for p in probs]
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("=" * 50)
    print("Handwritten Digit Recognition - Web Version")
    print("=" * 50)
    print("\nStarting web server...")
    print("Open http://localhost:5000 in your browser")
    app.run(host='0.0.0.0', port=5000, debug=True)
