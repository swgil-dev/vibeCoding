# CLAUDE.md - Web Version

<!-- Created: 2026-01-12 -->

This file provides guidance to Claude Code when working with the web version of the digit recognition application.

## Code Style

- All new files must include creation date and time as a comment at the top
  - Python: `# Created: YYYY-MM-DD HH:MM`
  - JavaScript/TypeScript: `// Created: YYYY-MM-DD HH:MM`
  - HTML/CSS: `<!-- Created: YYYY-MM-DD HH:MM -->`

## Project Overview

Web version of the handwritten digit recognition application. Uses the same PyTorch CNN model trained on MNIST, exposed via a web API with a browser-based drawing interface. Supports regional handwriting variations (European-style 7 with crossbar, Korean-style 0 with diagonal slash).

## Commands

```bash
# Run the web server
python app.py

# Or with Flask directly
flask run --host=0.0.0.0 --port=5000
```

## Dependencies

Required packages (Python 3.11+):
- torch, torchvision (PyTorch for neural network)
- numpy (numerical computing)
- pillow (image processing)
- flask (web framework)

Install with: `pip install torch torchvision numpy pillow flask`

## Architecture

Web application with frontend/backend separation:

### Backend (Python/Flask)
- **app.py**: Flask server with REST API endpoints
- **model.py**: CNN model definition and inference logic (shared architecture with desktop)
- **/api/predict**: POST endpoint accepting base64 image, returns predictions

### Frontend (HTML/CSS/JavaScript)
- **templates/index.html**: Main page with canvas drawing interface
- **static/js/main.js**: Canvas handling, API communication
- **static/css/style.css**: Styling for the web interface

### Model
- **CNN**: Same architecture as desktop (3 conv blocks + FC layers)
- **digit_model.pth**: Shared trained model weights

## Data Flow

1. User draws on HTML5 canvas in browser
2. Canvas data converted to base64 and sent to `/api/predict`
3. Backend preprocesses image: decode base64, resize to 28x28, center, normalize
4. Model inference: CNN outputs 10-class softmax probabilities
5. JSON response with predicted digit and all probabilities
6. Frontend displays results with probability visualization

## API Endpoints

### POST /api/predict
Request:
```json
{
  "image": "base64_encoded_image_data"
}
```

Response:
```json
{
  "prediction": 7,
  "confidence": 0.95,
  "probabilities": [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.95, 0.01, 0.01]
}
```

## Files

- `app.py` - Flask web server
- `model.py` - CNN model and inference
- `templates/index.html` - Main HTML page
- `static/js/main.js` - Frontend JavaScript
- `static/css/style.css` - Styles
- `digit_model.pth` - Trained model weights (can be copied from desktop or shared)
- `../data/MNIST/` - Dataset cache (shared with desktop version)
