# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Code Style

- All new files must include creation date and time as a comment at the top
  - Python: `# Created: YYYY-MM-DD HH:MM`
  - JavaScript/TypeScript: `// Created: YYYY-MM-DD HH:MM`
  - HTML/CSS: `<!-- Created: YYYY-MM-DD HH:MM -->`
  - Batch: `REM Created: YYYY-MM-DD HH:MM`

## Project Overview

Handwritten digit recognition application using a PyTorch CNN trained on MNIST. Supports regional handwriting variations (European-style 7 with crossbar, Korean-style 0 with diagonal slash).

The project is split into two versions:
- **Desktop**: Tkinter GUI application (`desktop/`)
- **Web**: Flask web application with browser-based canvas (`web/`)

## Project Structure

```
study-01/
├── desktop/                    # Desktop version (Tkinter)
│   ├── digit_recognition.py    # Main application
│   ├── digit_model.pth         # Trained model weights
│   ├── run_digit_recognition.bat
│   └── CLAUDE.md
├── web/                        # Web version (Flask)
│   ├── app.py                  # Flask server
│   ├── model.py                # CNN model
│   ├── digit_model.pth         # Trained model weights
│   ├── templates/
│   │   └── index.html
│   ├── static/
│   │   ├── css/style.css
│   │   └── js/main.js
│   ├── run_web_server.bat
│   └── CLAUDE.md
├── data/MNIST/                 # Shared dataset cache
└── CLAUDE.md                   # This file
```

## Commands

### Desktop Version
```bash
cd desktop
python digit_recognition.py
# Or use: run_digit_recognition.bat
```

### Web Version
```bash
cd web
python app.py
# Or use: run_web_server.bat
# Then open http://localhost:5000
```

## Dependencies

Required packages (Python 3.11+):
- torch, torchvision (PyTorch for neural network)
- numpy (numerical computing)
- pillow (image processing)
- tkinter (GUI - desktop only, usually included with Python)
- flask (web framework - web only)

Install with: `pip install torch torchvision numpy pillow flask`

## Architecture

Both versions share the same CNN architecture:
- **CNN**: 3 conv blocks (32→64→64 filters) + FC layers, 28x28 input, 10-class output
- **RegionalStyleAugmentation**: Adds crossbar to 7s and slash to 0s during training (50% probability)
- **Normalization**: MNIST standard (mean=0.1307, std=0.3081)

## Data Flow

1. User draws digit (canvas in GUI or browser)
2. Preprocess: resize to 28x28, find bounding box, center digit, normalize
3. Model inference: CNN outputs 10-class softmax probabilities
4. Display: predicted digit, confidence %, probability bars for all digits
