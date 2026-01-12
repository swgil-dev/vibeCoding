# CLAUDE.md - Desktop Version

<!-- Created: 2026-01-12 -->

This file provides guidance to Claude Code when working with the desktop version of the digit recognition application.

## Code Style

- All new files must include creation date and time as a comment at the top
  - Python: `# Created: YYYY-MM-DD HH:MM`
  - Batch: `REM Created: YYYY-MM-DD HH:MM`

## Project Overview

Desktop version of the handwritten digit recognition application using PyTorch CNN trained on MNIST with a Tkinter GUI. Supports regional handwriting variations (European-style 7 with crossbar, Korean-style 0 with diagonal slash).

## Commands

```bash
# Run the application (trains model on first run if digit_model.pth doesn't exist)
python digit_recognition.py

# Or use the Windows batch file
run_digit_recognition.bat
```

## Dependencies

Required packages (Python 3.11+):
- torch, torchvision (PyTorch for neural network)
- numpy (numerical computing)
- pillow (image processing)
- tkinter (GUI, usually included with Python)

Install with: `pip install torch torchvision numpy pillow`

## Architecture

Single-file application (`digit_recognition.py`) with these key components:

- **CNN**: 3 conv blocks (32→64→64 filters) + FC layers, 28x28 input, 10-class output
- **RegionalStyleAugmentation**: Adds crossbar to 7s and slash to 0s during training (50% probability)
- **AugmentedMNIST**: Dataset wrapper applying regional augmentation + normalization (mean=0.1307, std=0.3081)
- **DigitRecognitionModel**: Handles training (5 epochs, batch=128, Adam) and inference
- **DigitRecognitionApp**: Tkinter GUI with 280x280 canvas, preprocessing (resize/center to 28x28), probability visualization

## Data Flow

1. User draws on canvas → PIL Image captures strokes
2. Preprocess: resize to 28x28, find bounding box, center digit, normalize
3. Model inference: CNN outputs 10-class softmax probabilities
4. Display: predicted digit, confidence %, probability bars for all digits

## Files

- `digit_recognition.py` - Main application
- `digit_model.pth` - Trained model weights (created after first run)
- `run_digit_recognition.bat` - Windows batch launcher
- `../data/MNIST/` - Dataset cache (shared with web version)
