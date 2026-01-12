# Created: 2026-01-12
"""
Handwritten Digit Recognition Application - Desktop Version
Uses a CNN trained on MNIST dataset with a Tkinter GUI for drawing digits.
Built with PyTorch.

Supports regional handwriting variations:
- European-style 7 with horizontal crossbar (to distinguish from 1)
- Korean-style 0 with diagonal slash (to distinguish from letter O)
"""

import numpy as np
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageDraw
import os
import random

# PyTorch imports
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


class RegionalStyleAugmentation:
    """
    Augmentation class to add regional handwriting variations.
    - European 7: adds horizontal crossbar through the stem
    - Korean 0: adds diagonal slash through the center
    """

    def __init__(self, augment_prob=0.5):
        self.augment_prob = augment_prob

    def add_crossbar_to_seven(self, img_array):
        """Add horizontal crossbar to digit 7 (European style)."""
        img = img_array.copy()
        h, w = img.shape

        # Find the vertical stem of 7 (usually in left-center area)
        # Look for the brightest column in the middle rows
        mid_start = int(h * 0.35)
        mid_end = int(h * 0.65)

        # Find where the stem is located
        col_sums = np.sum(img[mid_start:mid_end, :], axis=0)
        if col_sums.max() > 0:
            stem_col = np.argmax(col_sums)

            # Draw horizontal crossbar
            crossbar_row = int(h * 0.5)
            crossbar_width = max(2, int(w * 0.35))
            crossbar_start = max(0, stem_col - crossbar_width // 2)
            crossbar_end = min(w, stem_col + crossbar_width // 2)

            # Add crossbar with slight thickness variation
            thickness = random.randint(1, 2)
            for t in range(thickness):
                row = min(h - 1, crossbar_row + t)
                img[row, crossbar_start:crossbar_end] = np.maximum(
                    img[row, crossbar_start:crossbar_end],
                    random.uniform(0.6, 0.9)
                )

        return img

    def add_slash_to_zero(self, img_array):
        """Add diagonal slash to digit 0 (Korean style)."""
        img = img_array.copy()
        h, w = img.shape

        # Find bounding box of the digit
        rows = np.any(img > 0.1, axis=1)
        cols = np.any(img > 0.1, axis=0)

        if rows.any() and cols.any():
            rmin, rmax = np.where(rows)[0][[0, -1]]
            cmin, cmax = np.where(cols)[0][[0, -1]]

            # Draw diagonal slash from top-right to bottom-left
            # with some randomness
            slash_intensity = random.uniform(0.6, 0.9)
            thickness = random.randint(1, 2)

            # Calculate diagonal line points
            for i in range(int(rmax - rmin)):
                r = rmin + i
                # Linear interpolation for column
                progress = i / max(1, (rmax - rmin))
                c = int(cmax - progress * (cmax - cmin))

                for t in range(-thickness // 2, thickness // 2 + 1):
                    cr = min(h - 1, max(0, r))
                    cc = min(w - 1, max(0, c + t))
                    img[cr, cc] = max(img[cr, cc], slash_intensity)

        return img

    def __call__(self, img_tensor, label):
        """Apply regional style augmentation based on digit label."""
        if random.random() > self.augment_prob:
            return img_tensor

        # Convert tensor to numpy for processing
        img_array = img_tensor.squeeze().numpy()

        if label == 7:
            img_array = self.add_crossbar_to_seven(img_array)
        elif label == 0:
            img_array = self.add_slash_to_zero(img_array)

        return torch.FloatTensor(img_array).unsqueeze(0)


class AugmentedMNIST(Dataset):
    """MNIST dataset with regional handwriting style augmentation."""

    def __init__(self, mnist_dataset, augmentation=None, normalize_transform=None):
        self.mnist_dataset = mnist_dataset
        self.augmentation = augmentation
        self.normalize_transform = normalize_transform

    def __len__(self):
        return len(self.mnist_dataset)

    def __getitem__(self, idx):
        img, label = self.mnist_dataset[idx]

        # Apply regional style augmentation for 0 and 7
        if self.augmentation and label in [0, 7]:
            img = self.augmentation(img, label)

        # Apply normalization
        if self.normalize_transform:
            img = self.normalize_transform(img)

        return img, label


class CNN(nn.Module):
    """Convolutional Neural Network for digit recognition."""

    def __init__(self):
        super(CNN, self).__init__()

        # First convolutional block
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        # Second convolutional block
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        # Third convolutional block
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )

        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.fc(x)
        return x


class DigitRecognitionModel:
    """Model handler for digit recognition trained on MNIST dataset."""

    def __init__(self, model_path='digit_model.pth', data_path='../data'):
        self.model_path = model_path
        self.data_path = data_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = CNN().to(self.device)

    def train(self):
        """Train the model on MNIST dataset with regional style augmentation."""
        print("Loading MNIST dataset...")
        print("Including regional handwriting variations:")
        print("  - European-style 7 with horizontal crossbar")
        print("  - Korean-style 0 with diagonal slash")

        # Base transform (just convert to tensor, no normalization yet)
        base_transform = transforms.ToTensor()

        # Normalization transform (applied after augmentation)
        normalize_transform = transforms.Normalize((0.1307,), (0.3081,))

        # Full transform for test set
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

        # Load base datasets
        base_train_dataset = datasets.MNIST(
            root=self.data_path,
            train=True,
            download=True,
            transform=base_transform
        )

        test_dataset = datasets.MNIST(
            root=self.data_path,
            train=False,
            download=True,
            transform=test_transform
        )

        # Create augmented training dataset
        regional_augmentation = RegionalStyleAugmentation(augment_prob=0.5)
        train_dataset = AugmentedMNIST(
            base_train_dataset,
            augmentation=regional_augmentation,
            normalize_transform=normalize_transform
        )

        train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters())

        # Training loop
        print("Training model...")
        epochs = 5

        for epoch in range(epochs):
            self.model.train()
            running_loss = 0.0
            correct = 0
            total = 0

            for batch_idx, (data, target) in enumerate(train_loader):
                data, target = data.to(self.device), target.to(self.device)

                optimizer.zero_grad()
                output = self.model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()

                if batch_idx % 100 == 99:
                    print(f'Epoch {epoch+1}/{epochs}, Batch {batch_idx+1}, '
                          f'Loss: {running_loss/100:.4f}, '
                          f'Acc: {100.*correct/total:.2f}%')
                    running_loss = 0.0

        # Evaluate on test set
        self.model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()

        print(f'\nTest accuracy: {100.*correct/total:.2f}%')

        # Save model
        torch.save(self.model.state_dict(), self.model_path)
        print(f"Model saved to {self.model_path}")

    def load(self):
        """Load a pre-trained model."""
        if os.path.exists(self.model_path):
            print("Loading pre-trained model...")
            self.model.load_state_dict(torch.load(self.model_path, weights_only=True))
            self.model.eval()
            return True
        return False

    def predict(self, image_array):
        """Predict digit from image array."""
        self.model.eval()

        # Normalize like MNIST
        image_array = (image_array - 0.1307) / 0.3081

        # Convert to tensor and add batch dimension
        tensor = torch.FloatTensor(image_array).unsqueeze(0).unsqueeze(0).to(self.device)

        # Get predictions
        with torch.no_grad():
            output = self.model(tensor)
            probabilities = torch.softmax(output, dim=1)[0]

        predicted_digit = probabilities.argmax().item()
        confidence = probabilities[predicted_digit].item()

        return predicted_digit, confidence, probabilities.cpu().numpy()


class DigitRecognitionApp:
    """Tkinter GUI application for drawing and recognizing digits."""

    def __init__(self, model):
        self.model = model
        self.canvas_size = 280  # 280x280 pixels (10x scale of 28x28)
        self.brush_size = 15

        # Create main window
        self.root = tk.Tk()
        self.root.title("Handwritten Digit Recognition - Desktop")
        self.root.resizable(False, False)

        # Create PIL image for drawing
        self.image = Image.new('L', (self.canvas_size, self.canvas_size), 'black')
        self.draw = ImageDraw.Draw(self.image)

        self.setup_ui()

    def setup_ui(self):
        """Setup the user interface."""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Title
        title_label = ttk.Label(
            main_frame,
            text="Draw a digit (0-9)",
            font=('Helvetica', 14, 'bold')
        )
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 10))

        # Canvas for drawing
        self.canvas = tk.Canvas(
            main_frame,
            width=self.canvas_size,
            height=self.canvas_size,
            bg='black',
            cursor='cross'
        )
        self.canvas.grid(row=1, column=0, padx=(0, 10))

        # Bind mouse events
        self.canvas.bind('<B1-Motion>', self.paint)
        self.canvas.bind('<Button-1>', self.paint)

        # Right panel for results
        result_frame = ttk.Frame(main_frame)
        result_frame.grid(row=1, column=1, sticky=(tk.N, tk.S))

        # Prediction result
        ttk.Label(result_frame, text="Prediction:", font=('Helvetica', 12)).pack(pady=(0, 5))

        self.result_label = ttk.Label(
            result_frame,
            text="-",
            font=('Helvetica', 48, 'bold'),
            foreground='blue'
        )
        self.result_label.pack(pady=(0, 10))

        # Confidence
        ttk.Label(result_frame, text="Confidence:", font=('Helvetica', 10)).pack()
        self.confidence_label = ttk.Label(
            result_frame,
            text="-",
            font=('Helvetica', 14)
        )
        self.confidence_label.pack(pady=(0, 20))

        # Probability bars
        ttk.Label(result_frame, text="Probabilities:", font=('Helvetica', 10)).pack()

        self.prob_frame = ttk.Frame(result_frame)
        self.prob_frame.pack(pady=5, fill=tk.X)

        self.prob_bars = []
        self.prob_labels = []

        for i in range(10):
            row_frame = ttk.Frame(self.prob_frame)
            row_frame.pack(fill=tk.X, pady=1)

            label = ttk.Label(row_frame, text=f"{i}:", width=3)
            label.pack(side=tk.LEFT)

            bar_canvas = tk.Canvas(row_frame, width=100, height=12, bg='lightgray')
            bar_canvas.pack(side=tk.LEFT, padx=2)

            prob_label = ttk.Label(row_frame, text="0%", width=5)
            prob_label.pack(side=tk.LEFT)

            self.prob_bars.append(bar_canvas)
            self.prob_labels.append(prob_label)

        # Buttons
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=2, column=0, columnspan=2, pady=10)

        self.recognize_btn = ttk.Button(
            button_frame,
            text="Recognize",
            command=self.recognize
        )
        self.recognize_btn.pack(side=tk.LEFT, padx=5)

        self.clear_btn = ttk.Button(
            button_frame,
            text="Clear",
            command=self.clear_canvas
        )
        self.clear_btn.pack(side=tk.LEFT, padx=5)

        # Instructions
        instructions = ttk.Label(
            main_frame,
            text="Draw a digit with your mouse, then click 'Recognize'",
            font=('Helvetica', 9),
            foreground='gray'
        )
        instructions.grid(row=3, column=0, columnspan=2)

    def paint(self, event):
        """Handle mouse painting on canvas."""
        x, y = event.x, event.y
        r = self.brush_size

        # Draw on canvas
        self.canvas.create_oval(
            x - r, y - r, x + r, y + r,
            fill='white', outline='white'
        )

        # Draw on PIL image
        self.draw.ellipse(
            [x - r, y - r, x + r, y + r],
            fill='white'
        )

    def clear_canvas(self):
        """Clear the drawing canvas."""
        self.canvas.delete('all')
        self.image = Image.new('L', (self.canvas_size, self.canvas_size), 'black')
        self.draw = ImageDraw.Draw(self.image)

        # Reset labels
        self.result_label.config(text="-")
        self.confidence_label.config(text="-")

        # Reset probability bars
        for i in range(10):
            self.prob_bars[i].delete('all')
            self.prob_labels[i].config(text="0%")

    def preprocess_image(self):
        """Preprocess the drawn image for prediction."""
        # Resize to 28x28
        img = self.image.resize((28, 28), Image.Resampling.LANCZOS)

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

    def recognize(self):
        """Recognize the drawn digit."""
        # Preprocess image
        img_array = self.preprocess_image()

        # Get prediction
        digit, confidence, probs = self.model.predict(img_array)

        if digit is not None:
            # Update result label
            self.result_label.config(text=str(digit))
            self.confidence_label.config(text=f"{confidence*100:.1f}%")

            # Update probability bars
            for i in range(10):
                prob = probs[i]
                bar_width = int(prob * 100)

                self.prob_bars[i].delete('all')
                color = 'green' if i == digit else 'blue'
                self.prob_bars[i].create_rectangle(
                    0, 0, bar_width, 12,
                    fill=color, outline=color
                )
                self.prob_labels[i].config(text=f"{prob*100:.0f}%")

    def run(self):
        """Run the application."""
        self.root.mainloop()


def main():
    """Main function to run the digit recognition application."""
    print("=" * 50)
    print("Handwritten Digit Recognition - Desktop Version")
    print("=" * 50)

    # Initialize model
    model = DigitRecognitionModel()

    # Try to load existing model, otherwise train new one
    if not model.load():
        print("No pre-trained model found. Training new model...")
        model.train()
    else:
        print("Model loaded successfully!")

    # Start GUI application
    print("\nStarting GUI application...")
    print("Draw a digit (0-9) and click 'Recognize' to see the prediction.")

    app = DigitRecognitionApp(model)
    app.run()


if __name__ == '__main__':
    main()
