# Created: 2026-01-12
"""
CNN Model for Handwritten Digit Recognition - Web Version
Shared model architecture with desktop version.
"""

import numpy as np
import os
import random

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

        mid_start = int(h * 0.35)
        mid_end = int(h * 0.65)

        col_sums = np.sum(img[mid_start:mid_end, :], axis=0)
        if col_sums.max() > 0:
            stem_col = np.argmax(col_sums)

            crossbar_row = int(h * 0.5)
            crossbar_width = max(2, int(w * 0.35))
            crossbar_start = max(0, stem_col - crossbar_width // 2)
            crossbar_end = min(w, stem_col + crossbar_width // 2)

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

        rows = np.any(img > 0.1, axis=1)
        cols = np.any(img > 0.1, axis=0)

        if rows.any() and cols.any():
            rmin, rmax = np.where(rows)[0][[0, -1]]
            cmin, cmax = np.where(cols)[0][[0, -1]]

            slash_intensity = random.uniform(0.6, 0.9)
            thickness = random.randint(1, 2)

            for i in range(int(rmax - rmin)):
                r = rmin + i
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

        if self.augmentation and label in [0, 7]:
            img = self.augmentation(img, label)

        if self.normalize_transform:
            img = self.normalize_transform(img)

        return img, label


class CNN(nn.Module):
    """Convolutional Neural Network for digit recognition."""

    def __init__(self):
        super(CNN, self).__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )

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

        base_transform = transforms.ToTensor()
        normalize_transform = transforms.Normalize((0.1307,), (0.3081,))

        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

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

        regional_augmentation = RegionalStyleAugmentation(augment_prob=0.5)
        train_dataset = AugmentedMNIST(
            base_train_dataset,
            augmentation=regional_augmentation,
            normalize_transform=normalize_transform
        )

        train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters())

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
