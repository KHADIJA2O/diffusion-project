from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.utils import ROOT, get_device, set_seed

class FashionClassifier(nn.Module):
    """Petit CNN pour classifier les 10 classes Fashion-MNIST."""

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

def get_classification_loaders(batch_size=128):
    """Charge les donnees reelles Fashion-MNIST."""

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    train_data = datasets.FashionMNIST(
        root=str(ROOT / "data"),
        train=True,
        download=True,
        transform=transform,
    )

    test_data = datasets.FashionMNIST(
        root=str(ROOT / "data"),
        train=False,
        download=True,
        transform=transform,
    )

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, test_loader

@torch.no_grad()
def evaluate_classifier(model, loader, device):
    """Calcule la precision du classifieur sur un ensemble de donnees."""

    model.eval()
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        predictions = model(images).argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return correct / total if total > 0 else 0.0

def train_classifier(
    epochs=5,
    batch_size=128,
    learning_rate=0.001,
    save_path=None,
):
    """Entraine le CNN sur Fashion-MNIST et sauvegarde ses poids."""

    set_seed(42)
    device = get_device("auto")

    train_loader, test_loader = get_classification_loaders(batch_size)

    model = FashionClassifier().to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        accuracy = evaluate_classifier(model, test_loader, device)
        average_loss = total_loss / len(train_loader)

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"- Loss: {average_loss:.4f} "
            f"- Accuracy test: {accuracy * 100:.2f}%"
        )

    if save_path is None:
        save_path = ROOT / "checkpoints" / "classifier_fashion_mnist.pt"

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model": model.state_dict(),
            "accuracy": accuracy,
            "epochs": epochs,
        },
        save_path,
    )

    print(f"Classifieur sauvegarde : {save_path}")
    return model, accuracy

def load_classifier(checkpoint_path=None, device=None):
    """Charge un classifieur deja entraine."""

    if device is None:
        device = get_device("auto")

    if checkpoint_path is None:
        checkpoint_path = ROOT / "checkpoints" / "classifier_fashion_mnist.pt"

    model = FashionClassifier().to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model.load_state_dict(checkpoint["model"])
    model.eval()

    return model

@torch.no_grad()
def predict_classes(model, images, device=None):
    """Predictions pour des images normalisees entre -1 et 1."""

    if device is None:
        device = next(model.parameters()).device

    model.eval()
    images = images.to(device)

    return model(images).argmax(dim=1)
