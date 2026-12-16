# data/download.py : télécharge Fashion-MNIST dans <racine du projet>/data
from pathlib import Path

from torchvision import datasets

# Racine du projet = dossier parent de data/
ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    for train in (True, False):
        datasets.FashionMNIST(root=str(ROOT / "data"), train=train, download=True)
    print("Fashion-MNIST téléchargé dans", ROOT / "data")