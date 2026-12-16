# src/data/dataset.py : charge Fashion-MNIST, filtre les classes, prend un sous-ensemble
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.utils import ROOT   # racine du projet, retrouvée automatiquement


def get_dataloader(cfg: dict, train: bool = True) -> DataLoader:
    d = cfg["data"]
    tf = transforms.Compose([
        transforms.ToTensor(),                      # valeurs dans [0, 1]
        transforms.Normalize((0.5,), (0.5,)),       # valeurs dans [-1, 1]
    ])
    # Le dossier des données est toujours <racine du projet>/data,
    # même si le code est lancé depuis le dossier notebooks/
    ds = datasets.FashionMNIST(root=str(ROOT / d["root"]), train=train,
                               download=True, transform=tf)

    # Garder seulement les classes choisies (les étiquettes gardent leur valeur d'origine 0 à 9)
    mask = torch.isin(ds.targets, torch.tensor(d["classes"]))
    idx = torch.nonzero(mask).squeeze(1)

    # Sous-ensemble reproductible (entraînement uniquement)
    if train and d.get("subset_size"):
        g = torch.Generator().manual_seed(cfg["seed"])
        perm = torch.randperm(len(idx), generator=g)[: d["subset_size"]]
        idx = idx[perm]

    return DataLoader(
        Subset(ds, idx.tolist()),
        batch_size=cfg["train"]["batch_size"],
        shuffle=train,
        num_workers=d["num_workers"],
        drop_last=train,
        pin_memory=torch.cuda.is_available(),
    )