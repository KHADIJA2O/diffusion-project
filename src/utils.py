# src/utils.py : fonctions communes au projet (config, seed, checkpoints, affichage d'images)
import random
from pathlib import Path

import numpy as np
import torch
import yaml

# ROOT = dossier racine du projet (diffusion-project).
# On le calcule à partir de l'emplacement de CE fichier : il reste correct
# même si on lance le code depuis un notebook, un terminal ou Colab.
ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed: int):
    """Fixe les graines aléatoires pour obtenir des résultats reproductibles."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name: str = "auto"):
    """Renvoie le GPU s'il existe (name='auto'), sinon le CPU."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _merge(base: dict, override: dict) -> dict:
    """Fusion récursive : les valeurs de override remplacent celles de base."""
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def _find(p):
    """Garde le chemin s'il existe tel quel, sinon le cherche depuis la racine du projet."""
    p = Path(p)
    return p if p.exists() else ROOT / p


def load_config(path: str, base: str = "configs/base.yaml") -> dict:
    """Lit base.yaml, puis y applique les changements du fichier demandé (ex. ddpm_small.yaml)."""
    base_path, path = _find(base), _find(path)
    with open(base_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if path.resolve() != base_path.resolve():
        with open(path, encoding="utf-8") as f:
            cfg = _merge(cfg, yaml.safe_load(f))
    return cfg


def save_checkpoint(path, model, optimizer, epoch, cfg, ema=None):
    """Sauvegarde l'état du modèle (et de l'EMA, de l'optimiseur) dans un fichier .pt."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "ema": ema.state_dict() if ema is not None else None,
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "epoch": epoch,
            "cfg": cfg,
        },
        path,
    )


def load_checkpoint(path, model, device, use_ema=True):
    """Charge un checkpoint dans le modèle. Par défaut, charge les poids EMA (meilleure qualité)."""
    ckpt = torch.load(path, map_location=device)
    state = ckpt["ema"] if (use_ema and ckpt.get("ema") is not None) else ckpt["model"]
    model.load_state_dict(state)
    return ckpt


def show_grid(images, nrow=8, title=None, save_path=None):
    """Affiche (et sauvegarde si save_path) une grille d'images. images : tenseur (N, C, H, W) dans [-1, 1]."""
    import matplotlib.pyplot as plt
    from torchvision.utils import make_grid

    grid = make_grid((images.detach().cpu().clamp(-1, 1) + 1) / 2, nrow=nrow, padding=2)
    plt.figure(figsize=(8, 8))
    plt.imshow(grid.permute(1, 2, 0).squeeze(), cmap="gray")
    plt.axis("off")
    if title:
        plt.title(title)
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.show()