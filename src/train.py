# src/train.py : entraîne le DDPM. Lancement : python -m src.train --config configs/ddpm_small.yaml
import argparse
import copy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # pas de fenêtre graphique : marche en script et sur Colab
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm

from src.data.dataset import get_dataloader
from src.models.diffusion import Diffusion
from src.models.unet import build_model
from src.utils import ROOT, get_device, load_config, save_checkpoint, set_seed, show_grid


@torch.no_grad()
def ema_update(ema, model, decay):
    """EMA = moyenne mobile des poids : donne des images plus propres que les poids bruts."""
    for pe, p in zip(ema.parameters(), model.parameters()):
        pe.mul_(decay).add_(p.detach(), alpha=1.0 - decay)


@torch.no_grad()
def quick_sample(model, diffusion, classes, device, n_per_class=8, shape=(1, 28, 28)):
    """Génère des images (DDPM simple) UNIQUEMENT pour contrôler l'entraînement.
    L'échantillonneur officiel du projet est celui de B (src/sampling/)."""
    model.eval()
    y = torch.tensor(classes, device=device).repeat_interleave(n_per_class)
    x = torch.randn(len(y), *shape, device=device)          # on part de bruit pur
    for i in reversed(range(diffusion.T)):                   # puis on retire le bruit pas à pas
        t = torch.full((len(y),), i, device=device, dtype=torch.long)
        eps = model(x, t, y)
        a, ab, b = diffusion.alphas[i], diffusion.alpha_bar[i], diffusion.betas[i]
        mean = (x - b / (1 - ab).sqrt() * eps) / a.sqrt()
        x = mean + b.sqrt() * torch.randn_like(x) if i > 0 else mean
    return x


def plot_losses(csv_path, out_path):
    """Trace la courbe de perte (une valeur par époque) et l'enregistre en image."""
    with open(csv_path) as f:
        rows = [line.strip().split(",") for line in f.readlines()[1:] if line.strip()]
    epochs = [int(r[0]) for r in rows]
    losses = [float(r[1]) for r in rows]
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, losses, marker="o")
    plt.xlabel("Époque")
    plt.ylabel("Perte (MSE du bruit)")
    plt.title("Courbe de perte")
    plt.grid(alpha=0.3)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close("all")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--epochs", type=int, default=None, help="remplace le nombre d'époques du YAML")
    ap.add_argument("--max-iters", type=int, default=None, help="test rapide : N itérations par époque")
    ap.add_argument("--ckpt-dir", default=None, help="dossier des checkpoints (ex. Google Drive)")
    ap.add_argument("--resume", action="store_true", help="reprendre depuis last.pt si il existe")
    ap.add_argument("--no-sample", action="store_true", help="ne pas générer d'images de contrôle (test rapide)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    if args.ckpt_dir:
        cfg["paths"]["checkpoints"] = args.ckpt_dir

    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    tc, mc = cfg["train"], cfg["model"]
    name = cfg["paths"]["experiment_name"]
    ckpt_dir = ROOT / cfg["paths"]["checkpoints"] / name        # un chemin absolu (Drive) reste inchangé
    samples_dir = ROOT / cfg["paths"]["results"] / "samples" / name
    csv_path = ROOT / cfg["paths"]["results"] / "tables" / f"loss_{name}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    loader = get_dataloader(cfg, train=True)
    model = build_model(cfg).to(device)
    ema = copy.deepcopy(model).eval()
    diffusion = Diffusion(**cfg["diffusion"], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])

    use_amp = tc["mixed_precision"] and device.type == "cuda"   # précision mixte : économise la VRAM
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Appareil : {device} | Paramètres : {n_params:.2f} M | "
          f"Images : {len(loader.dataset)} | Classes : {cfg['data']['classes']}")

    # Reprise après une coupure (Colab) ou nouveau départ
    start_epoch = 1
    last = ckpt_dir / "last.pt"
    if args.resume and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["optimizer"])
        start_epoch = ck["epoch"] + 1
        print(f"Reprise à l'époque {start_epoch}")
    else:
        csv_path.write_text("epoch,loss\n")

    for epoch in range(start_epoch, tc["epochs"] + 1):
        model.train()
        total, n = 0.0, 0
        bar = tqdm(loader, desc=f"Époque {epoch}/{tc['epochs']}")
        for it, (x, y) in enumerate(bar):
            if args.max_iters and it >= args.max_iters:
                break
            x, y = x.to(device), y.to(device)
            t = diffusion.sample_timesteps(x.size(0))            # un pas de temps au hasard par image

            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = diffusion.loss(
                    model, x, t, y if mc["class_conditional"] else None,
                    label_dropout=mc["label_dropout"],           # dropout de label (pour la guidance)
                    null_class=cfg["data"]["num_classes"],       # 10 = "sans classe"
                )

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            scaler.step(opt)
            scaler.update()
            ema_update(ema, model, tc["ema_decay"])

            total += loss.item()
            n += 1
            if it % tc["log_every"] == 0:
                bar.set_postfix(loss=f"{loss.item():.4f}")

        avg = total / max(n, 1)
        print(f"Époque {epoch} : perte moyenne = {avg:.4f}")
        with open(csv_path, "a") as f:
            f.write(f"{epoch},{avg:.6f}\n")

        save_checkpoint(last, model, opt, epoch, cfg, ema=ema)   # last.pt : permet de reprendre
        if epoch % tc["save_every"] == 0 or epoch == tc["epochs"]:
            save_checkpoint(ckpt_dir / f"epoch_{epoch:03d}.pt", model, opt, epoch, cfg, ema=ema)
        if not args.no_sample and (epoch % tc["sample_every"] == 0 or epoch == tc["epochs"]):
            imgs = quick_sample(ema, diffusion, cfg["data"]["classes"], device)
            show_grid(imgs, nrow=8, title=f"{name}, époque {epoch}",
                      save_path=samples_dir / f"epoch_{epoch:03d}.png")
            plt.close("all")

    plot_losses(csv_path, ROOT / cfg["paths"]["results"] / "figures" / f"loss_{name}.png")
    print("Terminé. Checkpoints :", ckpt_dir)


if __name__ == "__main__":
    main()