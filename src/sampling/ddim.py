# src/sampling/ddim.py : echantillonnage DDIM (partie B)
"""Sampling DDIM : meme modele entraine, mais on peut sauter des pas.

Au lieu des 1000 pas DDPM, on choisit une sous-suite de pas
(par exemple 250, 100, 50, 20 ou 10) et on va directement de t a t_prev.
A chaque pas on estime l'image propre x0, puis on reconstruit x_{t_prev}.

eta controle le bruit ajoute : eta = 0 donne DDIM deterministe
(meme bruit de depart = meme image), eta = 1 se rapproche de DDPM.
"""
import torch

from src.sampling.guidance import predict_noise


@torch.no_grad()
def sample_ddim(model, diffusion, y, shape=(1, 28, 28), steps=50, eta=0.0,
                guidance_scale=0.0, null_class=10, generator=None,
                clip_x0=True):
    """Genere len(y) images en `steps` pas DDIM (steps <= diffusion.T)."""
    if not 1 <= steps <= diffusion.T:
        raise ValueError(f"steps doit etre entre 1 et {diffusion.T}, recu {steps}")
    device = y.device
    model.eval()
    x = torch.randn(len(y), *shape, device=device, generator=generator)

    # Sous-suite reguliere de pas, de T-1 jusqu'a 0 inclus
    timesteps = torch.linspace(diffusion.T - 1, 0, steps).round().long().tolist()
    timesteps = sorted(set(timesteps), reverse=True)

    for index, i in enumerate(timesteps):
        t = torch.full((len(y),), i, device=device, dtype=torch.long)
        eps = predict_noise(model, x, t, y, guidance_scale, null_class)

        alpha_bar = diffusion.alpha_bar[i]
        # Estimation de l'image propre x0 a partir du bruit predit
        x0 = (x - (1 - alpha_bar).sqrt() * eps) / alpha_bar.sqrt()
        if clip_x0:
            x0 = x0.clamp(-1, 1)

        if index == len(timesteps) - 1:
            x = x0
            break

        i_prev = timesteps[index + 1]
        alpha_bar_prev = diffusion.alpha_bar[i_prev]
        sigma = eta * ((1 - alpha_bar_prev) / (1 - alpha_bar)).sqrt() \
            * (1 - alpha_bar / alpha_bar_prev).sqrt()
        direction = (1 - alpha_bar_prev - sigma ** 2).clamp(min=0).sqrt() * eps
        x = alpha_bar_prev.sqrt() * x0 + direction
        if sigma > 0:
            x = x + sigma * torch.randn(x.shape, device=device, generator=generator)
    return x
