# src/sampling/ddpm.py : echantillonnage DDPM (partie B)
"""Sampling DDPM : on part de bruit pur et on retire le bruit pas a pas,
de t = T-1 jusqu'a t = 0, avec le meme schedule que l'entrainement
(src/models/diffusion.py : 1000 pas, beta lineaire 1e-4 -> 0.02).

A chaque pas, le modele predit le bruit epsilon, puis on calcule la moyenne
de p(x_{t-1} | x_t) et on ajoute le bruit de variance beta_tilde
(variance posterieure), sauf au dernier pas t = 0.
"""
import torch

from src.sampling.guidance import predict_noise


@torch.no_grad()
def sample_ddpm(model, diffusion, y, shape=(1, 28, 28), guidance_scale=0.0,
                null_class=10, generator=None):
    """Genere len(y) images conditionnees par les classes y.

    Retourne un tenseur (N, 1, 28, 28) avec des valeurs proches de [-1, 1].
    """
    device = y.device
    model.eval()
    x = torch.randn(len(y), *shape, device=device, generator=generator)

    # alpha_bar precedent, avec alpha_bar_{-1} = 1 pour t = 0
    alpha_bar_prev = torch.cat([
        torch.ones(1, device=device), diffusion.alpha_bar[:-1]
    ])

    for i in reversed(range(diffusion.T)):
        t = torch.full((len(y),), i, device=device, dtype=torch.long)
        eps = predict_noise(model, x, t, y, guidance_scale, null_class)

        beta = diffusion.betas[i]
        alpha = diffusion.alphas[i]
        alpha_bar = diffusion.alpha_bar[i]
        mean = (x - beta / (1 - alpha_bar).sqrt() * eps) / alpha.sqrt()

        if i > 0:
            beta_tilde = (1 - alpha_bar_prev[i]) / (1 - alpha_bar) * beta
            noise = torch.randn(x.shape, device=device, generator=generator)
            x = mean + beta_tilde.sqrt() * noise
        else:
            x = mean
    return x
