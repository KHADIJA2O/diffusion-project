import math

import torch
import torch.nn.functional as F


class Diffusion:
    """Schedule de bruit, processus avant q(x_t | x_0) et perte DDPM."""

    def __init__(self, timesteps=1000, beta_schedule="linear",
                 beta_start=1e-4, beta_end=0.02, device="cpu"):
        self.T = timesteps
        self.device = torch.device(device)

        if beta_schedule == "linear":
            betas = torch.linspace(beta_start, beta_end, timesteps)
        elif beta_schedule == "cosine":
            s = 0.008
            steps = torch.arange(timesteps + 1, dtype=torch.float64) / timesteps
            f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
            ab = f / f[0]
            betas = (1 - ab[1:] / ab[:-1]).clamp(max=0.999).float()
        else:
            raise ValueError(f"beta_schedule inconnu : {beta_schedule}")

        self.betas = betas.to(self.device)
        self.alphas = 1.0 - self.betas
        self.alpha_bar = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_bar = self.alpha_bar.sqrt()
        self.sqrt_one_minus_alpha_bar = (1.0 - self.alpha_bar).sqrt()

    @staticmethod
    def _extract(a, t, shape):
        out = a.gather(0, t)
        return out.view(-1, *([1] * (len(shape) - 1)))

    def sample_timesteps(self, n):
        return torch.randint(0, self.T, (n,), device=self.device)

    def q_sample(self, x0, t, noise=None):
        """Processus avant : x_t = sqrt(ab_t) * x0 + sqrt(1 - ab_t) * bruit."""
        if noise is None:
            noise = torch.randn_like(x0)
        return (self._extract(self.sqrt_alpha_bar, t, x0.shape) * x0
                + self._extract(self.sqrt_one_minus_alpha_bar, t, x0.shape) * noise)

    def loss(self, model, x0, t, y=None, label_dropout=0.0, null_class=10):
        """Perte DDPM : MSE entre le bruit réel et le bruit prédit.
        label_dropout : proba de remplacer la classe par `null_class`
        (indispensable pour la guidance classifier-free)."""
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)

        if y is not None and label_dropout > 0:
            drop = torch.rand(y.shape[0], device=y.device) < label_dropout
            y = torch.where(drop, torch.full_like(y, null_class), y)

        pred = model(x_t, t, y)
        return F.mse_loss(pred, noise)