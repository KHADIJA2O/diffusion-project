# src/models/unet.py : U-Net compact qui prédit le bruit d'une image (conditionné par t et la classe)
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    """Transforme le pas de temps t (un entier) en vecteur de nombres (encodage sinusoïdal)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0)
                      * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=-1)


class ResBlock(nn.Module):
    """Bloc de base : 2 convolutions + injection de l'information (temps, classe)."""
    def __init__(self, in_ch, out_ch, emb_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb_proj(F.silu(emb))[:, :, None, None]   # ajoute t (+ classe) à l'image
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class Attention(nn.Module):
    """Auto-attention : chaque pixel regarde tous les autres. Utilisée seulement à 7x7 (léger)."""
    def __init__(self, ch):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(B, 3, C, H * W).unbind(1)
        attn = torch.softmax(torch.einsum("bcn,bcm->bnm", q, k) / math.sqrt(C), dim=-1)
        out = torch.einsum("bnm,bcm->bcn", attn, v).reshape(B, C, H, W)
        return x + self.proj(out)


class Downsample(nn.Module):
    """Divise la taille de l'image par 2 (28 -> 14 -> 7)."""
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    """Multiplie la taille de l'image par 2 (7 -> 14 -> 28)."""
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    """U-Net conditionné par le pas de temps et la classe.
    Convention : classe 10 (= num_classes) signifie 'sans classe' (utile pour la guidance)."""

    def __init__(self, in_channels=1, base_channels=64, channel_mults=(1, 2, 2),
                 num_res_blocks=2, time_emb_dim=128, num_classes=10,
                 class_conditional=True):
        super().__init__()
        self.num_classes = num_classes
        self.class_conditional = class_conditional
        self.time_emb_dim = time_emb_dim
        d = time_emb_dim

        self.time_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        if class_conditional:
            self.class_emb = nn.Embedding(num_classes + 1, d)   # 11 entrées : classes 0..9 + "sans classe"

        base = base_channels
        self.in_conv = nn.Conv2d(in_channels, base, 3, padding=1)

        # --- Descente : l'image rétrécit, le nombre de canaux augmente ---
        self.down = nn.ModuleList()
        chs = [base]            # mémorise les tailles de canaux pour les "skip connections"
        ch = base
        for i, mult in enumerate(channel_mults):
            out = base * mult
            for _ in range(num_res_blocks):
                self.down.append(ResBlock(ch, out, d))
                ch = out
                chs.append(ch)
            if i != len(channel_mults) - 1:
                self.down.append(Downsample(ch))
                chs.append(ch)

        # --- Milieu (résolution 7x7) ---
        self.mid1 = ResBlock(ch, ch, d)
        self.mid_attn = Attention(ch)
        self.mid2 = ResBlock(ch, ch, d)

        # --- Remontée : l'image ré-agrandit, en réutilisant les détails de la descente ---
        self.up = nn.ModuleList()
        for i, mult in reversed(list(enumerate(channel_mults))):
            out = base * mult
            for _ in range(num_res_blocks + 1):
                self.up.append(ResBlock(ch + chs.pop(), out, d))
                ch = out
            if i != 0:
                self.up.append(Upsample(ch))

        self.out = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(),
                                 nn.Conv2d(ch, in_channels, 3, padding=1))

    def forward(self, x, t, y=None):
        emb = self.time_mlp(timestep_embedding(t, self.time_emb_dim))
        if self.class_conditional:
            if y is None:   # pas de classe fournie -> on utilise "sans classe" (indice 10)
                y = torch.full((x.size(0),), self.num_classes, device=x.device, dtype=torch.long)
            emb = emb + self.class_emb(y)

        h = self.in_conv(x)
        hs = [h]                                   # on garde les étapes pour la remontée
        for m in self.down:
            h = m(h, emb) if isinstance(m, ResBlock) else m(h)
            hs.append(h)

        h = self.mid2(self.mid_attn(self.mid1(h, emb)), emb)

        for m in self.up:
            if isinstance(m, ResBlock):
                h = m(torch.cat([h, hs.pop()], dim=1), emb)
            else:
                h = m(h)
        return self.out(h)   # bruit prédit, même forme que x


def build_model(cfg):
    """Construit le U-Net à partir du YAML (utilisé par train.py, et par B et C pour charger le modèle)."""
    m = cfg["model"]
    return UNet(
        in_channels=cfg["data"]["channels"],
        base_channels=m["base_channels"],
        channel_mults=tuple(m["channel_mults"]),
        num_res_blocks=m["num_res_blocks"],
        time_emb_dim=m["time_emb_dim"],
        num_classes=cfg["data"]["num_classes"],
        class_conditional=m["class_conditional"],
    )