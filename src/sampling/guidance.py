# src/sampling/guidance.py : classifier-free guidance (partie B)
"""Guidance conditionnel sans classifieur.

Pendant l'entrainement, la partie A remplace la classe par la classe vide
(null_class = 10) avec une probabilite de 0.1 (label dropout). Le modele sait
donc predire le bruit avec une classe et sans classe.

Convention utilisee ici :
    eps = eps_conditionnel + guidance_scale * (eps_conditionnel - eps_sans_classe)

- guidance_scale = 0 : prediction conditionnelle simple.
- guidance_scale > 0 : on renforce la direction de la classe demandee.
  Trop grand peut deformer les images ; on teste 0, 1, 3 et 5.
"""
import torch


@torch.no_grad()
def predict_noise(model, x, t, y, guidance_scale=0.0, null_class=10):
    """Predit le bruit, avec guidance si guidance_scale > 0."""
    eps_cond = model(x, t, y)
    if guidance_scale == 0:
        return eps_cond
    y_null = torch.full_like(y, null_class)
    eps_uncond = model(x, t, y_null)
    return eps_cond + guidance_scale * (eps_cond - eps_uncond)
