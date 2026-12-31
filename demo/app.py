
from pathlib import Path
import sys
import time

import gradio as gr
import torch
import numpy as np
from PIL import Image

# ============================================================
# 1. CONFIGURATION DU PROJET
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = {
    0: "T-shirt / Haut",
    1: "Pantalon",
    2: "Pull",
    3: "Robe",
    4: "Manteau",
    5: "Sandale",
    6: "Chemise",
    7: "Basket",
    8: "Sac",
    9: "Bottine"
}

# ============================================================
# 2. IMPORTATION DES MODULES DU PROJET
# ============================================================

from src.utils import load_config, load_checkpoint
from src.models.unet import build_model
from src.models.diffusion import Diffusion
from src.sampling.ddim import sample_ddim

# ============================================================
# 3. CHARGEMENT DE LA CONFIGURATION
# ============================================================

config_path = ROOT / "configs" / "sampling.yaml"

if not config_path.exists():
    raise FileNotFoundError(
        f"Fichier de configuration introuvable : {config_path}"
    )

cfg = load_config(str(config_path))

# ============================================================
# 4. CHARGEMENT DU MODELE ENTRAINE
# ============================================================

model = build_model(cfg).to(DEVICE)

checkpoint_path = ROOT / cfg["paths"]["checkpoint"]

if not checkpoint_path.exists():
    raise FileNotFoundError(
        f"Checkpoint introuvable : {checkpoint_path}"
    )

load_checkpoint(
    str(checkpoint_path),
    model,
    DEVICE,
    use_ema=cfg["sampling"].get("use_ema", True)
)

model.eval()

print("Modèle chargé avec succès.")
print("Appareil utilisé :", DEVICE)

# ============================================================
# 5. INITIALISATION DE LA DIFFUSION
# ============================================================

diffusion_cfg = cfg["diffusion"]

diffusion = Diffusion(
    timesteps=diffusion_cfg["timesteps"],
    beta_schedule=diffusion_cfg["beta_schedule"],
    beta_start=diffusion_cfg["beta_start"],
    beta_end=diffusion_cfg["beta_end"],
    device=str(DEVICE)
)

print("Processus de diffusion initialisé.")

# ============================================================
# 6. FONCTION DE GENERATION DES IMAGES
# ============================================================

def generate_images(class_id, ddim_steps, guidance_scale, number_images):

    try:
        class_id = int(class_id)
        ddim_steps = int(ddim_steps)
        number_images = int(number_images)

        labels = torch.full(
            (number_images,),
            class_id,
            dtype=torch.long,
            device=DEVICE
        )

        start_time = time.time()

        with torch.no_grad():
            generated = sample_ddim(
                model=model,
                diffusion=diffusion,
                y=labels,
                shape=(1, 28, 28),
                steps=ddim_steps,
                eta=0.0,
                guidance_scale=float(guidance_scale),
                null_class=10
            )

        elapsed = time.time() - start_time

        # Conversion des pixels de [-1, 1] vers [0, 255]
        generated = (generated.clamp(-1, 1) + 1) / 2

        gallery_images = []

        for tensor_image in generated:

            array = (
                tensor_image.squeeze(0)
                .detach()
                .cpu()
                .numpy() * 255
            ).astype(np.uint8)

            pil_image = Image.fromarray(array, mode="L")
            gallery_images.append(pil_image)

        information = (
            f"Génération terminée avec succès !\n\n"
            f"Classe : {CLASS_NAMES[class_id]}\n"
            f"Nombre d'images : {number_images}\n"
            f"Étapes DDIM : {ddim_steps}\n"
            f"Guidance Scale : {guidance_scale}\n"
            f"Temps de génération : {elapsed:.2f} secondes\n"
            f"Appareil : {DEVICE}"
        )

        return gallery_images, information

    except Exception as error:

        return [], f"Erreur pendant la génération : {error}"


# ============================================================
# 7. CREATION DE L'INTERFACE GRADIO
# ============================================================

with gr.Blocks(
    theme=gr.themes.Soft(),
    title="Génération Fashion-MNIST"
) as app:

    gr.Markdown(
        """
        # Génération d'images Fashion-MNIST

        Démonstration interactive de notre modèle de diffusion
        avec la méthode d'échantillonnage DDIM.
        """
    )

    with gr.Row():

        with gr.Column():

            class_input = gr.Dropdown(
                choices=[
                    (f"{number} - {name}", number)
                    for number, name in CLASS_NAMES.items()
                ],
                value=0,
                label="Classe à générer"
            )

            steps_input = gr.Slider(
                minimum=10,
                maximum=250,
                value=10,
                step=10,
                label="Nombre d'étapes DDIM"
            )

            guidance_input = gr.Slider(
                minimum=0,
                maximum=5,
                value=1,
                step=0.5,
                label="Guidance Scale"
            )

            number_input = gr.Slider(
                minimum=1,
                maximum=8,
                value=2,
                step=1,
                label="Nombre d'images"
            )

            generate_button = gr.Button(
                "Générer les images",
                variant="primary"
            )

        with gr.Column():

            gallery = gr.Gallery(
                label="Images générées",
                columns=2,
                height=350
            )

            output_text = gr.Textbox(
                label="Informations sur la génération",
                lines=8
            )

    generate_button.click(
        fn=generate_images,
        inputs=[
            class_input,
            steps_input,
            guidance_input,
            number_input
        ],
        outputs=[
            gallery,
            output_text
        ]
    )

    gr.Markdown(
        """
        ---
        **Dataset :** Fashion-MNIST

        **Modèle :** DDPM

        **Méthode de génération :** DDIM

        **Dimensions :** 28 × 28 pixels
        """
    )


# ============================================================
# 8. LANCEMENT DE L'APPLICATION
# ============================================================

if __name__ == "__main__":
    app.launch()
