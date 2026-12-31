
from pathlib import Path
import time

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils import load_config, get_device, load_checkpoint, set_seed
from src.models.unet import build_model
from src.models.diffusion import Diffusion
from src.sampling.ddim import sample_ddim
from src.eval.classifier import load_classifier
from src.eval.metrics import evaluate_generated_images


def main():
    torch.set_num_threads(2)
    set_seed(42)

    output_dir = Path("results/evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config("configs/sampling.yaml")
    device = get_device("cpu")

    print("Chargement du modele...", flush=True)

    model = build_model(cfg).to(device)
    load_checkpoint(
        cfg["paths"]["checkpoint"],
        model,
        device,
        use_ema=True,
    )
    model.eval()

    diffusion = Diffusion(
        timesteps=cfg["diffusion"]["timesteps"],
        beta_schedule=cfg["diffusion"]["beta_schedule"],
        beta_start=cfg["diffusion"]["beta_start"],
        beta_end=cfg["diffusion"]["beta_end"],
        device=device,
    )

    classifier = load_classifier(
        "checkpoints/classifier_fashion_mnist.pt",
        device=device,
    )

    labels = torch.tensor([0, 1], device=device)
    guidance_values = [0.0, 1.0, 3.0, 5.0]

    results_table = []
    generated_images = []

    for guidance in guidance_values:
        print(
            f"\nGeneration DDIM avec guidance = {guidance}...",
            flush=True,
        )

        start = time.time()

        images = sample_ddim(
            model,
            diffusion,
            labels,
            shape=(1, 28, 28),
            steps=10,
            eta=0.0,
            guidance_scale=guidance,
        )

        elapsed = time.time() - start

        results = evaluate_generated_images(
            classifier,
            images,
            labels,
            device=device,
        )

        accuracy = results["accuracy"] * 100
        confidence = results["confidence"] * 100

        results_table.append({
            "guidance": guidance,
            "accuracy": accuracy,
            "confidence": confidence,
            "time": elapsed,
        })

        generated_images.append(images.cpu())

        torch.save(
            images.cpu(),
            output_dir / f"images_guidance_{guidance}.pt",
        )

        print(f"Accuracy : {accuracy:.2f}%")
        print(f"Confiance moyenne : {confidence:.2f}%")
        print(f"Temps : {elapsed:.2f} secondes")

    fig, axes = plt.subplots(4, 2, figsize=(6, 10))

    for row, guidance in enumerate(guidance_values):
        for col in range(2):
            axes[row, col].imshow(
                generated_images[row][col, 0],
                cmap="gray",
                vmin=-1,
                vmax=1,
            )
            axes[row, col].set_title(
                f"Guidance {guidance} - classe {col}"
            )
            axes[row, col].axis("off")

    fig.tight_layout()
    fig.savefig(output_dir / "comparaison_guidance.png")
    plt.close(fig)

    print("\n===== COMPARAISON GUIDANCE =====")
    print("Guidance | Accuracy | Confiance | Temps")

    for result in results_table:
        print(
            f"{result['guidance']:7.1f} | "
            f"{result['accuracy']:7.2f}% | "
            f"{result['confidence']:8.2f}% | "
            f"{result['time']:6.2f}s"
        )

    with open(
        output_dir / "resultats_guidance.txt",
        "w",
        encoding="utf-8",
    ) as file:
        for result in results_table:
            file.write(str(result) + "\n")

    print("\nResultats sauvegardes dans results/evaluation.")
    

if __name__ == "__main__":
    main()
