
from pathlib import Path
import nbformat

# ============================================================
# CREATION DU NOTEBOOK D'EVALUATION - PARTIE C
# ============================================================

ROOT = Path(__file__).resolve().parent
NOTEBOOK_PATH = ROOT / "notebooks" / "05_evaluation.ipynb"

cells = []

# ------------------------------------------------------------
# CELLULE 1 : PRESENTATION
# ------------------------------------------------------------

cells.append(nbformat.v4.new_markdown_cell("""
# Partie C - Evaluation du modèle de diffusion

## Objectif

Cette partie permet d'évaluer les images générées par notre modèle
de diffusion sur Fashion-MNIST.

Nous allons étudier :
- Les performances du classifieur utilisé pour évaluer les images.
- La comparaison entre DDPM et DDIM.
- L'influence du Classifier-Free Guidance.
- Les limites de notre évaluation.
"""))

# ------------------------------------------------------------
# CELLULE 2 : PREPARATION
# ------------------------------------------------------------

cells.append(nbformat.v4.new_code_cell("""
from pathlib import Path
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
from IPython.display import display, Image

# Recherche automatique de la racine du projet
ROOT = Path.cwd().resolve()

while not (ROOT / "src").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent

# Ajout de la racine aux chemins de recherche Python
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS_DIR = ROOT / "results" / "evaluation"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("Racine du projet :", ROOT)
print("Dossier des résultats :", RESULTS_DIR)
print("PyTorch :", torch.__version__)
print("Appareil disponible :", "CUDA" if torch.cuda.is_available() else "CPU")
"""))

# ------------------------------------------------------------
# CELLULE 3 : CHARGEMENT DU CLASSIFIEUR
# ------------------------------------------------------------

cells.append(nbformat.v4.new_markdown_cell("""
## 1. Chargement du classifieur

Nous utilisons un réseau de neurones convolutif (CNN) déjà entraîné
sur le jeu de données Fashion-MNIST.

Il permet de prédire la classe des images générées.
"""))

cells.append(nbformat.v4.new_code_cell("""
from src.eval.classifier import load_classifier

classifier_path = ROOT / "checkpoints" / "classifier_fashion_mnist.pt"

if not classifier_path.exists():
    raise FileNotFoundError(
        f"Classifieur introuvable : {classifier_path}"
    )

classifier = load_classifier(str(classifier_path))

print("Classifieur chargé avec succès.")
"""))

# ------------------------------------------------------------
# CELLULE 4 : PERFORMANCE DU CLASSIFIEUR
# ------------------------------------------------------------

cells.append(nbformat.v4.new_markdown_cell("""
## 2. Performance du classifieur

Nous présentons l'évolution de la précision du CNN pendant ses
cinq époques d'entraînement.
"""))

cells.append(nbformat.v4.new_code_cell("""
epochs = [1, 2, 3, 4, 5]

accuracies = [78.73, 77.22, 84.95, 84.58, 85.53]

plt.figure(figsize=(8, 5))
plt.plot(epochs, accuracies, marker="o")
plt.title("Evolution de la précision du classifieur")
plt.xlabel("Époque")
plt.ylabel("Précision (%)")
plt.xticks(epochs)
plt.grid(True)
plt.show()

print("Précision finale du classifieur : 85.53 %")
"""))

# ------------------------------------------------------------
# CELLULE 5 : COMPARAISON DDPM / DDIM
# ------------------------------------------------------------

cells.append(nbformat.v4.new_markdown_cell("""
## 3. Comparaison entre DDPM et DDIM

Nous comparons les deux méthodes de génération selon :
- La précision de classification des images générées.
- La confiance moyenne du classifieur.
- Le temps de génération.

Les résultats ci-dessous proviennent d'un test préliminaire
sur deux images par méthode.
"""))

cells.append(nbformat.v4.new_code_cell("""
methodes = ["DDIM", "DDPM"]

precisions = [100.0, 100.0]
confiances = [80.50, 98.06]
temps = [1.71, 127.62]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].bar(methodes, precisions)
axes[0].set_title("Précision (%)")
axes[0].set_ylim(0, 110)

axes[1].bar(methodes, confiances)
axes[1].set_title("Confiance moyenne (%)")
axes[1].set_ylim(0, 110)

axes[2].bar(methodes, temps)
axes[2].set_title("Temps de génération (secondes)")

plt.tight_layout()
plt.show()

for i, methode in enumerate(methodes):
    print(
        f"{methode} : précision={precisions[i]} %, "
        f"confiance={confiances[i]} %, "
        f"temps={temps[i]} secondes"
    )
"""))

# ------------------------------------------------------------
# CELLULE 6 : INFLUENCE DU GUIDANCE
# ------------------------------------------------------------

cells.append(nbformat.v4.new_markdown_cell("""
## 4. Influence du Classifier-Free Guidance

Le Guidance Scale contrôle l'influence de la classe demandée
pendant la génération.

Nous comparons quatre valeurs : 0, 1, 3 et 5.

Attention : les résultats sont obtenus sur un petit échantillon
de deux images par valeur.
"""))

cells.append(nbformat.v4.new_code_cell("""
guidance = [0.0, 1.0, 3.0, 5.0]

guidance_accuracy = [100.0, 100.0, 0.0, 0.0]
guidance_confidence = [80.50, 99.29, 55.11, 89.62]
guidance_time = [2.13, 4.99, 2.62, 3.22]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].bar([str(x) for x in guidance], guidance_accuracy)
axes[0].set_title("Précision selon le Guidance (%)")
axes[0].set_ylim(0, 110)

axes[1].bar([str(x) for x in guidance], guidance_confidence)
axes[1].set_title("Confiance moyenne (%)")
axes[1].set_ylim(0, 110)

axes[2].bar([str(x) for x in guidance], guidance_time)
axes[2].set_title("Temps de génération (secondes)")

plt.tight_layout()
plt.show()

for i, scale in enumerate(guidance):
    print(
        f"Guidance {scale} : "
        f"précision={guidance_accuracy[i]} %, "
        f"confiance={guidance_confidence[i]} %, "
        f"temps={guidance_time[i]} secondes"
    )
"""))

# ------------------------------------------------------------
# CELLULE 7 : AFFICHAGE DES IMAGES
# ------------------------------------------------------------

cells.append(nbformat.v4.new_markdown_cell("""
## 5. Visualisation des résultats

Nous affichons les images et les graphiques enregistrés
pendant les expériences.
"""))

cells.append(nbformat.v4.new_code_cell("""
fichiers_images = [
    "comparaison_ddpm_ddim.png",
    "comparaison_guidance.png",
    "images_ddim_20.png"
]

for nom in fichiers_images:
    chemin = RESULTS_DIR / nom

    if chemin.exists():
        print("Image :", nom)
        display(Image(filename=str(chemin)))
    else:
        print("Image non trouvée :", nom)
"""))

# ------------------------------------------------------------
# CELLULE 8 : LIMITES
# ------------------------------------------------------------

cells.append(nbformat.v4.new_markdown_cell("""
## 6. Limites de l'évaluation

Cette évaluation présente certaines limites :

- Le nombre d'images utilisé dans les comparaisons DDPM/DDIM
  et Guidance est très faible.
- Les résultats peuvent varier selon les images générées.
- La confiance du classifieur ne garantit pas que la prédiction
  soit correcte.
- Les expériences ont été réalisées sur CPU, ce qui augmente
  le temps de génération.

Il serait nécessaire de réaliser des tests sur un échantillon
plus important pour obtenir une comparaison plus fiable.
"""))

# ------------------------------------------------------------
# CELLULE 9 : CONCLUSION
# ------------------------------------------------------------

cells.append(nbformat.v4.new_markdown_cell("""
## 7. Conclusion

Cette partie nous a permis de mettre en place une démarche
d'évaluation du modèle de diffusion.

Le classifieur CNN atteint une précision de 85.53 % sur le jeu
de test Fashion-MNIST.

Dans notre test préliminaire, DDIM est beaucoup plus rapide
que DDPM. Les résultats montrent également que le choix du
Guidance Scale influence la qualité des prédictions.

Cependant, ces observations doivent être confirmées avec
un nombre plus important d'images.

L'évaluation complète permet donc d'étudier à la fois la
capacité de génération du modèle et les limites des résultats.
"""))

# ------------------------------------------------------------
# CREATION DU NOTEBOOK
# ------------------------------------------------------------

notebook = nbformat.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python (Diffusion Project)",
            "language": "python",
            "name": "diffusion-project"
        },
        "language_info": {
            "name": "python"
        }
    }
)

NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)

nbformat.write(notebook, NOTEBOOK_PATH)

# Vérification
nbformat.validate(notebook)

print("Notebook créé avec succès :", NOTEBOOK_PATH)
print("Nombre de cellules :", len(notebook.cells))
print("Notebook valide !")
