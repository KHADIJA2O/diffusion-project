
import torch
import numpy as np
from sklearn.metrics import confusion_matrix


def evaluate_generated_images(
    classifier,
    images,
    requested_labels,
    device="cpu"
):
    classifier.eval()

    images = images.to(device)
    requested_labels = torch.as_tensor(
        requested_labels,
        dtype=torch.long,
        device=device
    )

    with torch.no_grad():
        logits = classifier(images)
        probabilities = torch.softmax(logits, dim=1)

        predicted_labels = probabilities.argmax(dim=1)
        confidence = probabilities.max(dim=1).values

    accuracy = (
        predicted_labels == requested_labels
    ).float().mean().item()

    average_confidence = confidence.mean().item()

    matrix = confusion_matrix(
        requested_labels.cpu().numpy(),
        predicted_labels.cpu().numpy(),
        labels=list(range(10))
    )

    return {
        "accuracy": accuracy,
        "confidence": average_confidence,
        "confusion_matrix": matrix,
        "predictions": predicted_labels.cpu().numpy(),
        "requested_labels": requested_labels.cpu().numpy()
    }


def compare_samplers(results):
    comparison = []

    for name, result in results.items():
        comparison.append({
            "configuration": name,
            "accuracy": result["accuracy"],
            "confidence": result["confidence"]
        })

    return comparison


def print_evaluation_results(results):
    print("\n===== ÉVALUATION DES IMAGES GÉNÉRÉES =====")
    print(f"Accuracy : {results['accuracy'] * 100:.2f}%")
    print(
        f"Confidence moyenne : "
        f"{results['confidence'] * 100:.2f}%"
    )

    print("\nMatrice de confusion :")
    print(results["confusion_matrix"])
