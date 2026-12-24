# Dataset Card — Fashion-MNIST

## 1. Dataset Overview

| Property | Description |
|---|---|
| Dataset name | Fashion-MNIST |
| Creator | Zalando Research |
| Publication year | 2017 |
| Domain | Computer Vision |
| Task | Image classification and image generation |
| Data type | Grayscale images |
| Number of classes | 10 |

Fashion-MNIST is a dataset of Zalando's article images, designed as a more challenging alternative to the original MNIST dataset.

It is used in this project to train and evaluate a conditional Denoising Diffusion Probabilistic Model (DDPM).

## 2. Data Source

- Official repository: https://github.com/zalandoresearch/fashion-mnist
- Research paper: https://arxiv.org/abs/1708.07747
- License: MIT (official dataset repository).

## 3. Dataset Structure

Fashion-MNIST contains 70,000 grayscale images divided into two subsets.

| Subset | Number of images |
|---|---:|
| Training set | 60,000 |
| Test set | 10,000 |
| **Total** | **70,000** |

### Image characteristics

- Image dimensions: 28 × 28 pixels.
- Number of channels: 1.
- Color representation: Grayscale.
- Original pixel values: [0, 255].
- Pixel values after `ToTensor()`: [0, 1].

## 4. Class Distribution

The dataset contains 10 categories:

| Label | Class name |
|---:|---|
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

Each category contains:
- 6,000 training images.
- 1,000 test images.

The training dataset is balanced, with an equal number of images per class.

## 5. Data Preprocessing

The following preprocessing operations are applied:

1. Loading the dataset using Torchvision.
2. Converting images into PyTorch tensors using `ToTensor()`.
3. Scaling pixel values from [0, 255] to [0, 1].
4. Normalizing images from [0, 1] to [-1, 1].

The normalization formula is:

\[
x_{\text{normalized}} = 2x - 1
\]

This normalization is used to prepare the images for the DDPM training process.

## 6. Usage in the Project

Fashion-MNIST is used to train a conditional DDPM based on a U-Net architecture.

Two experimental configurations are considered.

### DDPM Small

- Training images: 10,000.
- Selected classes: 0, 1 and 7.
- Number of epochs: 40.
- Model parameters: approximately 5.85 million.
- Objective: validate the training pipeline and analyze image generation on a reduced dataset.

### DDPM Full

- Training images: 60,000.
- Classes: all 10 categories.
- Number of epochs: 60.
- Model parameters: approximately 5.85 million.
- Objective: train the model on the complete training dataset and generate images from all categories.

The 10,000 test images are kept separate from the training process for evaluation.

## 7. Limitations

Fashion-MNIST has several limitations:

- Low image resolution (28 × 28 pixels).
- Grayscale representation.
- Limited visual complexity.
- Only 10 clothing categories.

Therefore, models trained on this dataset are mainly intended for educational and experimental purposes rather than realistic high-resolution image generation.

## 8. References

Xiao, H., Rasul, K., & Vollgraf, R. (2017).

*Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.*

Research paper: https://arxiv.org/abs/1708.07747

Official repository: https://github.com/zalandoresearch/fashion-mnist