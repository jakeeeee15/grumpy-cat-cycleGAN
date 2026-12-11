# Grumpify Cat — Unpaired Image-to-Image Translation with CycleGAN

A PyTorch implementation of **CycleGAN** trained to translate standard cat photos (Domain $X$, e.g., Russian Blue) into Grumpy Cat-style images (Domain $Y$) without paired training examples.

---

## Project Overview

Unpaired image-to-image translation learns two bidirectional mappings between visual domains $X$ and $Y$:

- $G_Y : X \rightarrow Y$ (Grumpifies a standard cat photo while preserving pose, framing, and identity)
- $G_X : Y \rightarrow X$ (Translates Grumpy Cat images back to Domain $X$)

Two PatchGAN discriminators ($D_X$ and $D_Y$) evaluate realism in each domain, stabilized with image replay buffers (`max_size=50`), cycle-consistency regularization, and identity mapping loss.

---

## Repository Structure

```text
CYCLEGAN/
├── data.py                 # Image loading, resizing (256x256), augmentation, and DataLoaders
├── models.py               # Generator (256x256) and PatchGAN Discriminator architectures
├── train.py                # CycleGAN training loop, replay buffers, checkpointing, and sample logging
├── infer_epoch_170.py      # Side-by-side inference visualization script (Input X | Generated Y)
├── grumpifycat/
│   ├── trainA/             # Domain X training images (standard cats)
│   └── trainB/             # Domain Y training images (Grumpy Cat)
├── models/                 # Saved atomic checkpoints (.pth)
├── samples/                # Side-by-side progress snapshots saved every 10 epochs
└── README.md
```

---

## Loss Objective & Training Mechanics

The total generator objective combines adversarial least-squares loss (LSGAN), cycle-consistency loss, and identity regularization:

$$\mathcal{L}_{\text{total}}(G_Y, G_X) = \mathcal{L}_{\text{GAN}}(G_Y, D_Y) + \mathcal{L}_{\text{GAN}}(G_X, D_X) + \gamma \, \mathcal{L}_{\text{cyc}}(G_Y, G_X) + \lambda_{\text{id}} \, \mathcal{L}_{\text{id}}(G_Y, G_X)$$

Where:
- **Adversarial Loss ($\mathcal{L}_{\text{GAN}}$):** Mean Squared Error (`nn.MSELoss()`) against target `1.0` for generated images.
- **Cycle-Consistency Loss ($\mathcal{L}_{\text{cyc}}$):** $L_1$ reconstruction loss (`nn.L1Loss()`) enforcing $G_X(G_Y(X)) \approx X$ and $G_Y(G_X(Y)) \approx Y$ ($\gamma = 10.0$).
- **Identity Loss ($\mathcal{L}_{\text{id}}$):** $L_1$ loss enforcing $G_Y(Y) \approx Y$ and $G_X(X) \approx X$ ($\lambda_{\text{id}} = 5.0$) to preserve cat anatomy, coat structure, and color stability.
- **Discriminator Loss ($\mathcal{L}_{D}$):** $0.5 \times \big(\text{MSE}(D(\text{fake}), 0) + \text{MSE}(D(\text{real}), 1)\big)$ computed using historical generated samples from `ReplayBuffer(50)`.

### Key Training Safeguards
- **Atomic Checkpointing:** Saves weights and optimizer states to `.pth.tmp` before atomically replacing the target `.pth` file, preventing corrupted archives if training is interrupted.
- **Generator/Discriminator Pacing:** Supports updating discriminators every `d_every=2` steps to prevent discriminator over-dominance when $D$ loss drops too low.
- **Fine-Tuning Learning Rate:** Uses Adam (`betas=(0.5, 0.999)`) starting at `2e-4` and stepping down to `5e-5` in later epochs to eliminate alternating checkpoint oscillation.
- **Visual Progress Tracking:** Evaluates a fixed input sample every 10 epochs and exports a `512x256` side-by-side PNG (`Input X | Generated Y`) to `samples/`.

---

## Experimental Findings & Hyperparameter Tuning

Through iterative training beyond 200+ epochs, several empirical trade-offs were observed:

1. **Identity Regularization ($\lambda_{\text{id}}$) Sensitivity:**
   - Setting $\lambda_{\text{id}} = 0.0$ allowed aggressive expression changes by epoch 330, but caused saturated red/green color bleed and anatomical distortion.
   - Restoring $\lambda_{\text{id}} = 5.0$ with $\gamma = 10.0$ preserved cat structure and facial proportions while keeping the grumpy expression intact.
2. **Discriminator Update Frequency (`d_every=2`):**
   - When $D$ loss hovered around `0.09` against $G$ loss around `4.0`, updating the discriminators half as frequently as the generators balanced adversarial feedback.
3. **Learning Rate Reduction (`2e-4` $\rightarrow$ `5e-5`):**
   - Lowering the learning rate in later epochs eliminated every-other-checkpoint oscillation (where epochs 220/240 and 230/250 mirrored one another) and allowed smooth convergence of grumpy facial features.

---

## Getting Started

### Prerequisites
- Python 3.10+
- PyTorch & Torchvision (CUDA recommended)
- Pillow (`PIL`) & NumPy

```bash
pip install torch torchvision pillow numpy
```

### Training

1. Place Domain $X$ images in `grumpifycat/trainA/` and Domain $Y$ images in `grumpifycat/trainB/`.
2. Start training from scratch or resume from an existing checkpoint in `train.py`:

```python
run_training(
    epochs=400,
    resume_from="models/cyclegan_epoch_250.pth",
    gamma=10.0,
    lambda_id=5.0,
    lr_g=5e-5,
    lr_d=5e-5,
    d_every=2,
)
```

```bash
python train.py
```

### Inference & Side-by-Side Visualization

To generate side-by-side comparisons (`X` on the left, `G_Y(X)` on the right) from a saved checkpoint:

```bash
python infer_epoch_170.py
```

Or call `run_inference(...)` directly on any checkpoint and folder:

```python
from infer_epoch_170 import run_inference

run_inference(
    ckpt_path="models/cyclegan_epoch_270.pth",
    input_dir="grumpifycat/trainA",
    out_dir="results_epoch_270",
    limit=10,
)
```