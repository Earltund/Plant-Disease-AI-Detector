# Plant Disease Detection — ViT vs CNN Domain Gap Analysis

A cross-dataset comparison of MobileNetV2, ResNet50, and ViT-Base/16 for plant disease classification, evaluating how well models trained on lab-condition images (PlantVillage) generalise to real-world field images (PlantDoc).

This is the code accompanying my MSc Technical Data Science Report.

---

## TL;DR

I trained three models on PlantVillage and evaluated them on both a held-out PlantVillage split (in-distribution) and on PlantDoc (out-of-distribution).

| Model | In-Distribution Acc | Out-of-Distribution Acc | Drop |
|---|---|---|---|
| MobileNetV2 | 97.29% | 21.03% | 78% |
| ResNet50 | 99.54% | 27.64% | 72% |
| ViT-Base/16 | 99.95% | 26.44% | 73% |

All three models lose 72–78% of their relative accuracy when moving from lab to field images. ViT-Base does **not** offer a substantial out-of-distribution robustness advantage over CNNs for this task. Grad-CAM analysis reveals that on field images, models often attend to non-leaf regions including human hands and background plants — the lab-trained models have learned dataset-specific contextual features alongside the actual disease signatures.

---

## Repository structure

```
.
├── 01_EDA.ipynb                        # Section 3: data analysis, class mapping, splits
├── 02_preprocessing.ipynb              # Datasets, augmentations, weighted sampling
├── 03_training_infrastructure.ipynb    # Smoke tests for the training pipeline
├── 04_training.ipynb                   # Trains all three models
├── 05_evaluation.ipynb                 # ID + OOD evaluation, confusion matrices, efficiency
├── 06_interpretability.ipynb           # Grad-CAM analysis
├── utils.py                            # Model factory, training driver, eval helpers
├── splits.csv                          # Master split definition (train/val/test_id/test_ood)
├── class_index.json                    # 27-class label-to-index mapping
├── training_summary.csv                # Per-model training stats
├── results/
│   ├── headline_results.csv            # ID vs OOD comparison
│   ├── per_class_metrics.csv           # Per-class precision/recall/F1
│   ├── efficiency_comparison.csv       # Params, GPU/CPU latency
│   └── interpretability_samples.csv    # Sample predictions on selected images
├── figures/                            # All figures used in the report
├── requirements.txt
├── .gitignore
└── README.md
```

**Not included** (excluded by `.gitignore` due to size):
- `checkpoints/` — trained model weights (~460 MB total). See "Reproducing the results" below for retraining instructions.
- `checkpoints_backup_*/` — periodic backups taken during development.
- The PlantVillage and PlantDoc datasets themselves (see "Datasets" below).

---

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/Plant-Disease-AI-Detector.git
cd Plant-Disease-AI-Detector
```

### 2. Create a Python environment

Tested on Python 3.11 with PyTorch 2.x. A virtual environment is strongly recommended:

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

This installs PyTorch with CUDA 12.1 support by default. If you have a different CUDA version, or want CPU-only, install PyTorch separately first per the [official instructions](https://pytorch.org/get-started/locally/) and then `pip install -r requirements.txt --no-deps` followed by the rest of the listed packages.

### 4. Verify the environment

A quick GPU and import sanity check:

```python
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
```

---

## Datasets

You'll need to download the two datasets separately as they are not included in this repo (license + size).

### PlantVillage (color variant)

Download from Kaggle: [abdallahalidev/plantvillage-dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset). Use the `color/` subdirectory. Expected structure:

```
plantvillage_dataset/color/
├── Apple___Apple_scab/
├── Apple___Black_rot/
├── ...
└── Tomato___healthy/
```

### PlantDoc

Clone from GitHub: [pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset). Note that the original PlantDoc folder names contain spaces; the code in this project assumes underscored folder names (e.g. `Apple_Scab_Leaf` rather than `Apple Scab Leaf`). The included `folder_renamer.py` and `file_renamer.py` scripts handle this transformation.

Expected structure after renaming:

```
plantdoc/
├── train/
│   ├── Apple_Scab_Leaf/
│   ├── Apple_leaf/
│   └── ...
└── test/
    ├── Apple_Scab_Leaf/
    └── ...
```

### Configuring paths

The dataset paths are hard-coded near the top of `01_EDA.ipynb`. **Update these to match your local paths before running anything**:

```python
PLANTVILLAGE_ROOT = r"C:\path\to\plantvillage_dataset\color"
PLANTDOC_TRAIN    = r"C:\path\to\plantdoc\train"
PLANTDOC_TEST     = r"C:\path\to\plantdoc\test"
```

The other notebooks load `splits.csv` directly and don't need dataset paths.

---

## Reproducing the results

### Option A: Re-run end-to-end (long)

This trains all three models from scratch. Approximate runtimes on a GTX 1650 (4 GB VRAM):

| Notebook | What it does | Runtime |
|---|---|---|
| `01_EDA.ipynb` | EDA, class mapping, splits | 5–10 min |
| `02_preprocessing.ipynb` | Sanity-check the dataloaders | 5 min |
| `03_training_infrastructure.ipynb` | Smoke test on 200 images | 5 min |
| `04_training.ipynb` | Train all three models | **~32 hours** |
| `05_evaluation.ipynb` | Evaluate on ID and OOD | 30–60 min |
| `06_interpretability.ipynb` | Grad-CAM figures | 10 min |

ViT-Base alone takes ~30 hours on a GTX 1650. Plan accordingly.

### Option B: Skip training, use the saved metrics

If you only want to inspect the analysis and figures, every notebook from `05` onwards can be partially run from the saved CSVs in `results/`. The training itself is what you'd skip.

### Hyperparameters

All three models share identical training settings except where noted:

- Optimiser: AdamW, weight_decay=0.01
- Schedule: CosineAnnealingLR, decaying to 1e-6 over 10 epochs
- Loss: Cross-entropy
- Effective batch size: 32 (achieved via gradient accumulation)
- Early stopping: patience 3
- Image size: 224×224 (standard ImageNet)
- Random seed: 42

Per-model differences:

| Model | LR | Physical batch | Accum steps | Precision |
|---|---|---|---|---|
| MobileNetV2 | 1e-4 | 32 | 1 | FP16 |
| ResNet50 | 1e-4 | 16 | 2 | FP32 (FP16 caused NaN losses on Turing GPUs) |
| ViT-Base/16 | 5e-5 | 8 | 4 | FP16 |

### Hardware used

- **GPU**: NVIDIA GTX 1650 (4 GB VRAM, Turing architecture)
- **Platform**: Local laptop, Windows
- **Memory**: 16 GB RAM (training fits comfortably)

The 4 GB VRAM is what drove the gradient-accumulation strategy. On a card with 8+ GB, you could likely train each model with the full 32 physical batch size and skip the accumulation.

---

## Key findings

1. **All three architectures collapse on PlantDoc.** Despite achieving 97–99.95% accuracy on PlantVillage held-out images, the same models score only 21–28% on PlantDoc. This is the central finding of the project.

2. **ViT-Base does not clearly outperform CNNs on out-of-distribution data.** Despite recent literature suggesting otherwise, ViT-Base and ResNet50 perform within ~1 percentage point of each other on PlantDoc, with ResNet50 winning on accuracy and ViT narrowly winning on macro-F1.

3. **Failures are dataset-driven, not architecture-driven.** Per-class F1 drops are strongly correlated across all three architectures — a class that fails for one model fails for all of them. This argues that any model trained on lab-only images will inherit the same dataset-specific shortcuts.

4. **Models attend to dataset artefacts on OOD failures.** Grad-CAM analysis shows that on field images, models often attend to non-leaf regions including human hands and background plants. Because PlantVillage contains only isolated leaves on uniform backgrounds, anything else in the frame becomes a strong but incorrect signal.

5. **Models are confidently wrong on OOD.** ViT-Base predicts incorrect classes at up to 99.9% confidence on field images — a known calibration issue under distribution shift (Guo et al., 2017).

6. **Computational efficiency does not track parameter count.** ResNet50 (24M params) is faster on the GPU than MobileNetV2 (2.3M params) due to depthwise-separable convolutions being poorly suited to GPU parallelism. MobileNetV2 wins on the CPU. ViT-Base sits between but has the most consistent latency.

---

## Limitations and known caveats

- **Augmentation ablation deferred.** A more aggressive augmentation pipeline (ColorJitter, RandomRotation, RandomPerspective, RandomGrayscale, GaussianBlur) was prepared but not run due to time constraints. See `figures/aug_aggressive.png` and Appendix B of the report.
- **27 classes only.** I used the 27 classes shared between PlantVillage and PlantDoc. The original PlantVillage has 38 classes; I dropped 11 with no PlantDoc equivalent and one (Tomato two-spotted spider mites) with insufficient PlantDoc data.
- **No PlantDoc training.** This is a strict cross-dataset evaluation — no PlantDoc images were used during training. Fine-tuning on PlantDoc would likely improve OOD performance but was not the goal here.
- **Single GPU.** All training was on a single GTX 1650. Larger models or more aggressive batch sizes were not feasible.

---

## License

Code: MIT (see LICENSE file if added).

Datasets: PlantVillage and PlantDoc retain their original licenses; this repo does not redistribute them. Refer to the original sources for licensing.

---

## References

Key papers cited in the report:

- Mohanty, S.P., Hughes, D.P. and Salathé, M. (2016) 'Using deep learning for image-based plant disease detection', *Frontiers in Plant Science*, 7, p. 1419.
- Singh, D. et al. (2020) 'PlantDoc: A dataset for visual plant disease detection', *Proceedings of the 7th ACM IKDD CoDS*, pp. 249–253.
- He, K., Zhang, X., Ren, S. and Sun, J. (2016) 'Deep residual learning for image recognition', *CVPR*, pp. 770–778.
- Sandler, M. et al. (2018) 'MobileNetV2: Inverted residuals and linear bottlenecks', *CVPR*, pp. 4510–4520.
- Dosovitskiy, A. et al. (2021) 'An image is worth 16x16 words', *ICLR*.
- Selvaraju, R.R. et al. (2017) 'Grad-CAM: Visual explanations from deep networks via gradient-based localization', *ICCV*, pp. 618–626.
- Guo, C. et al. (2017) 'On calibration of modern neural networks', *ICML*, 70, pp. 1321–1330.

Full Harvard-formatted reference list is in the accompanying technical report.

---

## Acknowledgements

This project was completed as the assessment for the AI/ML module of my MSc programme. Dataset access via Kaggle and the PlantDoc authors. Implementation built on `timm` (Wightman, 2019), `torchvision`, and `pytorch-grad-cam`.
