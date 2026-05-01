# Image Classification Survey — Reference Implementations

Companion code repository for the survey:

> **From Handcrafted Features to Vision Transformers: A Multi-Domain Survey of Image Classification Architectures, Datasets, and Applications in Visual Computing**
> *Mustafa Yurdakul, Kırıkkale University*
> Submitted to **The Visual Computer** (Submission ID: d5b40379-9985-4165-8a7c-e63efa800061).

This repository accompanies the manuscript and provides reference implementations of the methods reviewed in the survey. The code is organised to mirror the structure of the manuscript and is intended to help readers reproduce the kinds of pipelines discussed across the five application domains: general-purpose vision, healthcare and medical imaging, agriculture and environmental monitoring, remote sensing and Earth observation, and industrial automation and quality inspection.

> ⚠️ *This repository is a survey companion and does not propose a new method. Its purpose is to provide reproducible, documented baselines for the methods reviewed in the manuscript and to make the survey's claims independently verifiable.*

---

## Repository Structure

```
image-classification-survey-tvc/
├── README.md                     # This file
├── LICENSE                       # MIT License
├── requirements.txt              # Python dependencies
├── environment.yml               # Conda environment file
├── classical_pipelines/          # Handcrafted features + classical ML
│   ├── handcrafted_features.py   # HOG, SIFT, LBP, GLCM, Gabor, Color hist.
│   ├── classifiers.py            # SVM, k-NN, RF, AdaBoost, GBM
│   └── train_classical.py        # End-to-end classical pipeline
├── cnn_baselines/                # CNN reference implementations
│   ├── train_cnn.py              # Unified training script
│   └── models.py                 # Model factory (VGG, ResNet, ...)
├── vit_baselines/                # Vision Transformer baselines
│   ├── train_vit.py              # Unified training script
│   └── models.py                 # ViT/DeiT/Swin via timm
├── hybrid_models/                # Hybrid CNN-Transformer designs
│   └── hybrid_cnn_vit.py         # Reference hybrid implementation
├── augmentation/                 # Data augmentation modules
│   ├── geometric.py              # Geometric transformations
│   ├── photometric.py            # Photometric / colour-space ops
│   ├── noise_filtering.py        # Noise injection and filtering
│   └── synthetic.py              # GAN/diffusion synthetic-data hooks
├── evaluation/                   # Metrics and evaluation utilities
│   └── metrics.py                # Accuracy, P, R, F1, AUC, latency
├── configs/                      # Per-domain example configs
│   ├── general_purpose/
│   ├── medical/
│   ├── agriculture/
│   ├── remote_sensing/
│   └── industrial/
├── datasets/                     # Dataset preparation scripts
│   └── dataset_catalogue.md      # Sources, licences, splits
├── utils/                        # Utility modules
│   └── seed.py                   # Reproducibility utilities
├── notebooks/                    # Demo notebooks
│   └── quickstart.ipynb          # End-to-end walkthrough
└── docs/                         # Extended documentation
    └── architecture_summary.md   # Architecture reference table
```

---

## Quick Start

### 1. Environment

```bash
# Option 1: pip
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Option 2: conda
conda env create -f environment.yml
conda activate ic-survey-tvc
```

### 2. A minimal CNN baseline

```bash
python -m cnn_baselines.train_cnn \
    --config configs/general_purpose/resnet50_cifar100.yaml
```

### 3. A minimal ViT baseline

```bash
python -m vit_baselines.train_vit \
    --config configs/general_purpose/vit_base_cifar100.yaml
```

### 4. A classical baseline (HOG + SVM)

```bash
python -m classical_pipelines.train_classical \
    --features hog --classifier svm --config configs/general_purpose/hog_svm.yaml
```

---

## Reproducibility Statement

Every script in this repository:

* Reads its hyper-parameters from a YAML configuration file (no magic constants).
* Sets the global RNG seed for `random`, `numpy`, `torch`, `torch.cuda`, and (where applicable) `cudnn.deterministic = True`.
* Logs the exact configuration and the resulting metrics to a per-run output directory.
* Uses only datasets that are publicly available and explicitly cited in the survey. No proprietary or restricted data is bundled.
* Uses pre-trained weights only from their original public sources (`timm`, `torchvision`, or the original authors). Weights are not redistributed in this repository.

See [`docs/reproducibility.md`](docs/reproducibility.md) (in this repository) for full details on environment versions, hardware, and the exact commands used to produce the example results.

---

## Datasets

A full catalogue of the datasets discussed in the survey, including their official sources, licence terms, image counts, class distributions, and recommended evaluation splits, is provided in [`datasets/dataset_catalogue.md`](datasets/dataset_catalogue.md).

The five application domains (matching Section 2.1 of the manuscript) are:

| Domain                                  | Example datasets                                    |
|-----------------------------------------|------------------------------------------------------|
| General-purpose vision                  | CIFAR-10/100, ImageNet, Caltech-101/256, Places365 |
| Healthcare and medical imaging          | ChestX-ray14, ISIC, EyePACS, HAM10000, MedMNISTv2  |
| Agriculture and environmental monitoring| PlantVillage, IP102, PlantDoc, DeepWeeds, CropDeep |
| Remote sensing and Earth observation    | EuroSAT, AID, RESISC45, UC Merced, So2Sat LCZ42    |
| Industrial automation and quality      | MVTec AD, Magnetic Tile, RealWaste, Tyre Quality   |

---

## Connection to the Manuscript

Each top-level folder maps to one or more sections of the manuscript:

| Folder                  | Manuscript section                                                    |
|-------------------------|----------------------------------------------------------------------|
| `classical_pipelines/`  | §2 (Tables 1–3): handcrafted features and classical classifiers     |
| `cnn_baselines/`        | §2.3 (Table 4): CNN architectures                                    |
| `vit_baselines/`        | §2.3 (Table 5): Vision Transformers                                  |
| `hybrid_models/`        | §2.5 + §2.4: hybrid CNN-ViT designs across domains                  |
| `augmentation/`         | §2.2: data augmentation taxonomy                                    |
| `evaluation/`           | §2.3 + §2.6: metrics and efficiency analysis                        |
| `configs/`              | §2.4: per-domain studies                                             |
| `datasets/`             | §2.1: dataset catalogue                                              |

---

## Visual-Computing Connections

In line with the scope of *The Visual Computer*, the repository includes hooks (in `augmentation/synthetic.py` and the configs) for:

* **Synthetic / rendered training data** — placeholder loaders for renders produced by external tools such as Blender, Unity Perception, and NeRF-based view synthesis pipelines.
* **3D-aware classification** — example configs that operate on 2D projections of 3D representations (point-cloud renderings, mesh views, NeRF renders).
* **Visualization-driven explainability** — Grad-CAM and decomposition-style explanation utilities under `evaluation/`.
* **Edge / VR-AR-friendly profiles** — lightweight model configs (MobileNetV2, EfficientNet-B0, distilled ViT) and inference-latency benchmarking.

These hooks are intentionally kept thin: they do not reimplement renderers or NeRF/3DGS pipelines, but they make it straightforward to integrate the classification side of a graphics-aware system.

---

## License

Released under the MIT License. See [`LICENSE`](LICENSE) for details.

---

## Citation

If you use any part of this repository, please cite the accompanying survey:

```bibtex
@article{yurdakul2026visualcomputing,
  author  = {Mustafa Yurdakul},
  title   = {From Handcrafted Features to Vision Transformers: A Multi-Domain Survey of Image Classification Architectures, Datasets, and Applications in Visual Computing},
  journal = {The Visual Computer},
  year    = {2026},
  note    = {Under review}
}
```

---

## Maintenance and Issues

This repository will be actively maintained alongside the manuscript. Please open an issue on GitHub for bug reports, reproducibility problems, or suggestions for additional baselines.
