# Weight-Space Mixture-of-Experts for Implicit Neural Representation Classification

[![arXiv](https://img.shields.io/badge/arXiv-2607.29463-b31b1b.svg)](https://arxiv.org/pdf/2607.29463)
[![Base Codebase](https://img.shields.io/badge/GitHub-HMoE_MWT-blue.svg)](https://github.com/stasiek-j/HMoE-MWT)
[![Python & UV](https://img.shields.io/badge/environment-uv-purple.svg)](https://github.com/astral-sh/uv)

Official repository accompanying the paper **"Weight-Space Mixture-of-Experts for Implicit Neural Representation Classification"** ([arXiv:2607.29463](https://arxiv.org/pdf/2607.29463)).

---

## 📌 Overview

This codebase extends the **Meta-Weight Transformer (MWT)** framework to introduce **Hierarchical Weight-Space Mixture-of-Experts (MoE)** architectures for processing and classifying Implicit Neural Representations (INRs). Additionally, it includes experiments for interpretability and occlusion analysis on neural weight spaces.

### Key Contributions & Features
* 🧠 **Weight-Space MoE Architectures**: Specialized Mixture-of-Experts design operating directly on INR weight spaces.
* 🌿 **Hierarchical MoE**: Support for multi-level routing (layer-level, token-level, and global expert routing).
* 🔍 **Interpretability Experiments**: Evaluation scripts and tools for analyzing expert selection and occlusion sensitivity. (More experiments from the paper to come.)
* ⚡ **Fast & Modern Tooling**: Environment and execution managed seamlessly via [`uv`](https://github.com/astral-sh/uv).

---

## 🚀 Getting Started

### Prerequisites

Ensure you have [`uv`](https://github.com/astral-sh/uv) installed for fast Python package management.

### Installation

Clone the repository and run setup using `uv`:

```bash
git clone https://github.com/stasiek-j/HMoE-MWT.git
cd HMoE-MWT
uv sync
```

*Note: For ImageNet and its derivatives, specify dataset paths in `datasets.py` (marked with `'DEFINE_PATH_HERE'`).*

---

## 💻 Running Experiments

### 1. Training Weight-Space MoE Models
To train a Weight-Space Mixture-of-Experts model, execute `train_moe.py`:

```bash
uv run train_moe.py --name cifar_moe_run --dataset cifar10 --model WT_moe --num_layer_experts 4 --top_k_layer 1
```

### 2. Training Baseline Models
To train standard Weight Transformer (WT) or Neural Functional Network (NFN) baselines, execute `train.py`:

```bash
# Meta-Weight Transformer (WT) baseline
uv run train.py --name cifar_wt_run --dataset cifar10 --model WT --config MWT

# Neural Functional Network (NFN-NP) baseline
uv run train.py --name cifar_nfn_run --dataset cifar10 --model NFN_NP
```

### 3. Interpretability & Occlusion Analysis
To run occlusion-based neuron importance visualization on trained models:

```bash
uv run occlusion.py --ckpt <PATH_TO_CHECKPOINT> --weights <PATH_TO_WEIGHT_OFFSETS>
```

---

### Key Command-Line Options

| Argument | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `--name` | `str` | *Required* | Experiment / logging run name |
| `--dataset` | `str` | `mnist` | Dataset name (`cifar10`, `mnist`, `fashionmnist`, `pets`, `modelnet40`, `imagenette`, `imagenet`) |
| `--model` | `str` | `WT` | Model architecture (`WT_moe` for `train_moe.py`; `WT`, `NFN_NP`, `NFN_HNP` for `train.py`) |
| `--config` | `str` | `None` | Configuration preset (`MWT`, `MWT-L`, `MWT-W`, `WT-sim`, `WT-seq`) |
| `--epochs` | `int` | `0` | Number of training epochs (0 uses dataset default) |
| `--batch_size` | `int` | `16` | Batch size for training |
| `--num_layer_experts` | `int` | `4` | Number of layer-wise experts for MoE |
| `--top_k_layer` | `int` | `1` | Number of top layer experts activated per sample |
| `--num_token_experts` | `int` | `4` | Number of token-wise experts for MoE |
| `--top_k_token` | `int` | `1` | Number of top token experts activated per sample |
| `--balance_weight` | `float` | `0.1` | Auxiliary load-balancing loss weight |
| `--drop_out` | `float` | `0.1` | Dropout probability |
| `--device` | `str` | `cuda` | Execution device (`cuda` or `cpu`) |

---

## 📁 Repository Structure

```text
.
├── data/
│   ├── augment.py             # Data augmentation transformations
│   ├── imagenet_dataloader.py  # ImageNet dataset loader
│   └── modelnet_dataloader.py  # ModelNet40 3D dataset loader
├── datasets.py                # Dataset loading and preprocessing pipelines
├── meta_sgd.py                # Meta-SGD inner-loop step size module
├── nfn_network.py             # Neural Functional Networks (NFN) baseline modules
├── occlusion.py               # Occlusion and interpretability experiment scripts
├── pyproject.toml             # Project dependency specifications
├── README.md                  # Project README
├── README_pretty.md           # Formatted project documentation
├── siren_model.py             # SIREN (Implicit Neural Representation) definitions
├── tconfig.py                 # Argument parsing and configuration presets
├── train.py                   # Main training script for baseline models (WT, NFN)
├── train_moe.py               # Main training script for Weight-Space MoE models (WT_moe)
├── util.py                    # Utility functions (PSNR, coordinates, visualization)
├── validation.py              # Evaluation routines and metric computation (accuracy, F1, PSNR)
└── wt.py                      # Weight Transformer & Weight-Space MoE implementations
```

---

## 📜 Citation

If you find this work useful in your research, please cite our paper:

```bibtex
@article{weightspace_moe_2026,
  title   = {Weight-Space Mixture-of-Experts for Implicit Neural Representation Classification},
  journal = {arXiv preprint arXiv:2607.29463},
  year    = {2026}
}
```

---

## 🙏 Acknowledgments

This codebase is built upon and inspired by the **Meta-Weight Transformer** paper and repository:
* Paper: [Meta-Weight Transformer (arXiv:2503.18123)](https://arxiv.org/pdf/2503.18123)
* Repository: [SanderGielisse/MWT](https://github.com/SanderGielisse/MWT)
