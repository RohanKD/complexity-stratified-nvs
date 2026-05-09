# Complexity-Stratified Evaluation Reveals Shortcut Regimes in Rotational Novel View Synthesis

**Rohan Dalal** (Georgia Tech) · **Han (Harrison) Lee** (Stanford) · **Irene Tang** (MIT)

*FoGen Workshop, ICML 2026*

---

## Overview

Standard novel-view synthesis (NVS) benchmarks report aggregate metrics across heterogeneous object sets, obscuring systematic performance differences tied to object appearance complexity. This repository contains the full codebase for our paper, which:

1. Introduces a **view-change complexity score** C(o; α) based on mean VGG-16 perceptual distance between views of the same object separated by rotation angle α
2. Uses it to stratify the COIL-100 turntable dataset into four complexity quartiles
3. Documents a **regime crossover** between two training-free baselines: copy-source wins on low-complexity objects (Q1), NN retrieval wins on high-complexity objects (Q4)
4. Evaluates a conditional DDPM under stratified metrics and shows that rotation-angle conditioning provides no measurable benefit at mid-training

## Repository Structure

```
complexity-stratified-nvs/
├── src/grokking_rotation/      # Main Python package
│   ├── baselines/              # Copy-source and NN-retrieval baselines
│   ├── data/                   # COIL-100 dataset, manifests, splits
│   ├── experiments/            # Experiment logic (complexity, DDPM training, ablations)
│   ├── figures/                # Figure generation (complexity grid, crossover, dynamics)
│   ├── metrics/                # VGG perceptual distance, LPIPS, pixel metrics
│   ├── models/                 # Conditional U-Net, DDPM diffusion process
│   ├── training/               # DDPM trainer, checkpointing
│   └── utils/                  # Logging, seeding, I/O helpers
├── scripts/
│   ├── prepare_coil.py         # Download and preprocess COIL-100
│   ├── build_splits.py         # Generate deterministic train/test splits
│   ├── train_ddpm.py           # Train the conditional DDPM
│   └── validate_dataset.py     # Sanity-check dataset manifests
├── paper/
│   ├── build_paper_results.py  # Read result CSVs → LaTeX macros + tables
│   └── build_paper_figures.py  # Generate all paper figures from result CSVs
├── configs/
│   └── smoke/                  # Quick smoke-test configs (100 steps, small model)
├── tests/                      # Unit and integration tests
├── data/                       # Place COIL-100 here (see below)
├── results/                    # Output CSVs written here
└── runs/                       # Training checkpoints and logs
```

## Installation

```bash
git clone https://github.com/RohanKD/complexity-stratified-nvs.git
cd complexity-stratified-nvs
pip install -e .
```

Requires Python ≥ 3.11 and PyTorch ≥ 2.1.

## Data Preparation

1. Download COIL-100 from the [Columbia Vision Lab](https://www.cs.columbia.edu/CAVE/software/softlib/coil-100.php) and extract to `data/coil-100/`
2. Preprocess and build splits:

```bash
python scripts/prepare_coil.py --data-dir data/coil-100 --image-size 64
python scripts/build_splits.py --n-train 40 --n-test 20 --seed 42
python scripts/validate_dataset.py
```

## Running Experiments

### Baseline evaluation (complexity scoring + regime crossover)

```bash
python -m grokking_rotation.experiments.complexity \
    --split data/splits/test_manifest.parquet \
    --output results/complexity_scores.csv

python -m grokking_rotation.experiments.complexity \
    --split data/splits/test_manifest.parquet \
    --baselines copy_source nn_retrieval \
    --output results/exp1_summary_real.csv
```

### Train the conditional DDPM

```bash
python scripts/train_ddpm.py configs/smoke/coil_ddpm_smoke.yaml   # quick smoke test
python scripts/train_ddpm.py configs/paper/coil_ddpm_paper.yaml   # full paper run
```

Training saves checkpoints and per-step evaluation CSVs to `runs/`.

### Angle utilization ablation

The ablation (shuffled vs. correct angle labels) is controlled by the `evaluation.condition_modes` config key. Both conditions are evaluated automatically during training.

### Data scale experiment

```bash
python -m grokking_rotation.experiments.exp2_data_scale \
    --n-train 10 20 40 60 80 --seeds 42 7 123 \
    --output results/exp2_data_scale_real.csv
```

## Reproducing Paper Figures and Numbers

After all result CSVs are in `results/`:

```bash
python paper/build_paper_results.py   # → paper/generated/results_macros.tex
python paper/build_paper_figures.py   # → paper/figures/fig{1-5}_*.png
```

`build_paper_results.py` fails loudly if any required CSV is missing or has unexpected columns, ensuring all reported numbers are traceable to source data.

## Key Design Decisions

- **Object-disjoint splits**: training and test objects never overlap; complexity quartiles are balanced across both splits
- **Deterministic evaluation**: all (source, target) pairs are generated from a fixed manifest with a content hash, so results are bit-reproducible
- **VGG relu3\_3 features**: the complexity metric uses the same feature extractor as the primary evaluation metric; the circularity is acknowledged and partially mitigated by DINOv2 cross-validation (Spearman r = 0.782)
- **NN retrieval is oracle-like**: it has access to training images at the exact target angle; it is a diagnostic baseline, not a practical system

## Citation

```bibtex
@inproceedings{dalal2026complexity,
  title     = {Complexity-Stratified Evaluation Reveals Shortcut Regimes
               in Rotational Novel View Synthesis},
  author    = {Dalal, Rohan and Lee, Harrison and Tang, Irene},
  booktitle = {FoGen Workshop, International Conference on Machine Learning},
  year      = {2026},
}
```
