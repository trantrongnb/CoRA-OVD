# CoRA-OVD: Context-Adaptive Prompt Modulation with Auxiliary Region Alignment for Few-Shot Open-Vocabulary Object Detection

**CoRA-OVD** is a parameter-efficient method for few-shot open-vocabulary
object detection, combining context-adaptive prompt modulation with
auxiliary region alignment.

CoRA-OVD freezes GroundingDINO and learns an image-conditioned prompt enhancer.
A region-level contrastive objective aligns each class token with its
ground-truth visual regions. Only **143,504 parameters (0.0830%)** are
optimized with a Swin-T GroundingDINO backbone; the projection heads are
discarded after training, leaving **77,712 additional inference parameters
(0.0450%)**.

## Method

```text
text prompt ── BERT (frozen) ───────────────┐
                                             ▼
image ── Swin-T (frozen) ── P4/P5 ── Low-Rank Prompt Enhancer
              │                              │
              │                              ▼
              └──────── GroundingDINO detector (frozen) ── boxes/scores
              │
              └── P4 RoI features ── class-region contrastive objective
```

For frozen text features \(X\) and multi-scale visual tokens \(M\), the
enhanced prompt is

\[
\widetilde X = E_{\theta_E}(X,M).
\]

The attention projections use low-rank factors:

\[
\phi(U)=(UA+a)B+b,\qquad
A\in\mathbb R^{d\times r},\quad
B\in\mathbb R^{r\times d},\quad r\ll d.
\]

For class \(c\), CoRA-OVD contrasts the projected class-token feature
\(z_c^t\) with a positive RoI prototype \(z_c^+\) and a negative/background
prototype \(z_c^-\):

\[
\mathcal L_{\mathrm{con}}^c
=-\log
\frac{\exp((z_c^t)^\top z_c^+/\tau)}
{\exp((z_c^t)^\top z_c^+/\tau)
+\exp((z_c^t)^\top z_c^-/\tau)}.
\]

The complete objective is

\[
\mathcal L
=2\mathcal L_{\mathrm{cls}}
+5\mathcal L_{\mathrm{L1}}
+2\mathcal L_{\mathrm{GIoU}}
+\lambda(t)\mathcal L_{\mathrm{con}},
\]

where \(\lambda(t)\) is linearly warmed up during the first 25% of training.
See [docs/METHOD.md](docs/METHOD.md) for the full mathematical description.

## Repository layout

```text
CoRA-OVD/
├── configs/            # Reproducible dataset configurations
├── docs/METHOD.md      # Detailed formulation
├── lrcpe/
│   ├── data.py         # Few-shot dataset loaders
│   ├── engine.py       # Training and evaluation
│   ├── evaluation.py   # COCO AP evaluation
│   ├── grounding.py    # Frozen GroundingDINO forward
│   ├── losses.py       # Detection losses and Hungarian matching
│   └── model.py        # CoRA-OVD modules and contrastive objective
├── train.py
└── evaluate.py
```

This repository contains only CoRA-OVD. Experimental implementations of other
adaptation methods and ablation variants are intentionally excluded.

The Python package `lrcpe`, config filenames ending in `_lrcpe.json`, and
existing output paths retain their legacy identifiers for compatibility.
The method name in documentation, command-line help, and new training
logs/checkpoint metadata is **CoRA-OVD**. Existing LR-CPE and V4 checkpoints
remain supported without renaming files or state-dictionary keys.

## Installation

The code is tested with Python 3.12, CUDA 12.8, PyTorch 2.11 development
build, torchvision 0.26 development build, and transformers 4.38.2. A stable
PyTorch build compatible with the local CUDA driver can also be used.

```bash
git clone <repository-url> CoRA-OVD
cd CoRA-OVD

conda create -n coraovd python=3.12 -y
conda activate coraovd

# Install PyTorch/torchvision for your CUDA version first:
# https://pytorch.org/get-started/locally/

pip install -r requirements.txt

git clone https://github.com/IDEA-Research/GroundingDINO.git \
  third_party/GroundingDINO
git -C third_party/GroundingDINO checkout \
  856dde20aee659246248e20734ef9ba5214f5e44
pip install -e third_party/GroundingDINO
```

Download the official GroundingDINO Swin-T checkpoint:

```bash
wget -P third_party/GroundingDINO \
  https://github.com/IDEA-Research/GroundingDINO/releases/download/weights/groundingdino_swint_ogc.pth

export GROUNDINGDINO_ROOT="$PWD/third_party/GroundingDINO"
```

If the CUDA extension cannot be imported, verify that `CUDA_HOME`, the CUDA
toolkit and the installed PyTorch CUDA version are compatible, then reinstall
GroundingDINO.

Replace `<repository-url>` with the URL of this code repository.

## Dataset preparation

Paths are supplied through environment variables; no machine-specific
absolute paths are stored in the configs.

### RarePlanes

```text
$RAREPLANES_ROOT/
└── real/
    ├── metadata_annotations/
    │   ├── RarePlanes_Train_Coco_Annotations_tiled.json
    │   └── RarePlanes_Test_Coco_Annotations_tiled.json
    ├── train/PS-RGB_tiled/
    └── test/PS-RGB_tiled/
```

```bash
export RAREPLANES_ROOT=/path/to/RarePlanes
```

### ODinW datasets

The included configs support `Aquarium`, `CatDog`, `Mushrooms`, and
`Vehicles`.

```text
$ODINW_ROOT/
├── CatDog/
│   ├── train/
│   │   ├── _annotations.coco.json
│   │   └── images...
│   └── test/
│       ├── _annotations.coco.json
│       └── images...
└── ...
```

```bash
export ODINW_ROOT=/path/to/odinw_13
```

### HOIST

```text
$HOIST_ROOT/
├── annotations/train.json
└── train/JPEGImages/
```

```bash
export HOIST_ROOT=/path/to/HOIST
```

COCO category names must match the dot-separated class names in the config
prompt (case-insensitive). Detection remains class-agnostic, while the
original category IDs supervise the class-token contrastive branch.

## Training

The `CUDA_MPS_PIPE_DIRECTORY` override avoids connecting to an active CUDA MPS
server. Use the command below from the repository root:

```bash
CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_disabled \
GROUNDINGDINO_ROOT="$PWD/third_party/GroundingDINO" \
RAREPLANES_ROOT=/path/to/RarePlanes \
python train.py --config configs/rareplanes_lrcpe.json
```

Other included configurations:

```bash
CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_disabled \
GROUNDINGDINO_ROOT="$PWD/third_party/GroundingDINO" \
ODINW_ROOT=/path/to/odinw_13 \
python train.py --config configs/catdog_lrcpe.json
```

Replace the config with `mushrooms_lrcpe.json`, `vehicles_lrcpe.json`, or
`aquarium_lrcpe.json` as required. For HOIST:

```bash
CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_disabled \
GROUNDINGDINO_ROOT="$PWD/third_party/GroundingDINO" \
HOIST_ROOT=/path/to/HOIST \
python train.py --config configs/hoist_lrcpe.json
```

Useful overrides:

```bash
# One-iteration integration check without inline AP evaluation
CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_disabled \
GROUNDINGDINO_ROOT="$PWD/third_party/GroundingDINO" \
RAREPLANES_ROOT=/path/to/RarePlanes \
python train.py --config configs/rareplanes_lrcpe.json \
  --iterations 1 --skip-evaluation --output-dir outputs/smoke_test
```

Each run creates:

```text
outputs/<dataset>_lrcpe/
├── best.pth
├── last.pth
├── config.json
└── train_log.json
```

`best.pth` is selected by COCO AP during periodic evaluation. For a strict
benchmark protocol, select checkpoints on a validation set and reserve the
test set for the final report.

## Evaluation

```bash
CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_disabled \
GROUNDINGDINO_ROOT="$PWD/third_party/GroundingDINO" \
RAREPLANES_ROOT=/path/to/RarePlanes \
python evaluate.py \
  --config configs/rareplanes_lrcpe.json \
  --checkpoint outputs/rareplanes_lrcpe/best.pth
```

The evaluator reports class-agnostic COCO `AP` (IoU 0.50:0.95) and `AP50`.
Projection heads are not used during evaluation.

## Reproduced results

Single-run results recorded with the corresponding included configurations:

| Dataset | Train images | AP | AP50 |
|---|---:|---:|---:|
| Aquarium | 10 | 33.34 | 60.47 |
| CatDog | 50 | 62.36 | 88.26 |
| HOIST | 1 frame/video | 38.67 | 53.77 |
| Mushrooms | 50 | 37.77 | 68.93 |
| RarePlanes | 50 | 57.20 | 90.55 |
| Vehicles | 50 | 77.22 | 95.90 |

These values are reported as experiment records, not multi-seed estimates.
For publication, report the mean and standard deviation over at least three
seeds.

## Checkpoints

Model weights and datasets are deliberately excluded from Git history.
Release CoRA-OVD checkpoints through GitHub Releases or another model registry,
then document their checksum and matching config.

The loader accepts both:

- the CoRA-OVD training checkpoint containing `enhancer`, `text_proj`, and
  `image_proj`; and
- a plain Prompt Enhancer state dictionary for evaluation.

Legacy LR-CPE and PromptAdaptOVD V4 checkpoint filenames (for example,
`gdinoswint_CatDog_1shot_unseen_enhancer_v4_best.pth`) can be passed directly
to `--checkpoint`. Existing `weights/*_enhancer_v4/` directories do not need
to be renamed. The loader uses the state-dictionary entries rather than
the method label stored in checkpoint metadata.

## Acknowledgements

CoRA-OVD builds on
[GroundingDINO](https://github.com/IDEA-Research/GroundingDINO) and the
PromptAdaptOVD research codebase. Please follow the licenses and citation
requirements of all third-party datasets, checkpoints, and dependencies.

## Citation

If this repository is useful in your research, cite the accompanying
manuscript. Replace the placeholder below once the bibliographic record is
available:

```bibtex
@article{tran2026coraovd,
  title   = {CoRA-OVD: Context-Adaptive Prompt Modulation with Auxiliary Region Alignment for Few-Shot Open-Vocabulary Object Detection},
  author  = {Tran, Trong},
  year    = {2026}
}
```

## License

A project-specific license has not yet been selected. Third-party components
remain under their respective licenses. Add a license before redistributing
or accepting external contributions.
