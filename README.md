# ltep — Latent-space Topology Evolution Pipeline

A topological-data-analysis pipeline that tracks how the topology of a neural network's
latent space evolves across depth. It builds a **simplicial tower** over the per-layer
representations and reads two complementary views:

* **layer persistence** — topological features *within* a layer, across scales;
* **MLP persistence** — how those features *transform through the network*.

From the MLP-persistence tower it reads **collapsible blocks** (maximal runs of layers
joined only by inert transitions), the **redundancy `R`** (number of removable layers)
and the **collapsed depth** (number of topological stages). Significance enters once, on
the scale axis, via a bootstrap confidence band (Fasy et al.); the layer axis is then
pure tracking.

Besides the tower, the repository computes two readings that say what the tower can and
cannot see:

* the **separation ratio** `d(A,B) / median merge scale`, which tells layer by layer
  whether the classes are cluster-shaped (where a degree-zero reading is informative);
* the **degree-one certificate** `kappa_i = beta_1(K_i) - beta_1(M_i)`, which splits the
  loops visible at a layer into those the output resolves and those it ignores.

What the experiments support: an actionable depth selection for MLPs (cardiotocography,
COIL-100 autoencoder), and a descriptive reading for pretrained ResNets and Vision
Transformers on CIFAR-10 (where the class components assemble, and at which sub-layers).
No compression claim is made for deep residual networks or Transformers.

This is the analysis code for the paper *Latent Space Topology Evolution in Multilayer
Perceptrons* ([arXiv:2506.01569](https://arxiv.org/abs/2506.01569)). See
[Citation](#citation).

---

## Installation

Requires Python >= 3.9.

```bash
git clone https://github.com/EduPH/Latent-Space-Topology-Evolution-in-Multilayer-Perceptrons.git
cd Latent-Space-Topology-Evolution-in-Multilayer-Perceptrons
pip install -e .                 # installs the `ltep` package (editable)
```

The core install pulls `numpy`, `scipy`, `gudhi`, `scikit-learn`, `matplotlib`,
`networkx`; `import ltep` needs nothing else. Backend-specific dependencies used only by
some dataset loaders are optional:

```bash
pip install -e ".[tf]"           # TensorFlow          -- cardio / COIL MLPs
pip install -e ".[torch]"        # PyTorch/torchvision -- pretrained ResNet features
pip install -e ".[vit]"          # transformers/datasets/pandas -- Vision Transformer study
pip install -e ".[tf,torch,vit]" # everything
```

---

## Repository tree

```
.
├── pyproject.toml
├── README.md
├── PIPELINE.md                     # formal, definition-level reference for the method
├── ltep/                           # SHARED CORE — common logic in one place
│   ├── __init__.py
│   ├── pipeline.py                 #   select_epsilon (H0+H1 bands, guarded H0 ladder),
│   │                               #   convergence_depth, collapsible_blocks / R, mlp_persistence
│   ├── bipersistence.py            #   composed (functoriality) H0 tower + bi-persistence band
│   ├── metrics.py                  #   low-level TDA: persistence, Betti curves, tau band
│   ├── plots.py                    #   layer-persistence diagrams, MLP barcodes, trajectories
│   ├── vr.py                       #   Vietoris–Rips / pullback complex builders
│   ├── runtime.py                  #   bottleneck / sparsify / timing helpers
│   ├── output.py                   #   per-run output folders (log + params + figures)
│   └── datasets/                   #   per-dataset LOADERS (data + model building)
│       ├── cardio.py               #     load_cardio_dataset, build_mlp, get_all_latents …
│       ├── coil100.py              #     load_coil100, diameter_normalize, longest_h1_bar …
│       ├── resnet_features.py      #     find_basic_blocks, extract_block_features, cifar_subsample
│       ├── resnet.py               #     ResNet family RUNNER (see note below)
│       └── _mlp_persistence.py
├── experiments/                    # per-dataset RUNNERS and analysis scripts
│   ├── cardio.py                   #   python -m experiments.cardio
│   ├── coil100.py                  #   python -m experiments.coil100
│   ├── circles.py                  #   python -m experiments.circles   (running toy example)
│   ├── resnet_margin.py            #   per-block separation ratio, probe, CKA (ResNet family)
│   ├── resnet_trajectory.py        #   trajectory-flow figure (ResNet)
│   ├── resnet_shallow.py           #   trains a shallow member of the family (ResNet-14)
│   ├── kappa_lib.py                #   degree-one certificate: nerve M_i and kappa_i
│   ├── kappa_resnet.py             #     … on the ResNet towers
│   ├── kappa_coil.py               #     … on the COIL-100 autoencoder towers
│   ├── flags_resnet.py             #   per-block guard flags under both scale rules
│   ├── sweep_guards.sh             #   sensitivity of the reading to the guard thresholds
│   ├── time_bands.py               #   per-stage timings of the ResNet family (no memory tracing)
│   └── time_fullband.py            #   H0-edge band vs full band timing
├── transformer_study/              # Vision Transformer study (own README)
│   ├── run.py, topology.py, extract_vit.py, baselines.py, layerdrop.py, config.py …
│   ├── sweep_guards_vit.py, superclass_analysis.py, patch_tower.py, replot_vit.py …
│   ├── tables_vit.py               #   the paper's ViT tables from the saved readings
│   └── server_results/             #   saved readings (JSON/CSV) behind the paper's ViT tables
└── reference_logs/                 # logs of the runs behind the paper's ResNet, COIL and
                                    # certificate numbers (see "Reference logs" below)
```

> **Note on the ResNet runner.** The ResNet family runner lives in the package, at
> `ltep/datasets/resnet.py`, and is invoked as `python -m ltep.datasets.resnet`.

---

## Use the package directly on any dataset

The method needs **only** a list of per-layer latent representations with a **shared row
order** — row `r` is the image of the same input `x_r` at every layer. Anything that
produces such a list (any framework, any architecture) works.

```python
import numpy as np
from ltep import pipeline as pl
from ltep import bipersistence as bp

# 1. Per-layer representations of YOUR data through YOUR network, input -> output.
#    Each is an (N, d_i) array; row r is the same sample x_r at every layer.
latents = [X0, H1, H2, ..., out]            # list of numpy arrays

# 2. One scale per layer from the bootstrap confidence band (significance, once).
pl.set_alpha(0.05)                          # this run's level (pre-commit it)
eps = pl.select_epsilon(latents, max_hom_dim=0)["epsilons_H0"]   # H0 (components)
#   use max_hom_dim=1 and ["epsilons_H1"] to also track loops

# 3. Read the MLP-persistence tower: collapsible blocks, redundancy R, collapsed depth.
#    degrees=(0,) for an H0 reading; R = (L-1) - #active transitions (paper, Def. stages).
conv = pl.convergence_depth(latents, eps, significance=False, degrees=(0,))
red  = conv["redundancy"]
print("R =", red["redundancy"], " collapsed depth =", red["collapsed_depth"])
print("collapsible blocks:", red["collapsible_blocks"])
print("active transitions:", red["active_transitions"])

# 4. (Optional) scale robustness — the bi-persistence band around the chosen epsilon.
#    Sweeps a multiplier t (t=1 == chosen eps); returns the beta0 surface, R(t) and a
#    scale-stability scalar. A flat R(t) near t=1 means the reading is scale-robust.
band = bp.bipersistence_band(latents, eps)
print("R(t) =", band["R"], " stability =", band["stability"])
bp.plot_bipersistence_band(band, "biband.png")

# 5. (Optional, deep H0 nets) faithful layer COMPOSITION (functoriality) for a cheaper /
#    coarser reading. Reads at a strided subset while every intermediate layer still
#    constrains the edges (per-layer eps_j); H0 via union-find, no simplex trees.
read = bp.composed_h0_reading(latents, eps, read_idx=list(range(0, len(latents), 2)))
print("composed R =", read["redundancy"], " beta0 =", read["beta0"])

# Figures
from ltep import plots
plots.plot_mlp_persistence(conv, epsilons=eps)
```

Helper loaders/extractors are available if you want to reuse ours, e.g.
`ltep.datasets.cardio.get_all_latents(model, X)` (Keras) or
`ltep.datasets.resnet_features.extract_block_features(model, imgs)` (pretrained ResNet).

---

## Reproduce our experiments

Run from the repository root. Every run creates its own timestamped output folder
under `results/<dataset>/` (`log.txt`, `params.json`, figures, JSON tables).

### Cardiotocography — deep tabular MLP (H0; actionable compression)

```bash
# Iterated train–collapse–retrain over 5 seeds (8 -> ~5 hidden layers, accuracy retained)
python -m experiments.cardio --full --iterative --trials 5 \
    --hidden-widths 64,32,16,8,8,8,8,8 --epochs 2000 --alpha 0.05

# Matched-depth baselines (paired): topological vs random-position vs CKA layer removal
python -m experiments.cardio --full --baseline-trials --trials 5 --n-random 5 \
    --hidden-widths 64,32,16,8,8,8,8,8 --epochs 2000 --alpha 0.05

# Bi-persistence band (single net): beta0 surface + R(t) + scale-stability
python -m experiments.cardio --full --biband \
    --hidden-widths 64,32,16,8,8,8,8,8 --epochs 2000 --alpha 0.05
```

### COIL-100 — dense autoencoder (H1-preserving feature; encoder collapse)

```bash
# Depth-3 encoder: loop strength per layer, loop present / preserved per object.
# Loads the cached model experiments/coil_ae_5obj.keras (the one analysed in the paper);
# add --retrain to train a new one.
python -m experiments.coil100 --select-by-loop --objects 5 --enc-depth 3 \
    --bottleneck 32 --ae-width 256 --angles 24 --epochs 500

# Encoder-depth collapse (5 -> 1) + non-topological depth-selection baselines
# (reconstruction-only and CKA), over 5 seeds
python -m experiments.coil100 --collapse-ae --baselines --select-by-loop \
    --objects 5 --enc-depth 5 --bottleneck 32 --ae-width 256 \
    --angles 24 --epochs 200 --seeds 5
```

### ResNet family — pretrained CIFAR-10 (H0; scaling + redundancy diagnostic)

The H0 scale rule carries two guards against noise-level significance (PIPELINE.md,
Section 4.3). They are on by default; `LTEP_LADDER=original` switches them off.

```bash
# Family analysis (H0-edge band makes the bootstrap fast); reports R / collapsed depth
python -m ltep.datasets.resnet --all --seeds 5 --no-scaling

# Per-stage wall-clock times of the paper (no memory tracing; run on an idle machine)
python experiments/time_bands.py 20 32 44 56
python experiments/time_fullband.py 56

# Ablation: the same subsamples with the guards switched off
LTEP_LADDER=original python -m ltep.datasets.resnet --all --seeds 5

# Per-block guard flags under both rules, and sensitivity to the two thresholds
LTEP_LADDER=guarded  python experiments/flags_resnet.py 20 32 44 56
LTEP_LADDER=original python experiments/flags_resnet.py 20 32 44 56
bash experiments/sweep_guards.sh | tee sweep_guards.log

# Per-block separation ratio, linear probe and CKA (the margin figure)
python experiments/resnet_margin.py 56 20 32 44

# A shallow member of the family trained from scratch (ResNet-14, 160 epochs)
python experiments/resnet_shallow.py --n 2 --epochs 160 --workers 4

# With functoriality layer-composition (stride 2) and a larger subsample (N = 500)
python -m ltep.datasets.resnet --all --seeds 5 --layer-stride 2 --per-class 50

# Subsample-robustness sweep (R / collapsed depth vs N), composed tower
python -m ltep.datasets.resnet --subsample-sweep --sweep-depth 56 \
    --seeds 5 --sweep-per-class 20,35,50 --layer-stride 2

# Bi-persistence band on ResNet-56 (single subsample)
python -m ltep.datasets.resnet --biband --sweep-depth 56 --per-class 50 --layer-stride 2
```

### Degree-one certificate — which loops the output resolves

```bash
# kappa_i at every layer of the ResNet towers (4 depths x 5 subsamples)
python experiments/kappa_resnet.py 20 32 44 56

# kappa_i on the COIL-100 autoencoder towers (encoder depths 1 and 5, 5 seeds)
python experiments/kappa_coil.py
```

Both print one summary line per model and write `kappa_*.json`. On the ResNets the tower
carries many degree-one classes and the nerve carries none in the first two stages; on
the COIL autoencoder the nerve carries the rotation loop exactly in the runs where the
tower's bar is essential.

### Vision Transformers — CIFAR-10 class token (H0; separation ratio + tower)

The study lives in `transformer_study/` and has its own README. In short:

```bash
cd transformer_study
# ViT-B/16, 5 subsamples, guarded and original rule (N = 200); --n 500 for the larger sample
python run.py --arch vit --subsamples 5 --clamp edge --ladder guarded  --save-raw --out results_vit_guarded
python run.py --arch vit --subsamples 5 --clamp edge --ladder original --save-raw --out results_vit_orig

# Guard-threshold sweep on the saved activations, superclass analysis, patch-token tower
python sweep_guards_vit.py results_vit_guarded/<model>/cifar10
python superclass_analysis.py results_vit_guarded
python patch_tower.py patches_vitB.npz            # after extract_patches.py

# Figures and tables of the paper from the saved readings (no model needed)
python replot_vit.py
python tables_vit.py
```

### Running toy example (every pipeline step, fully visualisable)

```bash
python -m experiments.circles
```

Useful shared flags: `--alpha` (scale-axis significance, pre-committed per dataset),
`--n-boot` (bootstrap replicates; lower = faster, noisier), `--seeds` / `--trials` (input
subsamples). Each runner opens with a `PARAMS` block documenting its dataset-specific
defaults.

---

## Outputs

```
results/<dataset>/<run-tag>_<timestamp>/
    log.txt        full stdout/stderr of the run (mirrored to console)
    params.json    the exact parameters used (including the active alpha, layer_stride, …)
    *.png          figures (layer diagrams, MLP barcodes, trajectories, bi-persistence band)
    *.json         tables (iterative_chains.json, baselines.json, *_subsample_sweep.json, biband.json)
```

The `<run-tag>` encodes the distinguishing parameters; a timestamp is appended so repeated
runs never overwrite each other. Change the root with the `LTEP_RESULTS` environment
variable (default `./results`).

---

## Reference logs

`reference_logs/` holds the logs and tables of the runs behind the numbers in the paper
that are not regenerated by a one-line command:

```
reference_logs/
    resnet/family_guarded, family_original   family tables and per-stage timings (both rules)
    resnet/biband_guarded, biband_original   bi-persistence band on ResNet-56
    resnet/margin                            per-block separation ratio / probe / CKA
    resnet/resnet14_*                        training log of the shallow member
    guards/                                  per-block flags and the two threshold sweeps
    certificate/                             kappa_i on the ResNets and on COIL-100
    coil100/collapse_sweep, depth3_preservation.log
    cardio/iterative_guarded                 iterated collapse with the guarded rule
```

The Vision Transformer readings are in `transformer_study/server_results/`.

The ResNet family, guard-flag, bi-persistence and COIL logs above were produced before the
reading of the tower was aligned with the paper's definitions (H0-only active transitions
for H0 readings, a death at the last tracked layer counted as a death, R = (L-1) - #active
with no forced stage before the output); regenerate them with the commands above.

---

## Citation

If you use this code, please cite the paper:

```bibtex
@misc{paluzohidalgo2025latentspacetopologyevolution,
  title         = {Latent Space Topology Evolution in Multilayer Perceptrons},
  author        = {Eduardo Paluzo-Hidalgo},
  year          = {2025},
  eprint        = {2506.01569},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2506.01569},
}
```

Paluzo-Hidalgo, E. (2025). *Latent Space Topology Evolution in Multilayer Perceptrons.*
arXiv:2506.01569.
