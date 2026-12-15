# Vision Transformer study

Applies the pipeline of the paper to the class token of Vision Transformers fine-tuned on
CIFAR-10 (ViT-B/16 and ViT-S/16), at sub-layer resolution: one representation after every
attention and every MLP sub-layer, plus the logits (25 nodes; the input token is constant
across images and is not a node of the tower).

The code here is self-contained (degree zero only, minimum-spanning-tree based) and mirrors
the `ltep` package: per-representation PCA to 10 components with global RMS normalisation,
bootstrap band, the guarded H0 ladder, the clamp recursion
`E_i = VR_{eps_i}(X_i) ∩ E_{i+1}`, and the reading (active transitions, stages, `R`,
collapsed depth).

## What it computes

| question | script | output |
|---|---|---|
| tower reading per subsample, both scale rules | `run.py --arch vit` | `subsample_*.json`, `summary.json` |
| separation ratio, linear probe, adjacent CKA, angular distance per node | `baselines.py` (called by `run.py`) | `descriptors_*.csv` |
| retrain-free sub-layer removal vs random / CKA / angular selection | `layerdrop.py` (called by `run.py`) | `layerdrop_*.csv` |
| class vs superclass (animal / vehicle) structure | `superclass_analysis.py` | printed table |
| sensitivity to the guard thresholds | `sweep_guards_vit.py` | `sweep_guards_vit.json` |
| patch-token tower | `extract_patches.py`, `patch_tower.py` | `patch_tower.{log,json}` |
| trajectory flow coloured by superclass | `vit_trajectory.py` | figure |
| figures of the paper from the saved readings | `replot_vit.py` | `figures/*.png` |
| tables of the paper (R, collapsed depth, noise, probe; removal) from the saved readings | `tables_vit.py` | printed tables |

## Run

```bash
pip install torch transformers datasets scikit-learn scipy gudhi matplotlib pandas

# ViT-B/16 (default model), 5 subsamples, N = 200
python run.py --arch vit --subsamples 5 --clamp edge --ladder guarded  --save-raw --out results_vit_guarded
python run.py --arch vit --subsamples 5 --clamp edge --ladder original --save-raw --out results_vit_orig
# N = 500, and ViT-S/16
python run.py --arch vit --n 500 --subsamples 5 --clamp edge --ladder guarded --out results_vitB_n500
python run.py --arch vit --model MF21377197/vit-small-patch16-224-finetuned-Cifar10 --subsamples 5 --clamp edge --ladder guarded --out results_vitS_guarded

# analyses on the saved activations (need the raw_*.npz written by --save-raw)
python sweep_guards_vit.py results_vit_guarded/aaraki_vit-base-patch16-224-in21k-finetuned-cifar10/cifar10
python superclass_analysis.py results_vit_guarded

# patch tokens
python extract_patches.py --n-images 300 --n-patches 2000 --out patches_vitB.npz
python patch_tower.py patches_vitB.npz

# figures from the saved readings in server_results/ (no model needed)
python replot_vit.py
python tables_vit.py

python test_synthetic.py     # pipeline sanity check, no model needed
```

The input token (`embed`) is the same vector for every image and is not a node of the
tower (25 representations). `run.py` still extracts it and draws its bootstrap band, so the
random draws are those of the saved runs, but reads the tower without it; under the clamp
its edge set equals that of `attn_1`, so dropping it removes exactly one always-inert
transition. Runs saved before this change store it as node 0; `replot_vit.py`,
`sweep_guards_vit.py` and `tables_vit.py` drop it when they read them. The stride-2
reading is attn_1, mlp_1, ..., mlp_12, out (14 nodes). A block that ends at the output is
represented by the output, so its hidden sub-layers are the removable ones; `tables_vit.py`
lists the saved removal entries whose selection predates this rule (they need `run.py`
again with the same seeds). `--ladder` defaults to `guarded`.

## Saved readings

`server_results/` contains the JSON/CSV outputs behind the tables of the paper:

| folder | model | N | rule |
|---|---|---|---|
| `results_vit_guarded`, `results_vit_orig` | ViT-B/16 | 200 | guarded / original |
| `results_vitB_n500` | ViT-B/16 | 500 | guarded |
| `results_vitB_n500_s2` | ViT-B/16 | 500 | guarded, composed tower at stride 2 |
| `results_vit_guarded_layer` | ViT-B/16 | 200 | guarded, block granularity |
| `results_vitS_guarded`, `results_vitS_orig`, `results_vitS_n500` | ViT-S/16 | 200 / 500 | guarded / original |
| `results_timing_n200`, `results_timing_n500` | ViT-B/16 | 200 / 500 | timing of band and persistence |
| `results_lm_guarded` | decoder language model (Qwen2.5-0.5B), sentiment | 2000 | guarded; separation-ratio pre-check only |

The removal table of the paper is computed from the `layerdrop_*.csv` files (one row per
rule and number of removed sub-layers). The raw activation caches (`raw_*.npz`) are not
stored here; `--save-raw` regenerates them.

## Note on the reading

With class-token rows, the map from one node to the next depends on the other tokens of
the image, so it is not a function of the row, and the pullback and comparison
certificates of the paper do not apply; the tower is read observationally, as for the
pooled ResNet features. The language-model extractor (`extract.py`, `--arch lm`) is kept
because the separation-ratio pre-check on a sentiment task is reported in the paper; no
tower reading is claimed there.
