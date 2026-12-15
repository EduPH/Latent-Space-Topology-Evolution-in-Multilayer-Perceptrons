"""Pre-committed configuration for the Transformer study.

Everything here is fixed BEFORE any barcode, probe or accuracy curve is inspected
(cf. supplement Table 'Pipeline hyperparameters'). Change values only by editing this
file and recording the change.
"""
from dataclasses import dataclass, field, asdict
import json


@dataclass
class Config:
    # ---- model / data -------------------------------------------------------
    arch: str = "vit"                          # "vit" (CLS-token rows, CIFAR-10; the paper's study) | "lm" (decoder LM pre-check)
    model_name: str = "Qwen/Qwen2.5-0.5B"      # sequential pre-norm decoder (attn -> mlp)
    vit_model: str = "aaraki/vit-base-patch16-224-in21k-finetuned-cifar10"
    dtype: str = "float32"                     # extraction precision; float32 keeps distances exact
    device: str = "cuda"
    batch_size: int = 16
    max_length: int = 128
    tasks: tuple = ("sst2", "boolq")           # binary tasks, verbaliser-scored (scalar output)
    n_examples: int = 2000                     # analysis cloud size N (per subsample)
    n_subsamples: int = 5                      # input subsamples (as ResNet study)
    seed: int = 0
    # ---- tower granularity ---------------------------------------------------
    granularity: str = "sublayer"              # "sublayer": embed, (attn_1, mlp_1), ..., out  |  "layer"
    # ---- preprocessing (ResNet convention + residual-stream z-scoring) -------
    zscore_per_layer: bool = False             # per-coordinate whitening isotropises the residual cloud: keep off
    layer_norm: str = "rms"                    # "rms" | "diameter" (COIL) | "none": per-layer scalar normalisation before PCA
    preprocess: str = "per_layer"              # "per_layer": pca_normalize per representation (ResNet code) | "stack"
    pca_dim: int = 10                          # PCA_K = 10 in ltep/datasets/resnet.py
    # ---- scale selection (Section III-D; supplement 'three-tier ladder') -----
    alpha: float = 0.01                        # pre-committed significance level (ResNet value)
    n_bootstrap: int = 100                     # B
    # ---- output cover ---------------------------------------------------------
    clamp: str = "edge"                        # "edge" (paper's Def.) | "component" (degree-0 pullback-of-cover variant)
    output_cover: str = "prediction"           # "prediction": sign of logit-diff (network's own output) | "label"
    # ---- probes / baselines --------------------------------------------------
    probe_folds: int = 5
    probe_on: str = "raw"                      # ResNet code probes RAW full-dim features
    # ---- layer-drop evaluation ------------------------------------------------
    ppl_dataset: str = "wikitext"              # wikitext-2-raw-v1 test slice
    ppl_tokens: int = 100_000
    n_random_baselines: int = 5
    k_grid: tuple = (2, 4, 6, 8, 12, 16, 24)      # layer-drop sweep (R is always added)
    out_dir: str = "results"

    def dump(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)


TASKS = {
    # name: (hf dataset args, split, text builder, label key, verbaliser pair (neg, pos))
    "sst2": dict(load=("nyu-mll/glue", "sst2"), split="validation",
                 prompt=lambda ex: f"Review: {ex['sentence'].strip()}\nSentiment:",
                 label="label", verbaliser=(" negative", " positive")),
    "boolq": dict(load=("google/boolq",), split="validation",
                  prompt=lambda ex: f"Passage: {ex['passage'].strip()}\nQuestion: {ex['question'].strip()}?\nAnswer:",
                  label="answer", verbaliser=(" no", " yes")),
}
