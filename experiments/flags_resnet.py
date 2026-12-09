"""Per-block scale-rule flags for the ResNet towers (same subsamples and bootstrap seeds as the runner).
Run from the repository root (PyTorch environment), once per rule:
    LTEP_LADDER=guarded  python experiments/flags_resnet.py 20 32 44 56
    LTEP_LADDER=original python experiments/flags_resnet.py 20 32 44 56
Writes flags_resnet_<rule>.json and prints, per model and subsample, the number of blocks whose
significant count exceeds N/4 (guard 1), the number read at the fallback split, and the unclamped
component count of every block at its selected scale."""
import sys, os, json
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import connected_components
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ltep.pipeline as pl

RULE = os.environ.get("LTEP_LADDER", "guarded").lower()
PCA_K, NORMALIZE, PER_CLASS, SEEDS = 10, "global", 20, range(5)


def get_model(depth):
    import torch
    m = torch.hub.load("chenyaofo/pytorch-cifar-models", f"cifar10_resnet{depth}", pretrained=True, trust_repo=True)
    m.eval()
    return m


def get_subsample(seed):
    from ltep.datasets.resnet_features import cifar_subsample
    return cifar_subsample(PER_CLASS, seed=seed)


def b0(X, eps):
    return int(connected_components(squareform(pdist(X)) <= eps, directed=False)[0])


def run(depth):
    from ltep.datasets.resnet_features import extract_block_features
    model = get_model(depth); out = []
    for s in SEEDS:
        imgs, labels = get_subsample(s)
        reps, names = extract_block_features(model, imgs)
        lat = pl.preprocess_latents(reps, "pca", n_components=PCA_K, normalize=NORMALIZE)
        res = pl.select_epsilon(lat, use_bootstrap=True, max_hom_dim=0, n_boot=pl.N_BOOT, rng=s)
        N = len(labels); rows = []
        for nm, X, r in zip(names, lat, res["per_layer"]):
            rows.append(dict(layer=nm, n_sig=int(r["n_sig_H0"]), over_quarter=bool(r["n_sig_H0"] > 0.25 * N),
                             flag=bool(r["h0_noise_level"]), split=bool(r["h0_separability"]), tier=int(r["h0_tier"]),
                             eps=float(r["eps_H0_used"]), b0_unclamped=b0(np.asarray(X), r["eps_H0_used"])))
        out.append(dict(seed=s, N=N, rows=rows))
        print(f"  ResNet-{depth} [{RULE}] seed {s}: n_sig > N/4 in {sum(r['over_quarter'] for r in rows)}/{len(rows)} blocks "
              f"({[r['layer'] for r in rows if r['over_quarter']]}); fallback split in {sum(r['split'] for r in rows)}/{len(rows)}; "
              f"unclamped beta0 = {[r['b0_unclamped'] for r in rows]}", flush=True)
    return out


if __name__ == "__main__":
    allout = {}
    for d in [int(a) for a in sys.argv[1:]] or [20, 32, 44, 56]:
        allout[d] = run(d)
        o = allout[d]; L = len(o[0]["rows"])
        print(f"SUMMARY ResNet-{d} [{RULE}]: blocks with n_sig > N/4, per subsample: "
              f"{[sum(r['over_quarter'] for r in x['rows']) for x in o]} of {L}; fallback split: "
              f"{[sum(r['split'] for r in x['rows']) for x in o]}; max unclamped beta0 below N: "
              f"{[max([r['b0_unclamped'] for r in x['rows'] if r['b0_unclamped'] < x['N']], default=0) for x in o]}", flush=True)
        json.dump(allout, open(f"flags_resnet_{RULE}.json", "w"))
