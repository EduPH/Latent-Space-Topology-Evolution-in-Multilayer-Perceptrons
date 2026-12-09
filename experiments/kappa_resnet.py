"""kappa_i on the published ResNet towers (guarded rule, same subsamples and seeds as the runner).
Run from the repository root (PyTorch environment):
    python experiments/kappa_resnet.py 20 32 44 56
Writes kappa_resnet<depth>.json and prints one summary line per model."""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ltep.pipeline as pl
from kappa_lib import adjacency_from_tree, kappa_per_layer

PCA_K, NORMALIZE, PER_CLASS, ALPHA, SEEDS = 10, "global", 20, 0.01, range(5)


def get_model(depth):
    import torch
    m = torch.hub.load("chenyaofo/pytorch-cifar-models", f"cifar10_resnet{depth}",
                       pretrained=True, trust_repo=True)
    m.eval()
    return m


def get_subsample(seed):
    from ltep.datasets.resnet_features import cifar_subsample
    return cifar_subsample(PER_CLASS, seed=seed)


def run_depth(depth):
    from ltep.datasets.resnet_features import extract_block_features
    model = get_model(depth)
    out = []
    for s in SEEDS:
        t0 = time.time()
        imgs, labels = get_subsample(s)
        reps, names = extract_block_features(model, imgs)
        lat = pl.preprocess_latents(reps, "pca", n_components=PCA_K, normalize=NORMALIZE)
        eps = pl.select_epsilon(lat, use_bootstrap=True, max_hom_dim=0,
                                n_boot=pl.N_BOOT, rng=s)["epsilons_H0"]
        mp = pl.mlp_persistence(lat, eps, augment_output=False, exclude_output=True)
        n = len(labels)
        A = [adjacency_from_tree(t, n) for t in mp["pullback_trees"]]
        rows = kappa_per_layer(A, names)
        last = len(rows) - 2          # H1 is read on the hidden nodes only; cap essential bars there
        h1 = [[float(a), float(min(b, last))] for a, b in mp["mlp_intervals_by_dim"][1]]
        out.append(dict(seed=s, rows=rows, h1_bars=h1))
        ok = [r for r in rows if r["b1M"] is not None]
        print(f"  ResNet-{depth} seed {s}: beta0 start {rows[0]['b0K']}, H1 bars in K {len(h1)} "
              f"(longest {max([b - a for a, b in h1], default=0):.0f} blocks), "
              f"sum beta1(K) {sum(r['b1K'] for r in ok)}, sum beta1(M) {sum(r['b1M'] for r in ok)}, "
              f"layers with beta1(M)=0: {sum(r['b1M'] == 0 for r in ok)}/{len(rows)}, "
              f"beta0 equal: {sum(r['b0K'] == r['b0M'] for r in ok)}/{len(rows)}  [{time.time() - t0:.0f}s]",
              flush=True)
    json.dump(out, open(f"kappa_resnet{depth}.json", "w"))
    return out


def summary(depth, out):
    L = len(out[0]["rows"])
    sK = [sum(r["b1K"] for r in o["rows"]) for o in out]
    sM = [sum(r["b1M"] or 0 for r in o["rows"]) for o in out]
    z = [sum(r["b1M"] == 0 for r in o["rows"]) for o in out]
    # nerve classes away from the last two nodes (where M is equivalent to the output complex)
    inner = [sum(r["b1M"] or 0 for r in o["rows"][:-2]) for o in out]
    eq = sum(r["b0K"] == r["b0M"] for o in out for r in o["rows"])
    nb = [len(o["h1_bars"]) for o in out]
    lg = [max([b - a for a, b in o["h1_bars"]], default=0) for o in out]
    print(f"SUMMARY ResNet-{depth}: layers {L} | H1 bars in K {np.mean(nb):.1f}+-{np.std(nb):.1f} "
          f"(longest {np.mean(lg):.1f} blocks) | sum beta1(K) {np.mean(sK):.1f}+-{np.std(sK):.1f} | "
          f"sum beta1(M) {np.mean(sM):.1f}+-{np.std(sM):.1f} (before the last two nodes: {np.mean(inner):.1f}) | "
          f"layers with beta1(M)=0: {np.mean(z):.1f}/{L} | beta0(K)=beta0(M): {eq}/{L * len(out)}", flush=True)


if __name__ == "__main__":
    pl.set_alpha(ALPHA)
    print("ladder:", os.environ.get("LTEP_LADDER", "guarded"), flush=True)
    for d in [int(a) for a in sys.argv[1:]] or [20, 32, 44, 56]:
        summary(d, run_depth(d))
