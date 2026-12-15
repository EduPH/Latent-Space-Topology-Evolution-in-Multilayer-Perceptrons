"""Per-stage wall-clock of the ResNet analysis WITHOUT memory tracing (plain perf_counter),
on the subsamples and seeds of the family runner.
Run from the repository root (PyTorch environment), on an otherwise idle machine:
    python time_bands.py 20 32 44 56            # in the repository: python experiments/time_bands.py ...
Prints per-seed times and the median per model; writes time_bands.json."""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ltep.pipeline as pl

PCA_K, NORMALIZE, PER_CLASS, SEEDS = 10, "global", 20, range(5)


def get_model(depth):
    import torch
    m = torch.hub.load("chenyaofo/pytorch-cifar-models", f"cifar10_resnet{depth}", pretrained=True, trust_repo=True)
    m.eval()
    return m


def get_subsample(seed):
    from ltep.datasets.resnet_features import cifar_subsample
    return cifar_subsample(PER_CLASS, seed=seed)


def run(depth, seeds=SEEDS):
    from ltep.datasets.resnet_features import extract_block_features
    model = get_model(depth); rows = []
    for s in seeds:
        imgs, _ = get_subsample(s)
        t = time.perf_counter(); reps, _ = extract_block_features(model, imgs); t_ext = time.perf_counter() - t
        lat = pl.preprocess_latents(reps, "pca", n_components=PCA_K, normalize=NORMALIZE)
        t = time.perf_counter()
        eps = pl.select_epsilon(lat, use_bootstrap=True, max_hom_dim=0, n_boot=pl.N_BOOT, rng=s)["epsilons_H0"]
        t_band = time.perf_counter() - t
        t = time.perf_counter()
        conv = pl.convergence_depth(lat, eps, significance=False, augment_output=False, rng=s, degrees=(0,))
        t_pers = time.perf_counter() - t
        R = conv["redundancy"]["redundancy"]
        rows.append(dict(seed=s, extract=t_ext, band=t_band, persistence=t_pers, R=int(R)))
        print(f"  ResNet-{depth} seed {s}: extract {t_ext:.2f}s  band {t_band:.1f}s  persistence {t_pers:.2f}s  R={R}", flush=True)
    med = {k: float(np.median([r[k] for r in rows])) for k in ("extract", "band", "persistence")}
    print(f"MEDIAN ResNet-{depth}: extract {med['extract']:.2f}s | band {med['band']:.1f}s | persistence {med['persistence']:.2f}s | "
          f"band+persistence {med['band'] + med['persistence']:.1f}s | R mean {np.mean([r['R'] for r in rows]):.1f}", flush=True)
    return dict(rows=rows, median=med)


if __name__ == "__main__":
    out = {}
    for d in [int(a) for a in sys.argv[1:]] or [20, 32, 44, 56]:
        out[d] = run(d)
        json.dump(out, open("time_bands.json", "w"), indent=1)
