"""Guard-threshold sweep on the saved ViT activations (no model needed).
Reproduces run.py exactly: same preprocessing, same bootstrap draws (one generator per subsample,
nodes visited in order, embed included), then reads the tower without the constant embed node.
    python sweep_guards_vit.py results_vit_guarded/<model>/cifar10        # needs raw_*.npz there
Prints one line per threshold: R mean+-std, collapsed depth, beta0 at the first node (attn_1),
over the subsamples found, and writes sweep_guards_vit.json next to the raw files."""
import sys, os, glob, json
import numpy as np
from scipy.spatial.distance import pdist
from topology import pca_normalize, bootstrap_threshold, output_relation, layerwise_tower, read_tower

ALPHA, B, PCA_K = 0.01, 100, 10
FRACS = [0.05, 0.10, 0.15, 0.25, 0.35, 0.45, 0.55]
QS = [0.0, 0.25, 0.50, 0.75]


def ladder(X, tau, e, frac, q, n_grid=200):
    """select_scale_h0_guarded with the two thresholds exposed (q = 0 switches guard 2 off)."""
    n = X.shape[0]; sig = e[e > tau]; n_sig = len(sig)
    if 0 < n_sig <= frac * n and len(e) > 0:
        lo, hi = float(e.min()), float(e.max()); span = max(hi - lo, 1e-12)
        grid = np.linspace(lo, hi + 0.05 * span, n_grid)
        betti = (np.concatenate([e, [np.inf]])[None, :] > grid[:, None]).sum(1)
        keep = grid > tau; g, b = grid[keep], betti[keep]
        best = None; i = 0
        while i < len(b):
            j = i
            while j + 1 < len(b) and b[j + 1] == b[i]: j += 1
            if b[i] == n_sig:
                w = g[j] - g[i]
                if best is None or w > best[0]: best = (w, i, j)
            i = j + 1
        if best is not None:
            return min(0.5 * (g[best[1]] + g[best[2]]), float(sig.max()))
    if len(e) >= 2:
        ee = e[e >= (np.median(e) if q == 0.5 else np.quantile(e, q))] if q > 0 else e
        if len(ee) >= 2:
            k = int(np.argmax(np.diff(ee))); return float(0.5 * (ee[k] + ee[k + 1]))
    if len(e) == 1: return float(e[0] / 2)
    return float(np.median(pdist(X)))


def main(folder):
    files = sorted(glob.glob(os.path.join(folder, "raw_*.npz")))
    assert files, f"no raw_*.npz in {folder} (the run must have used --save-raw)"
    cache = []
    for s, f in enumerate(files):
        d = np.load(f, allow_pickle=True); names = [str(n) for n in d["names"]]
        Xr = [d[f"X{i}"] for i in range(len(names))]; y, labels = d["y"], d["labels"]
        X = [pca_normalize(x, PCA_K, "global") for x in Xr[:-1]] + [Xr[-1].astype(np.float64)]
        rng = np.random.default_rng(s)
        band = [bootstrap_threshold(x, ALPHA, B, rng) for x in X]
        E_out, _ = output_relation(y, labels, "none")
        cache.append((names, X, band, E_out))
        print(f"  cached subsample {s}: N={len(labels)}, {len(names)} nodes", flush=True)
    rows = []
    def one(frac, q):
        R, C, b0 = [], [], []
        for names, X, band, E_out in cache:
            eps = [ladder(x, t, e, frac, q) for x, (t, e) in zip(X, band)]
            E = layerwise_tower(X, eps, E_out, "edge")
            r = read_tower(E[1:], names[1:])                      # embed is constant: not a node
            R.append(r["R"]); C.append(r["collapsed_depth"]); b0.append(r["betti0"][0])
        rows.append(dict(noise_frac=frac, split_q=q, R=R, collapsed=C, b0_first=b0))
        print(f"noise_frac={frac:.2f} split_q={q:.2f}: R = {np.mean(R):.1f}+-{np.std(R):.1f}  collapsed = {np.mean(C):.1f}  "
              f"beta0(attn_1) = {np.mean(b0):.0f}   per subsample R={R}", flush=True)
    print("-- guard 1 (noise fraction), split quantile 0.5")
    for f in FRACS: one(f, 0.5)
    print("-- guard 2 (split quantile; 0 = off), noise fraction 0.25")
    for q in QS: one(0.25, q)
    json.dump(rows, open(os.path.join(folder, "sweep_guards_vit.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
