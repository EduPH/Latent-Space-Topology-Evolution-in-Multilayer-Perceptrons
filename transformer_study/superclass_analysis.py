"""Early-block structure in the ViT class token: class vs superclass (animal/vehicle).
Usage: python superclass_analysis.py results_vit_guarded   (uses the raw_*.npz caches)
Prints, per sub-layer and averaged over subsamples: kNN label agreement for class and
superclass, the separation ratio d(A,B)/median-merge for both, and the superclass purity
of the first split of the unclamped VR complex at the guarded scale."""
import sys, glob, numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from topology import pca_normalize, merge_scales, select_scale_h0_guarded

ANIMAL = [2, 3, 4, 5, 6, 7]          # CIFAR-10: bird cat deer dog frog horse

def knn_agree(D, y, k=5):
    idx = np.argsort(D, 1)[:, 1:k + 1]; return float((y[idx] == y[:, None]).mean())

def sep(D, y, e):
    diff = y[:, None] != y[None, :]; return float(D[diff].min() / np.median(e))

rows = {}
for f in sorted(glob.glob(f"{sys.argv[1]}/*/*/raw_*.npz")):
    d = np.load(f); names = list(d["names"]); labels = d["labels"]; animal = np.isin(labels, ANIMAL).astype(int)
    rng = np.random.default_rng(0)
    for i, n in enumerate(names):
        Z = pca_normalize(d[f"X{i}"], 10, "global"); D = squareform(pdist(Z)); e = merge_scales(Z)
        eps, tier, _ = select_scale_h0_guarded(Z, 0.01, 100, rng)
        nc, lab = connected_components(csr_matrix(D <= eps), directed=False)
        sizes = np.bincount(lab); big = np.argsort(sizes)[::-1][:2]
        pur_s = np.mean([max(np.mean(animal[lab == c]), 1 - np.mean(animal[lab == c])) for c in big])
        pur_c = np.mean([np.bincount(labels[lab == c]).max() / np.sum(lab == c) for c in big])
        rows.setdefault(n, []).append((knn_agree(D, labels), knn_agree(D, animal), sep(D, labels, e), sep(D, animal, e), nc, pur_c, pur_s))
print(f"{'node':8s} kNN-class kNN-super  sep-class sep-super  comps  split-purity class/super   (mean over subsamples)")
for n, v in rows.items():
    m = np.mean(v, 0)
    print(f"{n:8s}   {m[0]:.2f}      {m[1]:.2f}       {m[2]:.2f}      {m[3]:.2f}    {m[4]:4.1f}     {m[5]:.2f} / {m[6]:.2f}")
