"""Patch-token tower (supplement, paragraph 'Patch tokens'): beta0 of the clamped tower per block.
    python patch_tower.py patches_vitB.npz
Rows = patch tokens after the embedding (node 0) and after each block; per-node PCA-10 with RMS
normalisation; guarded scale rule (alpha 0.01, B 100, seed 0); output cover = connected components
of the last block at its own scale; edge clamp. Also prints 5-nearest-neighbour agreement by
border/centre position (border = outer two rings of the 14x14 grid), by class and by image."""
import sys, json, numpy as np
from scipy.spatial.distance import pdist, squareform
from topology import pca_normalize, select_scale_h0_guarded, layerwise_tower, components_relation, betti0

d = np.load(sys.argv[1], allow_pickle=True)
names = [str(n) for n in d["names"]]; L = len(names)
pos, labels, img = d["pos"], d["labels"], d["img_idx"]
side = 14; r, c = pos // side, pos % side
border = ((r < 2) | (r >= side - 2) | (c < 2) | (c >= side - 2)).astype(int)     # outer two rings: 49% of the positions
Z = [pca_normalize(d[f"X{l}"], 10, "global") for l in range(L)]
rng = np.random.default_rng(0)
eps, info = [], []
for z in Z:
    e, t, i = select_scale_h0_guarded(z, 0.01, 100, rng); eps.append(e); info.append((t, i["n_sig"], i["noise_level"]))
D_last = squareform(pdist(Z[-1])) <= eps[-1]
E_out = components_relation(D_last)
E = layerwise_tower(Z, eps, E_out, "edge")
b0 = betti0(E)
from scipy.sparse.csgraph import connected_components
unc = [int(connected_components(squareform(pdist(z)) <= e, directed=False)[0]) for z, e in zip(Z, eps)]
def knn(z, y, k=5):
    idx = np.argsort(squareform(pdist(z)), 1)[:, 1:k + 1]; return float((y[idx] == y[:, None]).mean())
print(f"border fraction (chance for position agreement): {max(border.mean(), 1 - border.mean()):.2f} majority, "
      f"{border.mean()**2 + (1-border.mean())**2:.2f} random-pair")
print("node      eps    tier n_sig noise  beta0(tower) beta0(unclamped)  kNN position / class / image")
rows = []
for l in range(L):
    row = dict(node=names[l], eps=float(eps[l]), tier=int(info[l][0]), n_sig=int(info[l][1]), noise=bool(info[l][2]),
               b0=int(b0[l]), b0_unclamped=unc[l], knn_pos=knn(Z[l], border), knn_class=knn(Z[l], labels), knn_img=knn(Z[l], img))
    rows.append(row)
    print(f"{names[l]:9s} {eps[l]:6.3f}  {info[l][0]}  {info[l][1]:5d} {str(info[l][2]):5s}  {b0[l]:6d}  {unc[l]:6d}        "
          f"{row['knn_pos']:.2f} / {row['knn_class']:.2f} / {row['knn_img']:.2f}")
lab = connected_components(D_last, directed=False)
print("components of the last block at its scale (the output cover):", lab[0], "sizes", sorted(np.bincount(lab[1]).tolist(), reverse=True)[:8])
json.dump(rows, open("patch_tower.json", "w"), indent=1)
