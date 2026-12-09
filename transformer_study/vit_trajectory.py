"""Trajectory flow of the ViT class-token tower (guarded ladder), coloured by superclass.
Reproduces subsample <s> of the published run exactly: it loads that run's config.json.
Usage (from transformer_study/):
  python vit_trajectory.py server_results/results_vit_guarded/aaraki_vit-base-patch16-224-in21k-finetuned-cifar10/cifar10/config.json 0
"""
import sys, json, numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from config import Config
from extract_vit import load_vit, load_cifar, extract_vit
from topology import preprocess, select_scale_h0, select_scale_h0_guarded, output_relation, layerwise_tower

cfg_path = sys.argv[1]; s = int(sys.argv[2]) if len(sys.argv) > 2 else 0
cfg = Config()
for k, v in json.load(open(cfg_path)).items():
    setattr(cfg, k, tuple(v) if isinstance(v, list) else v)
cfg.arch = "vit"
cfg.ladder = "guarded"          # not stored in config.json; the published run used --ladder guarded
cfg.model_name = cfg.vit_model if "vit" not in str(cfg.model_name).lower() else cfg.model_name
import torch
if not torch.cuda.is_available(): cfg.device = "cpu"
print("model", cfg.model_name, "N", cfg.n_examples, "ladder", getattr(cfg, "ladder", "?"), "clamp", cfg.clamp, "cover", cfg.output_cover)

rng = np.random.default_rng(cfg.seed + s)
proc, model = load_vit(cfg)
imgs, labels = load_cifar(cfg.n_examples, cfg.seed + s)
names, X_raw, y = extract_vit(cfg, proc, model, imgs)
X, _ = preprocess(X_raw, cfg)
sel = select_scale_h0_guarded
eps = [sel(Xi, cfg.alpha, cfg.n_bootstrap, rng)[0] for Xi in X]
E_out, _ = output_relation(y, labels, cfg.output_cover)
E = layerwise_tower(X, eps, E_out, clamp=cfg.clamp)
comp = [connected_components(csr_matrix(A), directed=False)[1] for A in E]
print("beta0:", [int(c.max() + 1) for c in comp])

VEH = np.isin(labels, [0, 1, 8, 9])          # airplane, automobile, ship, truck
L = len(comp); N = len(labels)
# order components backwards from the output so that merges do not cross
order = [None] * L
def stats(i, c):
    m = comp[i] == c; return m.sum(), VEH[m].mean()
cs = np.unique(comp[L - 1]); order[L - 1] = sorted(cs, key=lambda c: stats(L - 1, c)[1])
for i in range(L - 2, -1, -1):
    pos = {c: k for k, c in enumerate(order[i + 1])}
    parent = {c: comp[i + 1][np.where(comp[i] == c)[0][0]] for c in np.unique(comp[i])}
    order[i] = sorted(np.unique(comp[i]), key=lambda c: (pos[parent[c]], stats(i, c)[1], -stats(i, c)[0]))
# vertical layout: each layer stacks its components (height = size) with small gaps
gap = 0.6; y0 = {}
for i in range(L):
    t = 0.0
    for c in order[i]:
        n = stats(i, c)[0]; y0[(i, c)] = t; t += n + (gap if n > 1 else 0.15)
    tot = t
    for c in order[i]:
        y0[(i, c)] = y0[(i, c)] / tot * N                      # normalise to height N
scale = {i: N / (sum(stats(i, c)[0] for c in order[i]) + sum(gap if stats(i, c)[0] > 1 else .15 for c in order[i])) for i in range(L)}
cmap = plt.get_cmap("coolwarm")
fig, ax = plt.subplots(figsize=(11, 4.6)); w = 0.28
for i in range(L - 1):
    off_child = {}
    for c in order[i]:
        m = comp[i] == c; n = m.sum(); p = comp[i + 1][np.where(m)[0][0]]
        o = off_child.get(p, 0.0); off_child[p] = o + n
        ya = y0[(i, c)] + n * scale[i] / 2; yb = y0[(i + 1, p)] + (o + n / 2) * scale[i + 1]
        xs = np.linspace(i + w / 2, i + 1 - w / 2, 30); t = (xs - xs[0]) / (xs[-1] - xs[0]); sm = t * t * (3 - 2 * t)
        ax.plot(xs, ya + (yb - ya) * sm, color=cmap(VEH[m].mean()), lw=max(0.3, 6 * n / N * 4), alpha=0.35, solid_capstyle="butt")
for i in range(L):
    for c in order[i]:
        n, f = stats(i, c)
        ax.add_patch(Rectangle((i - w / 2, y0[(i, c)]), w, n * scale[i], facecolor=cmap(f), edgecolor="k", lw=0.2))
ax.set_xlim(-0.6, L - 0.4); ax.set_ylim(-2, N + 2); ax.invert_yaxis(); ax.set_yticks([])
lab = [nm.replace("attn_", "a").replace("mlp_", "m") for nm in names]
ax.set_xticks(range(L)); ax.set_xticklabels(lab, fontsize=7, rotation=0)
for i, nm in enumerate(names):
    if nm.startswith("attn"): ax.axvspan(i - 0.5, i + 0.5, color="0.93", zorder=-1, lw=0)
sm_ = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1)); cb = fig.colorbar(sm_, ax=ax, pad=0.01, fraction=0.025)
cb.set_label("vehicle fraction (0 = animal, 1 = vehicle)", fontsize=8)
ax.set_title(f"ViT class-token tower, CIFAR-10, N={N}, guarded scale rule: components per sub-layer (grey bands: attention)", fontsize=9)
fig.tight_layout()
out = f"vit_trajectory_superclass_s{s}.png"; fig.savefig(out, dpi=200); print("saved", out)
np.savez_compressed(f"vit_trajectory_s{s}.npz", comp=np.array(comp), labels=labels, names=np.array(names), eps=np.array(eps))
