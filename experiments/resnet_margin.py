"""Per-block margin evidence for the ResNet family (Remark 'separation regime').
Run from the repository root (PyTorch environment). For each depth and seed: ltep's own GAP block
features + PCA-10/global-RMS preprocessing, then per representation
  d(A,B)       min inter-class distance (PCA latents)
  median merge median H0 merge scale (MST) (PCA latents)
  sep_ratio    d(A,B)/median merge
  probe        logistic regression on RAW features, train split -> test subsample
  cka_prev     linear CKA with previous representation
  beta0        components at the guarded ladder's chosen H0 scale
Writes resnet_margin_<depth>.csv (means over seeds) and resnet56_margin.png.
Usage: python experiments/resnet_margin.py 56 20 32 44
"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ltep.datasets.resnet import load_model, PCA_K, NORMALIZE, PER_CLASS
from ltep.datasets.resnet_features import extract_block_features, cifar_subsample
import ltep.pipeline as pl
from scipy.spatial.distance import pdist, squareform, cdist
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def merge_scales(X):
    m = minimum_spanning_tree(squareform(pdist(X))).toarray(); return np.sort(m[m > 0])
def margin(X, y):
    D = cdist(X, X); diff = y[:, None] != y[None, :]; return float(D[diff].min())
def cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    return float(np.linalg.norm(X.T @ Y)**2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y) + 1e-12))

depths = [int(a) for a in sys.argv[1:]] or [56]
seeds = range(5)
for depth in depths:
    model = load_model(depth)
    tr_imgs, tr_y = cifar_subsample(100, seed=123, train=True)
    tr_reps, names = extract_block_features(model, tr_imgs)
    rows = []
    for s in seeds:
        imgs, y = cifar_subsample(PER_CLASS, seed=s)
        reps, names = extract_block_features(model, imgs)
        lat = pl.preprocess_latents(reps, "pca", n_components=PCA_K, normalize=NORMALIZE)
        eps = pl.select_epsilon(lat, use_bootstrap=True, rng=np.random.default_rng(s))
        e0 = eps["epsilons_H0"]
        for i, nm in enumerate(names):
            X = lat[i]; ms = merge_scales(X)
            sc = StandardScaler().fit(tr_reps[i])
            clf = LogisticRegression(max_iter=2000).fit(sc.transform(tr_reps[i]), tr_y)
            b0 = int((ms > e0[i]).sum() + 1) if i < len(e0) and e0[i] is not None else -1
            rows.append(dict(seed=s, idx=i, node=nm, margin=margin(X, y), med_merge=float(np.median(ms)),
                             sep_ratio=margin(X, y) / float(np.median(ms)),
                             probe=float(clf.score(sc.transform(reps[i]), y)),
                             cka_prev=cka(reps[i-1], reps[i]) if i else np.nan, beta0=b0))
        print(f"ResNet-{depth} seed {s} done", flush=True)
    import csv
    keys=["margin","med_merge","sep_ratio","probe","cka_prev","beta0"]
    with open(f"resnet_margin_{depth}_raw.csv","w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    nodes=[(i,nm) for i,nm in enumerate(names)]
    agg=[]
    for i,nm in nodes:
        rr=[r for r in rows if r["idx"]==i]; d=dict(idx=i,node=nm)
        for k in keys:
            v=np.array([r[k] for r in rr],float); v=v[~np.isnan(v)]
            d[k+"_mean"]=float(v.mean()) if v.size else float("nan"); d[k+"_std"]=float(v.std()) if v.size else float("nan")
        agg.append(d)
    with open(f"resnet_margin_{depth}.csv","w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=list(agg[0])); w.writeheader(); w.writerows(agg)
    print(f"{'node':<14}{'probe':>7}{'sep':>7}{'margin':>8}{'medmrg':>8}{'cka':>7}{'b0':>6}")
    for d in agg:
        print(f"{d['node']:<14}{d['probe_mean']:7.3f}{d['sep_ratio_mean']:7.2f}{d['margin_mean']:8.3f}{d['med_merge_mean']:8.3f}{d['cka_prev_mean']:7.3f}{d['beta0_mean']:6.1f}")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing; CSV written, figure skipped"); continue
    x=[d["idx"] for d in agg]; P=[d["probe_mean"] for d in agg]; S=[d["sep_ratio_mean"] for d in agg]; B=[d["beta0_mean"] for d in agg]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.plot(x, P, "o-", color="tab:purple", label="linear probe (raw)")
    ax.plot(x, S, "s-", color="tab:green", label="separation ratio d(A,B)/median merge")
    ax.axhline(1, color="tab:green", ls=":", lw=1)
    ax2 = ax.twinx(); ax2.plot(x, B, "^-", color="tab:gray", label=r"$\beta_0$ (guarded scale)")
    ax2.set_ylabel(r"$\beta_0$"); ax.set_ylim(0, None)
    ax.set_xticks(x); ax.set_xticklabels([d["node"] for d in agg], rotation=60, ha="right", fontsize=6)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left"); ax.set_title(f"ResNet-{depth}: probe vs. separation ratio vs. components", fontsize=9)
    fig.tight_layout(); fig.savefig(f"resnet{depth}_margin.png", dpi=150); plt.close(fig)
