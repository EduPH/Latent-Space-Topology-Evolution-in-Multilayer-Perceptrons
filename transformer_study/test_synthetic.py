"""Synthetic sanity test of the H0 pipeline: a 'network' whose clouds merge 4 clusters -> 2 -> 2 -> 1-per-class.
Expected: active transitions where cluster counts drop; inert elsewhere; R = #inert transitions."""
import numpy as np
from types import SimpleNamespace
from topology import preprocess, select_scale_h0, output_relation, layerwise_tower, mlp_persistence_h0, read_tower
from baselines import per_node_descriptors

rng = np.random.default_rng(0)
N, d = 400, 20
labels = np.repeat([0, 1], N // 2)
sub = np.tile(np.repeat([0, 1], N // 4), 2)              # two sub-clusters per class
def cloud(centers_scale, within=0.3):
    C = rng.normal(size=(4, d)) * centers_scale
    return C[labels * 2 + sub] + rng.normal(size=(N, d)) * within
X = [cloud(6), cloud(6), cloud(6)]                        # 4 clusters, inert, inert
Cc = rng.normal(size=(2, d)) * 6
X += [Cc[labels] + rng.normal(size=(N, d)) * 0.3] * 3     # merge sub-clusters -> 2 clusters, then inert x2
y = np.where(labels == 1, 1.0, -1.0) + rng.normal(size=N) * 0.1
X.append(y[:, None])
names = ["embed", "attn_1", "mlp_1", "attn_2", "mlp_2", "attn_3", "out"]
cfg = SimpleNamespace(zscore_per_layer=True, pca_dim=10, seed=0, alpha=0.05, n_bootstrap=30,
                      output_cover="prediction", probe_folds=3, probe_on="pca")
Xp, _ = preprocess(X, cfg)
eps, tiers = [], []
for Xi in Xp:
    e, t, info = select_scale_h0(Xi, cfg.alpha, cfg.n_bootstrap, rng); eps.append(e); tiers.append(t)
    print(f"eps={e:.3f} tier={t} n_sig={info['n_sig']} tau={info['tau']:.3f}")
E_out, cls = output_relation(y, labels, cfg.output_cover)
E = layerwise_tower(Xp, eps, E_out)
r = read_tower(E, names)
print("beta0 per node:", r["betti0"])
print("active:", r["active"], "stages:", r["stages"], "R:", r["R"], "collapsed:", r["collapsed_depth"])
print("attribution:", r["attribution"], "inert nodes:", r["inert_nodes"])
bars = mlp_persistence_h0(E); print("barcode deaths:", sorted(b[1] for b in bars))
desc = per_node_descriptors(X, Xp, names, labels, cfg)
print("probe:", np.round(desc["probe"], 3)); print("margin:", np.round(desc["margin"], 2)); print("cka:", np.round(desc["cka_prev"], 3))
