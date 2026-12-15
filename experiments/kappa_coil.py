"""kappa_i and the certificate (H) on the COIL-100 autoencoder towers, with the paper's own pipeline
(object selection, autoencoder, 24 stratified angles, diameter normalisation, bootstrap scale at alpha=0.05).
Run from the repository root (TensorFlow environment):
    python experiments/kappa_coil.py            # encoder depths 1 and 5, 5 seeds
Writes kappa_coil.json and prints one summary line per depth."""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ltep.pipeline as pl
from ltep.datasets import coil100 as base
import experiments.coil100 as ex
from kappa_lib import adjacency_from_tree, kappa_per_layer

DEPTHS, SEEDS, EPOCHS, ANGLES = (1, 5), range(5), 200, 24
if __name__ == "__main__":
    pl.set_alpha(0.05)
    X, obj, ang = base.load_coil100(n_objects=20, img_size=ex.IMG_SIZE)
    X, obj, ang = ex.select_top_loop_objects(X, obj, ang, 5)
    keep = ex.subsample_by_angle(obj, ang, ANGLES)
    out = []
    for d in DEPTHS:
        for s in SEEDS:
            model = ex.build_mlp_autoencoder(enc_depth=d, width=256, bottleneck_dim=32, seed=s)
            model.fit(X, X, epochs=EPOCHS, batch_size=32, verbose=0)
            names = ex.encoder_layer_names(d)
            reps = base.head_representations(model, X, names)
            for o in np.unique(obj):
                m = (obj == o) & keep
                Q = [base.diameter_normalize(R[m]) for R in reps]
                er = pl.select_epsilon(Q, use_bootstrap=True, n_boot=pl.N_BOOT,
                                       exclude_output=False, rng=ex.SEED)
                eps = er["epsilons_H1"]
                mp = pl.mlp_persistence(Q, eps, augment_output=False, exclude_output=False)
                A = [adjacency_from_tree(t, int(m.sum())) for t in mp["pullback_trees"]]
                rows = kappa_per_layer(A, names)
                h1 = [[float(a), float(b)] for a, b in mp["mlp_intervals_by_dim"][1]]
                out.append(dict(depth=d, seed=s, obj=int(o), rows=rows, h1_bars=h1,
                                h1_tier=[p.get("h1_tier") for p in er["per_layer"]]))
                print(f"  d={d} seed {s} obj {int(o)}: "
                      + " ".join(f"{r['layer']}:{r['b1K']}/{r['b1M']}" for r in rows)
                      + f"   (beta1(K)/beta1(M));  H1 bars {h1}", flush=True)
    json.dump(out, open("kappa_coil.json", "w"))
    for d in DEPTHS:
        cells = [r for o in out if o["depth"] == d for r in o["rows"]]
        runs = [o for o in out if o["depth"] == d]
        print(f"SUMMARY COIL d={d}: cells {len(cells)} | loop in the nerve (beta1(M)>=1): "
              f"{sum((r['b1M'] or 0) >= 1 for r in cells)} | kappa=0: {sum(r['kappa'] == 0 for r in cells)} | "
              f"beta0(K)=beta0(M): {sum(r['b0K'] == r['b0M'] for r in cells)} | "
              f"runs with the loop in the nerve at every layer: "
              f"{sum(all((r['b1M'] or 0) >= 1 for r in o['rows']) for o in runs)}/{len(runs)}", flush=True)
