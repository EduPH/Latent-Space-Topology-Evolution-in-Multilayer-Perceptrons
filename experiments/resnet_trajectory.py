"""ResNet trajectory-flow figure (guarded scale rule).
Run from the repository root (PyTorch environment):  python experiments/resnet_trajectory.py 56 0
Same pipeline as the family runner ltep/datasets/resnet.py (GAP block features, PCA-10 + global RMS, bootstrap
ladder, clamped layer-wise tower); communities are the components of that tower, coloured
by dominant class."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib; matplotlib.use("Agg")
from ltep.datasets.resnet import load_model, PCA_K, NORMALIZE, PER_CLASS
from ltep.datasets.resnet_features import extract_block_features, cifar_subsample
import ltep.pipeline as pl
from ltep import plots

depth = int(sys.argv[1]) if len(sys.argv) > 1 else 56
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
print("ladder:", os.environ.get("LTEP_LADDER", "guarded (default)"))
model = load_model(depth)
imgs, y = cifar_subsample(PER_CLASS, seed=seed)
reps, names = extract_block_features(model, imgs)
lat = pl.preprocess_latents(reps, "pca", n_components=PCA_K, normalize=NORMALIZE)
eps_res = pl.select_epsilon(lat, use_bootstrap=True, n_boot=pl.N_BOOT, rng=seed, max_hom_dim=0)
conv = pl.convergence_depth(lat, eps_res["epsilons_H0"], significance=False,
                            augment_output=False, rng=seed)
red = pl.collapsible_blocks({0: conv["per_dim"][0]}, conv["n_layers"])
d_star = max(red["active_transitions"], default=None)
print("noise-level flags:", [int(bool(p.get("h0_noise_level"))) for p in eps_res["per_layer"]])
print(f"R={red['redundancy']} collapsed depth={red['collapsed_depth']} d*={d_star}")
out = f"resnet{depth}_trajectory_pca_guarded_s{seed}.png"
kw = dict(labels=y, layer_names=names, d_star=d_star, path=out, augment_output=False)
if "pullback_trees" in conv:
    kw["trees"] = conv["pullback_trees"]
plots.plot_trajectory_flow(lat, eps_res, **kw)
print("saved", out)
