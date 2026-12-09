"""Cost of the full (H0+H1) scale band against the H0-edge band on one ResNet-56 subsample.
Run from the repository root (PyTorch environment; the full band takes about an hour):
    python experiments/time_fullband.py 56"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import ltep.pipeline as pl
from ltep.datasets.resnet_features import cifar_subsample, extract_block_features

depth = int(sys.argv[1]) if len(sys.argv) > 1 else 56
m = torch.hub.load("chenyaofo/pytorch-cifar-models", f"cifar10_resnet{depth}", pretrained=True, trust_repo=True); m.eval()
imgs, _ = cifar_subsample(20, seed=0)
reps, _ = extract_block_features(m, imgs)
lat = pl.preprocess_latents(reps, "pca", n_components=10, normalize="global")
for name, dim in (("H0-edge band", 0), ("full band (H0+H1)", 1)):
    t = time.perf_counter()
    pl.select_epsilon(lat, use_bootstrap=True, max_hom_dim=dim, n_boot=pl.N_BOOT, rng=0)
    print(f"ResNet-{depth} {name}: {time.perf_counter() - t:.1f} s", flush=True)
