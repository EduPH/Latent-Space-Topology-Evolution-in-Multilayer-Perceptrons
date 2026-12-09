"""Patch-token extraction for the cross-layer reading of ViT patch groups.
Records a stratified subsample of patch tokens after the embedding and after every block,
together with the pixel patch (for thumbnails), the image index/class and the patch position.
    python extract_patches.py --n-images 300 --n-patches 2000 --out patches_vitB.npz
"""
import argparse, numpy as np, torch
from extract_vit import load_vit, load_cifar, vit_layers
from config import Config

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=Config.vit_model); ap.add_argument("--n-images", type=int, default=300)
ap.add_argument("--n-patches", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="patches_vitB.npz"); ap.add_argument("--device", default="cuda")
a = ap.parse_args()
cfg = Config(); cfg.model_name = a.model; cfg.device = a.device; cfg.batch_size = 16
proc, model = load_vit(cfg)
imgs, labels = load_cifar(a.n_images, a.seed)
layers, _, _ = vit_layers(model); L = len(layers)
store = {l: [] for l in range(L + 1)}               # 0 = after embedding, l = after block l

def pre0(mod, args, kwargs):
    h = args[0] if args else kwargs["hidden_states"]; store[0].append(h[:, 1:].detach().float().cpu())
handles = [layers[0].register_forward_pre_hook(pre0, with_kwargs=True)]
for l, layer in enumerate(layers):
    handles.append(layer.register_forward_hook(lambda m, a_, o, l=l: store[l + 1].append((o[0] if isinstance(o, tuple) else o)[:, 1:].detach().float().cpu())))

pix = []
with torch.no_grad():
    for b in range(0, len(imgs), cfg.batch_size):
        enc = proc(images=imgs[b:b + cfg.batch_size], return_tensors="pt")
        pix.append(enc["pixel_values"]); model(**enc.to(cfg.device))
for h in handles: h.remove()
pix = torch.cat(pix)                                  # (n_img, 3, 224, 224)
tok = {l: torch.cat(v) for l, v in store.items()}     # (n_img, 196, d)
n_img, P, dim = tok[0].shape; side = int(P ** 0.5); ps = pix.shape[-1] // side
# stratified subsample of (image, position) pairs
rng = np.random.default_rng(a.seed)
pairs = np.array([(i, p) for i in range(n_img) for p in range(P)])
sel = pairs[rng.choice(len(pairs), size=min(a.n_patches, len(pairs)), replace=False)]
patches = np.stack([pix[i, :, (p // side) * ps:(p // side + 1) * ps, (p % side) * ps:(p % side + 1) * ps].numpy() for i, p in sel])
out = {f"X{l}": np.stack([tok[l][i, p].numpy() for i, p in sel]).astype(np.float32) for l in range(L + 1)}
np.savez_compressed(a.out, names=np.array(["embed"] + [f"block_{l}" for l in range(1, L + 1)]),
                    img_idx=sel[:, 0], pos=sel[:, 1], labels=labels[sel[:, 0]], patches=patches.astype(np.float16),
                    mean=np.array(proc.image_mean), std=np.array(proc.image_std), **out)
print("saved", a.out, {k: v.shape for k, v in out.items() if k in ("X0", "X12")}, "patches", patches.shape)
