"""ViT extraction: CLS-token residual after every attention / MLP sublayer, logits as the output node.
Mirrors the ResNet study (pooled block features -> here the CLS token; multi-class logits as X_{m+1},
VR at the output's own scale, no class clamp = augment_output=False in the original code).
HF ViTForImageClassification: layer l = vit.encoder.layer[l] with .attention (pre-residual output,
tuple[0]) and .output (ViTOutput: dense(mlp_hidden) + residual)."""
import numpy as np, torch
from transformers import AutoImageProcessor, ViTForImageClassification
from datasets import load_dataset


def load_vit(cfg):
    proc = AutoImageProcessor.from_pretrained(cfg.model_name)
    model = ViTForImageClassification.from_pretrained(cfg.model_name).to(cfg.device).eval()
    return proc, model


def load_cifar(n, seed, split="test"):
    ds = load_dataset("uoft-cs/cifar10", split=split)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(ds))[:n]
    ds = ds.select(idx.tolist())
    imgs = [ex["img"].convert("RGB") for ex in ds]
    labels = np.array([int(ex["label"]) for ex in ds])
    return imgs, labels


def vit_layers(model):
    """Find the encoder layer stack and the names of its attention / MLP-output submodules,
    whatever the transformers version calls them."""
    import torch.nn as nn
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > 1:
            child_names = [n for n, _ in mod[0].named_children()]
            attn = next((n for n in child_names if "attention" in n or n == "attn"), None)
            out = next((n for n in child_names if n in ("output", "mlp")), None)
            if attn and out:
                return mod, attn, out
    raise ValueError("ViT layer stack not found; module names: " + ", ".join(n for n, _ in model.named_modules())[:2000])


class ViTRecorder:
    def __init__(self, model, granularity="sublayer"):
        self.layers, self.attn_name, self.out_name = vit_layers(model)
        self.granularity = granularity
        self.handles, self.store = [], {}
        for l, layer in enumerate(self.layers):
            self.handles.append(layer.register_forward_pre_hook(self._pre(l), with_kwargs=True))
            if granularity == "sublayer":
                self.handles.append(getattr(layer, self.attn_name).register_forward_hook(self._attn(l)))
            self.handles.append(layer.register_forward_hook(self._post(l)))

    @staticmethod
    def _cls(h):
        return h[:, 0].detach().float().cpu().numpy()

    def _pre(self, l):
        def hook(mod, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            self._h_in = h
            if l == 0:
                self.store["embed"] = self._cls(h)
        return hook

    def _attn(self, l):
        def hook(mod, args, out):
            a = out[0] if isinstance(out, tuple) else out
            self.store[f"attn_{l+1}"] = self._cls(self._h_in + a)
        return hook

    def _post(self, l):
        def hook(mod, args, out):
            h = out[0] if isinstance(out, tuple) else out
            self.store[f"mlp_{l+1}" if self.granularity == "sublayer" else f"layer_{l+1}"] = self._cls(h)
        return hook

    def node_names(self):
        L = len(self.layers)
        if self.granularity == "sublayer":
            return ["embed"] + [n for l in range(1, L + 1) for n in (f"attn_{l}", f"mlp_{l}")]
        return ["embed"] + [f"layer_{l}" for l in range(1, L + 1)]

    def remove(self):
        for h in self.handles: h.remove()


@torch.no_grad()
def extract_vit(cfg, proc, model, imgs):
    rec = ViTRecorder(model, cfg.granularity)
    names = rec.node_names()
    clouds = {n: [] for n in names}; logits = []
    for b in range(0, len(imgs), cfg.batch_size):
        enc = proc(images=imgs[b:b + cfg.batch_size], return_tensors="pt").to(cfg.device)
        out = model(**enc)
        logits.append(out.logits.float().cpu().numpy())
        for n in names: clouds[n].append(rec.store[n])
    rec.remove()
    X = [np.concatenate(clouds[n]) for n in names]
    lg = np.concatenate(logits)
    X.append(lg.astype(np.float64))
    return names + ["out"], X, lg


class ViTSublayerDropper:
    """Zero a sublayer's residual contribution: attention -> zeros; MLP -> ViTOutput returns its residual input."""
    def __init__(self, model):
        self.layers, self.attn_name, self.out_name = vit_layers(model); self.handles = []

    def drop(self, nodes):
        self.restore()
        for n in nodes:
            kind, l = n.split("_"); l = int(l) - 1
            kinds = ("attn", "mlp") if kind == "layer" else (kind,)
            for k in kinds:
                if k == "attn":
                    self.handles.append(getattr(self.layers[l], self.attn_name).register_forward_hook(
                        lambda m, a, o: (torch.zeros_like(o[0]),) + tuple(o[1:]) if isinstance(o, tuple) else torch.zeros_like(o)))
                else:
                    self.handles.append(getattr(self.layers[l], self.out_name).register_forward_hook(
                        self._drop_mlp))

    @staticmethod
    def _drop_mlp(mod, args, out):
        # ViTOutput.forward(hidden_states, input_tensor) returns dense(hidden)+input_tensor: return the residual
        # alone. If the module has no residual argument (a plain MLP returning its delta), return zeros.
        if len(args) >= 2:
            return args[1]
        return torch.zeros_like(out)

    def restore(self):
        for h in self.handles: h.remove()
        self.handles = []


@torch.no_grad()
def vit_accuracy(cfg, proc, model, imgs, labels):
    preds = []
    for b in range(0, len(imgs), cfg.batch_size):
        enc = proc(images=imgs[b:b + cfg.batch_size], return_tensors="pt").to(cfg.device)
        preds.append(model(**enc).logits.argmax(-1).cpu().numpy())
    return float((np.concatenate(preds) == labels).mean())
