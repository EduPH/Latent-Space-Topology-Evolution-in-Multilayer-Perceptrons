"""Residual-stream extraction at (sub)layer granularity, last-token rows.

Tower nodes (granularity="sublayer"):
    X_0 = embeddings (residual stream entering layer 1)
    X_{2l-1} = residual after the attention sublayer of layer l   (h + attn(h))
    X_{2l}   = residual after the MLP sublayer of layer l         (layer output)
    X_{m+1}  = scalar logit difference  ell(pos) - ell(neg)       (n_{m+1} = 1)
Rows are indexed by example (consistent row order), as in Notation 'Shared vertex set'.

Supported families: Qwen2/Llama-style (model.model.layers[i].self_attn / .mlp) and
GPT-2 (model.transformer.h[i].attn / .mlp). Both are sequential pre-norm, so
"after attention" is a genuine intermediate of the residual stream. Parallel-residual
models (Pythia/GPT-NeoX) have no such intermediate: use granularity="layer" for them.
"""
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from config import TASKS


def load_model(cfg):
    dtype = getattr(torch, cfg.dtype)
    if cfg.device == "cuda" and not torch.cuda.is_available():
        cfg.device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"[device] CUDA unavailable, using {cfg.device}")
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, dtype=dtype).to(cfg.device).eval()
    return tok, model


def layer_modules(model):
    """Return (layers, attn_name, mlp_name) for the supported families."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers, "self_attn", "mlp"
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h, "attn", "mlp"
    raise ValueError("unsupported architecture; add its module names to layer_modules()")


def is_parallel_residual(model):
    return "gpt_neox" in type(model).__name__.lower() or getattr(model.config, "use_parallel_residual", False)


def load_task(name, n, seed):
    spec = TASKS[name]
    ds = load_dataset(*spec["load"], split=spec["split"])
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(ds))[: min(n, len(ds))]
    ds = ds.select(idx.tolist())
    prompts = [spec["prompt"](ex) for ex in ds]
    labels = np.array([int(bool(ex[spec["label"]])) for ex in ds])
    return prompts, labels, spec["verbaliser"]


def verbaliser_ids(tok, pair):
    ids = [tok.encode(w, add_special_tokens=False) for w in pair]
    assert all(len(i) >= 1 for i in ids)
    return ids[0][0], ids[1][0]     # first sub-token of each verbaliser word


class ResidualRecorder:
    """Forward hooks that record last-token residuals at every sublayer."""

    def __init__(self, model, granularity):
        self.layers, self.attn_name, self.mlp_name = layer_modules(model)
        self.granularity = granularity
        if granularity == "sublayer" and is_parallel_residual(model):
            raise ValueError("parallel-residual model: 'after attention' is not an intermediate; use granularity='layer'")
        self.handles, self.store, self.last_idx = [], {}, None
        for l, layer in enumerate(self.layers):
            self.handles.append(layer.register_forward_pre_hook(self._pre(l), with_kwargs=True))
            if granularity == "sublayer":
                self.handles.append(getattr(layer, self.attn_name).register_forward_hook(self._attn(l)))
            self.handles.append(layer.register_forward_hook(self._post(l)))

    def _gather(self, h):
        return h[torch.arange(h.shape[0], device=h.device), self.last_idx].detach().float().cpu().numpy()

    def _pre(self, l):
        def hook(mod, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            self._h_in = h
            if l == 0:
                # X_0: mean token embedding of the prompt (a function of the input text). The last-token
                # embedding alone is constant across examples (same final token, RoPE adds no position).
                m = self.mask.unsqueeze(-1).to(h.dtype)
                self.store["embed"] = ((h * m).sum(1) / m.sum(1)).detach().float().cpu().numpy()
        return hook

    def _attn(self, l):
        def hook(mod, args, out):
            a = out[0] if isinstance(out, tuple) else out
            self.store[f"attn_{l+1}"] = self._gather(self._h_in + a)
        return hook

    def _post(self, l):
        def hook(mod, args, out):
            h = out[0] if isinstance(out, tuple) else out
            self.store[f"mlp_{l+1}" if self.granularity == "sublayer" else f"layer_{l+1}"] = self._gather(h)
        return hook

    def node_names(self):
        L = len(self.layers)
        if self.granularity == "sublayer":
            return ["embed"] + [n for l in range(1, L + 1) for n in (f"attn_{l}", f"mlp_{l}")]
        return ["embed"] + [f"layer_{l}" for l in range(1, L + 1)]

    def remove(self):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def extract(cfg, tok, model, prompts, verb_pair):
    rec = ResidualRecorder(model, cfg.granularity)
    names = rec.node_names()
    neg_id, pos_id = verbaliser_ids(tok, verb_pair)
    clouds = {n: [] for n in names}
    logit_diff = []
    for b in range(0, len(prompts), cfg.batch_size):
        enc = tok(prompts[b:b + cfg.batch_size], return_tensors="pt", padding=True,
                  truncation=True, max_length=cfg.max_length).to(cfg.device)
        rec.last_idx = enc["attention_mask"].sum(1) - 1
        rec.mask = enc["attention_mask"]
        out = model(**enc)
        lg = out.logits[torch.arange(enc["input_ids"].shape[0]), rec.last_idx]
        logit_diff.append((lg[:, pos_id] - lg[:, neg_id]).float().cpu().numpy())
        for n in names:
            clouds[n].append(rec.store[n])
    rec.remove()
    X = [np.concatenate(clouds[n]) for n in names]
    y = np.concatenate(logit_diff)
    X.append(y[:, None])                      # X_{m+1}: scalar output node
    return names + ["out"], X, y
