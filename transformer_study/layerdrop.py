"""Retrain-free sublayer removal and its evaluation (task accuracy, held-out perplexity).

A dropped sublayer contributes zero to the residual stream (h <- h + 0). Selection rules:
  topology : the inert nodes of each collapsible block (all but the first), from read_tower
  random   : k uniformly random droppable sublayers
  cka      : k sublayers with HIGHEST linear CKA to their predecessor (most redundant)
  angular  : k sublayers with SMALLEST per-sublayer input/output angular distance
  angular_block : the CONTIGUOUS block of k sublayers with smallest angular distance between the
             block's input and output residuals (Gromov et al. 2024, their actual criterion)
`cka` is the matched-depth CKA rule of the cardio baseline (highest linear CKA to the
predecessor first).
"""
import math, numpy as np, torch
from datasets import load_dataset
from extract import layer_modules, verbaliser_ids


def _parse(node):
    kind, l = node.split("_"); return kind, int(l) - 1


class SublayerDropper:
    def __init__(self, model):
        self.layers, self.attn_name, self.mlp_name = layer_modules(model)
        self.handles = []

    def drop(self, nodes):
        self.restore()
        for n in nodes:
            kind, l = _parse(n)
            mods = ([getattr(self.layers[l], self.attn_name), getattr(self.layers[l], self.mlp_name)]
                    if kind == "layer" else
                    [getattr(self.layers[l], self.attn_name if kind == "attn" else self.mlp_name)])
            for mod in mods:
                self.handles.append(mod.register_forward_hook(self._zero))

    @staticmethod
    def _zero(mod, args, out):
        if isinstance(out, tuple):
            return (torch.zeros_like(out[0]),) + tuple(out[1:])
        return torch.zeros_like(out)

    def restore(self):
        for h in self.handles: h.remove()
        self.handles = []


def droppable(nodes):
    return [n for n in nodes if n not in ("embed", "out") and n.split("_")[0] in ("attn", "mlp", "layer")]


@torch.no_grad()
def task_accuracy(cfg, tok, model, prompts, labels, verb_pair):
    neg_id, pos_id = verbaliser_ids(tok, verb_pair)
    preds = []
    for b in range(0, len(prompts), cfg.batch_size):
        enc = tok(prompts[b:b + cfg.batch_size], return_tensors="pt", padding=True,
                  truncation=True, max_length=cfg.max_length).to(cfg.device)
        last = enc["attention_mask"].sum(1) - 1
        lg = model(**enc).logits[torch.arange(enc["input_ids"].shape[0]), last]
        preds.append((lg[:, pos_id] > lg[:, neg_id]).cpu().numpy())
    return float((np.concatenate(preds).astype(int) == labels).mean())


@torch.no_grad()
def perplexity(cfg, tok, model, ctx=1024):
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok("\n\n".join(ds["text"]), return_tensors="pt")["input_ids"][0][: cfg.ppl_tokens]
    nll, n = 0.0, 0
    for s in range(0, len(ids) - 1, ctx):
        chunk = ids[s:s + ctx + 1].unsqueeze(0).to(cfg.device)
        out = model(chunk[:, :-1])
        logp = torch.log_softmax(out.logits.float(), -1)
        tgt = chunk[:, 1:]
        nll += -logp.gather(2, tgt.unsqueeze(-1)).sum().item(); n += tgt.numel()
    return float(math.exp(nll / n))


def angular_block(k, names, X_raw):
    """Contiguous block of k droppable nodes minimising mean angular distance between the residual
    entering the block (node s) and leaving it (node s+k). Hidden nodes only."""
    import numpy as np
    H = len(names) - 1
    best, best_nodes = np.inf, []
    for s_ in range(0, H - k):
        block = names[s_ + 1: s_ + k + 1]
        if any(n not in droppable(names) for n in block):
            continue
        A, B = X_raw[s_], X_raw[s_ + k]
        cos = np.sum(A * B, 1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-12)
        d = float(np.mean(np.arccos(np.clip(cos, -1, 1))) / np.pi)
        if d < best:
            best, best_nodes = d, block
    return best_nodes


def selections(k, names, inert_nodes, desc, rng, n_random, order=None, X_raw=None):
    """Matched-depth selections of exactly k droppable sublayers.
    `order` (optional) is the topological removal order for k != R: inert nodes sorted by the
    smallest beta_0 drop of their stage... we use the simplest defensible rule: later inert nodes first
    (deeper stages are where the paper's ResNet reading found the redundancy)."""
    cand = droppable(names)
    topo = droppable(inert_nodes)
    if k != len(topo):
        topo = (topo[::-1][:k] if order is None else order[:k])
    out = {"topology": topo}
    # scores indexed by node name
    cka = {n: v for n, v in zip(desc["node"], desc["cka_prev"]) if n in cand}
    ang = {n: v for n, v in zip(desc["node"], desc["angular"]) if n in cand}
    out["cka"] = sorted(cka, key=lambda n: -np.nan_to_num(cka[n], nan=-1))[:k]
    out["angular"] = sorted(ang, key=lambda n: np.nan_to_num(ang[n], nan=1e9))[:k]
    if X_raw is not None:
        out["angular_block"] = angular_block(k, names, X_raw)
    for r in range(n_random):
        out[f"random_{r}"] = list(rng.choice(cand, size=k, replace=False))
    return out


def evaluate_selections(cfg, tok, model, sels, prompts, labels, verb_pair, with_ppl=True, base=True):
    dropper = SublayerDropper(model)
    rows = []
    if base:
        base_acc = task_accuracy(cfg, tok, model, prompts, labels, verb_pair)
        base_ppl = perplexity(cfg, tok, model) if with_ppl else float("nan")
        rows.append(dict(rule="none", k=0, acc=base_acc, ppl=base_ppl, nodes=[]))
    for rule, nodes in sels.items():
        nodes = [str(n) for n in nodes]
        dropper.drop(nodes)
        acc = task_accuracy(cfg, tok, model, prompts, labels, verb_pair)
        ppl = perplexity(cfg, tok, model) if with_ppl else float("nan")
        dropper.restore()
        rows.append(dict(rule=rule, k=len(nodes), acc=acc, ppl=ppl, nodes=nodes))
    return rows
