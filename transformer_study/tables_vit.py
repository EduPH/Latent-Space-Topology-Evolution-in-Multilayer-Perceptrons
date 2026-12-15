"""Numbers of the paper's Vision Transformer tables, recomputed from the saved readings.

    python tables_vit.py                            # reads server_results/
    python tables_vit.py --root server_results_r2   # reruns first, server_results/ for the rest

No model and no recomputation of the tower: every quantity is read from the saved
subsample_*.json (beta_0 of the clamped tower per node, scale tiers, band info),
descriptors_*.csv (linear probe) and layerdrop_*.csv (accuracies) of server_results/.

Conventions (paper, supplement 'Vision Transformers'):
  * the input token ("embed") is constant across images and is not a node. Runs made before
    this convention still store it as node 0. Under the clamp its edge set equals that of
    attn_1, so for a stride-1 reading it is simply dropped, and in a strided reading it stands
    for attn_1 (the stride-2 reading is attn_1, mlp_1, ..., mlp_12, out: 14 nodes);
  * a transition is active iff beta_0 drops; R = (#nodes - 1) - #active, collapsed depth =
    #active + 1 (Definition 'Stages and collapsible blocks');
  * "noise": sub-layers read at tier 1 although n_sig > N/4 (the unguarded rule only);
  * "probe>=0.95": first node whose linear probe, averaged over subsamples, reaches 0.95;
  * removal table: the topological entry at k averages the subsamples with R >= k (their
    selection is the k latest inert sub-layers); baselines average all five subsamples.
"""
import os, glob, json, ast
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
B = "aaraki_vit-base-patch16-224-in21k-finetuned-cifar10"
S = "MF21377197_vit-small-patch16-224-finetuned-Cifar10"
ROWS = [("ViT-B/16", 200, "original", "results_vit_orig", B),
        ("ViT-B/16", 200, "guarded", "results_vit_guarded", B),
        ("ViT-B/16", 500, "guarded", "results_vitB_n500", B),
        ("ViT-B/16", 500, "guarded, stride 2", "results_vitB_n500_s2", B),
        ("ViT-S/16", 200, "original", "results_vitS_orig", S),
        ("ViT-S/16", 200, "guarded", "results_vitS_guarded", S),
        ("ViT-S/16", 500, "guarded", "results_vitS_n500", S)]
DROP = [("ViT-B", 200, "results_vit_guarded", B), ("ViT-B", 500, "results_vitB_n500", B),
        ("ViT-S", 200, "results_vitS_guarded", S), ("ViT-S", 500, "results_vitS_n500", S)]


ROOTS = ["server_results"]


def run_dir(run, model):
    for root in ROOTS:                       # first root that holds this run wins
        d = os.path.join(HERE, root, run, model, "cifar10")
        if glob.glob(os.path.join(d, "subsample_*.json")):
            return d
    raise FileNotFoundError(f"{run}/{model} in {ROOTS}")


def reading(r):
    """Embed-free reading of one saved subsample: names, beta_0, tiers, band info."""
    names, b0 = list(r["names"]), list(r["betti0"])
    tiers, band = list(r["tiers"]), list(r["band"])
    if names[0] == "embed":
        all_names = r.get("all_names", names)
        read_idx = r.get("read_idx") or list(range(len(names)))
        strided = len(read_idx) < len(all_names)
        if strided:                                  # embed stands for attn_1 (same edge set)
            names[0] = "attn_1"
        else:                                        # stride 1: drop the constant node
            names, b0, tiers, band = names[1:], b0[1:], tiers[1:], band[1:]
    active = [i for i in range(1, len(b0)) if b0[i] < b0[i - 1]]
    stages, cur = [], [0]
    for i in range(1, len(b0)):
        if i in active:
            stages.append(cur); cur = [i]
        else:
            cur.append(i)
    stages.append(cur)
    last = len(b0) - 1          # a block ending at the output is represented by the output
    inert = [names[n] for s in stages if len(s) >= 2 for n in (s[:-1] if s[-1] == last else s[1:])]
    R = (len(b0) - 1) - len(active)
    return dict(names=names, b0=b0, tiers=tiers, band=band, active=active, R=R,
                collapsed=len(active) + 1, inert=[n for n in inert if n != "out"])


def load(run, model):
    d = run_dir(run, model)
    reads = []
    for f in sorted(glob.glob(os.path.join(d, "subsample_*.json"))):
        rd = reading(json.load(open(f))); rd["sub"] = os.path.basename(f); reads.append(rd)
    desc = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, "descriptors_*.csv")))]
    drops = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, "layerdrop_*.csv")))]
    return reads, desc, drops


def noise_count(rd, N):
    return sum(1 for t, b in zip(rd["tiers"], rd["band"]) if t == 1 and b.get("n_sig", 0) > N / 4)


def probe_first(desc, thr=0.95):
    df = pd.concat(desc).groupby("node", sort=False)["probe"].mean()
    df = df[[n for n in df.index if n not in ("embed",)]]
    hit = [n for n, v in df.items() if v >= thr]
    return hit[0] if hit else "---"


def table_vit():
    print("Table vit: R and collapsed depth (mean +- std over subsamples)")
    print(f"{'model':<9}{'N':>5}  {'rule':<18}{'R':>12}{'collapsed':>14}{'nodes':>7}{'noise':>8}  probe>=0.95")
    for model, N, rule, run, mdir in ROWS:
        reads, desc, _ = load(run, mdir)
        R = np.array([r["R"] for r in reads]); C = np.array([r["collapsed"] for r in reads])
        nz = [noise_count(r, N) for r in reads]
        nz_s = f"{min(nz)}-{max(nz)}" if max(nz) > 0 else "0"
        pr = probe_first(desc) if "stride" not in rule else "---"
        print(f"{model:<9}{N:>5}  {rule:<18}{R.mean():>6.1f}+-{R.std():<4.1f}{C.mean():>8.1f}+-{C.std():<4.1f}"
              f"{len(reads[0]['b0']):>7}{nz_s:>8}  {pr}   (R per subsample {R.tolist()})")


def table_drop(ks=(2, 4, 6, 8)):
    """Entries whose saved selection differs from the current inert set (a block ending at the
    output, which earlier runs represented by its first node) are listed as stale: they need
    `run.py` again (same seeds, so same subsamples and scales) to evaluate the new selection."""
    stale = []
    print("\nTable vit_drop: top-1 accuracy after removing k sub-layers (no retraining)")
    print(f"{'model, N':<12}{'k':>3}{'topo.':>9}{'(n)':>5}{'CKA':>8}{'ang.':>8}{'ang.blk':>9}{'rand.':>8}")
    for model, N, run, mdir in DROP:
        reads, _, drops = load(run, mdir)
        base = np.mean([d[d.rule == "none"].acc.iloc[0] for d in drops])
        for k in ks:
            topo = []
            for rd, d in zip(reads, drops):
                if rd["R"] < k:
                    continue
                row = d[(d.rule == "topology") & (d.k == k)]
                if not len(row):
                    stale.append((model, N, k, rd["sub"], None, rd["inert"][::-1][:k]))
                    continue
                nodes = ast.literal_eval(row.nodes.iloc[0])
                want = rd["inert"][::-1][:k]                       # latest first
                if sorted(nodes) != sorted(want):
                    stale.append((model, N, k, rd["sub"], nodes, want))
                    continue
                topo.append(row.acc.iloc[0])
            def mean_rule(rule):
                v = [d[(d.rule.str.startswith(rule)) & (d.k == k)].acc.mean() for d in drops]
                v = [x for x in v if np.isfinite(x)]
                return np.mean(v) if v else float("nan")
            t = f"{np.mean(topo):.3f}" if topo else "---"
            print(f"{model + ', ' + str(N):<12}{k:>3}{t:>9}{len(topo):>5}{mean_rule('cka'):>8.3f}"
                  f"{np.mean([d[(d.rule == 'angular') & (d.k == k)].acc.mean() for d in drops]):>8.3f}"
                  f"{mean_rule('angular_block'):>9.3f}{mean_rule('random'):>8.3f}")
        print(f"{'':<12}full model accuracy {base:.3f}")
    if stale:
        print(f"\n{len(stale)} topological entries need re-evaluation (saved selection != current inert set):")
        for m, N, k, sub, have, want in stale:
            print(f"  {m}, N={N}, k={k}, {sub}: saved {have} -> current {want}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", action="append", default=[],
                    help="results folder (relative to transformer_study/) searched before server_results/")
    a = ap.parse_args()
    ROOTS[:0] = a.root
    for model, N, rule, run, mdir in ROWS:
        print(f"  {run:<22} <- {os.path.relpath(run_dir(run, mdir), HERE)}")
    table_vit()
    table_drop()
