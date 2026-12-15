"""Orchestration: per task, per input subsample -> tower reading, descriptors, layer-drop.

    python run.py                      # full study with config.py
    python run.py --tasks sst2 --n 500 --subsamples 1 --no-ppl   # smoke test

Outputs (results/<model>/<task>/):
    subsample_<s>.json   tower reading (eps, tiers, beta_0, barcode, stages, R, attribution)
    descriptors_<s>.csv  per-node probe / margin / CKA / angular
    layerdrop_<s>.csv    accuracy & perplexity per selection rule
    summary.json         means ± std over subsamples
    fig_depth_axis.png   stages + probe/margin/CKA on one depth axis; attribution bar
"""
import argparse, json, os, time, numpy as np, pandas as pd
from config import Config
from extract import load_model, load_task, extract
from extract_vit import load_vit, load_cifar, extract_vit, ViTSublayerDropper, vit_accuracy
from topology import preprocess, select_scale_h0, output_relation, layerwise_tower, mlp_persistence_h0, read_tower, betti0_unclamped, edge_survival, select_scale_h0_guarded
from baselines import per_node_descriptors
from layerdrop import selections, evaluate_selections, droppable
import plots


def run_task(cfg, tok, model, task, with_ppl=True):
    out = os.path.join(cfg.out_dir, cfg.model_name.replace("/", "_"), task)
    vit = cfg.arch == "vit"
    os.makedirs(out, exist_ok=True)
    cfg.dump(os.path.join(out, "config.json"))
    readings, drops = [], []
    for s in range(cfg.n_subsamples):
        rng = np.random.default_rng(cfg.seed + s)
        if vit:
            prompts, labels = load_cifar(cfg.n_examples, cfg.seed + s); verb = None
            names, X_raw, y = extract_vit(cfg, tok, model, prompts)        # tok = image processor
        else:
            prompts, labels, verb = load_task(task, cfg.n_examples, cfg.seed + s)
            names, X_raw, y = extract(cfg, tok, model, prompts, verb)
        if getattr(cfg, "save_raw", False):
            np.savez_compressed(os.path.join(out, f"raw_{s}.npz"), names=np.array(names), y=y, labels=labels,
                                **{f"X{i}": X.astype(np.float32) for i, X in enumerate(X_raw)})
        X, _ = preprocess(X_raw, cfg)
        # --- scale per node (degree 0), tier flagged
        eps, tiers, infos = [], [], []
        t_band = time.perf_counter()
        for Xi in X:
            sel = select_scale_h0_guarded if getattr(cfg, "ladder", "guarded") == "guarded" else select_scale_h0
            e, t, info = sel(Xi, cfg.alpha, cfg.n_bootstrap, rng)
            eps.append(e); tiers.append(t); infos.append(info)
        t_band = time.perf_counter() - t_band
        E_out, cls = output_relation(y, labels, cfg.output_cover)
        t_pers = time.perf_counter()
        E = layerwise_tower(X, eps, E_out, clamp=cfg.clamp)
        stride = getattr(cfg, "read_stride", 1)
        # The input token of a ViT ("embed") is the same vector for every image, so it is not a
        # node of the tower (paper, supplement: 25 representations). It is still extracted and
        # given a scale above, so the bootstrap draws are those of the earlier runs; under the
        # clamp its edge set equals that of attn_1, so dropping it removes exactly the always-
        # inert transition embed -> attn_1. The LM extractor's embed node (mean token embedding)
        # is not constant and is kept.
        start = 1 if (vit and names[0] == "embed") else 0
        if stride > 1:
            # composed tower (paper, Sec. combinatorial): every layer still constrains the edges,
            # the tower is READ at a strided subset of nodes (first node, every stride-th, out);
            # for the ViT at stride 2 this is attn_1, mlp_1, ..., mlp_12, out (14 nodes)
            idx = sorted(set([start] + [i for i in range(0, len(E) - 1, stride) if i > start]
                             + [len(E) - 1]))
        else:
            idx = list(range(start, len(E)))
        E_read, names_read = [E[i] for i in idx], [names[i] for i in idx]
        X_read, eps_read = [X[i] for i in idx], [eps[i] for i in idx]
        reading = read_tower(E_read, names_read)
        reading["read_idx"] = idx
        reading["time_band_s"] = t_band
        reading["time_persistence_s"] = time.perf_counter() - t_pers
        reading.update(names=names_read, all_names=names, eps=eps_read, tiers=[tiers[i] for i in idx],
                       band=[infos[i] for i in idx], betti0_unclamped=betti0_unclamped(X_read, eps_read),
                       edge_survival=edge_survival(X_read, eps_read, E_read),
                       barcode=mlp_persistence_h0(E_read),
                       zero_shot_acc=float(((y.argmax(1) if y.ndim == 2 and y.shape[1] > 1 else (y > 0).astype(int)) == labels).mean()))
        json.dump(reading, open(os.path.join(out, f"subsample_{s}.json"), "w"), indent=1, default=float)
        # --- established descriptors on the same axis
        desc = per_node_descriptors(X_raw, X, names, labels, cfg)
        pd.DataFrame(desc).to_csv(os.path.join(out, f"descriptors_{s}.csv"), index=False)
        # --- retrain-free removal vs matched-depth baselines
        R_drop = len(droppable(reading["inert_nodes"]))
        n_cand = len(droppable(names))
        ks = sorted({k for k in [R_drop] + list(cfg.k_grid) if 0 < k <= n_cand})
        rows = []
        if getattr(cfg, "skip_drop", False): ks = []
        for j, k in enumerate(ks):
            sels = selections(k, names, reading["inert_nodes"], desc, rng, cfg.n_random_baselines, X_raw=X_raw)
            if vit:
                rows += evaluate_vit(cfg, tok, model, sels, prompts, labels, base=(j == 0))
            else:
                rows += evaluate_selections(cfg, tok, model, sels, prompts, labels, verb, with_ppl, base=(j == 0))
        if rows:
            pd.DataFrame(rows).to_csv(os.path.join(out, f"layerdrop_{s}.csv"), index=False)
        readings.append(reading); drops.append(rows)
        print(f"[{task} s={s}] beta0 clamped={reading['betti0']}\n            beta0 unclamped={reading['betti0_unclamped']}\n            edge survival={[round(v, 2) for v in reading['edge_survival']]}\n            tiers={tiers}")
        print(f"[{task} s={s}] time: eps-band {t_band:.1f}s, tower+persistence {reading['time_persistence_s']:.1f}s")
        print(f"[{task} s={s}] R={reading['R']} collapsed={reading['collapsed_depth']} "
              f"active={reading['active']} attribution={reading['attribution']} zero-shot={reading['zero_shot_acc']:.3f}")
    summary = summarise(readings, drops)
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)
    try:
        plots.depth_axis(out, readings, cfg)
    except Exception as e:                       # figures are never allowed to kill a run
        print("[plots] skipped:", e)
    return summary


def evaluate_vit(cfg, proc, model, sels, imgs, labels, base=True):
    dropper = ViTSublayerDropper(model); rows = []
    if base:
        rows.append(dict(rule="none", k=0, acc=vit_accuracy(cfg, proc, model, imgs, labels), ppl=float("nan"), nodes=[]))
    for rule, nodes in sels.items():
        nodes = [str(n) for n in nodes]
        dropper.drop(nodes); acc = vit_accuracy(cfg, proc, model, imgs, labels); dropper.restore()
        rows.append(dict(rule=rule, k=len(nodes), acc=acc, ppl=float("nan"), nodes=nodes))
    return rows


def summarise(readings, drops):
    R = [r["R"] for r in readings]; C = [r["collapsed_depth"] for r in readings]
    attr = {}
    for r in readings:
        for k, v in r["attribution"].items():
            attr.setdefault(k, []).append(v)
    s = dict(R_mean=np.mean(R), R_std=np.std(R), collapsed_mean=np.mean(C), collapsed_std=np.std(C),
             n_nodes=len(readings[0]["names"]),
             attribution={k: dict(mean=np.mean(v), std=np.std(v)) for k, v in attr.items()},
             tiers=[r["tiers"] for r in readings])
    # one row per (subsample, rule, k): when k exceeds a subsample's R the topology selection is capped
    # at R and would otherwise be stored (and averaged) once per requested k
    df = pd.concat([pd.DataFrame(d).drop_duplicates(["rule", "k"]) for d in drops if d], ignore_index=True) if any(drops) else None
    if df is not None:
        df["rule"] = df["rule"].str.replace(r"random_\d+", "random", regex=True)
        g = df.groupby("rule")[["k", "acc", "ppl"]].agg(["mean", "std"])
        g.columns = [f"{a}_{b}" for a, b in g.columns]
        s["layerdrop"] = {str(k): v for k, v in g.to_dict(orient="index").items()}
        gk = df.groupby(["rule", "k"])[["acc", "ppl"]].mean()
        s["layerdrop_by_k"] = {f"{r}@{k}": v for (r, k), v in gk.to_dict(orient="index").items()}
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model"); ap.add_argument("--tasks", nargs="*"); ap.add_argument("--n", type=int)
    ap.add_argument("--subsamples", type=int); ap.add_argument("--device"); ap.add_argument("--no-ppl", action="store_true")
    ap.add_argument("--granularity", choices=["sublayer", "layer"])
    ap.add_argument("--no-zscore", action="store_true"); ap.add_argument("--pca", type=int)
    ap.add_argument("--layer-norm", choices=["rms", "diameter", "none"])
    ap.add_argument("--clamp", choices=["edge", "component"])
    ap.add_argument("--preprocess", choices=["per_layer", "stack"])
    ap.add_argument("--save-raw", action="store_true"); ap.add_argument("--skip-drop", action="store_true")
    ap.add_argument("--arch", choices=["lm", "vit"]); ap.add_argument("--ladder", choices=["original", "guarded"]);
    ap.add_argument("--read-stride", type=int, default=1); ap.add_argument("--output-cover", choices=["prediction", "label", "none"])
    ap.add_argument("--alpha", type=float); ap.add_argument("--B", type=int); ap.add_argument("--out")
    a = ap.parse_args()
    cfg = Config()
    if a.model: cfg.model_name = a.model
    if a.tasks: cfg.tasks = tuple(a.tasks)
    if a.n: cfg.n_examples = a.n
    if a.subsamples: cfg.n_subsamples = a.subsamples
    if a.device: cfg.device = a.device
    if a.granularity: cfg.granularity = a.granularity
    if a.no_zscore: cfg.zscore_per_layer = False
    if a.layer_norm: cfg.layer_norm = a.layer_norm
    if a.clamp: cfg.clamp = a.clamp
    if a.preprocess: cfg.preprocess = a.preprocess
    cfg.save_raw = a.save_raw; cfg.skip_drop = a.skip_drop
    if a.arch: cfg.arch = a.arch
    cfg.ladder = a.ladder or "guarded"              # the paper's rule; --ladder original = ablation
    cfg.read_stride = a.read_stride
    if a.output_cover: cfg.output_cover = a.output_cover
    if cfg.arch == "vit":
        if not a.model: cfg.model_name = cfg.vit_model
        if not a.tasks: cfg.tasks = ("cifar10",)
        if not a.n: cfg.n_examples = 200                 # ResNet value
        if not a.output_cover: cfg.output_cover = "none" # multi-class: VR on logits only (original convention)
        cfg.batch_size = 32
    if a.pca: cfg.pca_dim = a.pca
    if a.alpha: cfg.alpha = a.alpha
    if a.B: cfg.n_bootstrap = a.B
    if a.out: cfg.out_dir = a.out
    tok, model = load_vit(cfg) if cfg.arch == "vit" else load_model(cfg)
    for task in cfg.tasks:
        print(json.dumps(run_task(cfg, tok, model, task, with_ppl=not a.no_ppl), indent=1, default=float))
