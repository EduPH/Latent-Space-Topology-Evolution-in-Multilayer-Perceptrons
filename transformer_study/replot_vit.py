"""ViT figures of the paper from the saved results (the constant embed token is not a node).
    python replot_vit.py            # run from transformer_study/; writes into figures/
Reads server_results/<run>/<model>/cifar10/{subsample_*.json, descriptors_*.csv}; no recomputation."""
import os, glob, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
VITB = "aaraki_vit-base-patch16-224-in21k-finetuned-cifar10"
OUT = os.path.join(HERE, "figures"); os.makedirs(OUT, exist_ok=True)


def load(run, model=VITB):
    d = os.path.join(HERE, "server_results", run, model, "cifar10")
    R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "subsample_*.json")))]
    D = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, "descriptors_*.csv")))]
    names = R[0]["names"]; keep = [i for i, n in enumerate(names) if n not in ("embed", "out")]
    b0 = np.array([[r["betti0"][i] for i in keep] for r in R], float)
    act = np.zeros(len(keep))
    for r in R:
        for i in r["active"]:
            if i in keep and i - 1 in keep: act[keep.index(i)] += 1      # the transition out of embed is not a transition of the tower
    col = lambda c: np.array([[d[c].values[i] for i in keep] for d in D], float)
    return dict(names=[names[i] for i in keep], b0=b0, act=act / len(R), probe=col("probe"), ratio=col("sep_ratio"),
                margin=col("margin"), cka=col("cka_prev"), n=len(R))


def ticks(ax, names, small=False):
    x = np.arange(len(names))
    if small:
        t = [i for i, n in enumerate(names) if n.startswith("mlp_")]
        ax.set_xticks(t); ax.set_xticklabels([names[i].split("_")[1] for i in t]); ax.set_xlabel("block (ticks at MLP sub-layer outputs)")
    else:
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=90, fontsize=6)


def overview(run, N, path):
    r = load(run); x = np.arange(len(r["names"]))
    fig, ax = plt.subplots(figsize=(3.4, 2.4), dpi=300)
    for i in np.nonzero(r["act"])[0]: ax.axvline(i, color="C3", alpha=0.25 + 0.5 * r["act"][i], lw=1.6)
    ax.fill_between(x, r["b0"].min(0), r["b0"].max(0), color="0.6", alpha=.35)
    h1, = ax.plot(x, r["b0"].mean(0), "k-o", ms=2.5, lw=1.1, label=r"$\beta_0$ (clamped tower)")
    ax.set_yscale("log"); ax.set_ylim(1, None); ax.set_ylabel(r"$\beta_0$"); ticks(ax, r["names"], small=True)
    a2 = ax.twinx(); ratio = np.nanmean(r["ratio"], 0)
    h2, = a2.plot(x, np.nanmean(r["probe"], 0), "C0-", lw=1.3, label="linear probe")
    h3, = a2.plot(x, ratio / ratio.max(), "C2--", lw=1.3, label=r"$d(A,B)/\tilde e$ (scaled)")
    a2.set_ylim(0, 1.05); a2.set_ylabel("probe acc. / scaled ratio")
    ax.legend(handles=[h1, h2, h3], fontsize=5.5, loc="lower left", frameon=True, framealpha=0.9, edgecolor="none")
    ax.set_title(f"ViT-B/16, $N$={N}: active transitions (red), probe, separation", fontsize=7)
    for a in (ax, a2): a.tick_params(labelsize=6.5); a.yaxis.label.set_size(7.5)
    ax.xaxis.label.set_size(7.5)
    fig.tight_layout(); fig.savefig(path); plt.close(fig); print("saved", os.path.relpath(path, HERE), f"(max ratio {ratio.max():.2f}, {r['n']} subsamples)")


def depth_axis(run, title, path):
    r = load(run); x = np.arange(len(r["names"]))
    fig, ax = plt.subplots(4, 1, figsize=(10, 8), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1, 1, 0.8]))
    ax[0].plot(x, r["b0"].mean(0), "k-o", ms=3); ax[0].set_yscale("log"); ax[0].set_ylabel(r"$\beta_0$ at $\varepsilon_i$")
    for i in np.nonzero(r["act"])[0]: ax[0].axvline(i, color="C3", alpha=r["act"][i], lw=2)
    ax[0].set_title(title + r": active $H_0$ transitions (red, opacity = frequency over subsamples)")
    cka = r["cka"].copy(); cka[:, 0] = np.nan                       # no previous node for the first sub-layer
    for a, Y, lab in ((ax[1], r["probe"], "linear probe acc."), (ax[2], r["margin"], r"class margin $d(A,B)$"), (ax[3], cka, "CKA to previous")):
        a.plot(x, np.nanmean(Y, 0), "-o", ms=3); a.fill_between(x, np.nanmin(Y, 0), np.nanmax(Y, 0), alpha=.2); a.set_ylabel(lab)
    ticks(ax[3], r["names"]); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig); print("saved", os.path.relpath(path, HERE))


if __name__ == "__main__":
    import warnings; warnings.simplefilter("ignore")
    overview("results_vit_guarded", 200, os.path.join(OUT, "vitB_overview_panel.png"))
    overview("results_vitB_n500", 500, os.path.join(OUT, "vitB_overview_panel_n500.png"))
    depth_axis("results_vit_guarded", "ViT-B/16, $N$=200, guarded rule", os.path.join(OUT, "vitB_n200_depth_axis.png"))
    depth_axis("results_vit_orig", "ViT-B/16, $N$=200, original rule", os.path.join(OUT, "vitB_n200_original_depth_axis.png"))
