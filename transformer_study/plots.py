"""Main-text figure: stages/active transitions aligned with probe, margin and adjacent CKA;
attribution of active transitions to attention vs MLP sublayers."""
import os, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def depth_axis(out, readings, cfg):
    r0 = readings[0]; names = r0["names"]; H = len(names) - 1
    descs = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(out, "descriptors_*.csv")))]
    probe = np.array([d["probe"].values for d in descs]); margin = np.array([d["margin"].values for d in descs])
    cka = np.array([d["cka_prev"].values for d in descs])
    b0 = np.array([r["betti0"][:H] for r in readings], dtype=float)
    x = np.arange(H)
    fig, ax = plt.subplots(4, 1, figsize=(10, 8), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1, 1, 0.8]))
    # (a) beta_0 across depth with active transitions (frequency over subsamples)
    ax[0].plot(x, b0.mean(0), "k-o", ms=3); ax[0].set_ylabel(r"$\beta_0$ at $\varepsilon_i$"); ax[0].set_yscale("log")
    act = np.zeros(H)
    for r in readings:
        for i in r["active"]:
            if i < H: act[i] += 1
    for i in np.nonzero(act)[0]:
        ax[0].axvline(i, color="C3", alpha=act[i] / len(readings), lw=2)
    ax[0].set_title(f"{cfg.model_name} — {os.path.basename(out)}: active $H_0$ transitions (red, opacity = frequency over subsamples)")
    # (b) probe, (c) margin, (d) adjacent CKA
    for a, Y, lab in ((ax[1], probe, "linear probe acc."), (ax[2], margin, r"class margin $d(A,B)$"), (ax[3], cka, "CKA to previous")):
        a.plot(x, np.nanmean(Y, 0), "-o", ms=3); a.fill_between(x, np.nanmin(Y, 0), np.nanmax(Y, 0), alpha=.2); a.set_ylabel(lab)
    ax[3].set_xticks(x); ax[3].set_xticklabels(names[:H], rotation=90, fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_depth_axis.png"), dpi=200); plt.close(fig)
    # attribution bar
    attr = {}
    for r in readings:
        for k, v in r["attribution"].items(): attr.setdefault(k, []).append(v)
    if attr:
        fig, a = plt.subplots(figsize=(3.5, 3))
        ks = sorted(attr); a.bar(ks, [np.mean(attr[k]) for k in ks], yerr=[np.std(attr[k]) for k in ks], capsize=3)
        a.set_ylabel("# active transitions"); a.set_title("attribution"); fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_attribution.png"), dpi=200); plt.close(fig)
