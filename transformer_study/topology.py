"""H_0 pipeline: preprocessing, bootstrap band, three-tier ladder, layer-wise VR tower,
MLP persistence, active transitions, stages and redundancy R.

Faithful to: Definition 'Layer-wise VR complex' (clamp recursion E_i = VR_eps(X_i) ∩ E_{i+1}),
Definition 'Active transition' / 'Stages and collapsible blocks', Section III-D and the
supplement's 'three-tier ladder'. Degree 0 only (the paper's diagnostic carrier), so the
layer diagrams are MST edge weights and no simplicial complex beyond the 1-skeleton is built.

Tier 1 reads 'the plateau at that count' as the widest constant-beta_0 interval above tau,
capped at the largest significant merge scale, which is the convention of ltep.metrics /
ltep.pipeline (the eps grid differs slightly: here it spans the merge scales). R follows
the paper's formula R = (number of nodes - 1) - #active, as ltep.pipeline.collapsible_blocks.
"""
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import minimum_spanning_tree, connected_components
from scipy.sparse import csr_matrix
from sklearn.decomposition import PCA

import gudhi                             # required: the original pipeline uses gudhi's bottleneck distance


# ----------------------------------------------------------------------------- preprocessing
def pca_normalize(X, k, normalize="global"):
    """Port of ltep.pipeline.pca_normalize (Hiraoka et al. curse-of-dimensionality mitigation):
    centre, PCA-project to k components, divide the scores by their overall RMS."""
    X = np.asarray(X, float).reshape(len(X), -1)
    Xc = X - X.mean(0, keepdims=True)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    Z = (U * S)[:, :min(k, Xc.shape[1])]
    if normalize == "global":
        Z = Z / (float(np.sqrt((Z ** 2).mean())) or 1.0)
    elif normalize == "whiten":
        sd = Z.std(0, keepdims=True); sd[sd == 0] = 1.0; Z = Z / sd
    return Z


def preprocess(X_list, cfg, fit_idx=None):
    """ResNet convention of the original code: pca_normalize applied to EACH representation
    (k = cfg.pca_dim, global RMS normalisation). The scalar output node is left untouched.
    cfg.preprocess="stack" keeps the earlier variant (one PCA on the stacked clouds) for comparison."""
    hidden = X_list[:-1]
    mode = getattr(cfg, "preprocess", "per_layer")
    if mode == "per_layer":
        out = [pca_normalize(X, cfg.pca_dim, "global") for X in hidden]
        return out + [X_list[-1].astype(np.float64)], None
    if cfg.zscore_per_layer:
        hidden = [(X - X.mean(0)) / (X.std(0) + 1e-8) for X in hidden]
    elif getattr(cfg, "layer_norm", "rms") == "rms":
        hidden = [(X - X.mean(0)) for X in hidden]
        hidden = [X / (np.sqrt((X ** 2).sum(1).mean()) + 1e-12) for X in hidden]
    stack = np.concatenate(hidden, 0)
    pca = PCA(n_components=min(cfg.pca_dim, stack.shape[1]), random_state=cfg.seed).fit(stack)
    return [pca.transform(X) for X in hidden] + [X_list[-1].astype(np.float64)], pca


# ----------------------------------------------------------------------------- H0 diagrams
def merge_scales(X):
    """Finite H_0 deaths of VR(X) = MST edge weights, sorted ascending."""
    if X.shape[0] < 2:
        return np.array([])
    D = squareform(pdist(X))
    T = minimum_spanning_tree(csr_matrix(D + (D == 0) * 1e-300))  # keep zero edges (duplicates)
    e = np.sort(T.data)
    e[e < 1e-200] = 0.0
    # MST of a complete graph on n points has n-1 edges; zero-weight edges may be dropped by csr
    if len(e) < X.shape[0] - 1:
        e = np.concatenate([np.zeros(X.shape[0] - 1 - len(e)), e])
    return e


def bottleneck_h0(e1, e2):
    """Bottleneck distance between H_0 diagrams {(0, e)} (essential class stripped, as in the original)."""
    d1 = np.c_[np.zeros_like(e1), e1]; d2 = np.c_[np.zeros_like(e2), e2]
    return gudhi.bottleneck_distance(d1, d2)


def bootstrap_threshold(X, alpha, B, rng):
    """tau = 2 * q_{1-alpha} of bottleneck distances between the diagram of X and B bootstrap diagrams."""
    e0 = merge_scales(X)
    dists = []
    for _ in range(B):
        Xb = X[rng.integers(0, X.shape[0], X.shape[0])]
        dists.append(bottleneck_h0(e0, merge_scales(Xb)))
    c = np.quantile(dists, 1 - alpha)
    return 2 * c, e0


def select_scale_h0(X, alpha, B, rng, n_grid=200, tau_floor_frac=1e-2):
    """Exact port of the original H0 ladder (ltep.metrics.select_epsilon_for_layer +
    ltep.pipeline.select_epsilon, H0 branch). Returns (eps, tier, info) with
    tier 1 = significant plateau (capped), 2 = largest-gap split ('h0_separability'), 3 = median."""
    n = X.shape[0]
    tau, e = bootstrap_threshold(X, alpha, B, rng)
    diam = float(pdist(X).max()) if n > 1 else 1.0
    degenerate = bool(diam > 0 and tau < tau_floor_frac * diam)
    sig = e[e > tau]
    n_sig = len(sig)
    info = dict(tau=float(tau), n_sig=int(n_sig), degenerate=degenerate, n_merge=int(len(e)), capped=False)
    eps = None
    if n_sig > 0 and len(e) > 0:
        # grid over the finite H0 deaths (+5% pad), beta_0 INCLUDING the essential class
        lo, hi = float(e.min()), float(e.max()); span = max(hi - lo, 1e-12)
        grid = np.linspace(lo, hi + 0.05 * span, n_grid)
        deaths = np.concatenate([e, [np.inf]])
        betti = (deaths[None, :] > grid[:, None]).sum(1)          # births are all 0 <= eps
        keep = grid > tau
        g, b = grid[keep], betti[keep]
        best = None; i = 0
        while i < len(b):                                        # widest plateau with beta_0 == n_sig
            j = i
            while j + 1 < len(b) and b[j + 1] == b[i]: j += 1
            if b[i] == n_sig:
                w = g[j] - g[i]
                if best is None or w > best[0]: best = (w, i, j)
            i = j + 1
        if best is not None:
            eps = 0.5 * (g[best[1]] + g[best[2]])
            cap = float(sig.max())                               # never in the fully-merged tail
            if eps > cap: eps, info["capped"] = cap, True
            return float(eps), 1, info
    # no significant scale, or no clean plateau -> coarsest genuine split (largest merge gap)
    if len(e) == 1:
        return float(e[0] / 2), 2, info
    if len(e) >= 2:
        gaps = np.diff(e); k = int(np.argmax(gaps))
        return float(0.5 * (e[k] + e[k + 1])), 2, info
    if n >= 2:
        return float(np.median(pdist(X))), 3, info
    return 1.0, 3, info


def select_scale_h0_guarded(X, alpha, B, rng, n_grid=200, tau_floor_frac=1e-2, noise_frac=0.25):
    """Original ladder with two guards (both flagged in info):
    (i) noise-level significance: if n_sig > noise_frac * N the band sits at the nearest-neighbour
        spacing and 'significant' does not mean 'cluster' -> no tier 1; fall through to the split;
    (ii) coarsest split: the largest gap is searched among merge scales >= median only, so a
        near-duplicate pair at the bottom cannot be selected (the layer-poisoning case)."""
    n = X.shape[0]
    tau, e = bootstrap_threshold(X, alpha, B, rng)
    diam = float(pdist(X).max()) if n > 1 else 1.0
    degenerate = bool(diam > 0 and tau < tau_floor_frac * diam)
    sig = e[e > tau]; n_sig = len(sig)
    info = dict(tau=float(tau), n_sig=int(n_sig), degenerate=degenerate, n_merge=int(len(e)), capped=False,
                noise_level=bool(n_sig > noise_frac * n))
    if 0 < n_sig <= noise_frac * n and len(e) > 0:
        lo, hi = float(e.min()), float(e.max()); span = max(hi - lo, 1e-12)
        grid = np.linspace(lo, hi + 0.05 * span, n_grid)
        deaths = np.concatenate([e, [np.inf]])
        betti = (deaths[None, :] > grid[:, None]).sum(1)
        keep = grid > tau; g, b = grid[keep], betti[keep]
        best = None; i = 0
        while i < len(b):
            j = i
            while j + 1 < len(b) and b[j + 1] == b[i]: j += 1
            if b[i] == n_sig:
                w = g[j] - g[i]
                if best is None or w > best[0]: best = (w, i, j)
            i = j + 1
        if best is not None:
            eps = 0.5 * (g[best[1]] + g[best[2]]); cap = float(sig.max())
            if eps > cap: eps, info["capped"] = cap, True
            return float(eps), 1, info
    if len(e) >= 2:
        m = np.median(e); ee = e[e >= m]
        if len(ee) >= 2:
            gaps = np.diff(ee); k = int(np.argmax(gaps))
            return float(0.5 * (ee[k] + ee[k + 1])), 2, info
    if len(e) == 1:
        return float(e[0] / 2), 2, info
    if n >= 2:
        return float(np.median(pdist(X))), 3, info
    return 1.0, 3, info


# ----------------------------------------------------------------------------- tower
def output_relation(y, labels, mode):
    """E^out as a boolean co-membership matrix on rows.
    "prediction": sign of a scalar output (binary; = augment_output in the original code)
    "label"     : ground-truth labels
    "none"      : no class clamp -- the output node is VR at its own scale only (original multi-class convention)."""
    if mode == "none":
        N = len(labels); return np.ones((N, N), bool), (y.argmax(1) if y.ndim == 2 else (y > 0).astype(int))
    cls = (y > 0).astype(int) if mode == "prediction" else labels.astype(int)
    return cls[:, None] == cls[None, :], cls


def components_relation(A):
    """Co-membership matrix of the connected components of the graph A."""
    _, lab = connected_components(csr_matrix(A), directed=False)
    return lab[:, None] == lab[None, :]


def layerwise_tower(X_list, eps, E_out, clamp="edge"):
    """Clamp recursion (downward): E_{m+1} = VR(X_{m+1}) ∩ E^out,  E_i = VR(X_i) ∩ E_{i+1}.
    clamp="edge"      : Definition 'Layer-wise VR complex' verbatim (intersect downstream EDGES).
    clamp="component" : degree-0 variant, intersect the downstream COMPONENT relation C_{i+1}
                        (pullback of cover elements rather than of edges). beta_0 is still
                        non-increasing and the H_0 module is still a filtration; degree-1
                        certificates do not apply. Use only with the paper's consent.
    Returns the list of boolean adjacency matrices E_0..E_{m+1}."""
    m1 = len(X_list) - 1
    E = [None] * (m1 + 1)
    prox = squareform(pdist(X_list[m1])) <= eps[m1]
    E[m1] = prox & E_out
    for i in range(m1 - 1, -1, -1):
        prox = squareform(pdist(X_list[i])) <= eps[i]
        down = E[i + 1] if clamp == "edge" else components_relation(E[i + 1])
        E[i] = prox & down
    for A in E:
        np.fill_diagonal(A, True)
    return E


def betti0_unclamped(X_list, eps):
    """beta_0 of VR_{eps_i}(X_i) alone (layer reading, no clamp): exposes discrete layers."""
    out = []
    for X, e in zip(X_list, eps):
        A = squareform(pdist(X)) <= e
        np.fill_diagonal(A, True)
        out.append(int(connected_components(csr_matrix(A), directed=False)[0]))
    return out


def edge_survival(X_list, eps, E):
    """|E_i| / |VR_eps_i(X_i)|: fraction of a layer's proximity edges that survive the clamp recursion."""
    out = []
    for X, e, A in zip(X_list, eps, E):
        P = squareform(pdist(X)) <= e
        np.fill_diagonal(P, False)
        B = A.copy(); np.fill_diagonal(B, False)
        out.append(float(B.sum() / max(P.sum(), 1)))
    return out


def betti0(E):
    return [int(connected_components(csr_matrix(A), directed=False)[0]) for A in E]


def mlp_persistence_h0(E):
    """H_0 barcode of the filtration K_0 ⊂ K_1 ⊂ ... ⊂ K_{m+1} indexed by layer.
    Every vertex is present at layer 0, so every bar is born at 0; a bar dies at the first
    layer where its component merges into an older one (elder rule = larger component id).
    Returns list of (birth=0, death) with death = layer index or inf, one bar per component of K_0."""
    N = E[0].shape[0]
    _, lab0 = connected_components(csr_matrix(E[0]), directed=False)
    n0 = lab0.max() + 1
    parent = np.arange(n0)
    size = np.bincount(lab0, minlength=n0)
    death = np.full(n0, np.inf)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a

    for i in range(1, len(E)):
        new = E[i] & ~E[i - 1]
        r, c = np.nonzero(np.triu(new, 1))
        for u, v in zip(lab0[r], lab0[c]):
            a, b = find(u), find(v)
            if a == b:
                continue
            if size[a] < size[b]:           # elder rule on component size (ties: lower id survives)
                a, b = b, a
            parent[b] = a; size[a] += size[b]; death[b] = i
    return [(0, float(d)) for d in death]


def read_tower(E, names):
    """Active transitions, stages, collapsible blocks, R and collapsed depth (Def. 'Stages')."""
    b0 = betti0(E)
    active = [i for i in range(1, len(E)) if b0[i] < b0[i - 1]]      # degree 0: a transition is active iff beta_0 drops
    stages, cur = [], [0]
    for i in range(1, len(E)):
        if i in active:
            stages.append(cur); cur = [i]
        else:
            cur.append(i)
    stages.append(cur)
    R = sum(len(s) - 1 for s in stages)
    blocks = [s for s in stages if len(s) >= 2]
    last = len(E) - 1
    # removable (sub)layers: all but one representative per block; the representative is the
    # first node, except for a block that ends at the output, which the output represents
    inert_nodes = [names[n] for s in blocks for n in (s[:-1] if s[-1] == last else s[1:])]
    attribution = {}
    for i in active:
        kind = names[i].split("_")[0]
        attribution[kind] = attribution.get(kind, 0) + 1
    return dict(betti0=b0, active=active, stages=stages, blocks=blocks, R=int(R),
                collapsed_depth=len(stages), inert_nodes=inert_nodes, attribution=attribution)
