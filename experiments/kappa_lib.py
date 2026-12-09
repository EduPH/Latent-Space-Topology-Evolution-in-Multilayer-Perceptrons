"""Defect kappa_i = beta_1(K_i) - beta_1(M_i) of the layer-wise tower (Proposition 'Comparison morphism').

Output cover: all sets of output-diameter <= eps_{m+1} (for a scalar output: all intervals of that
length). Its fibers are the cliques of the output graph; the maximal cliques suffice, because a
cluster coming from a sub-clique is contained in one coming from a maximal clique and is therefore a
dominated vertex of the nerve. (H) holds by construction and E^out is the VR relation.
"""
import itertools
import numpy as np
import networkx as nx
import gudhi as gd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def adjacency_from_tree(tree, n):
    A = np.zeros((n, n), bool)
    for s, _ in tree.get_skeleton(1):
        if len(s) == 2:
            A[s[0], s[1]] = A[s[1], s[0]] = True
    return A


def _betti01(n, edges, tris):
    st = gd.SimplexTree()
    for v in range(n):
        st.insert([v])
    for e in edges:
        st.insert(list(e))
    for t in tris:
        st.insert(list(t))
    st.compute_persistence(homology_coeff_field=2, persistence_dim_max=True)
    b = list(st.betti_numbers()) + [0, 0]
    return int(b[0]), int(b[1])


def _clique_2skeleton(A):
    n = len(A)
    nb = [set(np.where(A[i])[0].tolist()) for i in range(n)]
    E = [(i, j) for i in range(n) for j in nb[i] if j > i]
    T = [(i, j, k) for (i, j) in E for k in (nb[i] & nb[j]) if k > j]
    return E, T


def kappa_per_layer(A_list, names, clique_cap=500000, member_cap=400):
    """A_list: boolean adjacency matrices of the clamped tower, input first, output last.
    Returns one dict per layer with beta_0, beta_1 of K_i and of the nerve M_i, and kappa_i."""
    n = len(A_list[0])
    G = nx.from_numpy_array(A_list[-1].astype(int))
    fibers, capped = [], False
    for c in nx.find_cliques(G):
        fibers.append(np.array(sorted(c)))
        if len(fibers) >= clique_cap:
            capped = True
            break
    rows = []
    for A, nm in zip(A_list, names):
        E, T = _clique_2skeleton(A)
        b0K, b1K = _betti01(n, E, T)
        clusters = set()
        for f in fibers:
            nc, lab = connected_components(csr_matrix(A[np.ix_(f, f)]), directed=False)
            for c in range(nc):
                clusters.add(frozenset(f[lab == c].tolist()))
        keep, idx = [], {r: [] for r in range(n)}
        for c in sorted(clusters, key=len, reverse=True):       # keep inclusion-maximal clusters
            r0 = min(c, key=lambda r: len(idx[r]))
            if any(c <= keep[k] for k in idx[r0]):
                continue
            keep.append(c)
            for r in c:
                idx[r].append(len(keep) - 1)
        mx = max(len(v) for v in idx.values())
        if mx <= member_cap and not capped:
            Me, Mt = set(), set()
            for ks in idx.values():
                Me.update(itertools.combinations(ks, 2))
                Mt.update(itertools.combinations(ks, 3))
            b0M, b1M = _betti01(len(keep), Me, Mt)
            kap = b1K - b1M
        else:
            b0M = b1M = kap = None
        rows.append(dict(layer=nm, b0K=b0K, b1K=b1K, b0M=b0M, b1M=b1M, kappa=kap,
                         n_clusters=len(keep), n_fibers=len(fibers), capped=capped))
    return rows
