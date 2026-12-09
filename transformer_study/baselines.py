"""Established representation-analysis descriptors on the same depth axis as the tower:
per-node linear probe, class margin d(A,B) (Proposition 'Scale-dependent class separation'),
adjacent-layer linear CKA, and the per-sublayer angular distance used by layer-pruning
selectors (Gromov et al. 2024 / ShortGPT, Men et al. 2024 -- verify citations)."""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def linear_probe(X, labels, folds=5, seed=0):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    return float(cross_val_score(clf, X, labels, cv=folds).mean())


def class_margin(X, cls):
    """d(A,B) = min inter-class Euclidean distance in the analysis space (min over all class pairs)."""
    D = cdist(X, X); diff = cls[:, None] != cls[None, :]
    return float(D[diff].min()) if diff.any() else float("nan")


def separation_ratio(X, cls):
    """Pre-check: d(A,B) / median H0 merge scale. >> 1: classes are cluster-shaped at the chosen scale
    (the tower can read them); << 1: class information is margin-shaped only (Prop. 'Scale-dependent
    class separation' gives no separating scale above the noise floor)."""
    from topology import merge_scales
    e = merge_scales(X)
    return float(class_margin(X, cls) / (np.median(e) + 1e-12))


def linear_cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    hsic = np.linalg.norm(X.T @ Y, "fro") ** 2
    return float(hsic / (np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro") + 1e-12))


def angular_distance(X_in, X_out):
    """Mean arccos cosine similarity between a sublayer's input and output rows (Gromov et al.)."""
    cos = np.sum(X_in * X_out, 1) / (np.linalg.norm(X_in, axis=1) * np.linalg.norm(X_out, axis=1) + 1e-12)
    return float(np.mean(np.arccos(np.clip(cos, -1, 1))) / np.pi)


def per_node_descriptors(X_raw, X_pca, names, labels, cfg):
    """Returns dict of per-node arrays (hidden nodes only; the scalar 'out' node is skipped)."""
    H = len(names) - 1
    feats = X_pca if cfg.probe_on == "pca" else X_raw
    probe = [linear_probe(feats[i], labels, cfg.probe_folds, cfg.seed) for i in range(H)]
    margin = [class_margin(X_pca[i], labels) for i in range(H)]
    sep = [separation_ratio(X_pca[i], labels) for i in range(H)]
    cka = [np.nan] + [linear_cka(X_pca[i - 1], X_pca[i]) for i in range(1, H)]
    ang = [np.nan] + [angular_distance(X_raw[i - 1], X_raw[i]) for i in range(1, H)]
    return dict(node=names[:H], probe=probe, margin=margin, sep_ratio=sep, cka_prev=cka, angular=ang)
