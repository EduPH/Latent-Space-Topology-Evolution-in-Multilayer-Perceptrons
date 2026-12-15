"""
ltep -- Latent-space Topology Evolution Pipeline
================================================

Dataset-agnostic core of the paper "Latent Space Topology Evolution in Multilayer
Perceptrons": layer-wise Vietoris-Rips towers, the bootstrap scale band with the guarded
H0 ladder, MLP persistence, and the reading of the tower (active transitions, collapsible
blocks, redundancy R, collapsed depth). Dataset loaders live in ltep.datasets; the runners
of the paper's experiments in experiments/ and transformer_study/.

Submodules
----------
ltep.metrics        persistence diagrams, Betti curves, bootstrap band tau, plateau selection
ltep.pipeline       select_epsilon (H0 and H1 scales, guarded H0 ladder), mlp_persistence,
                    convergence_depth / collapsible_blocks (stages, R, collapsed depth),
                    preprocessing (pca_normalize), set_alpha
ltep.bipersistence  composed (strided) H0 tower and the bi-persistence band R(t)
ltep.vr             Vietoris-Rips and pullback complex builders, trajectories
ltep.plots          layer-persistence diagrams, MLP barcodes, trajectory flow
ltep.runtime        timing helpers
ltep.output         per-run output folders (log, params, figures)

Typical use
-----------
    from ltep import pipeline as pl
    pl.set_alpha(0.01)                                           # pre-committed level
    eps = pl.select_epsilon(latents, max_hom_dim=0)["epsilons_H0"]
    conv = pl.convergence_depth(latents, eps, significance=False, degrees=(0,))
    print(conv["redundancy"]["redundancy"], conv["redundancy"]["collapsed_depth"])
"""

from . import metrics, pipeline, plots, output

from .pipeline import (
    select_epsilon,
    convergence_depth,
    collapsible_blocks,
    signal_dimension,
    simplification_dimension,
    carrier_dimension,
    relevant_dimension,
    parse_manual_epsilons,
    cross_check_bottleneck,
    output_loop_anomaly,
    pretty_print,
    set_alpha,
    PARAMS,
)

__all__ = [
    "metrics", "pipeline", "plots", "output",
    "select_epsilon", "convergence_depth", "collapsible_blocks",
    "signal_dimension", "simplification_dimension", "carrier_dimension",
    "relevant_dimension", "parse_manual_epsilons", "cross_check_bottleneck",
    "output_loop_anomaly", "pretty_print", "set_alpha", "PARAMS",
]

__version__ = "0.1.0"
