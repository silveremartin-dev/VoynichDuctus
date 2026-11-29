"""
Feature extraction, causal Forger word decomposition, and latent embedding module.
"""

from voynich_ductus.embeddings.geometric_features import GeometricFeatureExtractor
from voynich_ductus.embeddings.stroke_autoencoder import StrokeLatentProjector
from voynich_ductus.embeddings.word_decomposition import (
    WordScribalEncoder,
    ForgerWordDecomposer,
)

__all__ = [
    "GeometricFeatureExtractor",
    "StrokeLatentProjector",
    "WordScribalEncoder",
    "ForgerWordDecomposer",
]
