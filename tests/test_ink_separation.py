"""Unit tests for Beer-Lambert Optical Deconvolution and Self-Supervised Neural Ink U-Net."""

import cv2
import numpy as np

from voynich_ductus.ingestion.ink_separation import (
    NeuralHistoricalBinarizer,
    OpticalDensityDeconvolver,
)


def test_optical_density_deconvolver_isolates_brown_ink_over_green():
    # Warm beige parchment (BGR)
    img = np.full((120, 120, 3), (175, 195, 210), dtype=np.uint8)
    # Iron-gall brown stroke on left (absorbs B strongly, R lightly)
    cv2.rectangle(img, (20, 40), (50, 52), (80, 110, 145), -1)
    # Botanical green patch on right (absorbs R and B, high G)
    cv2.rectangle(img, (75, 40), (105, 80), (110, 175, 115), -1)

    deconv = OpticalDensityDeconvolver()
    ink_prob, clean_bgr = deconv.extract_ink_map(img)
    assert ink_prob.shape == (120, 120)
    assert clean_bgr.shape == (120, 120, 3)
    # Brown stroke should score significantly higher than green botanical patch
    brown_score = float(ink_prob[42:50, 25:45].mean())
    green_score = float(ink_prob[45:75, 80:100].mean())
    assert brown_score > green_score + 0.15


def test_neural_historical_binarizer_trains_and_predicts():
    bg = np.full((160, 160, 3), (175, 195, 210), dtype=np.uint8)
    nn_bin = NeuralHistoricalBinarizer(device="cpu")
    meta = nn_bin.train_self_supervised(
        [bg], num_patches=12, patch_size=64, epochs=2, batch_size=6, lr=5e-3, seed=42
    )
    assert nn_bin.is_trained is True
    assert meta["patches"] == 12

    prob, clean_bgr = nn_bin.predict_ink_map(bg[:80, :80])
    assert prob.shape == (80, 80)
    assert clean_bgr.shape == (80, 80, 3)
    assert 0.0 <= float(prob.min()) <= float(prob.max()) <= 1.0
