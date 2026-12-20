"""cloud_noise.py's measure: the 3-15 px band where the clouds' mottling lives."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from cloud_noise import band, band_noise  # noqa: E402


def test_band_is_zero_on_flat_and_linear_images():
    flat = np.full((64, 64), 120.0)
    ramp = np.tile(np.arange(64.0), (64, 1))
    assert np.abs(band(flat)).max() < 1e-9
    assert np.abs(band(ramp)[16:-16, 16:-16]).max() < 1e-9


def test_band_noise_sees_ten_pixel_blobs_and_not_their_absence():
    y, x = np.mgrid[0:128, 0:128]
    blobs = 4.0 * np.sin(x / 10.0 * np.pi) * np.sin(y / 10.0 * np.pi)
    base = np.full((128, 128), 100.0)
    mask = np.ones((128, 128), bool)
    assert band_noise(base + blobs, base, mask) > 1.0
    assert band_noise(base, base, mask) == 0.0
