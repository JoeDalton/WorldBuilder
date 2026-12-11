"""
Noise shaped in the frequency domain: tileable 1/f^beta images (the
placeholder materials' textures, the sample stamps) and blue noise (the
cloud march's jitter: void and cluster).
"""

from __future__ import annotations

import functools

import numpy as np

__all__ = ["BLUE_NOISE_SIZE", "blue_noise", "tileable_noise"]


def tileable_noise(
    size: int, beta: float, seed: int, low_cut: float = 1.0
) -> np.ndarray:
    """Periodic 1/f^beta noise, by shaping white noise in the frequency domain.

    :param size: side, pixels
    :param beta: spectral slope; 0 white, 1 pink, 2 smooth
    :param seed: random seed
    :param low_cut: frequencies below this (cycles per tile) are removed
    :returns: (size, size) in [0, 1], tiling seamlessly
    """
    rng = np.random.default_rng(seed)
    white = rng.normal(size=(size, size))
    # Real input: the half spectrum is enough (the same noise, twice as fast).
    noise = np.fft.irfft2(
        np.fft.rfft2(white) * _spectrum(size, beta, low_cut), s=white.shape
    )
    noise -= noise.min()
    return noise / max(noise.max(), 1e-9)


@functools.lru_cache(maxsize=32)
def _spectrum(size: int, beta: float, low_cut: float) -> np.ndarray:
    """:returns: the 1/f^beta filter over the half spectrum of a size x size
    real image (frequencies in cycles per tile, below *low_cut* removed)"""
    fy = np.fft.fftfreq(size) * size
    fx = np.fft.rfftfreq(size) * size
    f = np.hypot(fx[None, :], fy[:, None])
    return np.where(f >= low_cut, 1.0 / np.maximum(f, 1e-6) ** beta, 0.0)


#: The blue noise's side, texels (cloud_march.frag's jitter reads it repeated).
BLUE_NOISE_SIZE = 64


@functools.cache
def blue_noise(size: int = BLUE_NOISE_SIZE, sigma: float = 1.9) -> np.ndarray:
    """A tileable blue noise (void and cluster: Ulichney's): *size* x *size* in
    [0, 1), each value once, neighbours as unlike as can be, so the march's
    jitter has no lattice and no clumps at any scale.

    :returns: (size, size) float32, the ranks over their count
    """
    n = size * size
    axis = np.minimum(np.arange(size), size - np.arange(size))
    kernel = np.exp(-(axis[:, None] ** 2 + axis[None, :] ** 2) / (2.0 * sigma**2))
    spectrum = np.fft.rfft2(kernel)

    def energy(pattern: np.ndarray) -> np.ndarray:
        return np.fft.irfft2(np.fft.rfft2(pattern) * spectrum, s=pattern.shape)

    def shifted(y: int, x: int) -> np.ndarray:
        return np.roll(kernel, (y, x), axis=(0, 1))

    rng = np.random.default_rng(3)
    pattern = np.zeros((size, size))
    ones = max(n // 10, 1)
    pattern.flat[rng.choice(n, ones, replace=False)] = 1.0
    field = energy(pattern)
    # Relax: the tightest cluster's point moves to the largest void, until it
    # lands where it was.
    for _ in range(4 * n):
        tight = int(np.argmax(np.where(pattern > 0, field, -np.inf)))
        pattern.flat[tight] = 0.0
        field -= shifted(*divmod(tight, size))
        void = int(np.argmin(np.where(pattern > 0, np.inf, field)))
        pattern.flat[void] = 1.0
        field += shifted(*divmod(void, size))
        if void == tight:
            break
    rank = np.zeros(n)
    # The ones, the tightest cluster's first, rank down from their count
    work, work_field = pattern.copy(), field.copy()
    for r in range(ones - 1, -1, -1):
        tight = int(np.argmax(np.where(work > 0, work_field, -np.inf)))
        rank[tight] = r
        work.flat[tight] = 0.0
        work_field -= shifted(*divmod(tight, size))
    # The rest, the largest void's first, rank up from there
    work, work_field = pattern.copy(), field.copy()
    for r in range(ones, n):
        void = int(np.argmin(np.where(work > 0, np.inf, work_field)))
        rank[void] = r
        work.flat[void] = 1.0
        work_field += shifted(*divmod(void, size))
    return (rank.reshape(size, size) / n).astype(np.float32)
