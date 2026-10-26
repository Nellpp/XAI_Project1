"""
Time <-> frequency transforms used to build the frequency-input models.

A real series x of length T is mapped to its one-sided spectrum
X = rfft(x, norm="ortho") with F = T // 2 + 1 complex bins. The model input is
the real and imaginary part stacked as channels, so a univariate series becomes
a (2, F) array. The mapping is lossless: irfft recovers x exactly, which means a
time model and a frequency model see the same information and differ only in
the representation they were trained on.
"""

from __future__ import annotations

import numpy as np
import torch

NORM = "ortho"


def to_frequency(x: np.ndarray) -> np.ndarray:
    """
    Map time-domain data (B, C, T) to frequency-domain data (B, 2C, F).

    Channels are ordered [Re(ch0), ..., Re(chC-1), Im(ch0), ..., Im(chC-1)].
    """
    spec = np.fft.rfft(x, axis=-1, norm=NORM)
    return np.concatenate([spec.real, spec.imag], axis=1).astype(np.float32)


def to_complex(xf: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Turn a stacked (B, 2C, F) array back into a complex (B, C, F) spectrum."""
    c = xf.shape[1] // 2
    return xf[:, :c] + 1j * xf[:, c:]


def to_time(xf: np.ndarray, length: int) -> np.ndarray:
    """Inverse of :func:`to_frequency`."""
    return np.fft.irfft(to_complex(xf), n=length, axis=-1, norm=NORM).astype(
        np.float32
    )


def check_roundtrip(x: np.ndarray, atol: float = 1e-4) -> float:
    """Return the max reconstruction error and fail loudly if it is too large."""
    err = float(np.abs(to_time(to_frequency(x), x.shape[-1]) - x).max())
    if err > atol:
        raise AssertionError(f"rfft round trip error {err:.2e} exceeds {atol:.0e}")
    return err


def bin_relevance(exp_values: np.ndarray, stacked_reim: bool) -> np.ndarray:
    """
    Reduce any frequency explanation to one non-negative relevance per rFFT bin.

    Parameters
    ----------
    exp_values : np.ndarray
        Either a (B, C, F) explanation over complex bins (real or complex
        values, e.g. FreqRISE or the FFT of a time attribution), or a (B, 2C, F)
        attribution over the stacked Re/Im input of a frequency model.
    stacked_reim : bool
        True for the second case. Re and Im relevance of a bin are combined
        with the Euclidean norm, the same way |.| treats a complex number.

    Returns
    -------
    np.ndarray
        (B, F) relevance, summed over the original channels.
    """
    if stacked_reim:
        c = exp_values.shape[1] // 2
        mag = np.sqrt(exp_values[:, :c] ** 2 + exp_values[:, c:] ** 2)
    else:
        mag = np.abs(exp_values)
    return mag.sum(axis=1).astype(np.float64)


def normalise(rel: np.ndarray) -> np.ndarray:
    """Scale every row to sum 1, so explanations become distributions over bins."""
    total = rel.sum(axis=1, keepdims=True)
    return np.divide(rel, total, out=np.zeros_like(rel), where=total > 0)
