"""
Input interfaces that let every explanation path run on both models.

The rFFT used here is linear and lossless, so a model trained on one
representation is also a well-defined function of the other one:

* ``TimeInterface(freq_model)``      x  -> rfft -> [Re, Im] -> frequency model
* ``SpectrumInterface(time_model)``  [Re, Im] -> irfft -> x  -> time model

Wrapping a model changes only the coordinates its input is written in, never
its output. With both interfaces the same explainer (same method, same input
space, same parameters) can be applied to the time model and to the frequency
model, so a difference between their explanations can only come from the
training domain. This is the controlled comparison the research question asks
for.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .transforms import NORM


class _Interface(nn.Module):
    """Shared plumbing: expose the wrapped model's output activation."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.output_activation = getattr(model, "output_activation", "softmax")

    def predict(self, data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(classes, probabilities)`` like ``xai4tsc.ModelBase.predict`` (used by its metrics)."""
        from xai4tsc.models.base import predict_probs

        self.eval()
        probs = predict_probs(self, data)
        return probs.argmax(axis=1), probs


class TimeInterface(_Interface):
    """Make a frequency-input model accept time series (B, C, T)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        spec = torch.fft.rfft(x, dim=-1, norm=NORM)
        return self.model(torch.cat([spec.real, spec.imag], dim=1))


class SpectrumInterface(_Interface):
    """Make a time-input model accept stacked spectra (B, 2C, F)."""

    def __init__(self, model: nn.Module, length: int) -> None:
        super().__init__(model)
        self.length = length

    def forward(self, xf: torch.Tensor) -> torch.Tensor:  # noqa: D102
        c = xf.shape[1] // 2
        spec = torch.complex(xf[:, :c], xf[:, c:])
        return self.model(torch.fft.irfft(spec, n=self.length, dim=-1, norm=NORM))


def as_input(model: nn.Module, trained_on: str, input_space: str, length: int) -> nn.Module:
    """Return *model* (trained on *trained_on*) accepting data in *input_space*."""
    if trained_on == input_space:
        return model
    if input_space == "time":
        return TimeInterface(model).eval()
    return SpectrumInterface(model, length).eval()
