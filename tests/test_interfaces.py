"""
Checks the two assumptions the controlled comparison rests on.

Run with ``python -m pytest tests`` or simply ``python tests/test_interfaces.py``.
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xai4tsc import FCN  # noqa: E402

from freqxai.interfaces import SpectrumInterface, TimeInterface  # noqa: E402
from freqxai.transforms import check_roundtrip, to_frequency, to_time  # noqa: E402

T = 96


def _data() -> np.ndarray:
    return np.random.default_rng(0).standard_normal((8, 1, T)).astype(np.float32)


def test_transform_is_lossless() -> None:
    x = _data()
    assert check_roundtrip(x) < 1e-5
    assert np.allclose(to_time(to_frequency(x), T), x, atol=1e-5)


def test_wrapping_does_not_change_the_model() -> None:
    torch.manual_seed(0)
    x = _data()
    freq_model = FCN(in_channels=2, num_classes=2).eval()
    time_model = FCN(in_channels=1, num_classes=2).eval()
    with torch.no_grad():
        native_f = freq_model(torch.from_numpy(to_frequency(x)))
        wrapped_f = TimeInterface(freq_model)(torch.from_numpy(x))
        native_t = time_model(torch.from_numpy(x))
        wrapped_t = SpectrumInterface(time_model, T)(torch.from_numpy(to_frequency(x)))
    assert torch.allclose(native_f, wrapped_f, atol=1e-4)
    assert torch.allclose(native_t, wrapped_t, atol=1e-4)


def test_gradients_flow_through_the_interfaces() -> None:
    torch.manual_seed(0)
    freq_model = FCN(in_channels=2, num_classes=2).eval()
    x = torch.from_numpy(_data()).requires_grad_(True)
    TimeInterface(freq_model)(x)[:, 0].sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


if __name__ == "__main__":
    test_transform_is_lossless()
    test_wrapping_does_not_change_the_model()
    test_gradients_flow_through_the_interfaces()
    print("all interface checks passed")
