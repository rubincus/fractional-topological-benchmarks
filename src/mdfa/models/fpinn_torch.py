"""PyTorch CPU fPINN utilities used by the reproducible benchmark suite."""

from __future__ import annotations

from dataclasses import dataclass

try:
    import torch
    from torch import nn
except ModuleNotFoundError:  # pragma: no cover - optional dependency path
    torch = None
    nn = None


def require_torch():
    if torch is None:
        raise RuntimeError(
            "PyTorch is not installed. Install the benchmark dependencies with "
            "`python -m pip install -r requirements.txt` before running fPINN training."
        )
    return torch


def preferred_device() -> str:
    torch_mod = require_torch()
    return "cuda" if torch_mod.cuda.is_available() else "cpu"


@dataclass(frozen=True)
class FPINNConfig:
    hidden_width: int = 64
    hidden_layers: int = 4
    activation: str = "tanh"
    dtype: str = "float64"


class ScalarFPINN(nn.Module if nn is not None else object):
    """Small MLP for scalar manufactured fractional-PDE residual tests."""

    def __init__(self, config: FPINNConfig = FPINNConfig()):
        require_torch()
        super().__init__()
        activation = nn.Tanh if config.activation == "tanh" else nn.SiLU
        layers: list[nn.Module] = [nn.Linear(2, config.hidden_width), activation()]
        for _ in range(config.hidden_layers - 1):
            layers.extend([nn.Linear(config.hidden_width, config.hidden_width), activation()])
        layers.append(nn.Linear(config.hidden_width, 1))
        self.net = nn.Sequential(*layers)
        dtype = torch.float64 if config.dtype == "float64" else torch.float32
        self.to(dtype=dtype)

    def forward(self, x):
        return self.net(x)
