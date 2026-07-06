"""Small CPU fPINN benchmarks for the manufactured 1D+1 problem."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from mdfa.models.fpinn_torch import FPINNConfig, ScalarFPINN, require_torch
from mdfa.operators.fractional import caputo_power_exact, riesz_spectral_matrix
from mdfa.benchmarks.simulation_cases import solve_l1_implicit_scalar


FPINN_VARIANTS = {
    "weak_interior_anchor": {
        "description": "residual + weak manufactured interior anchor + hard IC/BC",
        "hard_constraints": True,
        "residual_weight": 1.0,
        "data_weight": 5.0e-2,
        "boundary_weight": 0.0,
    },
    "residual_only": {
        "description": "residual only with hard IC/BC",
        "hard_constraints": True,
        "residual_weight": 1.0,
        "data_weight": 0.0,
        "boundary_weight": 0.0,
    },
    "soft_standard_fpinn": {
        "description": "standard soft-constraint fPINN: residual + soft IC/BC",
        "hard_constraints": False,
        "residual_weight": 1.0,
        "data_weight": 0.0,
        "boundary_weight": 10.0,
    },
    "ic_bc_only_no_residual": {
        "description": "soft IC/BC only, no interior residual",
        "hard_constraints": False,
        "residual_weight": 0.0,
        "data_weight": 0.0,
        "boundary_weight": 10.0,
    },
}


def _torch_caputo_l1(u, alpha: float, dt: float):
    torch = require_torch()
    steps = u.shape[0] - 1
    weights = (
        torch.arange(1, steps + 1, dtype=u.dtype, device=u.device) ** (1.0 - alpha)
        - torch.arange(0, steps, dtype=u.dtype, device=u.device) ** (1.0 - alpha)
    )
    coeff = 1.0 / (torch.exp(torch.lgamma(torch.tensor(2.0 - alpha, dtype=u.dtype, device=u.device))) * dt**alpha)
    out = torch.zeros_like(u)
    for n in range(1, steps + 1):
        increments = torch.stack([u[n - j] - u[n - j - 1] for j in range(n)], dim=0)
        out[n] = coeff * torch.sum(weights[:n, None] * increments, dim=0)
    return out


def train_fpinn_1d_seed(
    seed: int,
    variant: str = "weak_interior_anchor",
    alpha: float = 0.65,
    space_order: float = 1.4,
    power: float = 3.0,
    length: float = 1.0,
    time_steps: int = 24,
    space_nodes: int = 24,
    epochs: int = 700,
    learning_rate: float = 2.0e-3,
    residual_weight: float | None = None,
    hidden_width: int = 32,
    hidden_layers: int = 3,
    activation: str = "tanh",
) -> dict[str, float | int | str]:
    """Train a small residual network for the 1D+1 manufactured benchmark."""

    if variant not in FPINN_VARIANTS:
        raise ValueError(f"unknown fPINN variant: {variant}")
    variant_config = FPINN_VARIANTS[variant]
    if residual_weight is None:
        residual_weight = float(variant_config["residual_weight"])
    else:
        residual_weight = float(residual_weight)
    data_weight = float(variant_config["data_weight"])
    boundary_weight = float(variant_config["boundary_weight"])
    hard_constraints = bool(variant_config["hard_constraints"])

    torch = require_torch()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    dtype = torch.float64
    device = torch.device("cpu")

    x_np = np.arange(1, space_nodes + 1, dtype=float) * length / (space_nodes + 1)
    t_np = np.linspace(0.0, 1.0, time_steps + 1)
    xx_np, tt_np = np.meshgrid(x_np, t_np)
    exact_np = (tt_np**power) * np.sin(np.pi * xx_np / length)
    forcing_np = (
        caputo_power_exact(t_np, alpha=alpha, power=power)[:, None]
        + (np.pi / length) ** space_order * (t_np**power)[:, None]
    ) * np.sin(np.pi * x_np / length)[None, :]

    x = torch.tensor(xx_np, dtype=dtype, device=device)
    t = torch.tensor(tt_np, dtype=dtype, device=device)
    exact = torch.tensor(exact_np, dtype=dtype, device=device)
    forcing = torch.tensor(forcing_np, dtype=dtype, device=device)
    riesz = torch.tensor(
        riesz_spectral_matrix(space_nodes, length=length, order=space_order),
        dtype=dtype,
        device=device,
    )
    inputs = torch.stack([x.reshape(-1), t.reshape(-1)], dim=1)
    model = ScalarFPINN(
        FPINNConfig(
            hidden_width=hidden_width,
            hidden_layers=hidden_layers,
            activation=activation,
            dtype="float64",
        )
    ).to(device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    dt = float(t_np[1] - t_np[0])
    boundary_loss_value = 0.0
    parameter_count = int(sum(param.numel() for param in model.parameters()))

    if not hard_constraints:
        t_line = torch.tensor(t_np, dtype=dtype, device=device)
        x_zero = torch.zeros_like(t_line)
        x_one = torch.full_like(t_line, length)
        boundary_inputs = torch.cat(
            [
                torch.stack([x_zero, t_line], dim=1),
                torch.stack([x_one, t_line], dim=1),
            ],
            dim=0,
        )
        x_initial = torch.tensor(x_np, dtype=dtype, device=device)
        t_initial = torch.zeros_like(x_initial)
        initial_inputs = torch.stack([x_initial, t_initial], dim=1)
    else:
        boundary_inputs = None
        initial_inputs = None

    start = time.perf_counter()
    final_loss = np.nan
    final_residual = np.nan
    initial_loss = np.nan
    min_loss = np.inf
    last_grad_norm = np.nan
    for _ in range(epochs):
        optimizer.zero_grad()
        raw = model(inputs).reshape(time_steps + 1, space_nodes)
        if hard_constraints:
            u = t * x * (length - x) * raw
        else:
            u = raw
        caputo = _torch_caputo_l1(u, alpha=alpha, dt=dt)
        space_term = u @ riesz.T
        residual = caputo[1:] + space_term[1:] - forcing[1:]
        residual_loss = torch.mean(residual**2)
        data_loss = torch.mean((u - exact) ** 2)
        boundary_loss = torch.tensor(0.0, dtype=dtype, device=device)
        if boundary_inputs is not None and initial_inputs is not None:
            boundary_values = model(boundary_inputs)
            initial_values = model(initial_inputs)
            boundary_loss = torch.mean(boundary_values**2) + torch.mean(initial_values**2)
        loss = residual_weight * residual_loss + data_weight * data_loss + boundary_weight * boundary_loss
        loss.backward()
        grad_sq = torch.tensor(0.0, dtype=dtype, device=device)
        for parameter in model.parameters():
            if parameter.grad is not None:
                grad_sq = grad_sq + torch.sum(parameter.grad.detach() ** 2)
        last_grad_norm = float(torch.sqrt(grad_sq).detach().cpu())
        optimizer.step()
        final_loss = float(loss.detach().cpu())
        final_residual = float(residual_loss.detach().cpu())
        boundary_loss_value = float(boundary_loss.detach().cpu())
        if not np.isfinite(initial_loss):
            initial_loss = final_loss
        min_loss = min(min_loss, final_loss)

    with torch.no_grad():
        raw = model(inputs).reshape(time_steps + 1, space_nodes)
        prediction = t * x * (length - x) * raw if hard_constraints else raw
        error = prediction - exact
        rel_l2 = float(torch.linalg.norm(error) / (torch.linalg.norm(exact) + 1e-15))
        max_abs = float(torch.max(torch.abs(error)))
    elapsed = time.perf_counter() - start
    loss_drop_decades = float(np.log10((initial_loss + 1e-30) / (final_loss + 1e-30)))

    return {
        "variant": variant,
        "description": str(variant_config["description"]),
        "seed": int(seed),
        "alpha": float(alpha),
        "space_order": float(space_order),
        "epochs": int(epochs),
        "space_nodes": int(space_nodes),
        "time_steps": int(time_steps),
        "hidden_layers": int(hidden_layers),
        "hidden_width": int(hidden_width),
        "activation": activation,
        "learning_rate": float(learning_rate),
        "residual_weight": float(residual_weight),
        "data_weight": float(data_weight),
        "boundary_weight": float(boundary_weight),
        "parameter_count": parameter_count,
        "initial_loss": float(initial_loss),
        "final_loss": final_loss,
        "min_loss": float(min_loss),
        "loss_drop_decades": loss_drop_decades,
        "final_grad_norm": float(last_grad_norm),
        "residual_mse": final_residual,
        "boundary_mse": boundary_loss_value,
        "relative_l2_error": rel_l2,
        "max_abs_error": max_abs,
        "seconds": float(elapsed),
        "device": "cpu",
        "dtype": "float64",
        "finite_metrics": bool(
            np.isfinite(
                [
                    final_loss,
                    final_residual,
                    rel_l2,
                    max_abs,
                    elapsed,
                    loss_drop_decades,
                    last_grad_norm,
                ]
            ).all()
        ),
    }


def fpinn_multiseed_benchmark(
    seeds: tuple[int, ...] = (11, 23, 37, 41, 53),
    epochs: int = 700,
    time_steps: int = 24,
    space_nodes: int = 24,
) -> pd.DataFrame:
    rows = [
        train_fpinn_1d_seed(
            seed=seed,
            variant="weak_interior_anchor",
            epochs=epochs,
            time_steps=time_steps,
            space_nodes=space_nodes,
        )
        for seed in seeds
    ]
    return pd.DataFrame(rows)


def finite_difference_1d_baseline(
    alpha: float = 0.65,
    space_order: float = 1.4,
    power: float = 3.0,
    length: float = 1.0,
    time_steps: int = 24,
    space_nodes: int = 24,
    timing_repeats: int = 100,
) -> dict[str, float | int | str]:
    """Direct L1/spectral finite-difference baseline on the fPINN grid."""

    def solve_once() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_np = np.arange(1, space_nodes + 1, dtype=float) * length / (space_nodes + 1)
        t_np = np.linspace(0.0, 1.0, time_steps + 1)
        shape = np.sin(np.pi * x_np / length)
        eigenvalue = (np.pi / length) ** space_order
        exact_coeff = t_np**power
        forcing = caputo_power_exact(t_np, alpha=alpha, power=power) + eigenvalue * exact_coeff
        numerical_coeff = solve_l1_implicit_scalar(
            forcing=forcing,
            times=t_np,
            alpha=alpha,
            lambda_value=eigenvalue,
            initial_value=0.0,
        )
        exact = exact_coeff[:, None] * shape[None, :]
        prediction = numerical_coeff[:, None] * shape[None, :]
        return exact, prediction, prediction - exact

    start = time.perf_counter()
    exact, prediction, error = solve_once()
    for _ in range(max(0, timing_repeats - 1)):
        exact, prediction, error = solve_once()
    elapsed = (time.perf_counter() - start) / max(1, timing_repeats)
    return {
        "variant": "finite_difference_l1",
        "description": f"direct implicit L1/spectral finite-difference baseline averaged over {timing_repeats} runs",
        "seed": -1,
        "alpha": float(alpha),
        "space_order": float(space_order),
        "epochs": 0,
        "space_nodes": int(space_nodes),
        "time_steps": int(time_steps),
        "hidden_layers": 0,
        "hidden_width": 0,
        "activation": "none",
        "learning_rate": 0.0,
        "residual_weight": 0.0,
        "data_weight": 0.0,
        "boundary_weight": 0.0,
        "parameter_count": 0,
        "initial_loss": np.nan,
        "final_loss": np.nan,
        "min_loss": np.nan,
        "loss_drop_decades": np.nan,
        "final_grad_norm": np.nan,
        "residual_mse": np.nan,
        "boundary_mse": np.nan,
        "relative_l2_error": float(np.linalg.norm(error) / (np.linalg.norm(exact) + 1e-15)),
        "max_abs_error": float(np.max(np.abs(error))),
        "seconds": float(elapsed),
        "device": "cpu",
        "dtype": "float64",
        "finite_metrics": True,
    }


def fpinn_ablation_benchmark(
    seeds: tuple[int, ...] = (11, 23, 37, 41, 53),
    epochs: int = 700,
    time_steps: int = 24,
    space_nodes: int = 24,
) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for variant in FPINN_VARIANTS:
        for seed in seeds:
            rows.append(
                train_fpinn_1d_seed(
                    seed=seed,
                    variant=variant,
                    epochs=epochs,
                    time_steps=time_steps,
                    space_nodes=space_nodes,
                )
            )
    rows.append(
        finite_difference_1d_baseline(
            time_steps=time_steps,
            space_nodes=space_nodes,
        )
    )
    return pd.DataFrame(rows)


def fpinn_sensitivity_benchmark(
    seeds: tuple[int, ...] = (11, 23, 37),
    alphas: tuple[float, ...] = (0.55, 0.65, 0.85),
    space_orders: tuple[float, ...] = (1.2, 1.4, 1.8),
    epochs: int = 350,
    time_steps: int = 24,
    space_nodes: int = 24,
) -> pd.DataFrame:
    """Small sensitivity grid over fractional memory and spatial order."""

    rows: list[dict[str, float | int | str]] = []
    for alpha in alphas:
        for space_order in space_orders:
            for seed in seeds:
                rows.append(
                    train_fpinn_1d_seed(
                        seed=seed,
                        variant="weak_interior_anchor",
                        alpha=alpha,
                        space_order=space_order,
                        epochs=epochs,
                        time_steps=time_steps,
                        space_nodes=space_nodes,
                    )
                )
    return pd.DataFrame(rows)


def fpinn_architecture_benchmark(
    seeds: tuple[int, ...] = (11, 23, 37),
    architectures: tuple[tuple[int, int], ...] = ((2, 16), (3, 32), (4, 48)),
    epochs: int = 450,
    time_steps: int = 24,
    space_nodes: int = 24,
) -> pd.DataFrame:
    """Compare small MLP widths/depths for the scalar fPINN."""

    rows: list[dict[str, float | int | str]] = []
    for hidden_layers, hidden_width in architectures:
        for seed in seeds:
            rows.append(
                train_fpinn_1d_seed(
                    seed=seed,
                    variant="weak_interior_anchor",
                    epochs=epochs,
                    time_steps=time_steps,
                    space_nodes=space_nodes,
                    hidden_layers=hidden_layers,
                    hidden_width=hidden_width,
                )
            )
    return pd.DataFrame(rows)


def fpinn_grid_benchmark(
    seeds: tuple[int, ...] = (11, 23, 37),
    grids: tuple[tuple[int, int], ...] = ((24, 24), (32, 32)),
    epochs: int = 500,
) -> pd.DataFrame:
    """Check whether the scalar fPINN result survives a modest grid increase."""

    rows: list[dict[str, float | int | str]] = []
    for time_steps, space_nodes in grids:
        for seed in seeds:
            rows.append(
                train_fpinn_1d_seed(
                    seed=seed,
                    variant="weak_interior_anchor",
                    epochs=epochs,
                    time_steps=time_steps,
                    space_nodes=space_nodes,
                )
            )
    return pd.DataFrame(rows)
