"""Error metrics of the trained maps."""

from collections.abc import Callable
from typing import Any

import numpy as np
from motulator.drive.utils import BaseValues


# %%
def _print_errors(name: str, x: Any, x_map: Any, scale: float, unit: str) -> None:
    """Print the errors of the map divided by the scale."""
    err = np.abs(np.asarray(x_map) - np.asarray(x)) / scale
    rms, std = np.sqrt(np.mean(err**2)), np.std(err)
    print(
        f"{name}: rms={rms:.3f} {unit}, max={np.max(err):.3f} {unit}, "
        f"std={std:.3f} {unit}"
    )


def _evaluate_map(
    map_fcn: Callable, x: np.ndarray, harmonics: list[np.ndarray]
) -> tuple[Any, Any]:
    """Evaluate the map, giving also the torque with the spatial harmonics."""
    if harmonics:
        return map_fcn(x, np.exp(1j * harmonics[0]))
    return map_fcn(x), None


def _print_torque_errors(
    harmonics: list[np.ndarray], tau_m_map: Any, base: BaseValues | None
) -> None:
    """Print the errors of the torque per pole pair, if the map gives it."""
    if harmonics:
        scale, unit = (1.0, "Nm") if base is None else (base.tau / base.n_p, "p.u.")
        _print_errors("Torque", harmonics[1], tau_m_map, scale, unit)


def print_current_map_errors(
    current_map: Callable, data: tuple[np.ndarray, ...], base: BaseValues | None = None
) -> None:
    """
    Print the errors of a current map.

    The root-mean-square value, the maximum, and the standard deviation of the error
    magnitude are printed.

    Parameters
    ----------
    current_map : Callable
        Current map, e.g., `~motulator.drive.gradnet.CurrentMap` or, with spatial
        harmonics, `~motulator.drive.gradnet.CurrentMapWithHarmonics`.
    data : tuple[ndarray, ...]
        Reference data `(psi_s_dq, i_s_dq)` or, with spatial harmonics,
        `(psi_s_dq, i_s_dq, theta_m, tau_m)`, see `get_training_data`.
    base : ~motulator.drive.utils.BaseValues, optional
        Base values for scaling the errors. If not given, the errors are in SI units,
        that of the torque per pole pair.

    """
    psi_s_dq, i_s_dq, *harmonics = data
    i_s_dq_map, tau_m_map = _evaluate_map(current_map, psi_s_dq, harmonics)
    scale, unit = (1.0, "A") if base is None else (base.i, "p.u.")
    _print_errors("Current", i_s_dq, i_s_dq_map, scale, unit)
    _print_torque_errors(harmonics, tau_m_map, base)


def print_flux_map_errors(
    flux_map: Callable, data: tuple[np.ndarray, ...], base: BaseValues | None = None
) -> None:
    """
    Print the errors of a flux map.

    The root-mean-square value, the maximum, and the standard deviation of the error
    magnitude are printed.

    Parameters
    ----------
    flux_map : Callable
        Flux map, e.g., `~motulator.drive.gradnet.FluxMap` or, with spatial harmonics,
        `~motulator.drive.gradnet.FluxMapWithHarmonics`.
    data : tuple[ndarray, ...]
        Reference data `(psi_s_dq, i_s_dq)` or, with spatial harmonics,
        `(psi_s_dq, i_s_dq, theta_m, tau_m)`, see `get_training_data`.
    base : ~motulator.drive.utils.BaseValues, optional
        Base values for scaling the errors. If not given, the errors are in SI units,
        that of the torque per pole pair.

    """
    psi_s_dq, i_s_dq, *harmonics = data
    psi_s_dq_map, tau_m_map = _evaluate_map(flux_map, i_s_dq, harmonics)
    scale, unit = (1.0, "Vs") if base is None else (base.psi, "p.u.")
    _print_errors("Flux linkage", psi_s_dq, psi_s_dq_map, scale, unit)
    _print_torque_errors(harmonics, tau_m_map, base)
