"""Plots of the magnetic maps with spatial harmonics."""

from collections.abc import Callable
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from motulator.common.utils import set_style
from motulator.drive.utils import BaseValues
from mpl_toolkits.mplot3d.axes3d import Axes3D

type Component = Literal["i_d", "i_q", "psi_d", "psi_q", "tau_m"]


# %%
def _get_component(
    name: str, psi_s_dq: Any, i_s_dq: Any, tau_m: Any, base: BaseValues
) -> np.ndarray:
    """Get the values of the component, scaled with the base values."""
    if name == "tau_m":  # The torque values are per pole pair
        return base.n_p * np.asarray(tau_m) / base.tau
    x = i_s_dq / base.i if name.startswith("i") else psi_s_dq / base.psi
    return np.real(x) if name.endswith("d") else np.imag(x)


def _get_label(name: str, pu: bool) -> str:
    """Get the axis label of the component."""
    if name == "tau_m":
        if pu:
            return r"$\tau_\mathrm{m}$ (p.u.)"
        return r"$\tau_\mathrm{M}/n_\mathrm{p}$ (Nm)"
    symbol, unit = ("i", "A") if name.startswith("i") else (r"\psi", "Vs")
    return rf"${symbol}_\mathrm{{{name[-1]}}}$ ({'p.u.' if pu else unit})"


# %%
def plot_surface_vs_angle(
    map_fcn: Callable[[Any, Any], tuple[Any, Any]],
    input_range: np.ndarray,
    fixed_value: float,
    theta_m_range: np.ndarray,
    input: Literal["i_d", "i_q", "psi_d", "psi_q"] = "i_q",
    output: Component = "tau_m",
    base: BaseValues | None = None,
    trn_data: tuple[np.ndarray, ...] | None = None,
    val_data: tuple[np.ndarray, ...] | None = None,
    ax: Axes3D | None = None,
) -> Axes3D:
    """
    Plot an output component as a function of an input component and the rotor angle.

    Parameters
    ----------
    map_fcn : Callable
        Flux map or current map with spatial harmonics, e.g.,
        `~motulator.drive.gradnet.FluxMapWithHarmonics`.
    input_range : ndarray
        Values of the varied input component (A or Vs).
    fixed_value : float
        Value of the other input component (A or Vs).
    theta_m_range : ndarray
        Electrical rotor angles (rad).
    input : {"i_d", "i_q", "psi_d", "psi_q"}, optional
        Varied input component, defaults to "i_q".
    output : {"i_d", "i_q", "psi_d", "psi_q", "tau_m"}, optional
        Plotted component, defaults to "tau_m".
    base : ~motulator.drive.utils.BaseValues, optional
        Base values for scaling the maps. If not given, the maps are plotted in SI
        units, the torque per pole pair.
    trn_data : tuple[ndarray, ...], optional
        Training data `(psi_s_dq, i_s_dq, theta_m, tau_m)`, see `get_training_data`.
        The points at the fixed value of the other input component are shown in red.
    val_data : tuple[ndarray, ...], optional
        Validation data in the same form, shown in blue.
    ax : ~mpl_toolkits.mplot3d.axes3d.Axes3D, optional
        3D axes to plot on. If not given, a new figure is created.

    Returns
    -------
    ~mpl_toolkits.mplot3d.axes3d.Axes3D
        Axes of the plot.

    """
    pu = base is not None
    base = BaseValues.unity() if base is None else base
    if ax is None:
        set_style(plt.rcParams["text.usetex"])  # Keeps the choice of the LaTeX style
        ax = plt.figure().add_subplot(projection="3d")
        ax.view_init(elev=15, azim=-135)

    x, theta_m = np.meshgrid(input_range, theta_m_range, indexing="ij")
    x_dq = x + 1j * fixed_value if input.endswith("d") else fixed_value + 1j * x
    y_dq, tau_m = map_fcn(x_dq, np.exp(1j * theta_m))
    psi_s_dq, i_s_dq = (y_dq, x_dq) if input.startswith("i") else (x_dq, y_dq)
    grid = (
        _get_component(input, psi_s_dq, i_s_dq, tau_m, base),
        np.rad2deg(theta_m),
        _get_component(output, psi_s_dq, i_s_dq, tau_m, base),
    )
    ax.plot_surface(*grid, cmap="viridis", alpha=0.5)
    ax.plot_wireframe(*grid, color="k", linewidth=0.5, alpha=0.5)

    for data, style in ((val_data, "b."), (trn_data, "r*")):
        if data is None:
            continue
        psi_s_dq, i_s_dq, theta_m, tau_m = data
        x_dq = i_s_dq if input.startswith("i") else psi_s_dq
        x, other = np.imag(x_dq), np.real(x_dq)
        if input.endswith("d"):
            x, other = other, x
        # Points at the fixed value of the other component, within the range of the map
        k = np.isclose(other, fixed_value, atol=1e-5)
        for y, y_range in ((x, input_range), (theta_m, theta_m_range)):
            k &= (y >= np.min(y_range)) & (y <= np.max(y_range))
        points = (
            _get_component(input, psi_s_dq[k], i_s_dq[k], tau_m[k], base),
            np.rad2deg(theta_m[k]),
            _get_component(output, psi_s_dq[k], i_s_dq[k], tau_m[k], base),
        )
        ax.plot(*points, style, markersize=2, axlim_clip=True)

    ax.set_xlabel(_get_label(input, pu))
    ax.set_ylabel(r"$\vartheta_\mathrm{m}$ (deg)")
    ax.zaxis.set_rotate_label(False)
    ax.set_zlabel(_get_label(output, pu), rotation=90)
    return ax


# %%
def plot_output_vs_angle(
    map_fcn: Callable[[Any, Any], tuple[Any, Any]],
    fixed_value: complex,
    theta_m_range: np.ndarray,
    input: Literal["i_s_dq", "psi_s_dq"] = "i_s_dq",
    output: Component = "tau_m",
    base: BaseValues | None = None,
    trn_data: tuple[np.ndarray, ...] | None = None,
    val_data: tuple[np.ndarray, ...] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """
    Plot an output component as a function of the rotor angle at a fixed input.

    Parameters
    ----------
    map_fcn : Callable
        Flux map or current map with spatial harmonics, e.g.,
        `~motulator.drive.gradnet.FluxMapWithHarmonics`.
    fixed_value : complex
        Input of the map (A or Vs).
    theta_m_range : ndarray
        Electrical rotor angles (rad).
    input : {"i_s_dq", "psi_s_dq"}, optional
        Input of the map, the current for flux maps and the flux linkage for current
        maps, defaults to "i_s_dq".
    output : {"i_d", "i_q", "psi_d", "psi_q", "tau_m"}, optional
        Plotted component, defaults to "tau_m".
    base : ~motulator.drive.utils.BaseValues, optional
        Base values for scaling the maps. If not given, the maps are plotted in SI
        units, the torque per pole pair.
    trn_data : tuple[ndarray, ...], optional
        Training data `(psi_s_dq, i_s_dq, theta_m, tau_m)`, see `get_training_data`.
        The points at the fixed input are shown.
    val_data : tuple[ndarray, ...], optional
        Validation data in the same form.
    ax : ~matplotlib.axes.Axes, optional
        Axes to plot on. If not given, a new figure is created.

    Returns
    -------
    ~matplotlib.axes.Axes
        Axes of the plot.

    """
    pu = base is not None
    base = BaseValues.unity() if base is None else base
    if ax is None:
        set_style(plt.rcParams["text.usetex"])  # Keeps the choice of the LaTeX style
        ax = plt.subplots()[1]

    x_dq = np.full(np.shape(theta_m_range), complex(fixed_value))
    y_dq, tau_m = map_fcn(x_dq, np.exp(1j * theta_m_range))
    psi_s_dq, i_s_dq = (y_dq, x_dq) if input == "i_s_dq" else (x_dq, y_dq)
    z = _get_component(output, psi_s_dq, i_s_dq, tau_m, base)
    ax.plot(np.rad2deg(theta_m_range), z, "m", linewidth=1.5, label="Model")

    for data, style, label in (
        (val_data, "b.", "Validation"),
        (trn_data, "r*", "Training"),
    ):
        if data is None:
            continue
        psi_s_dq, i_s_dq, theta_m, tau_m = data
        x_dq = i_s_dq if input == "i_s_dq" else psi_s_dq
        k = np.isclose(x_dq, fixed_value, atol=1e-5)
        z = _get_component(output, psi_s_dq[k], i_s_dq[k], tau_m[k], base)
        ax.plot(np.rad2deg(theta_m[k]), z, style, alpha=0.6, label=label)

    ax.set_xlabel(r"$\vartheta_\mathrm{m}$ (deg)")
    ax.set_ylabel(_get_label(output, pu))
    ax.legend()
    return ax
