"""
5.6-kW PM-SyRM, train flux map, FEM data with spatial harmonics
===============================================================

This example trains a GradNet flux linkage map for a four-pole 5.6-kW PM synchronous
reluctance machine (Baldor ECS101M0H7EF4) from a FEM dataset with spatial harmonics.

"""

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import motulator.drive.gradnet as gn
import numpy as np
from motulator.drive import utils

from motulator_gradnet import (
    PNormGradient,
    get_training_data,
    plot_output_vs_angle,
    plot_surface_vs_angle,
    print_flux_map_errors,
    train_gradnet,
)

nom = utils.NominalValues(U=460, I=8.8, f=60, P=5.6e3, tau=29.7)
base = utils.BaseValues.from_nominal(nom, n_p=2)

# %%
# Set up the paths and parameters.

p = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()

dataset_path = p / "datasets/baldor_fem.npz"
trained_path = p / "trained_models/baldor_fem_flux_map_harm_pnorm_d48_sub10.npz"
subsample = 10
k = 6
activation = PNormGradient

# %%
# Train the model.

if not trained_path.exists():
    train_gradnet(
        dataset_path=dataset_path,
        base=base,
        save_model_path=trained_path,
        is_flux_map=True,
        k=k,
        embed_dim=48,
        epochs=1000,
        subsample=subsample,
        activation=activation,
    )

# %%
# Load the dataset for comparison and split it into training and validation sets.

trn_data, val_data = get_training_data(
    dataset_path, subsample, other_keys=("theta_m", "tau_m")
)

# %%
# Load the GradNet model and create its callable.

model = gn.load_gradnet(trained_path)
harm_map = gn.FluxMapWithHarmonics(model, k=k)

# %%
# Evaluate the model at a single point.

i_s_dq_mtpa = -9 + 9j  # Approximately the rated MTPA current
theta_m = np.deg2rad(30)
psi_s_dq, tau_m = harm_map(i_s_dq_mtpa, np.exp(1j * theta_m))
print(f"Current: {i_s_dq_mtpa:.2f} A")
print(f"Angle: {np.rad2deg(theta_m):.2f} deg")
print(f"Flux linkage: {psi_s_dq:.2f} Vs")
print(f"Torque per pole pair: {tau_m:.2f} Nm")

# %%
# Plot the torque as a function of the q-axis current and the rotor angle at a constant
# d-axis current. The wireframe is at the grid points of the dataset.

ax = plot_surface_vs_angle(
    harm_map,
    input_range=np.arange(0, 26),
    fixed_value=i_s_dq_mtpa.real,
    theta_m_range=np.deg2rad(np.arange(0, 61, 2)),
    input="i_q",
    output="tau_m",
    base=base,
    trn_data=trn_data,
    val_data=val_data,
)
ax.set(xlim=(0, 2), ylim=(0, 60), zlim=(0, 1.5))
ax.set(xticks=[0, 1, 2], yticks=[0, 30, 60], zticks=[0, 0.5, 1, 1.5])
plt.show()

# %%
# Plot the torque as a function of the rotor angle at a constant current.

ax = plot_output_vs_angle(
    harm_map,
    fixed_value=i_s_dq_mtpa,
    theta_m_range=np.linspace(0, 2 * np.pi / k, 120),
    base=base,
    trn_data=trn_data,
    val_data=val_data,
)
ax.set(xlim=(0, 60), ylim=(0, 1), xticks=[0, 15, 30, 45, 60])
plt.show()

# %%
# Print the errors in the validation data.

print_flux_map_errors(harm_map, val_data, base)
