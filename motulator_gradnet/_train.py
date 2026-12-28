"""Classes and functions for training GradNet magnetic models."""

from collections.abc import Callable
from pathlib import Path
from typing import Literal, cast

import torch
from motulator.drive.utils import BaseValues
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import trange

from motulator_gradnet._dataset import BaseDataset, SpatialHarmonicsDataset, get_loader
from motulator_gradnet._gn import GradNet, PNormGradient, to_function


# %%
class Trainer:
    """
    Trainer class for GradNet models.

    The loss is computed from the output symmetrized about the d axis, in the same way
    as the maps of *motulator* evaluate the trained model.

    Parameters
    ----------
    model : GradNet
        The GradNet model to be trained.
    data_loader : DataLoader
        DataLoader providing the training data.
    dataset : BaseDataset | SpatialHarmonicsDataset
        Dataset used for training.
    mode : {"current_map", "flux_map"}
        Which map to learn.
    k : int | None
        Spatial harmonic order. If None, no harmonics are used.
    lr : float
        Learning rate for the optimizer.
    i_low : float, optional
        Current limit (p.u.) below which the data points are weighted by `weight_low`.
    weight_low : float, optional
        Loss weight of the data points with current magnitude below `i_low`. The
        default 1.0 gives the unweighted loss.

    """

    def __init__(
        self,
        model: GradNet,
        data_loader: DataLoader,
        dataset: BaseDataset | SpatialHarmonicsDataset,
        mode: Literal["current_map", "flux_map"],
        k: int | None,
        lr: float,
        i_low: float = 0.0,
        weight_low: float = 1.0,
    ) -> None:
        self.model = model
        self.data_loader = data_loader
        self.dataset = dataset
        self.mode: Literal["current_map", "flux_map"] = mode
        self.k = k
        self.i_low = i_low
        self.weight_low = weight_low
        # Mean weight over the training set, which normalizes the loss
        self.w_mean = float(self._point_weights(dataset.i_d, dataset.i_q).mean())
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    def train_epoch(self) -> float:
        """Train the model for one epoch and return total loss."""
        self.model.train()
        total_loss = 0.0
        for batch in self.data_loader:
            self.optimizer.zero_grad()
            loss = self._compute_batch_loss(batch)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss

    def _compute_batch_loss(self, batch):
        # Move batch to the same device as the model
        batch = tuple(x.to(next(self.model.parameters()).device) for x in batch)

        if self.k is None:
            return self._compute_loss_no_harmonics(batch)
        return self._compute_loss_with_harmonics(batch)

    def _output(self, inputs: Tensor) -> Tensor:
        """Return the output of the model symmetrized about the d axis."""
        # The q-axis component and the sine of the angle change their signs
        conj = inputs.new_tensor([1.0, -1.0]).repeat(inputs.shape[1] // 2)
        return 0.5 * (self.model(inputs) + conj * self.model(conj * inputs))

    def _point_weights(self, i_d: Tensor, i_q: Tensor) -> Tensor:
        """Return the loss weights of the data points with the given currents."""
        is_low = i_d**2 + i_q**2 < self.i_low**2
        return torch.where(is_low, self.weight_low, 1.0)

    def _compute_loss_no_harmonics(self, batch: tuple[Tensor, ...]) -> Tensor:
        """Compute loss for a batch without spatial harmonics."""
        inputs, targets = self.dataset.prepare_batch(batch, self.mode)
        output = self._output(inputs)
        w = self._point_weights(batch[2], batch[3]) / self.w_mean
        return _mse_loss(output, targets, w)

    def _compute_loss_with_harmonics(self, batch: tuple[Tensor, ...]) -> Tensor:
        """Compute loss for a batch with spatial harmonics."""
        k = cast(int, self.k)
        inputs, targets = self.dataset.prepare_batch(batch, self.mode, k)
        cos_t, sin_t, tau_m_theta = inputs[:, 2], inputs[:, 3], batch[5]
        output = self._output(inputs)
        # Per-unit torque component due to the spatial harmonics, dW/dtheta_m of the
        # co-energy or -dW/dtheta_m of the magnetic energy
        dW_dtheta = k * (cos_t * output[:, 3] - sin_t * output[:, 2])
        tau_m_theta_pred = -dW_dtheta if self.mode == "current_map" else dW_dtheta

        w = self._point_weights(batch[2], batch[3]) / self.w_mean
        loss_main = _mse_loss(output[:, :2], targets, w)
        loss_tau = _mse_loss(tau_m_theta_pred, tau_m_theta, w)
        return loss_main + loss_tau


def _mse_loss(output: Tensor, targets: Tensor, w: Tensor) -> Tensor:
    """Mean squared error weighted over the data points."""
    err2 = (output - targets) ** 2
    return (w * err2.reshape(len(w), -1).mean(dim=1)).mean()


# %%
def train_gradnet(  # noqa: PLR0913, PLR0917
    dataset_path: str | Path,
    base: BaseValues,
    is_flux_map: bool = False,
    k: int | None = None,
    num_modules: int = 1,
    embed_dim: int = 12,
    batch_size: int = 128,
    epochs: int = 2000,
    lr: float = 1e-3,
    save_model_path: str | Path | None = None,
    subsample: int = 1,
    subsample_offset: int = 0,
    activation: Callable[[], torch.nn.Module] = PNormGradient,
    device: torch.device | None = None,
    i_low: float = 0.0,
    weight_low: float = 1.0,
    seed: int = 42,
) -> None:
    """
    Train and save the GradNet model.

    The loss is computed from the output symmetrized about the d axis, in the same way
    as the maps of *motulator* evaluate the trained model. Hence, the dataset does not
    need to contain the points mirrored about the d axis.

    Parameters
    ----------
    dataset_path : str | Path
        Path of the npz file with the arrays `i_s_dq` (A) and `psi_s_dq` (Vs) and, with
        spatial harmonics, `theta_m` (rad) and `tau_m` (Nm, per pole pair).
    base : ~motulator.drive.utils.BaseValues
        Base values of the target machine. The training data are normalized with the
        base current and flux linkage, which are also stored in the model.
    is_flux_map : bool, optional
        If True, a flux map is trained, otherwise a current map, defaults to False.
    k : int, optional
        Spatial harmonic order. If not given, no harmonics are used.
    num_modules : int, optional
        Number of GradNet modules, defaults to 1.
    embed_dim : int, optional
        Embedding dimension for the GradNet modules, defaults to 12.
    batch_size : int, optional
        Batch size for training, defaults to 128.
    epochs : int, optional
        Number of training epochs, defaults to 2000.
    lr : float, optional
        Learning rate for the optimizer, defaults to 1e-3.
    save_model_path : str | Path, optional
        Path of the npz file to which the trained model is saved (see `to_function`),
        defaults to `model.npz` in the current directory.
    subsample : int, optional
        Subsampling factor for the training data, defaults to 1 (uses all data).
    subsample_offset : int, optional
        Index of the first data point taken in the subsampling, defaults to 0.
    activation : Callable[[], torch.nn.Module], optional
        Activation function factory, defaults to `PNormGradient`. The trained model is
        saved as a NumPy function, which supports the activations in `ACTIVATIONS`.
    device : torch.device, optional
        Device used in the training, defaults to CUDA if available, otherwise CPU.
    i_low : float, optional
        Current limit (A, peak value) defining the low-current region, defaults to 0.
    weight_low : float, optional
        Loss weight of the data points whose current magnitude is below `i_low`,
        defaults to 1 (unweighted loss). A weight above 1 improves the accuracy at low
        currents, where a uniform current grid has only a few points.
    seed : int, optional
        Seed of the random number generators, defaults to 42. The seed determines the
        initial weights and the order of the data points in the batches.

    """
    torch.manual_seed(seed)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize model and data
    mode = "flux_map" if is_flux_map else "current_map"
    in_dim = 4 if k is not None else 2
    mu_dim = 2

    # Per-unit data, normalized with the given base values
    data_loader = get_loader(
        dataset_path=dataset_path,
        base=base,
        k=k,
        batch_size=batch_size,
        subsample=subsample,
        subsample_offset=subsample_offset,
    )
    dataset = cast(BaseDataset | SpatialHarmonicsDataset, data_loader.dataset)

    model = GradNet(
        in_dim,
        mu_dim,
        num_modules,
        embed_dim,
        activation,
        mu_log0=-1.0,
        psi_base=dataset.psi_base,
        i_base=dataset.i_base,
    ).to(device)
    to_function(model)  # Raises if the model cannot be saved
    _print_training_info(model, dataset)
    i_low = i_low / dataset.i_base
    trainer = Trainer(model, data_loader, dataset, mode, k, lr, i_low, weight_low)
    for epoch in trange(epochs, desc="Training"):
        total_loss = trainer.train_epoch()
        if epoch % (epochs // 10 if epochs > 10 else 1) == 0 or epoch == epochs - 1:
            print(f"[Training {epoch}] Loss: {total_loss / len(data_loader):.6f}")

    # Save the model as a NumPy function
    if save_model_path is None:
        save_model_path = Path.cwd() / "model.npz"
    save_model_path = Path(save_model_path)
    save_model_path.parent.mkdir(parents=True, exist_ok=True)
    to_function(model).save(save_model_path)


# %%
def _print_training_info(
    model: GradNet, dataset: BaseDataset | SpatialHarmonicsDataset
) -> None:
    """Print information about the training configuration."""
    print(f"Activation: {type(model.blocks[0].act).__name__}")
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_trainable}")

    print(
        f"Normalization factors: "
        f"i_base={dataset.i_base:.2f}, "
        f"psi_base={dataset.psi_base:.2f}, "
        f"tau_base={1.5 * dataset.psi_base * dataset.i_base:.2f}"
    )
