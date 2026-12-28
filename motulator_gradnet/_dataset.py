"""Dataset classes and data loaders for GradNet training."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from motulator.drive.utils import BaseValues
from torch import Tensor
from torch.utils.data import DataLoader, Dataset


def _training_indices(n: int, subsample: int, subsample_offset: int) -> np.ndarray:
    """Get the indices of the training points of a dataset with `n` points."""
    if not 0 <= subsample_offset < subsample:
        raise ValueError("subsample_offset must be in the range [0, subsample)")
    return np.arange(subsample_offset, n, subsample)


# %%
class BaseDataset(Dataset):
    """
    Base dataset class handling common fields.

    Parameters
    ----------
    dataset_path : str | Path
        Path to the npz file containing the dataset.
    base : ~motulator.drive.utils.BaseValues
        Base values of the target machine.
    subsample : int, optional
        Subsampling factor, defaults to 1 (no subsampling).
    subsample_offset : int, optional
        Index of the first data point taken in the subsampling, defaults to 0. The
        offset is in the range from 0 to ``subsample - 1``.

    """

    def __init__(
        self,
        dataset_path: str | Path,
        base: BaseValues,
        subsample: int = 1,
        subsample_offset: int = 0,
    ) -> None:
        with np.load(dataset_path) as data:
            i_full = data["i_s_dq"].flatten()
            psi_full = data["psi_s_dq"].flatten()
            # Apply subsampling
            indices = _training_indices(len(i_full), subsample, subsample_offset)
            # Load main fields
            i_s_dq = i_full[indices]
            psi_s_dq = psi_full[indices]
            # Tensor conversion
            self.psi_d = torch.tensor(psi_s_dq.real, dtype=torch.float32)
            self.psi_q = torch.tensor(psi_s_dq.imag, dtype=torch.float32)
            self.i_d = torch.tensor(i_s_dq.real, dtype=torch.float32)
            self.i_q = torch.tensor(i_s_dq.imag, dtype=torch.float32)
            # Get base values before calling _load_extra
            self.i_base = float(base.i)
            self.psi_base = float(base.psi)
            # Load additional fields if needed
            self._load_extra(data, indices)

        # Normalize data to per-unit values
        self.i_d /= self.i_base
        self.i_q /= self.i_base
        self.psi_d /= self.psi_base
        self.psi_q /= self.psi_base

    def _load_extra(self, data: Any, indices: np.ndarray) -> None:
        pass

    def __len__(self) -> int:
        return len(self.psi_d)

    def __getitem__(self, index: int) -> tuple[Tensor, ...]:
        return self.psi_d[index], self.psi_q[index], self.i_d[index], self.i_q[index]

    def prepare_batch(
        self,
        batch: tuple[Tensor, ...],
        mode: Literal["current_map", "flux_map"],
        k: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Prepare the inputs and the targets of the network from a batch."""
        psi_d, psi_q, i_d, i_q = batch[:4]
        inputs, targets = (psi_d, psi_q), (i_d, i_q)
        if mode == "flux_map":
            inputs, targets = targets, inputs
        if k is not None:
            theta_m = batch[4]
            inputs = (*inputs, torch.cos(k * theta_m), torch.sin(k * theta_m))
        return torch.stack(inputs, dim=1), torch.stack(targets, dim=1)


# %%
class SpatialHarmonicsDataset(BaseDataset):
    """
    Spatial harmonics dataset.

    Parameters
    ----------
    dataset_path : str | Path
        Path to the npz file containing the dataset.
    base : ~motulator.drive.utils.BaseValues
        Base values of the target machine.
    subsample : int, optional
        Subsampling factor, defaults to 1 (no subsampling).
    subsample_offset : int, optional
        Index of the first data point taken in the subsampling, defaults to 0. The
        offset is in the range from 0 to ``subsample - 1``.

    """

    def _load_extra(self, data: Any, indices: np.ndarray) -> None:
        # Load additional fields
        i_s_dq = data["i_s_dq"].flatten()[indices] / self.i_base
        psi_s_dq = data["psi_s_dq"].flatten()[indices] / self.psi_base
        theta_m = data["theta_m"].flatten()[indices]
        # Normalize torque by per-pole-pair base torque
        tau_base = 1.5 * self.i_base * self.psi_base
        tau_m = data["tau_m"].flatten()[indices] / tau_base
        tau_m_theta = tau_m - (i_s_dq * psi_s_dq.conj()).imag
        # Tensor conversion
        self.theta_m = torch.tensor(theta_m, dtype=torch.float32)
        self.tau_m_theta = torch.tensor(tau_m_theta, dtype=torch.float32)

    def __getitem__(self, index: int) -> tuple[Tensor, ...]:
        return (
            self.psi_d[index],
            self.psi_q[index],
            self.i_d[index],
            self.i_q[index],
            self.theta_m[index],  # Electrical angle (rad)
            self.tau_m_theta[index],  # Harmonic torque component (p.u.)
        )


# %%
def get_loader(
    dataset_path: str | Path,
    base: BaseValues,
    k: int | None,
    batch_size: int = 16,
    shuffle: bool = True,
    subsample: int = 1,
    subsample_offset: int = 0,
) -> DataLoader:
    """Create a DataLoader for GradNet training data."""
    dataset_cls = SpatialHarmonicsDataset if k is not None else BaseDataset
    dataset = dataset_cls(
        dataset_path=dataset_path,
        base=base,
        subsample=subsample,
        subsample_offset=subsample_offset,
    )
    return DataLoader(dataset=dataset, batch_size=batch_size, shuffle=shuffle)


# %%
def get_training_data(
    dataset_path: str | Path,
    subsample: int = 1,
    subsample_offset: int = 0,
    other_keys: Sequence[str] = (),
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """
    Get the training data and the validation data of a trained model.

    The training data are the points taken in the subsampling, and the validation data
    are the other points of the dataset.

    Parameters
    ----------
    dataset_path : str | Path
        Path to the npz file containing the dataset.
    subsample : int, optional
        Subsampling factor used in the training, defaults to 1 (no subsampling).
    subsample_offset : int, optional
        Index of the first data point taken in the subsampling, defaults to 0.
    other_keys : Sequence[str], optional
        Additional fields of the npz file to be returned after the flux linkage and
        the current, e.g., `("theta_m", "tau_m")`. Defaults to no additional fields.

    Returns
    -------
    tuple[tuple[ndarray, ...], tuple[ndarray, ...]]
        Training data and validation data, both `(psi_s_dq, i_s_dq, ...)`, where the
        arrays are flattened and in the units of the npz file.

    """
    with np.load(dataset_path) as data:
        fields = [data[key].flatten() for key in ("psi_s_dq", "i_s_dq", *other_keys)]
    is_trn = np.zeros(fields[0].shape, dtype=bool)
    is_trn[_training_indices(is_trn.size, subsample, subsample_offset)] = True
    return tuple(x[is_trn] for x in fields), tuple(x[~is_trn] for x in fields)
