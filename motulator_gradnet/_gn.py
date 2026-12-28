"""
Gradient networks (GradNets) defined with PyTorch, and their conversion to NumPy.

A GradNet models the current map or the flux linkage map of a synchronous machine as
the gradient of a scalar state function, the magnetic energy or co-energy, so the map
is a conservative vector field by construction. The monotonicity of the
flux-linkage--current map is also ensured. A trained network is converted to the
NumPy function of *motulator* by `to_function`.

"""

from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F
from motulator.drive.gradnet import GradNetFunction
from torch import nn
from torch.nn import init


# %%
class Softmax(nn.Module):
    """Softmax activation function."""

    def __init__(self, beta_log0: float = 2.0) -> None:
        super().__init__()
        self.beta_log = nn.Parameter(torch.tensor(beta_log0, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(torch.exp(self.beta_log) * x, dim=-1)


# %%
class PNormGradient(nn.Module):
    """
    p-norm gradient activation function.

    Defined as the gradient of S(z) = (1 + sum((beta*z_n)**p))**(1/p)/beta, where p is a
    positive even integer. This potential function corresponds to a smooth p-norm, which
    is convex, thus guaranteeing monotonicity.

    Parameters
    ----------
    p : int, optional
        Exponent p, a positive even integer, defaults to 8.
    beta_log0 : float, optional
        Initial value of the logarithm of beta, defaults to 0.

    """

    def __init__(self, p: int = 8, beta_log0: float = 0.0) -> None:
        super().__init__()
        if p < 2 or p % 2 != 0:
            raise ValueError("p must be a positive even integer")
        self.p = p
        self.beta_log = nn.Parameter(torch.tensor(beta_log0, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.exp(self.beta_log) * x
        norm = 1 + torch.sum(x**self.p, dim=-1, keepdim=True)
        return x ** (self.p - 1) / norm ** (1 - 1 / self.p)


# %%
class Squareplus(nn.Module):
    """Rectifier-type activation function with one learnable parameter."""

    def __init__(self, beta_log0: float = -2.0) -> None:
        super().__init__()
        self.beta_log = nn.Parameter(torch.tensor(beta_log0, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * (x + torch.sqrt(x**2 + torch.exp(self.beta_log)))


# %%
class AlgebraicSigmoid(nn.Module):
    """Sigmoid-type activation function with one learnable parameter."""

    def __init__(self, beta_log0: float = -3.0) -> None:
        super().__init__()
        self.beta_log = nn.Parameter(torch.tensor(beta_log0, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / torch.sqrt(x**2 + torch.exp(self.beta_log))


# %%
class GradNetModule(nn.Module):
    """
    Gradient network module.

    Parameters
    ----------
    in_dim : int
        Input dimension.
    embed_dim : int
        Embedding dimension.
    activation : Callable[[], nn.Module]
        Activation factory.

    """

    def __init__(
        self, in_dim: int, embed_dim: int, activation: Callable[[], nn.Module]
    ) -> None:
        super().__init__()
        self.W = nn.Parameter(init.xavier_normal_(torch.empty(embed_dim, in_dim)))
        self.b = nn.Parameter(torch.zeros(embed_dim))
        self.act = activation()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.linear(x, weight=self.W, bias=self.b)
        z = self.act(z)
        z = F.linear(z, weight=self.W.T)
        return z


# %%
class GradNet(nn.Module):
    """
    Modular and monotone gradient network.

    Parameters
    ----------
    in_dim : int, optional
        Input dimension, defaults to 2.
    mu_dim : int, optional
        Dimension of the linear term, defaults to 2.
    num_modules : int, optional
        Number of GradNet modules, defaults to 1.
    embed_dim : int, optional
        Embedding dimension for the GradNet modules, defaults to 12.
    activation : Callable[[], nn.Module], optional
        Activation factory used by GradNet modules, defaults to Softmax.
    mu_log0 : float, optional
        Initial value for the linear term coefficients in log-domain, defaults to 1.0.
    psi_base : float, optional
        Base value of the flux linkage (Vs), defaults to 1.0. The network operates in
        per-unit quantities. The base values are stored in the model and used by the
        maps of *motulator* (e.g., `~motulator.drive.gradnet.CurrentMap`) to convert
        between SI units and per-unit quantities.
    i_base : float, optional
        Base value of the current (A), defaults to 1.0.

    """

    psi_base: torch.Tensor
    i_base: torch.Tensor

    def __init__(
        self,
        in_dim: int = 2,
        mu_dim: int = 2,
        num_modules: int = 1,
        embed_dim: int = 12,
        activation: Callable[[], nn.Module] = Softmax,
        mu_log0: float = 1.0,
        psi_base: float = 1.0,
        i_base: float = 1.0,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [GradNetModule(in_dim, embed_dim, activation) for _ in range(num_modules)]
        )
        self.bias = nn.Parameter(torch.zeros(in_dim))
        self.mu_log = nn.Parameter(torch.full((mu_dim,), mu_log0))
        self.non_mu_dim = in_dim - mu_dim
        # Base values for scaling
        self.register_buffer("psi_base", torch.tensor(psi_base, dtype=torch.float32))
        self.register_buffer("i_base", torch.tensor(i_base, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Add linear term and bias
        mu = F.pad(torch.exp(self.mu_log), (0, self.non_mu_dim))
        z = mu * x + self.bias
        # Add modules
        for block in self.blocks:
            z += block(x)
        return z


# Activations supported by the NumPy function of motulator
ACTIVATIONS = (Softmax, PNormGradient, Squareplus, AlgebraicSigmoid)


# %%
def to_function(model: GradNet) -> GradNetFunction:
    """
    Convert a trained model to the NumPy function of *motulator*.

    The modules of the model must have the same activation, one of `ACTIVATIONS`, with
    the same exponent `p`. The function is evaluated in double precision. It is saved to
    an npz file by its method `save` and loaded by
    `motulator.drive.gradnet.load_gradnet`.

    Parameters
    ----------
    model : GradNet
        Trained model.

    Returns
    -------
    ~motulator.drive.gradnet.GradNetFunction
        The model as a NumPy function.

    """
    activations = {(type(m.act), getattr(m.act, "p", 0)) for m in model.blocks}
    if len(activations) != 1:
        raise ValueError("The modules must have the same activation")
    act, p = activations.pop()
    if act not in ACTIVATIONS:
        name = f"{act.__module__}.{act.__qualname__}"
        raise ValueError(f"Activation {name} not supported, see ACTIVATIONS")
    par = {
        key: value.detach().cpu().numpy().astype(float)
        for key, value in model.state_dict().items()
    }
    modules = range(len(model.blocks))
    return GradNetFunction(
        W=np.stack([par[f"blocks.{k}.W"] for k in modules]),
        b=np.stack([par[f"blocks.{k}.b"] for k in modules]),
        beta_log=np.array([par[f"blocks.{k}.act.beta_log"] for k in modules]),
        mu_log=par["mu_log"],
        bias=par["bias"],
        activation=act.__name__,
        p=p,
        psi_base=float(par["psi_base"]),
        i_base=float(par["i_base"]),
    )
