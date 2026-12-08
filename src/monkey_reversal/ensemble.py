"""Train many tiny GRUs at once, one per (outer fold, inner round, seed).

Every ensemble member has its own parameters and its own train/validation
block masks. Adam updates each parameter element independently, and the
total loss is a sum of per-member losses, so members never share gradients:
this is numerically the same as fitting them one at a time, only faster.

Equations follow Ji-An et al. (2025) Methods, eq. 1 (vanilla GRU) and eq. 2
(switching GRU), with the PyTorch GRUCell gate order (reset, update, new).
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .model import ChoiceGRU


class EnsembleGRU(nn.Module):
    def __init__(self, members: int, units: int, switching: bool,
                 generator: torch.Generator):
        super().__init__()
        self.members, self.units, self.switching = members, units, switching
        g, d = generator, units

        def normal(*shape, std):
            return nn.Parameter(torch.randn(*shape, generator=g, dtype=torch.float64) * std)

        def uniform(*shape, bound):
            return nn.Parameter((torch.rand(*shape, generator=g, dtype=torch.float64) * 2 - 1) * bound)

        if switching:
            # Same initialisation as ChoiceGRU(switching=True).
            self.weight_hh = normal(members, 4, 3 * d, d, std=0.15)
            self.bias_ih = normal(members, 4, 3 * d, std=0.15)
            self.bias_hh = nn.Parameter(torch.zeros(members, 4, 3 * d, dtype=torch.float64))
        else:
            # Same initialisation as torch.nn.GRUCell.
            k = 1 / np.sqrt(d)
            self.weight_ih = uniform(members, 3 * d, 3, bound=k)
            self.weight_hh = uniform(members, 3 * d, d, bound=k)
            self.bias_ih = uniform(members, 3 * d, bound=k)
            self.bias_hh = uniform(members, 3 * d, bound=k)
        k = 1 / np.sqrt(d)  # nn.Linear initialisation
        self.readout_weight = uniform(members, 2, d, bound=k)
        self.readout_bias = uniform(members, 2, bound=k)

    def readout(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.einsum("mad,mbd->mba", self.readout_weight, hidden) + \
            self.readout_bias[:, None]

    def step(self, hidden, action, reward):
        if self.switching:
            index = 2 * action + reward
            gi = self.bias_ih[:, index]
            gh = (self.weight_hh[:, index] @ hidden.unsqueeze(-1)).squeeze(-1) + \
                self.bias_hh[:, index]
        else:
            x = torch.stack((action, action, reward), dim=-1).to(hidden.dtype)
            gi = torch.einsum("mgi,bi->mbg", self.weight_ih, x) + self.bias_ih[:, None]
            gh = torch.einsum("mgd,mbd->mbg", self.weight_hh, hidden) + self.bias_hh[:, None]
        ir, iz, inn = gi.chunk(3, dim=-1)
        hr, hz, hn = gh.chunk(3, dim=-1)
        reset = torch.sigmoid(ir + hr)
        update = torch.sigmoid(iz + hz)
        candidate = torch.tanh(inn + reset * hn)
        return (1 - update) * candidate + update * hidden

    def forward(self, actions, rewards):
        """Return [member, block, trial, 2] scores; trial t sees only < t."""
        hidden = actions.new_zeros((self.members, actions.shape[0], self.units),
                                   dtype=torch.float64)
        scores = []
        for t in range(actions.shape[1]):
            scores.append(self.readout(hidden))
            if t + 1 < actions.shape[1]:
                hidden = self.step(hidden, actions[:, t], rewards[:, t])
        return torch.stack(scores, dim=2)

    def block_nll(self, actions, rewards):
        """Summed NLL per [member, block]."""
        scores = self(actions, rewards)
        logp = torch.log_softmax(scores, dim=-1)
        chosen = logp.gather(-1, actions[None, :, :, None].expand(
            self.members, -1, -1, 1)).squeeze(-1)
        return -chosen.sum(dim=-1)

    def member(self, i: int) -> ChoiceGRU:
        """Copy member i into an ordinary ChoiceGRU for plotting/simulation."""
        model = ChoiceGRU(self.units, self.switching).double()
        with torch.no_grad():
            if self.switching:
                model.weight_hh.copy_(self.weight_hh[i])
                model.bias_ih.copy_(self.bias_ih[i])
                model.bias_hh.copy_(self.bias_hh[i])
            else:
                model.cell.weight_ih.copy_(self.weight_ih[i])
                model.cell.weight_hh.copy_(self.weight_hh[i])
                model.cell.bias_ih.copy_(self.bias_ih[i])
                model.cell.bias_hh.copy_(self.bias_hh[i])
            model.readout.weight.copy_(self.readout_weight[i])
            model.readout.bias.copy_(self.readout_bias[i])
        model.eval()
        return model


@dataclass
class EnsembleFit:
    model: EnsembleGRU  # parameters restored to each member's best epoch
    best_epoch: np.ndarray
    train_nll: np.ndarray  # per-trial NLL at the best epoch
    validation_nll: np.ndarray
    epochs_run: int


def fit_ensemble(actions: torch.Tensor, rewards: torch.Tensor,
                 train_mask: np.ndarray, validation_mask: np.ndarray,
                 units: int, switching: bool, seed: int = 0, lr: float = 0.005,
                 l1_weight: float = 1e-5, patience: int = 200,
                 max_epochs: int = 20000, log_every: int = 500) -> EnsembleFit:
    """Full-batch Adam with per-member early stopping on validation NLL.

    train_mask / validation_mask: boolean [member, block]. Test blocks must be
    False in both, so they never influence fitting or stopping.
    """
    if (train_mask & validation_mask).any():
        raise ValueError("train and validation blocks overlap")
    members = train_mask.shape[0]
    generator = torch.Generator().manual_seed(seed)
    model = EnsembleGRU(members, units, switching, generator)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    trials = actions.shape[1]
    tm = torch.as_tensor(train_mask, dtype=torch.float64)
    vm = torch.as_tensor(validation_mask, dtype=torch.float64)
    n_train, n_val = tm.sum(1) * trials, vm.sum(1) * trials

    best_val = np.full(members, np.inf)
    best_epoch = np.zeros(members, dtype=int)
    best_train = np.full(members, np.nan)
    stopped = np.zeros(members, dtype=bool)
    snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}
    epoch = 0
    for epoch in range(max_epochs):
        optimizer.zero_grad()
        per_block = model.block_nll(actions, rewards)
        train_nll = (per_block * tm).sum(1) / n_train
        val_nll = ((per_block * vm).sum(1) / n_val).detach().numpy()
        improved = (val_nll < best_val - 1e-9) & ~stopped
        if improved.any():
            idx = torch.as_tensor(np.flatnonzero(improved))
            for k, v in model.state_dict().items():
                snapshot[k][idx] = v.detach()[idx]
            best_val[improved] = val_nll[improved]
            best_epoch[improved] = epoch
            best_train[improved] = train_nll.detach().numpy()[improved]
        stopped |= (epoch - best_epoch) >= patience
        if stopped.all():
            break
        loss = train_nll.sum() + l1_weight * model.weight_hh.abs().sum()
        loss.backward()
        optimizer.step()
        if log_every and epoch % log_every == 0:
            print(f"    epoch {epoch}: {stopped.sum()}/{members} stopped, "
                  f"median val {np.median(best_val):.4f}", flush=True)
    model.load_state_dict(snapshot)
    return EnsembleFit(model, best_epoch, best_train, best_val, epoch + 1)
