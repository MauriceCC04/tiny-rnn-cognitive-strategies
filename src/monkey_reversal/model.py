"""Single-layer GRUs for next-trial action prediction.

The one-unit switching GRU uses the discrete (action, reward) to select
recurrent weights and biases, as in Ji-An et al. Methods, equation 2.
The two-unit model uses the vanilla GRU of their equation 1.
"""

import torch
from torch import nn


class ChoiceGRU(nn.Module):
    def __init__(self, units: int, switching: bool = False):
        super().__init__()
        if units < 1:
            raise ValueError("units must be positive")
        self.units = units
        self.switching = switching
        if switching:
            # Index = 2 * last_action + last_reward: four discrete inputs.
            self.weight_hh = nn.Parameter(torch.empty(4, 3 * units, units))
            self.bias_ih = nn.Parameter(torch.zeros(4, 3 * units))
            self.bias_hh = nn.Parameter(torch.zeros(4, 3 * units))
            nn.init.normal_(self.weight_hh, std=0.15)
            nn.init.normal_(self.bias_ih, std=0.15)
        else:
            # Stage-two state equals action in this task, hence three inputs
            # (action, state, reward), matching the authors' vanilla GRU.
            self.cell = nn.GRUCell(input_size=3, hidden_size=units)
        self.readout = nn.Linear(units, 2)

    def step(self, hidden: torch.Tensor, action: torch.Tensor,
             reward: torch.Tensor) -> torch.Tensor:
        """Update hidden memory after observing one completed trial."""
        if not self.switching:
            x = torch.stack((action, action, reward), dim=1).to(hidden.dtype)
            return self.cell(x, hidden)

        index = 2 * action.long() + reward.long()
        input_gates = self.bias_ih[index]
        hidden_gates = torch.bmm(self.weight_hh[index], hidden.unsqueeze(-1))
        hidden_gates = hidden_gates.squeeze(-1) + self.bias_hh[index]
        ir, iz, inn = input_gates.chunk(3, dim=-1)
        hr, hz, hn = hidden_gates.chunk(3, dim=-1)
        reset = torch.sigmoid(ir + hr)
        update = torch.sigmoid(iz + hz)
        candidate = torch.tanh(inn + reset * hn)
        return (1 - update) * candidate + update * hidden

    def forward(self, actions: torch.Tensor,
                rewards: torch.Tensor) -> torch.Tensor:
        """Return [block, trial, action] scores; trial t sees history < t.

        Each 80-trial block has already been truncated. Initial state is zero,
        and its readout predicts the first retained action. The observed
        outcome at t updates memory only for the score at t+1.
        """
        if actions.shape != rewards.shape or actions.ndim != 2:
            raise ValueError("actions and rewards must have shape [block, trial]")
        hidden = self.readout.weight.new_zeros((actions.shape[0], self.units))
        scores = []
        for t in range(actions.shape[1]):
            scores.append(self.readout(hidden))
            if t + 1 < actions.shape[1]:
                hidden = self.step(hidden, actions[:, t], rewards[:, t])
        return torch.stack(scores, dim=1)

    def recurrent_weights(self) -> torch.Tensor:
        """Only recurrent weights receive the modest L1 penalty."""
        return self.weight_hh if self.switching else self.cell.weight_hh
