"""Figures for the reduced monkey reversal comparison."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import TrialBlock
from .model import ChoiceGRU


def plot_phase(model: ChoiceGRU, blocks: list[TrialBlock],
               destination: str | Path, label: str) -> None:
    """Plot logit change against current logit for four discrete outcomes."""
    if model.units != 1 or not model.switching:
        raise ValueError("This plot requires a one-unit switching GRU")
    colors = {(0, 0): "#95b9df", (0, 1): "#205795",
              (1, 0): "#e6a3a0", (1, 1): "#a43132"}
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    h = torch.linspace(-1, 1, 251, dtype=model.readout.weight.dtype)[:, None]
    with torch.no_grad():
        logit = model.readout(h)[:, 0] - model.readout(h)[:, 1]
        for action in (0, 1):
            for reward in (0, 1):
                actions = torch.full((len(h),), action, dtype=torch.long)
                rewards = torch.full((len(h),), reward, dtype=torch.long)
                updated = model.step(h, actions, rewards)
                nxt = model.readout(updated)
                delta = nxt[:, 0] - nxt[:, 1] - logit
                x, y = logit.numpy(), delta.numpy()
                order = np.argsort(x)
                ax.plot(x[order], y[order], color=colors[action, reward],
                        label=f"A{action + 1}, reward {reward}", linewidth=2)
        # Dots show states actually visited on held-out trials.
        for block in blocks:
            hidden = h.new_zeros((1, 1))
            for a, r in zip(block.action[:-1], block.reward[:-1]):
                before = model.readout(hidden)[0]
                after_h = model.step(hidden, torch.tensor([int(a)]),
                                     torch.tensor([int(r)]))
                after = model.readout(after_h)[0]
                old_logit = before[0] - before[1]
                change = after[0] - after[1] - old_logit
                ax.scatter(float(old_logit), float(change), s=5,
                           color=colors[int(a), int(r)], alpha=0.12,
                           linewidths=0)
                hidden = after_h
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="gray", linewidth=0.7, linestyle=":")
    ax.set_xlabel("Current logit: log P(A1) / P(A2)")
    ax.set_ylabel("Change in logit after outcome")
    ax.set_title(f"{label}: one-unit GRU dynamics")
    ax.legend(frameon=False, ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
