"""Free-running reversal-task simulation for the Fig. 1f-style summary."""

import numpy as np
from scipy.special import expit

from .baseline import QLearning
from .data import TrialBlock


def simulate_choices(model, block: TrialBlock, rollouts: int,
                     rng: np.random.Generator) -> np.ndarray:
    """Sample [rollout, trial] choices from a fitted policy and 70/30 task.

    The block supplies only task settings (initial best option and reversal
    time). Held-out animal choices and outcomes are not replayed here.
    """
    if block.best_initial is None or block.reversal_index is None:
        raise ValueError("Task needs a best action and reversal marker")
    if rollouts < 1:
        raise ValueError("rollouts must be positive")
    choices = np.empty((rollouts, len(block.action)), dtype=np.int64)
    is_q = isinstance(model, QLearning)
    if is_q:
        q = np.zeros((rollouts, 2))
    else:
        import torch
        from .model import ChoiceGRU

        if not isinstance(model, ChoiceGRU):
            raise TypeError("Expected a fitted QLearning or ChoiceGRU model")
        model.eval()
        hidden = model.readout.weight.new_zeros((rollouts, model.units))

    for t in range(len(block.action)):
        if is_q:
            p0 = expit(model.beta * (q[:, 0] - q[:, 1]) + model.bias)
        else:
            with torch.no_grad():
                p0 = torch.softmax(model.readout(hidden), dim=-1)[:, 0].cpu().numpy()
        action = np.where(rng.random(rollouts) < p0, 0, 1)
        choices[:, t] = action
        best = block.best_initial if t < block.reversal_index else 1 - block.best_initial
        reward = (rng.random(rollouts) < np.where(action == best, 0.7, 0.3)).astype(int)
        if is_q:
            rows = np.arange(rollouts)
            q[rows, action] += model.alpha * (reward - q[rows, action])
        else:
            with torch.no_grad():
                hidden = model.step(hidden, torch.as_tensor(action),
                                    torch.as_tensor(reward))
    return choices


def reversal_curve(model, test: list[TrialBlock], rollouts: int = 200,
                   seed: int = 0) -> dict:
    """Aggregate around each held-out reversal with block bootstrap CIs."""
    if not test:
        raise ValueError("No held-out blocks")
    rng = np.random.default_rng(seed)
    offsets = np.arange(-20, 21)
    observed = np.full((len(test), len(offsets)), np.nan)
    simulated = np.full_like(observed, np.nan)
    for i, block in enumerate(test):
        choices = simulate_choices(model, block, rollouts, rng)
        index = offsets + block.reversal_index
        valid = (index >= 0) & (index < len(block.action))
        observed[i, valid] = (block.action[index[valid]] == block.best_initial)
        simulated[i, valid] = (choices[:, index[valid]] == block.best_initial).mean(axis=0)

    def summarize(values):
        means, low, high = [], [], []
        for col in values.T:
            clean = col[np.isfinite(col)]
            means.append(float(clean.mean()))
            draws = rng.choice(clean, size=(1000, len(clean)), replace=True).mean(axis=1)
            lo, hi = np.quantile(draws, (0.025, 0.975))
            low.append(float(lo))
            high.append(float(hi))
        return {"mean": means, "ci_low": low, "ci_high": high}

    return {"offsets": offsets.tolist(), "n_test_blocks": len(test),
            "rollouts_per_block": rollouts, "observed": summarize(observed),
            "simulated": summarize(simulated)}
