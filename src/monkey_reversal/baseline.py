"""Two-value model-free RL baseline (paper Methods, equation 8)."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .data import TrialBlock


@dataclass(frozen=True)
class QLearning:
    alpha: float
    beta: float
    bias: float

    def logits(self, block: TrialBlock) -> np.ndarray:
        """Log odds of choosing action 0, computed BEFORE each trial outcome."""
        q = np.zeros(2, dtype=float)
        values = np.empty(len(block.action))
        for t, (a, r) in enumerate(zip(block.action, block.reward)):
            values[t] = self.beta * (q[0] - q[1]) + self.bias
            q[a] += self.alpha * (r - q[a])
        return values


def nll(model: QLearning, blocks: list[TrialBlock]) -> float:
    if not blocks:
        raise ValueError("Cannot score an empty set of blocks")
    loss, count = 0.0, 0
    for block in blocks:
        l = model.logits(block)
        loss += np.where(block.action == 0, np.logaddexp(0, -l),
                         np.logaddexp(0, l)).sum()
        count += len(l)
    return float(loss / count)


def fit_q(train: list[TrialBlock], validation: list[TrialBlock],
          seed: int = 0, restarts: int = 4) -> tuple[QLearning, float]:
    """Fit only on training blocks; select initializations by validation NLL."""
    rng = np.random.default_rng(seed)
    fitted = []
    for _ in range(restarts):
        x0 = [rng.uniform(0.05, 0.6), rng.uniform(1, 9), rng.uniform(-0.5, 0.5)]
        opt = minimize(lambda v: nll(QLearning(*v), train), x0, method="L-BFGS-B",
                       bounds=[(0.001, 0.999), (0.001, 30), (-10, 10)],
                       options={"maxiter": 250})
        if not opt.success and not np.isfinite(opt.fun):
            raise RuntimeError(f"Q-learning fit failed: {opt.message}")
        model = QLearning(*map(float, opt.x))
        fitted.append((nll(model, validation), model))
    best_val, best_model = min(fitted, key=lambda pair: pair[0])
    return best_model, best_val


def fit_q_full(train: list[TrialBlock], seed: int = 0,
               restarts: int = 4) -> QLearning:
    """Fit Q-learning on every non-test block in one outer CV round.

    There are no Q-learning hyperparameters in this baseline. Choose the best
    numerical optimization restart by *training* likelihood; never look at
    outer test choices when choosing parameters or a restart.
    """
    if not train or restarts < 1:
        raise ValueError("Expected training blocks and a positive number of restarts")
    rng = np.random.default_rng(seed)
    fitted = []
    for _ in range(restarts):
        x0 = [rng.uniform(0.05, 0.6), rng.uniform(1, 9), rng.uniform(-0.5, 0.5)]
        opt = minimize(lambda v: nll(QLearning(*v), train), x0, method="L-BFGS-B",
                       bounds=[(0.001, 0.999), (0.001, 30), (-10, 10)],
                       options={"maxiter": 250})
        if not np.isfinite(opt.fun):
            raise RuntimeError(f"Q-learning optimization failed: {opt.message}")
        fitted.append((float(opt.fun), QLearning(*map(float, opt.x))))
    return min(fitted, key=lambda pair: pair[0])[1]
