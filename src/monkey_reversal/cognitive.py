"""Classical cognitive models for two-option reversal learning.

Forms follow Ji-An et al. (2025) Methods, 'Models for the reversal learning
task':
  mf1   model-free RL, d = 1, fully anti-correlated values (eq. 7)
  mf2   model-free RL, d = 2, independent Q-learning (eq. 8)
  bayes Bayesian latent-state inference, d = 1 (eqs. 5-6)
Choice probabilities come from softmax(beta * dynamical variables) with no
extra bias term, as written in the paper.

Implementation choice (not specified in the paper text we used): the Bayes
model's reward likelihood is symmetric, P(r=1 | chosen action is the better
one) = p and P(r=1 | worse one) = 1 - p, with p fitted. Parameters are
(alpha, beta) for mf1/mf2 and (beta, p_switch, p) for bayes.

All models are vectorised over blocks: every block starts from the same
initial state, like the GRUs (zero hidden state).
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class CognitiveSpec:
    name: str
    label: str
    dimensions: int
    bounds: tuple
    init_ranges: tuple


SPECS = {
    "mf1": CognitiveSpec("mf1", "Model-free RL (d=1)", 1,
                         ((0.001, 0.999), (0.001, 30)), ((0.05, 0.8), (0.5, 8))),
    "mf2": CognitiveSpec("mf2", "Q-learning (d=2)", 2,
                         ((0.001, 0.999), (0.001, 30)), ((0.05, 0.8), (0.5, 8))),
    "bayes": CognitiveSpec("bayes", "Bayesian inference (d=1)", 1,
                           ((0.001, 30), (0.0005, 0.5), (0.501, 0.999)),
                           ((0.5, 8), (0.01, 0.2), (0.55, 0.9))),
}


def logits(name: str, params, actions: np.ndarray, rewards: np.ndarray) -> np.ndarray:
    """Log odds of choosing action 0 before each trial; shape [block, trial]."""
    actions = np.asarray(actions)
    rewards = np.asarray(rewards, dtype=float)
    n, trials = actions.shape
    out = np.empty((n, trials))
    rows = np.arange(n)
    if name in ("mf1", "mf2"):
        alpha, beta = params
        q = np.zeros((n, 2))
        for t in range(trials):
            out[:, t] = beta * (q[:, 0] - q[:, 1])
            a, r = actions[:, t], rewards[:, t]
            if name == "mf2":
                q[rows, a] += alpha * (r - q[rows, a])
            else:
                chosen = q[rows, a] + alpha * (r - q[rows, a])
                q[rows, a] = chosen
                q[rows, 1 - a] = -chosen  # eq. 7 keeps Q(A1) = -Q(A2)
        return out
    if name == "bayes":
        beta, p_switch, p = params
        belief = np.full(n, 0.5)  # P(action 0 is the better option)
        for t in range(trials):
            out[:, t] = beta * (2 * belief - 1)
            a, r = actions[:, t], rewards[:, t]
            # Likelihood of the observed reward if action 0 / action 1 is better.
            like_if_0 = np.where(a == 0, np.where(r == 1, p, 1 - p),
                                 np.where(r == 1, 1 - p, p))
            like_if_1 = np.where(a == 1, np.where(r == 1, p, 1 - p),
                                 np.where(r == 1, 1 - p, p))
            post = like_if_0 * belief / (like_if_0 * belief + like_if_1 * (1 - belief))
            belief = (1 - p_switch) * post + p_switch * (1 - post)
        return out
    raise ValueError(f"unknown model {name}")


def block_nll(name, params, actions, rewards) -> np.ndarray:
    """Summed NLL per block."""
    l = logits(name, params, actions, rewards)
    return np.where(actions == 0, np.logaddexp(0, -l), np.logaddexp(0, l)).sum(1)


def fit(name: str, actions, rewards, rng: np.random.Generator):
    """Maximum likelihood fit from one random start (a 'seed')."""
    spec = SPECS[name]
    x0 = [rng.uniform(*r) for r in spec.init_ranges]
    trials = actions.size
    opt = minimize(lambda v: block_nll(name, v, actions, rewards).sum() / trials,
                   x0, method="L-BFGS-B", bounds=spec.bounds,
                   options={"maxiter": 500})
    return tuple(float(v) for v in opt.x)


def phase_curve(name: str, params, action: int, reward: int, grid: int = 201):
    """Logit and logit change after one input, over the reachable state range."""
    if name == "mf1":
        alpha, beta = params
        q1 = np.linspace(-1, 1, grid)  # Q(A1); Q(A2) = -Q(A1)
        q = np.stack([q1, -q1], axis=1)
        chosen = q[:, action] + alpha * (reward - q[:, action])
        new_q1 = chosen if action == 0 else -chosen
        return 2 * beta * q1, 2 * beta * (new_q1 - q1)
    if name == "bayes":
        beta, p_switch, p = params
        belief = np.linspace(0.001, 0.999, grid)
        like_good, like_bad = (p, 1 - p) if reward == 1 else (1 - p, p)
        l0, l1 = (like_good, like_bad) if action == 0 else (like_bad, like_good)
        post = l0 * belief / (l0 * belief + l1 * (1 - belief))
        new = (1 - p_switch) * post + p_switch * (1 - post)
        return beta * (2 * belief - 1), beta * 2 * (new - belief)
    raise ValueError("phase portraits are defined here for d = 1 models only")
