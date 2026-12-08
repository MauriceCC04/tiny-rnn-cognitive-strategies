"""Classical cognitive models for two-option reversal learning.

Forms follow Ji-An et al. (2025) Methods, 'Models for the reversal learning
task':
  mf1    model-free RL, d = 1, fully anti-correlated values (eq. 7)
  mf2    model-free RL, d = 2, independent Q-learning (eq. 8)
  bayes  Bayesian latent-state inference, d = 1 (eqs. 5-6)
Choice probabilities come from softmax(beta * dynamical variables) with no
extra bias term, as written in the paper.

Variants added so the classical models are not handicapped relative to the
GRU, whose readout has a bias term (not in the paper's equations as written;
they are our additions, in the spirit of its model-free variants with
perseveration/'inertia'):
  mf1b   mf1 plus a constant side bias b (still d = 1)
  bayesb bayes plus a constant side bias b (still d = 1)
  mfp    mf1 plus side bias plus a perseveration trace k that moves toward
         +1 after A1 and -1 after A2 at rate tau, weighted by phi (d = 2)

Implementation choice (not specified in the paper text we used): the Bayes
model's reward likelihood is symmetric, P(r=1 | chosen action is the better
one) = p and P(r=1 | worse one) = 1 - p, with p fitted.

Every model is a (state, step, logit) triple vectorised over blocks, so the
same code scores recorded choices and simulates new ones. Every block starts
from the same initial state, like the GRUs (zero hidden state).
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class CognitiveSpec:
    name: str
    label: str
    dimensions: int
    params: tuple
    bounds: tuple
    init_ranges: tuple


A, B = (0.001, 0.999), (0.001, 30)
BIAS, PS, P = (-5, 5), (0.0005, 0.5), (0.501, 0.999)
SPECS = {
    "mf1": CognitiveSpec("mf1", "Model-free RL (d=1)", 1, ("alpha", "beta"),
                         (A, B), ((0.05, 0.8), (0.5, 8))),
    "mf2": CognitiveSpec("mf2", "Q-learning (d=2)", 2, ("alpha", "beta"),
                         (A, B), ((0.05, 0.8), (0.5, 8))),
    "bayes": CognitiveSpec("bayes", "Bayesian inference (d=1)", 1,
                           ("beta", "p_switch", "p_reward"), (B, PS, P),
                           ((0.5, 8), (0.01, 0.2), (0.55, 0.9))),
    "mf1b": CognitiveSpec("mf1b", "Model-free RL + bias (d=1)", 1,
                          ("alpha", "beta", "bias"), (A, B, BIAS),
                          ((0.05, 0.8), (0.5, 8), (-0.5, 0.5))),
    "bayesb": CognitiveSpec("bayesb", "Bayesian + bias (d=1)", 1,
                            ("beta", "p_switch", "p_reward", "bias"), (B, PS, P, BIAS),
                            ((0.5, 8), (0.01, 0.2), (0.55, 0.9), (-0.5, 0.5))),
    "mfp": CognitiveSpec("mfp", "Model-free RL + bias + perseveration (d=2)", 2,
                         ("alpha", "beta", "bias", "tau", "phi"),
                         (A, B, BIAS, A, (-10, 10)),
                         ((0.05, 0.8), (0.5, 8), (-0.5, 0.5), (0.1, 0.9), (-1, 1))),
}


def _family(name):
    return "bayes" if name.startswith("bayes") else "mf"


def init_state(name, n):
    if _family(name) == "bayes":
        return {"belief": np.full(n, 0.5)}  # P(action 0 is the better option)
    state = {"q": np.zeros((n, 2))}
    if name == "mfp":
        state["k"] = np.zeros(n)
    return state


def logit(name, params, state):
    """Log odds of choosing action 0 (A1) in the current state."""
    if _family(name) == "bayes":
        beta = params[0]
        out = beta * (2 * state["belief"] - 1)
        return out + (params[3] if name == "bayesb" else 0.0)
    beta = params[1]
    out = beta * (state["q"][:, 0] - state["q"][:, 1])
    if name in ("mf1b", "mfp"):
        out = out + params[2]
    if name == "mfp":
        out = out + params[4] * state["k"]
    return out


def step(name, params, state, action, reward):
    """New state after observing (action, reward) for every block."""
    reward = np.asarray(reward, dtype=float)
    n = len(action)
    rows = np.arange(n)
    if _family(name) == "bayes":
        p_switch, p = params[1], params[2]
        belief = state["belief"]
        good = np.where(reward == 1, p, 1 - p)  # likelihood if chosen is better
        bad = np.where(reward == 1, 1 - p, p)
        like0 = np.where(action == 0, good, bad)
        like1 = np.where(action == 1, good, bad)
        post = like0 * belief / (like0 * belief + like1 * (1 - belief))
        return {"belief": (1 - p_switch) * post + p_switch * (1 - post)}
    alpha = params[0]
    q = state["q"].copy()
    if name == "mf2":
        q[rows, action] += alpha * (reward - q[rows, action])
    else:  # eq. 7 keeps Q(A1) = -Q(A2)
        chosen = q[rows, action] + alpha * (reward - q[rows, action])
        q[rows, action] = chosen
        q[rows, 1 - action] = -chosen
    new = {"q": q}
    if name == "mfp":
        tau = params[3]
        new["k"] = state["k"] + tau * (np.where(action == 0, 1.0, -1.0) - state["k"])
    return new


def logits(name: str, params, actions: np.ndarray, rewards: np.ndarray) -> np.ndarray:
    """Log odds of choosing action 0 before each trial; shape [block, trial]."""
    actions = np.asarray(actions)
    n, trials = actions.shape
    out = np.empty((n, trials))
    state = init_state(name, n)
    for t in range(trials):
        out[:, t] = logit(name, params, state)
        state = step(name, params, state, actions[:, t], rewards[:, t])
    return out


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


def simulate(name, params, best_initial, reversal_index, trials, rng,
             p_high=0.7):
    """Closed-loop choices and rewards in the 70/30 reversal task.

    best_initial, reversal_index: arrays, one entry per simulated block.
    Returns (actions, rewards), each [block, trial].
    """
    best_initial = np.asarray(best_initial)
    reversal_index = np.asarray(reversal_index)
    n = len(best_initial)
    actions = np.empty((n, trials), dtype=np.int64)
    rewards = np.empty((n, trials), dtype=np.int64)
    state = init_state(name, n)
    for t in range(trials):
        p0 = 1 / (1 + np.exp(-logit(name, params, state)))
        a = np.where(rng.random(n) < p0, 0, 1)
        best = np.where(t < reversal_index, best_initial, 1 - best_initial)
        r = (rng.random(n) < np.where(a == best, p_high, 1 - p_high)).astype(np.int64)
        actions[:, t], rewards[:, t] = a, r
        state = step(name, params, state, a, r)
    return actions, rewards


def phase_curve(name: str, params, action: int, reward: int, grid: int = 201):
    """Logit and logit change after one input, over the reachable state range.

    Defined for the d = 1 models (mf1, mf1b, bayes, bayesb).
    """
    if name in ("mf1", "mf1b"):
        q1 = np.linspace(-1, 1, grid)
        state = {"q": np.stack([q1, -q1], axis=1)}
    elif name in ("bayes", "bayesb"):
        state = {"belief": np.linspace(0.001, 0.999, grid)}
    else:
        raise ValueError("phase portraits are defined here for d = 1 models only")
    before = logit(name, params, state)
    after = logit(name, params, step(name, params, state, np.full(grid, action),
                                     np.full(grid, reward)))
    return before, after - before
