"""Train one tiny RNN and keep the best validation epoch."""

from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from .data import TrialBlock
from .model import ChoiceGRU


def tensors(blocks: list[TrialBlock]) -> tuple[torch.Tensor, torch.Tensor]:
    if not blocks:
        raise ValueError("At least one block is required")
    return (torch.as_tensor(np.stack([b.action for b in blocks]), dtype=torch.long),
            torch.as_tensor(np.stack([b.reward for b in blocks]), dtype=torch.long))


def score(model: ChoiceGRU, blocks: list[TrialBlock]) -> dict[str, float]:
    model.eval()
    action, reward = tensors(blocks)
    with torch.no_grad():
        logits = model(action, reward)
        loss = F.cross_entropy(logits.reshape(-1, 2), action.reshape(-1))
        accuracy = (logits.argmax(dim=-1) == action).double().mean()
    return {"nll": float(loss), "accuracy": float(accuracy)}


def fit_gru(train: list[TrialBlock], validation: list[TrialBlock],
            units: int, switching: bool, seed: int = 0, epochs: int = 400,
            patience: int = 60, lr: float = 0.005,
            l1_weight: float = 1e-5) -> tuple[ChoiceGRU, dict]:
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive")
    torch.manual_seed(seed)
    torch.set_num_threads(min(2, torch.get_num_threads()))
    model = ChoiceGRU(units, switching).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    actions, rewards = tensors(train)
    history = {"train_nll": [], "validation_nll": []}
    best_val = float("inf")
    best_epoch = -1
    best_weights = None
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(actions, rewards)
        data_loss = F.cross_entropy(logits.reshape(-1, 2), actions.reshape(-1))
        loss = data_loss + l1_weight * model.recurrent_weights().abs().sum()
        loss.backward()
        optimizer.step()

        val = score(model, validation)["nll"]
        history["train_nll"].append(float(data_loss.detach()))
        history["validation_nll"].append(val)
        if val < best_val - 1e-7:
            best_val = val
            best_epoch = epoch + 1
            best_weights = deepcopy(model.state_dict())
        if epoch + 1 - best_epoch >= patience:
            break
    assert best_weights is not None
    model.load_state_dict(best_weights)
    model.eval()
    history["best_epoch"] = best_epoch
    history["best_validation_nll"] = best_val
    return model, history


def fit_gru_fixed_epochs(train: list[TrialBlock], units: int, switching: bool,
                         seed: int, epochs: int, lr: float = 0.005,
                         l1_weight: float = 1e-5) -> ChoiceGRU:
    """Refit on all outer training blocks for the inner-CV-selected duration."""
    if epochs < 1 or not train:
        raise ValueError("Expected training blocks and a positive training duration")
    torch.manual_seed(seed)
    torch.set_num_threads(min(2, torch.get_num_threads()))
    model = ChoiceGRU(units, switching).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    actions, rewards = tensors(train)
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(actions, rewards)
        loss = (F.cross_entropy(logits.reshape(-1, 2), actions.reshape(-1))
                + l1_weight * model.recurrent_weights().abs().sum())
        loss.backward()
        optimizer.step()
    return model.eval()
