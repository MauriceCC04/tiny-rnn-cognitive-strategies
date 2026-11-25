"""Prepare independent 80-trial Bartolo blocks for next-choice prediction.

The source MAT files contain neural recordings, but this project reads only
their behavioral Y matrix. Column selection and complete-block filtering
follow the BartoloMonkeyDataset loader in jil095/tinyRNN (see README).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.special import expit


@dataclass(frozen=True)
class TrialBlock:
    action: np.ndarray  # 0 or 1, indexed by trial
    reward: np.ndarray  # 0 or 1, indexed by trial
    session: str
    block_index: int
    block_type: int  # 1: object, 2: location; 0 for synthetic
    best_initial: int | None = None  # action favored before the reversal
    reversal_index: int | None = None  # zero-based index in retained block


def load_bartolo(data_dir: str | Path, monkey: str = "V", start: int = 10,
                 stop: int = 70) -> list[TrialBlock]:
    """Load one monkey's completed blocks, truncating to [start, stop).

    Time zero of each returned block is a fresh model state. In particular,
    the outcome from the original trial at start-1 is not fed to the model.
    """
    if monkey not in {"V", "W"}:
        raise ValueError("monkey must be V or W")
    if not 0 <= start < stop <= 80:
        raise ValueError("expected 0 <= start < stop <= 80")
    paths = sorted(Path(data_dir).glob(f"SPKcounts_{monkey}*cue_MW_250X250ms.mat"))
    if len(paths) != 4:
        raise FileNotFoundError(
            f"Expected four {monkey} MAT sessions in {data_dir}; found {len(paths)}. "
            "Download the Bartolo files listed in the README."
        )

    blocks: list[TrialBlock] = []
    for path in paths:
        y = loadmat(path, variable_names=["Y"])["Y"]
        if y.ndim != 2 or y.shape[1] < 13:
            raise ValueError(f"Unexpected behavioral Y matrix in {path}")
        # Author loader: include completed blocks with IDs 1 through 24.
        keep = ((y[:, 7] >= 1) & (y[:, 7] <= 24) & (y[:, 12] != 0))
        filtered = y[keep]
        if len(filtered) == 0 or len(filtered) % 80:
            raise ValueError(f"{path}: complete trials do not form 80-trial blocks")
        by_block = filtered.reshape(-1, 80, y.shape[1])
        for block_id, trial in enumerate(by_block):
            block_types = np.unique(trial[:, 9])
            if len(block_types) != 1 or int(block_types[0]) not in (1, 2):
                raise ValueError(f"{path}: unexpected block type at block {block_id}")
            kind = int(block_types[0])
            # For 'what' blocks choose the image; for 'where', the location.
            action = trial[:, 0] if kind == 1 else trial[:, 1]
            reward = trial[:, 2]
            if not np.isin(action, (0, 1)).all() or not np.isin(reward, (0, 1)).all():
                raise ValueError(f"{path}: action/reward must be coded 0 or 1")
            markers = np.flatnonzero(trial[:, 6])
            if len(markers) != 1 or not start <= markers[0] < stop:
                raise ValueError(f"{path}: expected one reversal within retained trials")
            reversal = int(markers[0])
            best_initial = int(action[start] if trial[start, 4] else 1 - action[start])
            best = np.where(np.arange(80) < reversal, best_initial, 1 - best_initial)
            if not np.array_equal(action[start:stop] == best[start:stop],
                                  trial[start:stop, 4] == 1):
                raise ValueError(f"{path}: best-choice flag does not match reversal")
            blocks.append(TrialBlock(action[start:stop].astype(np.int64).copy(),
                                     reward[start:stop].astype(np.int64).copy(),
                                     path.stem, block_id, kind, best_initial,
                                     reversal - start))
    return blocks


def split_blocks(blocks: list[TrialBlock], seed: int = 0,
                 validation_fraction: float = 0.15,
                 test_fraction: float = 0.15) -> dict[str, list[int]]:
    """Partition entire blocks within each session; never split a trial history."""
    if not 0 < validation_fraction < 1 or not 0 < test_fraction < 1:
        raise ValueError("fractions must lie between zero and one")
    result: dict[str, list[int]] = {"train": [], "validation": [], "test": []}
    rng = np.random.default_rng(seed)
    for session in sorted({b.session for b in blocks}):
        indices = np.array([i for i, block in enumerate(blocks) if block.session == session])
        if len(indices) < 4:
            raise ValueError(f"At least four blocks required in session {session}")
        rng.shuffle(indices)
        nv = max(1, round(len(indices) * validation_fraction))
        nt = max(1, round(len(indices) * test_fraction))
        if nv + nt >= len(indices):
            raise ValueError("Not enough blocks to create all splits")
        result["validation"].extend(indices[:nv].tolist())
        result["test"].extend(indices[nv:nv + nt].tolist())
        result["train"].extend(indices[nv + nt:].tolist())
    for key in result:
        result[key].sort()
    assert sorted(sum(result.values(), [])) == list(range(len(blocks)))
    return result


def synthetic_blocks(n_blocks: int = 48, seed: int = 0) -> list[TrialBlock]:
    """Toy RL-generated data for a smoke run only; never a paper reproduction."""
    rng = np.random.default_rng(seed)
    blocks = []
    for i in range(n_blocks):
        best_initial = int(rng.integers(0, 2))
        reversal = int(rng.integers(30, 51))
        q = np.zeros(2)
        actions = np.zeros(80, dtype=np.int64)
        rewards = np.zeros(80, dtype=np.int64)
        for t in range(80):
            actions[t] = 0 if rng.random() < expit(4.0 * (q[0] - q[1])) else 1
            best = best_initial if t < reversal else 1 - best_initial
            rewards[t] = int(rng.random() < (0.7 if actions[t] == best else 0.3))
            a = actions[t]
            q[a] += 0.25 * (rewards[t] - q[a])
        blocks.append(TrialBlock(actions[10:70], rewards[10:70],
                                 f"synthetic-{i // 12}", i, 0, best_initial,
                                 reversal - 10))
    return blocks
