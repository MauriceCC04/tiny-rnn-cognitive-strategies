"""Compare saved monkey fits with paired, session-stratified block bootstraps.

Usage: python -m monkey_reversal.paired_eval --data-dir data/bartolo-monkey
This re-scores the original held-out choices; it never refits a model.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .baseline import QLearning
from .data import TrialBlock, load_bartolo

MODEL_NAMES = ("q", "gru1", "gru2")


def selected_test_blocks(data_dir: Path, run_dir: Path,
                         monkey: str) -> tuple[list[TrialBlock], int]:
    """Rebuild precisely the saved split, checking every original block ID."""
    manifest = json.loads((run_dir / "split.json").read_text())
    if manifest["label"] != f"Monkey {monkey}" or manifest["retained_trials_zero_based"] != [10, 70]:
        raise ValueError(f"{run_dir}: unexpected subject or retained trial window")
    blocks = load_bartolo(data_dir, monkey=monkey)
    by_id = {(b.session, b.block_index): b for b in blocks}
    if len(by_id) != len(blocks):
        raise ValueError("Duplicate source block IDs")

    ids = []
    for group in ("train", "validation", "test"):
        for entry in manifest["blocks"][group]:
            key = entry["session"], entry["block_index"]
            if key not in by_id:
                raise ValueError(f"Missing source block {key}")
            block = by_id[key]
            for field in ("block_type", "best_initial", "reversal_index"):
                if entry[field] != getattr(block, field):
                    raise ValueError(f"Mismatched {field} for block {key}")
            ids.append(key)
    if len(ids) != len(blocks) or set(ids) != set(by_id):
        raise ValueError(f"{run_dir}: saved split is not a partition of the source blocks")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{run_dir}: split reuses a block")
    return [by_id[(e["session"], e["block_index"])]
            for e in manifest["blocks"]["test"]], manifest["seed"]


def per_block_losses(test: list[TrialBlock], run_dir: Path, seed: int) -> np.ndarray:
    """Return [held-out block, q/gru1/gru2] mean next-choice NLL."""
    try:
        import torch
        from torch.nn import functional as F

        from .fit import tensors
        from .model import ChoiceGRU
    except ImportError as exc:
        raise RuntimeError("PyTorch is needed to score the saved GRU checkpoints") from exc

    metrics = json.loads((run_dir / "metrics.json").read_text())
    if not all(name in metrics for name in MODEL_NAMES):
        raise ValueError(f"{run_dir}: expected q, gru1, and gru2 in metrics.json")
    lengths = {len(b.action) for b in test}
    if lengths != {60}:
        raise ValueError("This comparison requires 60 choices per held-out block")

    q = QLearning(**metrics["q"]["parameters"])
    q_losses = []
    for block in test:
        logit = q.logits(block)
        q_losses.append(np.where(block.action == 0, np.logaddexp(0, -logit),
                                 np.logaddexp(0, logit)).mean())
    columns = [np.asarray(q_losses)]

    actions, rewards = tensors(test)
    for name, units, switching in (("gru1", 1, True), ("gru2", 2, False)):
        saved = torch.load(run_dir / f"{name}.pt", map_location="cpu", weights_only=True)
        if (saved["units"], saved["switching"], saved["seed"]) != (units, switching, seed):
            raise ValueError(f"{run_dir}/{name}.pt: checkpoint settings differ from manifest")
        model = ChoiceGRU(units, switching).double()
        model.load_state_dict(saved["state_dict"])
        model.eval()
        with torch.no_grad():
            logits = model(actions, rewards)
            losses = F.cross_entropy(logits.transpose(1, 2), actions,
                                     reduction="none").mean(dim=1)
        columns.append(losses.numpy())

    result = np.column_stack(columns)
    for j, name in enumerate(MODEL_NAMES):
        saved_nll = metrics[name]["test"]["nll"]
        if not np.isclose(result[:, j].mean(), saved_nll, rtol=0, atol=1e-7):
            raise ValueError(f"{run_dir}: {name} losses do not match saved test NLL")
    return result


def bootstrap_summary(losses: np.ndarray, sessions: list[str],
                      draws: int = 10_000, seed: int = 2026) -> dict:
    """Resample test blocks within session, pairing models on every draw.

    Intervals condition on the fitted models and this already inspected split.
    They do not estimate variation across refits or random train/test folds.
    """
    losses = np.asarray(losses, dtype=float)
    if losses.ndim != 2 or losses.shape[1] != len(MODEL_NAMES):
        raise ValueError("Expected [test block, three models] losses")
    if len(sessions) != len(losses) or not len(losses) or not np.isfinite(losses).all():
        raise ValueError("Sessions and finite per-block losses are required")
    if draws < 1:
        raise ValueError("At least one bootstrap draw is required")

    rng = np.random.default_rng(seed)
    session_labels = np.asarray(sessions)
    samples_by_session = []
    for session in sorted(set(sessions)):
        group = np.flatnonzero(session_labels == session)
        samples_by_session.append(rng.choice(group, size=(draws, len(group)),
                                             replace=True))
    sampled = np.concatenate(samples_by_session, axis=1)
    means = losses[sampled].mean(axis=1)

    def interval(values):
        low, high = np.quantile(values, [0.025, 0.975])
        return {"mean": float(values.mean()), "ci_low": float(low),
                "ci_high": float(high)}

    out = {"models": {}, "paired_q_minus_gru": {}}
    for j, name in enumerate(MODEL_NAMES):
        entry = interval(means[:, j])
        entry["mean"] = float(losses[:, j].mean())
        out["models"][name] = entry
    for j, name in enumerate(MODEL_NAMES[1:], start=1):
        entry = interval(means[:, 0] - means[:, j])
        entry["mean"] = float((losses[:, 0] - losses[:, j]).mean())
        out["paired_q_minus_gru"][name] = entry
    return out


def plot_comparison(results: dict, destination: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ("#6d6d6d", "#89b5d9", "#2c699e")
    names = ("Q-learning", "1-unit GRU", "2-unit GRU")
    upper = max(results[who]["models"][name]["ci_high"]
                for who in ("V", "W") for name in MODEL_NAMES)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, who in zip(axes, ("V", "W")):
        summary = results[who]
        means = [summary["models"][name]["mean"] for name in MODEL_NAMES]
        low = [m - summary["models"][name]["ci_low"]
               for m, name in zip(means, MODEL_NAMES)]
        high = [summary["models"][name]["ci_high"] - m
                for m, name in zip(means, MODEL_NAMES)]
        ax.bar(range(3), means, yerr=[low, high], color=colors, width=0.7,
               error_kw={"capsize": 4, "elinewidth": 1.4, "ecolor": "#202020"})
        ax.set_xticks(range(3), names)
        ax.set_ylim(0, upper * 1.15)
        ax.set_title(f"Monkey {who}: {summary['n_test_blocks']} test blocks")
        for i, val in enumerate(means):
            ax.text(i, val + high[i] + upper * 0.025, f"{val:.3f}", ha="center", fontsize=9)
    axes[0].set_ylabel("Held-out negative log-likelihood / choice")
    fig.suptitle("Exploratory model comparison: one split per monkey")
    fig.text(0.5, 0.005, "95% session-stratified block bootstrap; fixed fits and test splits",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--v-run", type=Path, default=Path("results/monkey-v-long"))
    parser.add_argument("--w-run", type=Path, default=Path("results/monkey-w"))
    parser.add_argument("--output", type=Path, default=Path("results/monkey-comparison"))
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    summaries = {}
    for who, run_dir in (("V", args.v_run), ("W", args.w_run)):
        blocks, model_seed = selected_test_blocks(args.data_dir, run_dir, who)
        losses = per_block_losses(blocks, run_dir, model_seed)
        summary = bootstrap_summary(losses, [b.session for b in blocks],
                                    draws=args.draws, seed=args.seed)
        summary["n_test_blocks"] = len(blocks)
        summary["n_test_choices"] = sum(len(b.action) for b in blocks)
        summaries[who] = summary
        print(f"Monkey {who}: " + ", ".join(
            f"{name} {summary['models'][name]['mean']:.4f}" for name in MODEL_NAMES))

    args.output.mkdir(parents=True, exist_ok=True)
    figures = args.output / "figures"
    figures.mkdir(exist_ok=True)
    payload = {
        "interpretation": "Exploratory, conditional on saved fitted models and one test split per monkey; not nested CV",
        "bootstrap": "Paired resampling of entire held-out blocks within each session; percentile 95% CI",
        "draws": args.draws, "seed": args.seed, "monkeys": summaries,
    }
    (args.output / "paired_bootstrap.json").write_text(json.dumps(payload, indent=2) + "\n")
    plot_comparison(summaries, figures / "heldout_two_monkeys_ci.png")
    print(f"Comparison saved in {args.output}")


if __name__ == "__main__":
    main()
