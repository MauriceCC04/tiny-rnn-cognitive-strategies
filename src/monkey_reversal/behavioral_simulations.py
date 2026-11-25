"""Free-running behavioral checks on the previously held-out monkey blocks.

Usage: python -m monkey_reversal.behavioral_simulations --help
This script never trains a model. It loads the saved V/W fits, simulates fresh
70/30 rewards, and compares Q-learning, one-unit and two-unit GRUs with data.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit

from .baseline import QLearning
from .data import TrialBlock
from .numpy_policy import NumpyGRU, load_checkpoint
from .paired_eval import selected_test_blocks

MODELS = ("observed", "q", "gru1", "gru2")
COLORS = {"observed": "#161616", "q": "#898989", "gru1": "#8ab8d5",
          "gru2": "#23689d"}
LABELS = {"observed": "Monkey", "q": "Q-learning", "gru1": "1-unit GRU",
          "gru2": "2-unit GRU"}
OFFSETS = np.arange(-20, 21)


def simulate(model: QLearning | NumpyGRU, block: TrialBlock, rollouts: int,
             rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Generate new choices and rewards; use only the block's task settings."""
    if rollouts < 1 or block.best_initial is None or block.reversal_index is None:
        raise ValueError("Expected a reversal block and at least one rollout")
    actions = np.empty((rollouts, len(block.action)), dtype=np.int64)
    rewards = np.empty_like(actions)
    q = np.zeros((rollouts, 2)) if isinstance(model, QLearning) else None
    hidden = np.zeros((rollouts, model.units)) if isinstance(model, NumpyGRU) else None
    for t in range(actions.shape[1]):
        if q is not None:
            p0 = expit(model.beta * (q[:, 0] - q[:, 1]) + model.bias)
        else:
            p0 = model.probability_a0(hidden)
        a = np.where(rng.random(rollouts) < p0, 0, 1)
        best = block.best_initial if t < block.reversal_index else 1 - block.best_initial
        r = (rng.random(rollouts) < np.where(a == best, 0.7, 0.3)).astype(np.int64)
        actions[:, t], rewards[:, t] = a, r
        if q is not None:
            rows = np.arange(rollouts)
            q[rows, a] += model.alpha * (r - q[rows, a])
        else:
            hidden = model.step(hidden, a, r)
    return actions, rewards


def collect(blocks: list[TrialBlock], models: dict, rollouts: int,
            seed: int) -> dict:
    """Keep per-block statistics so resampling never treats rollouts as monkeys."""
    rng = np.random.default_rng(seed)
    out = {key: {"curve": [], "stay": [], "events": []} for key in MODELS}
    for block in blocks:
        # All fitted policies share the same random streams for this task block.
        block_seed = int(rng.integers(0, 2**63))
        for key in MODELS:
            if key == "observed":
                actions, rewards = block.action[None, :], block.reward[None, :]
            else:
                actions, rewards = simulate(models[key], block, rollouts,
                                            np.random.default_rng(block_seed))
            offset_indices = OFFSETS + block.reversal_index
            if np.any(offset_indices < 0) or np.any(offset_indices >= len(block.action)):
                raise ValueError("Retained reversal window does not contain [-20, 20]")
            curve = (actions[:, offset_indices] == block.best_initial).mean(axis=0)
            stayed = actions[:, 1:] == actions[:, :-1]
            per_outcome = np.array([(stayed * (rewards[:, :-1] == r)).sum()
                                    for r in (0, 1)], dtype=float)
            n_events = np.array([(rewards[:, :-1] == r).sum()
                                 for r in (0, 1)], dtype=float)
            out[key]["curve"].append(curve)
            out[key]["stay"].append(per_outcome)
            out[key]["events"].append(n_events)
    return {key: {name: np.stack(values) for name, values in statistics.items()}
            for key, statistics in out.items()}


def summarize(stats: dict, sessions: list[str], draws: int, seed: int) -> dict:
    """Pair the models when resampling held-out blocks within each session."""
    if draws < 1:
        raise ValueError("Expected at least one bootstrap draw")
    rng = np.random.default_rng(seed)
    labels = np.asarray(sessions)
    indices = np.concatenate([
        rng.choice(np.flatnonzero(labels == session),
                   size=(draws, np.count_nonzero(labels == session)), replace=True)
        for session in sorted(set(labels))], axis=1)
    output = {}
    for key in MODELS:
        data = stats[key]
        curves = data["curve"]
        means = curves[indices].mean(axis=1)
        low, high = np.quantile(means, [0.025, 0.975], axis=0)
        before = means[:, 10:20].mean(axis=1)
        new_best = 1 - means[:, 30:40].mean(axis=1)
        before_low, before_high = np.quantile(before, [0.025, 0.975])
        best_low, best_high = np.quantile(new_best, [0.025, 0.975])
        counts = data["stay"][indices].sum(axis=1)
        events = data["events"][indices].sum(axis=1)
        if np.any(events == 0):
            raise ValueError("No events of a reward type in a bootstrap sample")
        ratios = counts / events
        stay_low, stay_high = np.quantile(ratios, [0.025, 0.975], axis=0)
        output[key] = {
            "reversal": {"mean": curves.mean(axis=0).tolist(),
                         "ci_low": low.tolist(), "ci_high": high.tolist()},
            "stay_after_unrewarded": {
                "mean": float(data["stay"][:, 0].sum() / data["events"][:, 0].sum()),
                "ci_low": float(stay_low[0]), "ci_high": float(stay_high[0]),
                "n_events": int(data["events"][:, 0].sum())},
            "stay_after_rewarded": {
                "mean": float(data["stay"][:, 1].sum() / data["events"][:, 1].sum()),
                "ci_low": float(stay_low[1]), "ci_high": float(stay_high[1]),
                "n_events": int(data["events"][:, 1].sum())},
            "before_reversal": {
                "mean": float(curves[:, 10:20].mean()),
                "ci_low": float(before_low), "ci_high": float(before_high)},
            "new_best_10_to_19_after": {
                "mean": float(1 - curves[:, 30:40].mean()),
                "ci_low": float(best_low), "ci_high": float(best_high)},
        }
    obs_best = 1 - stats["observed"]["curve"][indices][:, :, 30:40].mean(axis=(1, 2))
    for key in MODELS[1:]:
        policy_best = 1 - stats[key]["curve"][indices][:, :, 30:40].mean(axis=(1, 2))
        diff = policy_best - obs_best
        low, high = np.quantile(diff, [0.025, 0.975])
        output[key]["paired_new_best_minus_monkey"] = {
            "mean": float(stats["observed"]["curve"][:, 30:40].mean()
                          - stats[key]["curve"][:, 30:40].mean()),
            "ci_low": float(low), "ci_high": float(high)}
    return output


def plot_reversals(results: dict, destination: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True, constrained_layout=True)
    for ax, who in zip(axes, ("V", "W")):
        for key in MODELS:
            measure = results[who]["models"][key]["reversal"]
            ax.plot(OFFSETS, measure["mean"], label=LABELS[key], color=COLORS[key],
                    linewidth=2.6 if key in ("observed", "gru2") else 1.9,
                    linestyle="--" if key == "observed" else "-")
            if key in ("observed", "gru2"):
                ax.fill_between(OFFSETS, measure["ci_low"], measure["ci_high"],
                                color=COLORS[key], alpha=0.14)
        ax.axvline(0, linestyle=":", color="black", alpha=0.7)
        ax.set(xlabel="Trial relative to reversal", title=f"Monkey {who} ({results[who]['n_blocks']} test blocks)",
               ylim=(0, 1))
    axes[0].set_ylabel("P(choose the option rewarded more before reversal)")
    axes[1].legend(loc="upper right", frameon=False)
    fig.suptitle("Free-running policies in a simulated 70/30 reversal task")
    fig.savefig(destination, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_stay(results: dict, destination: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True, constrained_layout=True)
    for ax, who in zip(axes, ("V", "W")):
        for i, reward in enumerate(("unrewarded", "rewarded")):
            field = f"stay_after_{reward}"
            for j, key in enumerate(MODELS):
                values = results[who]["models"][key][field]
                x = i * 1.35 + (j - 1.5) * 0.24
                ax.bar(x, values["mean"], width=0.22, color=COLORS[key],
                       label=LABELS[key] if i == 0 else None)
                ax.errorbar(x, values["mean"],
                            yerr=[[values["mean"] - values["ci_low"]],
                                  [values["ci_high"] - values["mean"]]],
                            fmt="none", color="#151515", capsize=3, linewidth=1)
        ax.set(xticks=(0, 1.35), xticklabels=("After no reward", "After reward"),
               title=f"Monkey {who} ({results[who]['n_blocks']} test blocks)", ylim=(0, 1))
    axes[0].set_ylabel("P(repeat previous choice)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.095),
               ncol=4, frameon=False)
    fig.suptitle("Reward-conditioned choice repetition: observation vs simulations")
    fig.savefig(destination, dpi=190, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--v-run", type=Path, required=True,
                        help="Existing run with split.json, metrics.json, gru1.pt and gru2.pt")
    parser.add_argument("--w-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rollouts", type=int, default=200)
    parser.add_argument("--bootstrap", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.rollouts < 1 or args.bootstrap < 1:
        parser.error("rollouts and bootstrap must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    output = {}
    for k, (who, run_dir) in enumerate((("V", args.v_run), ("W", args.w_run))):
        test, fit_seed = selected_test_blocks(args.data_dir, run_dir, who)
        metrics = json.loads((run_dir / "metrics.json").read_text())
        models = {"q": QLearning(**metrics["q"]["parameters"]),
                  "gru1": load_checkpoint(run_dir / "gru1.pt", 1, True, fit_seed),
                  "gru2": load_checkpoint(run_dir / "gru2.pt", 2, False, fit_seed)}
        per_block = collect(test, models, args.rollouts, args.seed + k)
        output[who] = {"n_blocks": len(test), "n_sessions": len(set(b.session for b in test)),
                       "models": summarize(per_block, [b.session for b in test],
                                           args.bootstrap, args.seed + 100 + k)}
        print(f"Monkey {who}: {len(test)} held-out blocks, {args.rollouts} rollouts per block and model")
    plot_reversals(output, args.output / "reversal_models.png")
    plot_reversals(output, args.output / "reversal_models.svg")
    plot_stay(output, args.output / "reward_conditioned_stay.png")
    plot_stay(output, args.output / "reward_conditioned_stay.svg")
    report = {
        "description": "Exploratory simulations of saved fits, conditional on one inspected split",
        "task": "Two options, higher/lower reward probabilities 0.7/0.3; original reversal timing per held-out block",
        "evaluation": f"Observed monkey test choices vs {args.rollouts} independently sampled trajectories per model and held-out block",
        "intervals": "95% paired, session-stratified bootstrap over held-out blocks, conditional on fixed models/split",
        "conditioning": "Stay probability conditional on the previous reward; descriptive, not a causal reward effect",
        "random_seed": args.seed, "rollouts_per_block_per_model": args.rollouts,
        "bootstrap_draws": args.bootstrap, "offsets_from_reversal": OFFSETS.tolist(),
        "monkeys": output,
    }
    (args.output / "behavioral_simulations.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved plots and behavioral_simulations.json in {args.output}")


if __name__ == "__main__":
    main()
