"""Review two completed monkey nested-CV runs without fitting another model.

Example: python -m monkey_reversal.cv_review --v-run results/nested-v \
         --w-run results/nested-w --output results/nested-comparison
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt
import numpy as np

from .nested_cv import validate_plan

NAMES = ("q", "gru1", "gru2")
COLORS = ("#858585", "#8ab8d5", "#23689d")


def load_scores(path: Path, monkey: str) -> tuple[dict, np.ndarray, list[str]]:
    plan = json.loads((path / "plan.json").read_text())
    summary = json.loads((path / "summary.json").read_text())
    validate_plan(plan)
    if plan["settings"]["monkey"] != monkey or tuple(plan["settings"]["models"]) != NAMES:
        raise ValueError(f"{path}: unexpected subject or model list")
    if summary["data_sha256"] != plan["data_sha256"] or summary["n_blocks"] != plan["n_blocks"]:
        raise ValueError(f"{path}: summary differs from saved fold plan")
    digest = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    scores = np.full((plan["n_blocks"], len(NAMES)), np.nan)
    sessions = [""] * plan["n_blocks"]
    for fold in plan["folds"]:
        result = json.loads((path / f"fold_{fold['outer_fold']:02d}" / "fold.json").read_text())
        if (result["plan_sha256"] != digest or result["test_block_ids"] != fold["test_block_ids"]
                or result["outer_fold"] != fold["outer_fold"]):
            raise ValueError("Saved fold does not match the run plan")
        indices = fold["test_indices"]
        for column, name in enumerate(NAMES):
            values = result["models"][name]["test_nll_per_block"]
            if len(values) != len(indices):
                raise ValueError("Incomplete per-block scores")
            scores[indices, column] = values
        for index, identity in zip(indices, fold["test_block_ids"]):
            sessions[index] = identity["session"]
    if not np.isfinite(scores).all() or not all(sessions):
        raise ValueError("A test block has no finite score or session")
    for column, name in enumerate(NAMES):
        # Every retained block has 60 trials, so the block and trial means agree.
        if not np.isclose(scores[:, column].mean(), summary["models"][name]["mean"], atol=1e-10):
            raise ValueError(f"{path}: {name} summary differs from saved test scores")
    return summary, scores, sessions


def paired_difference(scores: np.ndarray, sessions: list[str], draws: int,
                      seed: int) -> dict:
    """GRU1 minus GRU2; resample identical test blocks for both GRUs."""
    if draws < 1:
        raise ValueError("At least one bootstrap draw required")
    labels = np.asarray(sessions)
    rng = np.random.default_rng(seed)
    indices = np.concatenate([
        rng.choice(np.flatnonzero(labels == session),
                   size=(draws, np.count_nonzero(labels == session)), replace=True)
        for session in sorted(set(sessions))], axis=1)
    differences = scores[:, 1] - scores[:, 2]
    low, high = np.quantile(differences[indices].mean(axis=1), [0.025, 0.975])
    return {"mean": float(differences.mean()), "ci_low": float(low),
            "ci_high": float(high)}


def draw_figure(summaries: dict, destination: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, constrained_layout=True)
    setup = summaries["V"]["settings"]
    for ax, monkey in zip(axes, ("V", "W")):
        info = summaries[monkey]
        # Thin lines show that the same outer test fold scores all three models.
        by_fold = np.column_stack([info["models"][name]["outer_fold_nll"] for name in NAMES])
        for row in by_fold:
            ax.plot(range(3), row, "o-", color="#c8c8c8", lw=0.8,
                    markersize=3, alpha=0.9, zorder=1)
        for i, (name, color) in enumerate(zip(NAMES, COLORS)):
            record = info["models"][name]
            ax.errorbar(i, record["mean"], yerr=record["outer_fold_sem"],
                        marker="o", markersize=11, markerfacecolor=color,
                        markeredgecolor="white", markeredgewidth=1.5,
                        ecolor="#303030", capsize=5, elinewidth=1.5,
                        linestyle="none", zorder=3)
            ax.text(i, record["mean"] + record["outer_fold_sem"] + 0.012,
                    f"{record['mean']:.3f}", ha="center", fontsize=10)
        ax.set(title=f"Monkey {monkey}: {info['n_blocks']} blocks",
               xticks=(0, 1, 2), xticklabels=("Q-learning", "1-unit GRU", "2-unit GRU"),
               xlim=(-0.35, 2.35), ylim=(0.30, 0.59))
    axes[0].set_ylabel("Held-out negative log-likelihood / choice")
    fig.suptitle("Monkey reversal: nested cross-validated choice prediction")
    fig.supxlabel(f"{setup['outer_folds']} outer × {setup['inner_folds']} inner folds; "
                  "points: mean ± outer-fold s.e.m.; thin lines: individual folds", fontsize=9)
    fig.savefig(destination, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v-run", type=Path, required=True)
    parser.add_argument("--w-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summaries, contrasts = {}, {}
    for monkey, path in (("V", args.v_run), ("W", args.w_run)):
        summary, scores, sessions = load_scores(path, monkey)
        summaries[monkey] = summary
        contrasts[monkey] = paired_difference(scores, sessions, args.draws, args.seed)
        print(f"{monkey}: GRU1 minus GRU2 NLL = {contrasts[monkey]['mean']:.4f} "
              f"[{contrasts[monkey]['ci_low']:.4f}, {contrasts[monkey]['ci_high']:.4f}]")
    v_settings = {k: v for k, v in summaries["V"]["settings"].items() if k != "monkey"}
    w_settings = {k: v for k, v in summaries["W"]["settings"].items() if k != "monkey"}
    if v_settings != w_settings:
        raise ValueError("V and W runs use different cross-validation or training settings")
    result = {"description": "Exploratory comparison of the supplied nested-CV fits",
              "paired_gru1_minus_gru2": contrasts,
              "bootstrap_draws": args.draws, "seed": args.seed,
              "conditional_on": "The saved trained models and outer-fold allocation; sessions resampled in pairs"}
    (args.output / "review.json").write_text(json.dumps(result, indent=2) + "\n")
    for ext in ("png", "svg"):
        draw_figure(summaries, args.output / f"nested_cv_two_monkeys.{ext}")
    print(f"Wrote review and plots to {args.output}")


if __name__ == "__main__":
    main()
