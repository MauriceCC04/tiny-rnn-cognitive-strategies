"""Recreate the Bartolo reversal alignment used for the paper's Fig. 1f (left).

The observed curve needs only the original behavioral MAT files. The GRU
curve additionally needs `total_scores.pkl` files produced by the authors'
model code at the paths named in PAPER_SCORES. Our locally fitted checkpoint
weights may differ from those used to render the published figure.

Run ``python -m monkey_reversal.paper_fig1f --help`` for arguments.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .data import TrialBlock, load_bartolo


# Session order in jil095/tinyRNN/datasets/BartoloMonkeyDataset.py, main a8fc159.
SESSION_ORDER = {
    "V": ("V20161005", "V20160929", "V20160930", "V20161017"),
    "W": ("W20160112", "W20160113", "W20160121", "W20160122"),
}

# Paths below are from the authors' analyzing_experiments/ana_monkey.py.
PAPER_SCORES = {
    "V": "exp_monkeyV/rnn_type-GRU.hidden_dim-2.readout_FC-False.l1_weight-0.0001/outerfold2_innerfold2_seed0/total_scores.pkl",
    "W": "exp_monkeyW/rnn_type-GRU.hidden_dim-2.readout_FC-False.l1_weight-0.0001/outerfold8_innerfold0_seed0/total_scores.pkl",
}
OFFSETS = np.arange(-20, 20, dtype=int)


def ordered_blocks(data_dir: Path, monkey: str) -> list[TrialBlock]:
    """Use the source loader's session order, including its 10:70 crop."""
    blocks = load_bartolo(data_dir, monkey)
    order = {session: i for i, session in enumerate(SESSION_ORDER[monkey])}

    def key(block: TrialBlock) -> tuple[int, int]:
        session = block.session.removeprefix("SPKcounts_").split("cue_")[0]
        return order[session], block.block_index

    return sorted(blocks, key=key)


def load_author_scores(path: Path, blocks: list[TrialBlock]) -> list[np.ndarray]:
    """Read locally produced author score arrays in the dataset's block order.

    Only use trusted, locally generated joblib files: deserialization can
    execute code. This function never downloads or unpickles remote data.
    """
    import joblib

    raw = joblib.load(path)["scores"]
    if len(raw) != len(blocks):
        raise ValueError(f"{path}: expected {len(blocks)} score blocks, found {len(raw)}")
    result = [np.asarray(s, dtype=float) for s in raw]
    for index, (score, block) in enumerate(zip(result, blocks)):
        if score.shape != (len(block.action), 2) or not np.isfinite(score).all():
            raise ValueError(f"{path}: invalid scores at block {index}: {score.shape}")
    return result


def aligned_curves(blocks: list[TrialBlock],
                   scores: list[np.ndarray] | None = None) -> dict:
    """Match the authors' data-driven orientation and pointwise uncertainty.

    See `analyze_reversal_alignment` in jil095/tinyRNN's `ana_monkey.py`.
    The original aligns an option using observed pre/post choice frequencies,
    which sometimes disagrees with the task's actual pre-reversal best option.
    """
    if not blocks or scores is not None and len(scores) != len(blocks):
        raise ValueError("Expected nonempty blocks and one score array per block")
    aligned_data, aligned_model = [], []
    alignment_disagreements = 0
    for index, block in enumerate(blocks):
        r = block.reversal_index
        if r is None or r < 20 or r + 20 > len(block.action):
            raise ValueError(f"Block {index} lacks the full [-20, +19] window")
        before, after = block.action[:r], block.action[r:]
        flip = bool(before.mean() < after.mean())
        selected_option = 0 if flip else 1
        alignment_disagreements += selected_option != block.best_initial
        observed = np.concatenate((before[-20:], after[:20]))
        aligned_data.append(1 - observed if flip else observed)
        if scores is not None:
            score = scores[index]
            if score.shape != (len(block.action), 2) or not np.isfinite(score).all():
                raise ValueError(f"Invalid scores for block {index}")
            # Exactly the normalization used by the authors' plotting function.
            probability = np.exp(score) / np.exp(score).sum(axis=1, keepdims=True)
            if flip:
                probability = 1 - probability
            aligned_model.append(probability[r - 20:r + 20, 1])
    observed = np.stack(aligned_data)
    result = {
        "offsets": OFFSETS.tolist(),
        "n_blocks": len(blocks),
        "observed_mean": observed.mean(axis=0).tolist(),
        "observed_95_ci_half_width": (
            1.96 * observed.std(axis=0) / np.sqrt(len(blocks))).tolist(),
        "behavioral_orientation_disagreed_with_task_best_in": int(alignment_disagreements),
    }
    if scores is not None:
        result["author_gru_mean"] = np.stack(aligned_model).mean(axis=0).tolist()
    return result


def save(result: dict, output: Path, scores_paths: dict[str, Path] | None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    result["status"] = ("author-code GRU scores supplied; published weights unverified" if scores_paths else
                        "observed-data component only; GRU curve not reproduced")
    result["paper_model_score_paths"] = {key: str(value) for key, value in (scores_paths or {}).items()}
    result["source"] = ("Li Ji-An et al. (2025), Nature Fig. 1f; "
                        "jil095/tinyRNN analyzing_experiments/ana_monkey.py "
                        "at a8fc159a2b2d451be6756ae244b29b7d991aac1f")
    (output / "fig1f_reversal.json").write_text(json.dumps(result, indent=2) + "\n")
    with (output / "fig1f_reversal.csv").open("w", newline="") as dest:
        columns = ["trial_from_reversal", "data_probability", "data_ci_low", "data_ci_high"]
        if "author_gru_mean" in result:
            columns.append("author_gru_probability")
        writer = csv.DictWriter(dest, fieldnames=columns)
        writer.writeheader()
        for i, offset in enumerate(OFFSETS):
            row = {"trial_from_reversal": int(offset),
                   "data_probability": result["observed_mean"][i],
                   "data_ci_low": result["observed_mean"][i] - result["observed_95_ci_half_width"][i],
                   "data_ci_high": result["observed_mean"][i] + result["observed_95_ci_half_width"][i]}
            if "author_gru_mean" in result:
                row["author_gru_probability"] = result["author_gru_mean"][i]
            writer.writerow(row)
    x = OFFSETS
    y = np.asarray(result["observed_mean"])
    margin = np.asarray(result["observed_95_ci_half_width"])
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.plot(x, y, color="C6", label="Bartolo monkey choices")
    ax.fill_between(x, y - margin, y + margin, color="C6", alpha=0.3)
    if "author_gru_mean" in result:
        ax.plot(x, result["author_gru_mean"], color="C0", label="GRU (author code; local fit)")
    ax.axvline(0, color="black", linestyle="--", alpha=0.5)
    ax.set(xlim=(-20, 20), ylim=(0, 1), xlabel="Trials from reversal",
           ylabel="P(best initial)", title=f"Monkey reversal: {result['n_blocks']} blocks")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output / "fig1f_reversal.png", dpi=190)
    fig.savefig(output / "fig1f_reversal.svg")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scores-v", type=Path, help="Trusted local author total_scores.pkl")
    parser.add_argument("--scores-w", type=Path, help="Trusted local author total_scores.pkl")
    args = parser.parse_args()
    if bool(args.scores_v) != bool(args.scores_w):
        parser.error("Provide both --scores-v and --scores-w, or neither")
    paper_scores = {"V": args.scores_v, "W": args.scores_w} if args.scores_v else None
    all_blocks, all_scores = [], []
    for who in ("V", "W"):
        blocks = ordered_blocks(args.data_dir, who)
        all_blocks.extend(blocks)
        if paper_scores:
            all_scores.extend(load_author_scores(paper_scores[who], blocks))
    result = aligned_curves(all_blocks, all_scores if paper_scores else None)
    save(result, args.output, paper_scores)
    print(f"Wrote Fig. 1f {'observed + author GRU' if paper_scores else 'observed-only'} "
          f"data from {len(all_blocks)} blocks to {args.output}")


if __name__ == "__main__":
    main()
