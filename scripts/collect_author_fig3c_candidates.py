"""Generate Fig. 3c candidates with the paper authors' own phase-plot code.

The paper and released scripts do not specify which one-unit GRU checkpoint
was used in the published example. Consequently, this emits and identifies
all ten outer-fold winners; do not identify a chosen candidate with the
published checkpoint without a matching source file or author confirmation.
"""

import argparse
import os
from pathlib import Path
import sys

from run_author_monkey_grid import check_author_repo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", type=Path, required=True)
    parser.add_argument("--monkey", choices=("V", "W"), default="V")
    args = parser.parse_args()
    root = args.author.expanduser().resolve()
    check_author_repo(root)
    os.chdir(root)
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "plotting_experiments"))

    import matplotlib

    matplotlib.use("Agg")
    import joblib
    import pandas as pd
    from path_settings import ANA_SAVE_PATH, FIG_PATH
    from analyzing_experiments.analyzing import run_scores_for_each_model
    from plotting_experiments.plotting_dynamics import plot_one_model_value_change

    exp = f"exp_monkey{args.monkey}"
    summary_path = ANA_SAVE_PATH / exp / "rnn_final_best_summary.pkl"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Collect the original ten-fold model comparison first: {summary_path}")
    summary = joblib.load(summary_path)
    winners = summary.loc[(summary["rnn_type"] == "SGRU") &
                          (summary["hidden_dim"] == 1) &
                          (summary["readout_FC"] == True)].sort_values("outer_fold")
    if len(winners) != 10:
        raise ValueError(f"Expected ten selected one-unit SGRU folds, found {len(winners)}")
    output = []
    for _, row in winners.iterrows():
        model_path = Path(row["model_path"])
        scores_path = ANA_SAVE_PATH / model_path / "total_scores.pkl"
        scores_path.parent.mkdir(parents=True, exist_ok=True)
        scores, _, _ = run_scores_for_each_model(row, pointwise_loss=False,
                                                 dataset_loading_every_time=True)
        joblib.dump(scores, scores_path)
        plot_one_model_value_change(model_path, hidden_dim=1,
                                    plots=["2d_logit_change"], save_pdf=True,
                                    plot_max_logit=5, output_h0=True)
        output.append({"monkey": args.monkey, "outer_fold": int(row["outer_fold"]),
                       "model_path": str(model_path), "test_nll": float(row["test_loss"]),
                       "author_phase_plot_folder": str(FIG_PATH / model_path)})
    destination = ANA_SAVE_PATH / exp / "fig3c_one_unit_candidates.csv"
    pd.DataFrame(output).to_csv(destination, index=False)
    print(f"Saved ten original-code phase portraits and candidate identities at {destination}")


if __name__ == "__main__":
    main()
