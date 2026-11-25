"""Export the exact author model instances referenced by Fig. 1f plotting code.

Run after the pinned author code has finished `fig1f_diagonal_gru` for both
monkeys. Uses their own model loader and `run_scores_for_each_model`, rather
than converting checkpoints into this project's GRU implementation.
"""

import argparse
import os
from pathlib import Path
import sys

from configure_author_checkout import AUTHOR_COMMIT
from run_author_monkey_grid import check_author_repo


FIG1F_MODEL = {
    "V": ("exp_monkeyV", 2, 2, 0),
    "W": ("exp_monkeyW", 8, 0, 0),
}
MODEL_CONFIG = "rnn_type-GRU.hidden_dim-2.readout_FC-False.l1_weight-0.0001"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", required=True, type=Path)
    args = parser.parse_args()
    repo = args.author.expanduser().resolve()
    check_author_repo(repo)
    os.chdir(repo)
    sys.path.insert(0, str(repo))

    import joblib
    from path_settings import MODEL_SAVE_PATH, ANA_SAVE_PATH
    from analyzing_experiments.analyzing import run_scores_for_each_model

    print(f"Running original author score exporter at {AUTHOR_COMMIT}")
    for who, (exp, outer, inner, seed) in FIG1F_MODEL.items():
        config_folder = MODEL_SAVE_PATH / exp / MODEL_CONFIG
        summary_path = config_folder / "allfold_summary.pkl"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Train the diagonal-readout GRU first: {summary_path}")
        summary = joblib.load(summary_path)
        reference = f"{exp}/{MODEL_CONFIG}/outerfold{outer}_innerfold{inner}_seed{seed}"
        normalized = summary["model_path"].astype(str).str.replace("\\", "/", regex=False)
        rows = summary.loc[normalized == reference]
        if len(rows) != 1:
            raise ValueError(f"Expected exactly one trained author model for {reference}; got {len(rows)}")
        saved = ANA_SAVE_PATH / reference / "total_scores.pkl"
        saved.parent.mkdir(parents=True, exist_ok=True)
        result, _, _ = run_scores_for_each_model(rows.iloc[0], pointwise_loss=True,
                                                  dataset_loading_every_time=True)
        joblib.dump(result, saved)
        print(f"Monkey {who}: saved author GRU scores at {saved}")


if __name__ == "__main__":
    main()
