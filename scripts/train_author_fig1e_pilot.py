"""Time one *full-settings* author Fig. 1e fold before starting its grid.

Unlike --smoke, this uses the published max epochs, regularization,
10x9-fold partition, and original trainer. The saved fit is reused when
run_author_monkey_grid.py later completes this exact model configuration.
This is one fold only, not a Fig. 1e performance estimate.
"""

import argparse
import os
from pathlib import Path
import sys
from time import perf_counter

from run_author_monkey_grid import check_author_repo, selected_jobs
from train_author_fig1f_selected import train_original_fold


def pilot_model(monkey: str, rnn_type: str, hidden_dim: int,
                l1_weight: float) -> tuple[dict, dict]:
    selected = selected_jobs(monkey, "fig1e_rnn", rnn_type=rnn_type,
                             hidden_dim=hidden_dim, l1_weight=l1_weight)
    if len(selected) != 1:
        raise ValueError("Expected exactly one original Fig. 1e model configuration")
    return selected[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", type=Path, required=True)
    parser.add_argument("--monkey", choices=("V", "W"), default="V")
    parser.add_argument("--rnn-type", choices=("GRU", "SGRU"), default="SGRU")
    parser.add_argument("--hidden-dim", type=int, default=1)
    parser.add_argument("--l1-weight", type=float, default=0.0001)
    parser.add_argument("--outer", type=int, default=0)
    parser.add_argument("--inner", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    repo = args.author.expanduser().resolve()
    check_author_repo(repo)
    base, ranges = pilot_model(args.monkey, args.rnn_type,
                               args.hidden_dim, args.l1_weight)
    if not 0 <= args.outer < 10 or not 0 <= args.inner < 9 or not 0 <= args.seed < 3:
        parser.error("Original Fig. 1e folds require outer 0..9, inner 0..8, seed 0..2")
    print(f"Full-settings Fig. 1e pilot: monkey {args.monkey}, "
          f"{args.rnn_type} d={args.hidden_dim}, L1={args.l1_weight:g}, "
          f"outer={args.outer}, inner={args.inner}, seed={args.seed}", flush=True)
    if not args.run:
        print("Dry run only. Add --run to fit this one reusable original fold.")
        return
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    from training_experiments.config_control import vary_config
    from path_settings import MODEL_SAVE_PATH

    config = vary_config(base, ranges, mode="combinatorial")[0]
    model_path = Path(config["model_path"]) / (
        f"outerfold{args.outer}_innerfold{args.inner}_seed{args.seed}")
    checkpoint = MODEL_SAVE_PATH / model_path / "temp_summary.pkl"
    if checkpoint.is_file():
        print(f"Already fitted: {checkpoint}; use a different fold for a timing sample")
        return
    start = perf_counter()
    saved = train_original_fold(config, args.outer, args.inner, args.seed)
    print(f"Elapsed full-settings fit: {perf_counter() - start:.1f} seconds; "
          f"reused during Fig. 1e full grid: {saved}")


if __name__ == "__main__":
    main()
