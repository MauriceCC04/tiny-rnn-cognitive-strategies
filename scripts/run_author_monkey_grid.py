"""Run the *authors'* monkey configuration for Fig. 1e and Fig. 1f.

Uses jil095/tinyRNN's own dataset, trainer, model classes, and saved-model
format. This grid is intentionally expensive. Default is a non-training plan;
pass --run to perform the training. --smoke puts a very small software check
in a separate experiment folder and is never a paper result.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from configure_author_checkout import AUTHOR_COMMIT


FAMILIES = ("fig1e_rnn", "fig1e_cognitive", "fig1f_diagonal_gru")
COGNITIVE_MODELS = ("MB0s", "LS0", "MB0", "MB1", "MF0sp", "MB0p", "MBf", "RC")


def base(monkey: str, smoke: bool = False) -> dict:
    return {
        "dataset": "BartoloMonkey", "behav_format": "tensor",
        "behav_data_spec": {"animal_name": monkey, "filter_block_type": "both",
                            "block_truncation": (10, 70)},
        "agent_type": "RNN", "rnn_type": "GRU", "input_dim": 3,
        "hidden_dim": 2, "output_dim": 2, "device": "cpu",
        "output_h0": True, "trainable_h0": False,
        "readout_FC": True, "one_hot": False,
        "lr": 0.005, "l1_weight": 1e-5, "weight_decay": 0,
        "penalized_weight": "rec", "max_epoch_num": 20 if smoke else 2000,
        "early_stop_counter": 200,
        "outer_splits": 2 if smoke else 10,
        "inner_splits": 2 if smoke else 9,
        "seed_num": 1 if smoke else 3,
        "save_model_pass": "minimal", "training_diagnose": None,
        "exp_folder": f"exp_monkey{monkey}" + ("_smoke" if smoke else ""),
    }


def jobs(monkey: str, family: str, smoke: bool = False) -> list[tuple[dict, dict]]:
    """Keep configuration naming and model settings from exp_monkeyV/W.py."""
    common = base(monkey, smoke)
    strengths = [1e-5] if smoke else [1e-5, 1e-4, 1e-3]
    if family == "fig1e_rnn":
        if smoke:
            return [(common, {"rnn_type": ["GRU"], "hidden_dim": [2],
                              "readout_FC": [True], "l1_weight": strengths})]
        return [
            (common, {"rnn_type": ["GRU"], "hidden_dim": [2, 3, 4, 5, 10, 20],
                      "readout_FC": [True], "l1_weight": strengths}),
            ({**common, "rnn_type": "SGRU", "input_dim": 4, "one_hot": True},
             {"rnn_type": ["SGRU"], "hidden_dim": [1],
              "readout_FC": [True], "l1_weight": strengths}),
        ]
    if family == "fig1f_diagonal_gru":
        return [(common, {"rnn_type": ["GRU"], "hidden_dim": [2],
                          "readout_FC": [False], "l1_weight": [1e-4]})]
    if family == "fig1e_cognitive":
        # The authors specify a separate cognitive base config, without
        # RNN-specific training keys (notably rnn_type and max_epoch_num).
        settings = {
            "dataset": "BartoloMonkey", "behav_format": "cog_session",
            "behav_data_spec": common["behav_data_spec"],
            "agent_type": "PRLCog", "cog_type": "MB0", "device": "cpu",
            "outer_splits": common["outer_splits"],
            "inner_splits": common["inner_splits"],
            "seed_num": common["seed_num"],
            "save_model_pass": "minimal", "training_diagnose": None,
            "exp_folder": common["exp_folder"],
        }
        return [(settings, {"cog_type": ["MB0"] if smoke else list(COGNITIVE_MODELS)})]
    raise ValueError(f"Unknown family {family}")


def selected_jobs(monkey: str, family: str, smoke: bool = False,
                  rnn_type: str | None = None, hidden_dim: int | None = None,
                  l1_weight: float | None = None,
                  cog_type: str | None = None) -> list[tuple[dict, dict]]:
    """Select original configurations without changing their names or CV rules."""
    choices = {"rnn_type": rnn_type, "hidden_dim": hidden_dim,
               "l1_weight": l1_weight, "cog_type": cog_type}
    if family != "fig1e_rnn" and any(choices[k] is not None for k in
                                     ("rnn_type", "hidden_dim", "l1_weight")):
        raise ValueError("--rnn-type, --hidden-dim and --l1-weight require --family fig1e_rnn")
    if family != "fig1e_cognitive" and cog_type is not None:
        raise ValueError("--cog-type requires --family fig1e_cognitive")
    selected = []
    for config, ranges in jobs(monkey, family, smoke):
        narrowed = {key: [choices[key]] if choices.get(key) is not None else values[:]
                    for key, values in ranges.items()}
        if all(choices.get(key) is None or choices[key] in values
               for key, values in ranges.items()):
            selected.append((config, narrowed))
    if not selected:
        raise ValueError(f"No original {family} model matches the specified settings")
    return selected


def check_author_repo(repo: Path) -> None:
    if repo.name != "tinyRNN":
        raise ValueError(f"Author checkout must be named tinyRNN; received {repo}")
    if not (repo / "training_experiments" / "training.py").is_file():
        raise FileNotFoundError(
            f"Missing the authors' separate checkout at {repo}. From this project's "
            "root run: git clone https://github.com/jil095/tinyRNN.git ../tinyRNN "
            "(then pin the commit and run scripts/configure_author_checkout.py; "
            "see reports/full_published_monkey_panels.md).")
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if revision != AUTHOR_COMMIT:
        raise ValueError(f"Source is {revision}, expected the pinned author commit {AUTHOR_COMMIT}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", type=Path, required=True)
    parser.add_argument("--monkey", choices=("V", "W"), required=True)
    parser.add_argument("--family", choices=FAMILIES + ("all",), default="all")
    parser.add_argument("--rnn-type", choices=("GRU", "SGRU"),
                        help="Run only this Fig. 1e RNN architecture")
    parser.add_argument("--hidden-dim", type=int,
                        help="Run only this Fig. 1e RNN unit count")
    parser.add_argument("--l1-weight", type=float,
                        help="Run only this original Fig. 1e RNN L1 setting")
    parser.add_argument("--cog-type", choices=COGNITIVE_MODELS,
                        help="Run only this original Fig. 1e cognitive variant")
    parser.add_argument("--run", action="store_true", help="Start the real training job")
    parser.add_argument("--smoke", action="store_true",
                        help="Fast 2x2-fold software check (separate output; not a reproduction)")
    args = parser.parse_args()
    root = args.author.expanduser().resolve()
    check_author_repo(root)
    families = FAMILIES if args.family == "all" else (args.family,)
    if args.family == "all" and any(v is not None for v in
                                     (args.rnn_type, args.hidden_dim, args.l1_weight, args.cog_type)):
        parser.error("Model filters require --family fig1e_rnn or fig1e_cognitive")
    scheduled = [(family, base_config, ranges)
                 for family in families for base_config, ranges in selected_jobs(
                     args.monkey, family, args.smoke, args.rnn_type, args.hidden_dim,
                     args.l1_weight, args.cog_type)]
    fits_per_config = (2 * 2 if args.smoke else 10 * 9 * 3)
    n_configs = sum(__import__("math").prod(map(len, ranges.values()))
                    for _, _, ranges in scheduled)
    print(f"Author revision: {AUTHOR_COMMIT}")
    print(f"Monkey {args.monkey}; families {', '.join(families)}")
    print(f"{n_configs} model configurations x {fits_per_config} fold/seed fits = "
          f"{n_configs * fits_per_config} fits (completed jobs can be resumed)")
    for family, _, ranges in scheduled:
        print(f"  {family}: {ranges}")
    if not args.run:
        print("Dry-run only. Add --run to start. --smoke writes to *_smoke.")
        return
    if not (root / "data_path.json").is_file():
        raise FileNotFoundError("Run configure_author_checkout.py before training")
    os.chdir(root)
    sys.path.insert(0, str(root))
    from training_experiments.training import behavior_cv_training_config_combination

    for family, config, ranges in scheduled:
        print(f"Running {family} {ranges}", flush=True)
        behavior_cv_training_config_combination(config, ranges, n_jobs=1, verbose_level=1)


if __name__ == "__main__":
    main()
