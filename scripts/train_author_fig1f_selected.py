"""Train only the two author checkpoints explicitly plotted in Fig. 1f.

The published plotting script names V outer2/inner2/seed0 and W
outer8/inner0/seed0, both with a 2-unit diagonal-readout GRU and L1=1e-4.
Use the original Dataset, Agent, trainer, and *exact* nested-CV split rules;
only skip training folds that do not appear in this particular panel.
Default is a dry run; pass --run to fit the selected author models.
"""

import argparse
import os
from pathlib import Path
import sys

from export_author_fig1f_scores import FIG1F_MODEL
from run_author_monkey_grid import check_author_repo, jobs


def selected_indices(batch_size: int, outer: int, inner: int):
    """Reproduce behavior_cv_training's shuffled KFold indices and seeds."""
    from sklearn.model_selection import KFold

    if not 0 <= outer < 10 or not 0 <= inner < 9:
        raise ValueError("Expected an original 10-outer, 9-inner fold index")
    outer_kf = KFold(n_splits=10, shuffle=True, random_state=1)
    trainval, test = list(outer_kf.split(range(batch_size)))[outer]
    inner_kf = KFold(n_splits=9, shuffle=True, random_state=outer)
    train_relative, val_relative = list(inner_kf.split(trainval))[inner]
    return trainval[train_relative], trainval[val_relative], test


def train_original_fold(config: dict, outer: int, inner: int, seed: int) -> Path:
    """Fit one original CV fold and save where the author's grid will resume."""
    import joblib
    from datasets import Dataset
    from agents import Agent
    from path_settings import MODEL_SAVE_PATH
    from training_experiments.training import _train_one_agent

    if not 0 <= seed < config["seed_num"]:
        raise ValueError(f"Seed {seed} is outside the original training grid")
    behav = Dataset(config["dataset"], behav_data_spec=config["behav_data_spec"],
                    verbose=False).behav_to(config)
    train, val, test = selected_indices(behav.batch_size, outer, inner)
    model_config = config | {
        "outer_fold": outer, "inner_fold": inner, "seed": seed,
        "train_index": train, "val_index": val, "test_index": test,
        "model_path": Path(config["model_path"]) /
                      f"outerfold{outer}_innerfold{inner}_seed{seed}",
    }
    data = {part: behav.get_behav_data(indices, model_config)
            for part, indices in (("train", train), ("val", val), ("test", test))}
    print(f"{config['behav_data_spec']['animal_name']}: {behav.batch_size} blocks; {len(train)} train, "
          f"{len(val)} validation, {len(test)} test; {model_config['model_path']}", flush=True)
    model = Agent(config["agent_type"], ["train"], config=model_config)
    model.bind_data(data)
    model = _train_one_agent(model, verbose_level=1)
    model.training_diagnose()
    checkpoint = MODEL_SAVE_PATH / model_config["model_path"] / "temp_summary.pkl"
    summary = joblib.load(checkpoint)
    if str(summary["model_path"]) != str(model_config["model_path"]):
        raise ValueError(f"Checkpoint path does not match selected fold: {checkpoint}")
    print(f"Selected original-code fold saved: {checkpoint}")
    return checkpoint


def train_selected(repo: Path, monkey: str) -> None:
    from training_experiments.config_control import vary_config

    exp, outer, inner, seed = FIG1F_MODEL[monkey]
    base, ranges = jobs(monkey, "fig1f_diagonal_gru")[0]
    config = vary_config(base, ranges, mode="combinatorial")[0]
    if config["exp_folder"] != exp:
        raise ValueError(f"Unexpected experiment folder {config['exp_folder']}")
    train_original_fold(config, outer, inner, seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", type=Path, required=True)
    parser.add_argument("--monkey", choices=("V", "W", "both"), default="both")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    root = args.author.expanduser().resolve()
    check_author_repo(root)
    monkeys = ("V", "W") if args.monkey == "both" else (args.monkey,)
    for who in monkeys:
        exp, outer, inner, seed = FIG1F_MODEL[who]
        print(f"Selected Fig. 1f {who}: {exp}, outer={outer}, inner={inner}, seed={seed}")
    if not args.run:
        print(f"Dry run only. Add --run to fit {len(monkeys)} author-model checkpoint(s).")
        return
    if not (root / "data_path.json").is_file():
        raise FileNotFoundError("Run configure_author_checkout.py first")
    os.chdir(root)
    sys.path.insert(0, str(root))
    for who in monkeys:
        train_selected(root, who)


if __name__ == "__main__":
    main()
