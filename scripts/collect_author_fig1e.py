"""Collect and plot authors' exact two-monkey Fig. 1e (left) training grid.

Requires *all* model configurations from run_author_monkey_grid.py for both
monkeys. Calls the original authors' model selection, group averaging, and
plotting routines. A partial training grid is rejected, not called a panel.
"""

import argparse
import os
from pathlib import Path
import sys

from run_author_monkey_grid import FAMILIES, check_author_repo, jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", type=Path, required=True)
    args = parser.parse_args()
    root = args.author.expanduser().resolve()
    check_author_repo(root)
    os.chdir(root)
    sys.path.insert(0, str(root))
    # The original plotting_monkey module uses a top-level sibling import.
    sys.path.insert(0, str(root / "plotting_experiments"))

    import joblib
    from path_settings import MODEL_SAVE_PATH, ANA_SAVE_PATH, FIG_PATH
    from training_experiments.config_control import vary_config

    missing = []
    for who in ("V", "W"):
        for family in FAMILIES:
            for config, ranges in jobs(who, family):
                for option in vary_config(config, ranges, mode="combinatorial"):
                    path = MODEL_SAVE_PATH / option["model_path"] / "allfold_summary.pkl"
                    if not path.is_file():
                        missing.append(str(path))
    if missing:
        print(f"Training incomplete: {len(missing)} of 60 configurations missing. First missing files:")
        for path in missing[:10]:
            print("  ", path)
        raise SystemExit(2)

    from analyzing_experiments.analyzing_perf import (find_best_models_for_exp,
                                                      compile_perf_for_exps)

    experiments = ["exp_monkeyV", "exp_monkeyW"]
    for exp in experiments:
        find_best_models_for_exp(
            exp, "PRLCog",
            additional_rnn_keys={"model_identifier_keys": [
                "complex_readout", "symm", "finetune", "nonlinearity", "expand_size"]},
            include_acc=True)
    compile_perf_for_exps(experiments, "exp_monkey", rnn_filter={
        "readout_FC": True, "symm": "none", "finetune": "none",
        "complex_readout": "none"})

    # Reuse the authors' original plot settings and their plotting routine.
    # Importing plotting_monkey also saves its default accuracy panel.
    import plotting_experiments.plotting_monkey as paper_plot

    paper_plot.plot_all_model_losses(
        "exp_monkey", rnn_types=["GRU+SGRU"],
        cog_types=["MB0s", "LS0", "MB0", "MB1", "MF0sp", "MB0p", "MBf", "RC"],
        rnn_filters={"readout_FC": True, "finetune": "none"},
        xlim=[0.91, 22], xticks=[1, 2, 3, 4, 5, 10, 20],
        max_hidden_dim=20, minorticks=False, figsize=(1.5, 1.5),
        legend=True, title="monkey", perf_type="test_loss",
        figname="fig1e_monkey_nll", model_curve_setting=paper_plot.model_curve_setting,
        add_text=False, save_pdf=True)
    analysis = ANA_SAVE_PATH / "exp_monkey"
    for name in ("rnn_final_perf", "cog_final_perf"):
        table = joblib.load(analysis / f"{name}.pkl")
        table.to_csv(analysis / f"fig1e_{name}.csv", index=False)
    print(f"Published-method Fig. 1e group NLL: {FIG_PATH / 'exp_monkey' / 'fig1e_monkey_nll.pdf'}")
    print(f"Exact computed model values: {analysis / 'fig1e_rnn_final_perf.csv'}")


if __name__ == "__main__":
    main()
