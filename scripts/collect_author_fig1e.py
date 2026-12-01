"""Collect and plot authors' exact two-monkey Fig. 1e (left) training grid.

Requires the Fig. 1e RNN and cognitive configurations for both monkeys.
The separate diagonal-readout GRUs used to draw Fig. 1f are not required.
Calls the original authors' model selection, group averaging, and plotting
routines. A partial Fig. 1e grid is rejected, not called a panel.
"""

import argparse
import os
from pathlib import Path
import sys

from run_author_monkey_grid import check_author_repo, jobs


REQUIRED_FIG1E_FAMILIES = ("fig1e_rnn", "fig1e_cognitive")
FIG1E_COG_TYPES = ("MB0s", "LS0", "MB0", "MB1", "MF0sp", "MB0p", "MBf", "RC")


def missing_fig1e_summaries(model_save_path: Path, vary_config) -> tuple[int, list[str]]:
    """Check only model families plotted in Fig. 1e, for both monkeys."""
    missing = []
    expected_count = 0
    for who in ("V", "W"):
        for family in REQUIRED_FIG1E_FAMILIES:
            for config, ranges in jobs(who, family):
                for option in vary_config(config, ranges, mode="combinatorial"):
                    expected_count += 1
                    path = model_save_path / option["model_path"] / "allfold_summary.pkl"
                    if not path.is_file():
                        missing.append(str(path))
    return expected_count, missing


def fig1e_plot_styles(paper_plot) -> dict:
    """Restore the authors' first monkey style map, used for model performance.

    plotting_monkey.py reassigns its global model_curve_setting later for a
    different panel, removing GRU+SGRU and three cognitive entries. These
    are the exact labels, palette and marker sizes of its earlier Fig. 1e map.
    """
    curve = paper_plot.ModelCurve
    dot_alpha = paper_plot.dot_alpha
    mf = paper_plot.MF_color
    return {
        "GRU+SGRU": curve("GRU", "GRU", paper_plot.GRU_color,
                          paper_plot.curve_alpha, "x", 5, 1, "-"),
        "MB0s": curve("MF_corr", "MF", mf, dot_alpha, "o", 10, 1, "-"),
        "LS0": curve("LS", "LS", paper_plot.LS_color, dot_alpha, "v", 10, 1, "-"),
        "MB0": curve("MF", "MF", mf, dot_alpha, "o", 10, 1, "-"),
        "MB1": curve("MF_decay", "MF", mf, dot_alpha, "o", 10, 1, "-"),
        "MF0sp": curve("MF_corr_pers", "MF", mf, dot_alpha, "o", 10, 1, "-"),
        "MB0p": curve("MF_pers", "MF", mf, dot_alpha, "o", 10, 1, "-"),
        "MBf": curve("MF_forgetful", "MF", mf, dot_alpha, "o", 10, 1, "-"),
        "RC": curve("RC", "MF", mf, dot_alpha, "o", 10, 1, "-"),
    }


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

    expected_count, missing = missing_fig1e_summaries(MODEL_SAVE_PATH, vary_config)
    if missing:
        print(f"Fig. 1e training incomplete: {len(missing)} of {expected_count} configurations missing. First missing files:")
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

    # Importing plotting_monkey also saves its default accuracy panel.
    import plotting_experiments.plotting_monkey as paper_plot

    # The authors' module replaces its performance style map with another
    # dictionary at the end of import. Pass the original settings explicitly.
    styles = fig1e_plot_styles(paper_plot)
    paper_plot.plot_all_model_losses(
        "exp_monkey", rnn_types=["GRU+SGRU"],
        cog_types=list(FIG1E_COG_TYPES),
        rnn_filters={"readout_FC": True, "finetune": "none"},
        xlim=[0.91, 22], xticks=[1, 2, 3, 4, 5, 10, 20],
        max_hidden_dim=20, minorticks=False, figsize=(1.5, 1.5),
        legend=True, title="monkey", perf_type="test_loss",
        figname="fig1e_monkey_nll", model_curve_setting=styles,
        add_text=False, save_pdf=True)
    analysis = ANA_SAVE_PATH / "exp_monkey"
    for name in ("rnn_final_perf", "cog_final_perf"):
        table = joblib.load(analysis / f"{name}.pkl")
        table.to_csv(analysis / f"fig1e_{name}.csv", index=False)
    print(f"Published-method Fig. 1e group NLL: {FIG_PATH / 'exp_monkey' / 'fig1e_monkey_nll.pdf'}")
    print(f"Exact computed model values: {analysis / 'fig1e_rnn_final_perf.csv'}")


if __name__ == "__main__":
    main()
