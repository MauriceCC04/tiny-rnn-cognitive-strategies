"""Prevent reduced training settings from being mistaken for paper settings."""

from itertools import product
from math import prod
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from collect_author_fig1e import (FIG1E_COG_TYPES, REQUIRED_FIG1E_FAMILIES,
                                  fig1e_plot_styles, missing_fig1e_summaries)
from run_author_monkey_grid import FAMILIES, jobs, selected_jobs
from train_author_fig1e_pilot import pilot_model


class OriginalPaperGridChecks(unittest.TestCase):
    def test_both_monkeys_use_paper_crossvalidation_and_60_trial_crop(self):
        for monkey in ("V", "W"):
            for family in FAMILIES:
                for config, _ in jobs(monkey, family):
                    self.assertEqual(config["outer_splits"], 10)
                    self.assertEqual(config["inner_splits"], 9)
                    self.assertEqual(config["seed_num"], 3)
                    self.assertEqual(config["behav_data_spec"]["block_truncation"], (10, 70))
                    self.assertEqual(config["behav_data_spec"]["animal_name"], monkey)

    def test_published_panels_have_separate_config_requirements(self):
        n_configs = {family: sum(prod(len(v) for v in ranges.values())
                                 for _, ranges in jobs("V", family)) for family in FAMILIES}
        self.assertEqual(n_configs, {"fig1e_rnn": 21, "fig1e_cognitive": 8,
                                     "fig1f_diagonal_gru": 1})
        self.assertEqual(REQUIRED_FIG1E_FAMILIES, ("fig1e_rnn", "fig1e_cognitive"))
        self.assertEqual(2 * sum(n_configs[f] for f in REQUIRED_FIG1E_FAMILIES), 58)
        special, grid = jobs("V", "fig1f_diagonal_gru")[0]
        self.assertEqual(grid["l1_weight"], [0.0001])
        self.assertEqual(grid["readout_FC"], [False])
        self.assertEqual(grid["hidden_dim"], [2])

    def test_fig1e_collector_accepts_58_summaries_without_diagonal_fig1f_grid(self):
        def fake_vary_config(config, ranges, mode):
            self.assertEqual(mode, "combinatorial")
            for values in product(*ranges.values()):
                identifier = ".".join(f"{key}-{value}" for key, value in zip(ranges, values))
                yield {"model_path": Path(config["exp_folder"]) / identifier}

        with TemporaryDirectory() as directory:
            root = Path(directory)
            expected, missing = missing_fig1e_summaries(root, fake_vary_config)
            self.assertEqual((expected, len(missing)), (58, 58))
            for name in missing:
                path = Path(name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            self.assertEqual(missing_fig1e_summaries(root, fake_vary_config), (58, []))
            Path(missing[0]).unlink()
            self.assertEqual(missing_fig1e_summaries(root, fake_vary_config), (58, [missing[0]]))

    def test_fig1e_styles_survive_authors_later_plot_style_reassignment(self):
        # Mimic the end of plotting_monkey.py after its Fig. 1e style map is
        # overwritten by the smaller data-proportion plotting style map.
        plot = SimpleNamespace(
            ModelCurve=lambda *values: SimpleNamespace(
                name=values[0], label=values[1], color=values[2],
                marker=values[4], markersize=values[5]),
            GRU_color="C0", LS_color="C1", MF_color="C4",
            curve_alpha=.9, dot_alpha=.9,
            model_curve_setting={"GRU": object(), "MB0": object()},
        )
        styles = fig1e_plot_styles(plot)
        self.assertEqual(set(styles), {"GRU+SGRU", *FIG1E_COG_TYPES})
        self.assertEqual((styles["GRU+SGRU"].name, styles["GRU+SGRU"].markersize),
                         ("GRU", 5))
        self.assertEqual((styles["MF0sp"].label, styles["MF0sp"].markersize),
                         ("MF", 10))

    def test_cognitive_base_is_the_authors_separate_prl_config(self):
        cog, _ = jobs("V", "fig1e_cognitive")[0]
        self.assertEqual(cog["agent_type"], "PRLCog")
        self.assertEqual(cog["behav_format"], "cog_session")
        for rnn_key in ("rnn_type", "hidden_dim", "l1_weight", "max_epoch_num"):
            self.assertNotIn(rnn_key, cog)

    def test_staged_grid_reuses_exact_original_config_names_and_folds(self):
        for monkey in ("V", "W"):
            for rnn_type, dim in (("SGRU", 1), ("GRU", 2), ("GRU", 20)):
                selected = selected_jobs(monkey, "fig1e_rnn", rnn_type=rnn_type,
                                         hidden_dim=dim, l1_weight=1e-4)
                self.assertEqual(len(selected), 1)
                original_ranges = next(ranges for config, ranges in jobs(monkey, "fig1e_rnn")
                                       if rnn_type in ranges["rnn_type"])
                config, ranges = selected[0]
                self.assertEqual(tuple(ranges), tuple(original_ranges))
                self.assertEqual(ranges["rnn_type"], [rnn_type])
                self.assertEqual(ranges["hidden_dim"], [dim])
                self.assertEqual(ranges["l1_weight"], [1e-4])
                self.assertEqual((config["outer_splits"], config["inner_splits"],
                                  config["seed_num"], config["max_epoch_num"]),
                                 (10, 9, 3, 2000))
                self.assertEqual(pilot_model(monkey, rnn_type, dim, 1e-4),
                                 selected[0])
            cognitive = selected_jobs(monkey, "fig1e_cognitive", cog_type="MB1")
            self.assertEqual(cognitive[0][1], {"cog_type": ["MB1"]})
        with self.assertRaisesRegex(ValueError, "No original"):
            selected_jobs("V", "fig1e_rnn", rnn_type="GRU", hidden_dim=1)


if __name__ == "__main__":
    unittest.main()
