"""Prevent reduced training settings from being mistaken for paper settings."""

from math import prod
from pathlib import Path
import sys
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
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

    def test_all_required_plot_configs_including_diagonal_readout(self):
        n_configs = {family: sum(prod(len(v) for v in ranges.values())
                                 for _, ranges in jobs("V", family)) for family in FAMILIES}
        self.assertEqual(n_configs, {"fig1e_rnn": 21, "fig1e_cognitive": 8,
                                     "fig1f_diagonal_gru": 1})
        special, grid = jobs("V", "fig1f_diagonal_gru")[0]
        self.assertEqual(grid["l1_weight"], [0.0001])
        self.assertEqual(grid["readout_FC"], [False])
        self.assertEqual(grid["hidden_dim"], [2])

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
