"""Prevent reduced training settings from being mistaken for paper settings."""

from math import prod
from pathlib import Path
import sys
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_author_monkey_grid import FAMILIES, jobs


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


if __name__ == "__main__":
    unittest.main()
