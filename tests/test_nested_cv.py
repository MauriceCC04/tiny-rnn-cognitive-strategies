"""Check outer-test isolation and safe resumption before expensive GRU runs."""

import tempfile
import unittest
from pathlib import Path

from monkey_reversal.data import TrialBlock, synthetic_blocks
from monkey_reversal.nested_cv import (make_plan, prepare_plan, summarize,
                                       validate_plan)


class NestedCVChecks(unittest.TestCase):
    def setUp(self):
        self.blocks = synthetic_blocks(n_blocks=30, seed=9)
        self.settings = {"monkey": "V", "outer_folds": 5, "inner_folds": 2,
                         "seeds": 1, "seed": 2026, "l1": [1e-5],
                         "models": ["q", "gru1", "gru2"], "epochs": 20,
                         "patience": 5, "lr": 0.005, "q_restarts": 2}

    def test_nested_splits_keep_all_outer_test_blocks_out_of_inner_folds(self):
        plan = make_plan(self.blocks, self.settings)
        validate_plan(plan)
        self.assertEqual(sorted(sum([f["test_indices"] for f in plan["folds"]], [])),
                         list(range(len(self.blocks))))
        for fold in plan["folds"]:
            test = set(fold["test_indices"])
            for validation in fold["inner_validation_indices"]:
                self.assertFalse(test & set(validation))

    def test_saved_plan_rejects_changed_data_or_settings(self):
        plan = make_plan(self.blocks, self.settings)
        with tempfile.TemporaryDirectory() as tmp:
            original = prepare_plan(Path(tmp), plan)
            self.assertEqual(original, prepare_plan(Path(tmp), plan))
            other = dict(self.settings, seed=2027)
            with self.assertRaisesRegex(ValueError, "different data or settings"):
                prepare_plan(Path(tmp), make_plan(self.blocks, other))
            modified = list(self.blocks)
            block = modified[0]
            outcomes = block.reward.copy()
            outcomes[0] = 1 - outcomes[0]
            modified[0] = TrialBlock(block.action, outcomes, block.session,
                                     block.block_index, block.block_type,
                                     block.best_initial, block.reversal_index)
            with self.assertRaisesRegex(ValueError, "different data or settings"):
                prepare_plan(Path(tmp), make_plan(modified, self.settings))

    def test_summary_scores_each_block_once_and_pairs_same_blocks(self):
        plan = make_plan(self.blocks, self.settings)
        completed = []
        for round_ in plan["folds"]:
            n = len(round_["test_indices"])
            completed.append({"test_block_ids": round_["test_block_ids"],
                              "models": {name: {"test_nll_per_block": [value] * n}
                                         for name, value in (("q", 0.5),
                                                             ("gru1", 0.4),
                                                             ("gru2", 0.3))}})
        report = summarize(plan, completed, self.blocks, bootstrap=100, seed=2)
        self.assertAlmostEqual(report["models"]["q"]["mean"], 0.5)
        self.assertAlmostEqual(report["paired_q_minus_gru"]["gru2"]["mean"], 0.2)
        broken = [dict(x) for x in completed]
        broken[0]["test_block_ids"] = [{"session": "wrong", "block_index": 0}]
        with self.assertRaisesRegex(ValueError, "does not match"):
            summarize(plan, broken, self.blocks, bootstrap=100, seed=2)


try:
    import torch
    from monkey_reversal.fit import fit_gru, fit_gru_fixed_epochs
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed in this runtime")
class FinalRefitChecks(unittest.TestCase):
    def test_fixed_epoch_refit_matches_one_training_update(self):
        blocks = synthetic_blocks(n_blocks=12, seed=11)
        for units, switching in ((1, True), (2, False)):
            with self.subTest(units=units):
                selected, _ = fit_gru(blocks[:8], blocks[8:], units, switching,
                                      seed=8, epochs=1, patience=1)
                refit = fit_gru_fixed_epochs(blocks[:8], units, switching,
                                             seed=8, epochs=1)
                for name, expected in selected.state_dict().items():
                    self.assertTrue(torch.allclose(expected, refit.state_dict()[name]))


if __name__ == "__main__":
    unittest.main()
