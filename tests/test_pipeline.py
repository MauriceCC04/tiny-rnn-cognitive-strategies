"""Checks for data coding, causal trial alignment and disjoint evaluation."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import savemat

from monkey_reversal.baseline import QLearning, fit_q, nll
from monkey_reversal.data import TrialBlock, load_bartolo, split_blocks, synthetic_blocks
from monkey_reversal.simulate import reversal_curve, simulate_choices


class BehavioralChecks(unittest.TestCase):
    def test_loader_uses_object_or_location_and_discards_unfinished(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Two complete blocks per session, plus one incomplete block.
            y = np.zeros((240, 13), dtype=float)
            y[:80, 7], y[80:160, 7], y[160:, 7] = 1, 2, 3
            y[:80, 9], y[80:160, 9], y[160:, 9] = 1, 2, 1
            y[:160, 12] = 1
            y[:, 0] = np.arange(240) % 2
            y[:, 1] = 1 - y[:, 0]
            y[:, 2] = (np.arange(240) % 3 == 0).astype(float)
            # One reversal per block, with the fifth column checking best choice.
            for left in (0, 80, 160):
                y[left + 40, 6] = 1
                chosen = y[left:left + 80, 0] if left != 80 else y[left:left + 80, 1]
                best = np.where(np.arange(80) < 40, 0, 1)
                y[left:left + 80, 4] = (chosen == best)
            for session in ("20160929", "20160930", "20161005", "20161017"):
                savemat(Path(tmp) / f"SPKcounts_V{session}cue_MW_250X250ms.mat",
                        {"Y": y, "X": np.zeros((1, 1, 1))})
            blocks = load_bartolo(tmp)
            self.assertEqual(len(blocks), 8)
            self.assertEqual([len(b.action) for b in blocks], [60] * 8)
            self.assertEqual(blocks[0].block_type, 1)
            self.assertEqual(blocks[1].block_type, 2)
            self.assertEqual(int(blocks[0].action[1]), 1)  # image at trial 11
            self.assertEqual(int(blocks[1].action[1]), 0)  # location at trial 11
            self.assertEqual(int(blocks[0].reward[2]), 1)  # outcome at trial 12
            self.assertEqual(blocks[0].best_initial, 0)
            self.assertEqual(blocks[0].reversal_index, 30)

    def test_whole_block_splits_are_complete_and_disjoint(self):
        blocks = synthetic_blocks(seed=12)
        split = split_blocks(blocks, seed=8)
        groups = [set(v) for v in split.values()]
        self.assertEqual(set.union(*groups), set(range(len(blocks))))
        self.assertTrue(all(not groups[i] & groups[j] for i in range(3)
                            for j in range(i + 1, 3)))

    def test_q_prediction_cannot_see_current_choice_or_reward(self):
        a = TrialBlock(np.array([0, 0, 0]), np.array([1, 0, 1]), "s", 0, 1)
        b = TrialBlock(np.array([0, 1, 0]), np.array([1, 0, 0]), "s", 1, 1)
        model = QLearning(alpha=0.4, beta=4, bias=0.2)
        self.assertAlmostEqual(model.logits(a)[0], model.logits(b)[0])
        self.assertAlmostEqual(model.logits(a)[1], model.logits(b)[1])
        self.assertNotAlmostEqual(model.logits(a)[2], model.logits(b)[2])

    def test_baseline_recovers_predictive_structure_in_synthetic_data(self):
        blocks = synthetic_blocks(seed=21)
        split = split_blocks(blocks, seed=6)
        train = [blocks[i] for i in split["train"]]
        val = [blocks[i] for i in split["validation"]]
        test = [blocks[i] for i in split["test"]]
        model, _ = fit_q(train, val, seed=3, restarts=2)
        self.assertLess(nll(model, test), np.log(2))

    def test_free_running_simulation_uses_task_reversal(self):
        block = synthetic_blocks(n_blocks=4, seed=27)[0]
        q = QLearning(alpha=0.25, beta=4.0, bias=0.0)
        choices = simulate_choices(q, block, 25, np.random.default_rng(1))
        self.assertEqual(choices.shape, (25, 60))
        self.assertTrue(np.isin(choices, [0, 1]).all())
        summary = reversal_curve(q, [block], rollouts=25, seed=1)
        self.assertEqual(len(summary["offsets"]), 41)
        self.assertEqual(summary["n_test_blocks"], 1)


try:
    import torch
    from monkey_reversal.model import ChoiceGRU
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed in this runtime")
class RecurrentChecks(unittest.TestCase):
    def test_current_trial_outcome_only_changes_next_score(self):
        for switching, units in ((True, 1), (False, 2)):
            with self.subTest(switching=switching):
                torch.manual_seed(41)
                model = ChoiceGRU(units, switching).double()
                action = torch.tensor([[0, 0, 0], [0, 1, 0]])
                reward = torch.tensor([[1, 0, 1], [1, 0, 0]])
                scores = model(action, reward)
                self.assertTrue(torch.allclose(scores[0, 0], scores[1, 0]))
                self.assertTrue(torch.allclose(scores[0, 1], scores[1, 1]))
                self.assertFalse(torch.allclose(scores[0, 2], scores[1, 2]))


if __name__ == "__main__":
    unittest.main()
