"""Check the published reversal statistic on the real Bartolo sessions."""

from pathlib import Path
import unittest

import numpy as np

from monkey_reversal.paper_fig1f import aligned_curves, ordered_blocks


DATA = Path(__file__).resolve().parents[1] / "data" / "bartolo-monkey"


@unittest.skipUnless(DATA.exists(), "Bartolo MAT files are not installed")
class PaperReversalChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = ordered_blocks(DATA, "V")
        cls.w = ordered_blocks(DATA, "W")

    def test_published_190_block_window_and_session_order(self):
        self.assertEqual((len(self.v), len(self.w)), (96, 94))
        self.assertTrue(self.v[0].session.startswith("SPKcounts_V20161005"))
        self.assertTrue(self.w[0].session.startswith("SPKcounts_W20160112"))
        result = aligned_curves(self.v + self.w)
        self.assertEqual(result["offsets"], list(range(-20, 20)))
        self.assertEqual(result["n_blocks"], 190)
        self.assertEqual(result["behavioral_orientation_disagreed_with_task_best_in"], 11)

    def test_author_orientation_is_used_for_gru_probabilities(self):
        blocks = self.v + self.w
        # A constant preference for action 1 reveals that the authors' data-
        # driven flip must also reverse the model's action probabilities.
        scores = [np.column_stack((np.zeros(len(b.action)),
                                   np.ones(len(b.action)))) for b in blocks]
        result = aligned_curves(blocks, scores)
        n_flipped = sum(np.mean(b.action[:b.reversal_index]) <
                        np.mean(b.action[b.reversal_index:]) for b in blocks)
        expected = ((len(blocks) - n_flipped) * (np.e / (1 + np.e)) +
                    n_flipped * (1 / (1 + np.e))) / len(blocks)
        np.testing.assert_allclose(result["author_gru_mean"], expected)


if __name__ == "__main__":
    unittest.main()
