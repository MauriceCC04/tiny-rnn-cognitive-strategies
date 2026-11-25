"""Check that model differences use paired blocks in each session."""

import unittest

import numpy as np

from monkey_reversal.paired_eval import bootstrap_summary


class PairedEvaluationChecks(unittest.TestCase):
    def test_session_resampling_pairs_all_models_on_same_blocks(self):
        # Within a session these blocks differ, but the Q-minus-GRU gap is
        # exactly constant. Pairing must give a zero-width interval for it.
        losses = np.array([[0.3, 0.1, 0.2], [0.5, 0.3, 0.4],
                           [0.9, 0.7, 0.8], [1.1, 0.9, 1.0]])
        result = bootstrap_summary(losses, ["day1", "day1", "day2", "day2"],
                                   draws=2000, seed=3)
        self.assertAlmostEqual(result["models"]["q"]["mean"], 0.7)
        self.assertGreater(result["models"]["q"]["ci_high"],
                           result["models"]["q"]["ci_low"])
        for model, expected in (("gru1", 0.2), ("gru2", 0.1)):
            improvement = result["paired_q_minus_gru"][model]
            for key in ("mean", "ci_low", "ci_high"):
                self.assertAlmostEqual(improvement[key], expected)


if __name__ == "__main__":
    unittest.main()
