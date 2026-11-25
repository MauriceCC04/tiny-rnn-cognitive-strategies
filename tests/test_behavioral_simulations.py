"""Behavioral simulations must stay free-running and match the original Q simulator."""

import unittest

import numpy as np

from monkey_reversal.baseline import QLearning
from monkey_reversal.behavioral_simulations import simulate
from monkey_reversal.data import TrialBlock, synthetic_blocks
from monkey_reversal.simulate import simulate_choices


class AdditionalSimulationChecks(unittest.TestCase):
    def test_q_choices_match_original_free_running_simulator(self):
        block = synthetic_blocks(n_blocks=4, seed=27)[0]
        q = QLearning(alpha=0.25, beta=4.0, bias=0.0)
        actions, rewards = simulate(q, block, 25, np.random.default_rng(123))
        original = simulate_choices(q, block, 25, np.random.default_rng(123))
        np.testing.assert_array_equal(actions, original)
        self.assertEqual(rewards.shape, actions.shape)

    def test_simulation_does_not_read_test_choices_or_rewards(self):
        block = synthetic_blocks(n_blocks=4, seed=27)[0]
        altered = TrialBlock(1 - block.action, 1 - block.reward,
                             block.session, block.block_index, block.block_type,
                             block.best_initial, block.reversal_index)
        q = QLearning(alpha=0.25, beta=4.0, bias=0.0)
        original = simulate(q, block, 25, np.random.default_rng(123))
        counterfactual = simulate(q, altered, 25, np.random.default_rng(123))
        for observed, simulated in zip(original, counterfactual):
            np.testing.assert_array_equal(observed, simulated)


if __name__ == "__main__":
    unittest.main()
