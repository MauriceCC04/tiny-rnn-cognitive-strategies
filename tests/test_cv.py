"""Checks for nested CV bookkeeping, classical models and the GRU ensemble."""

import unittest

import numpy as np

from monkey_reversal import cognitive
from monkey_reversal.cv import inner_rounds, make_folds, masks, select


class CrossValidationChecks(unittest.TestCase):
    def test_folds_are_consecutive_and_cover_all_blocks(self):
        fold = make_folds(96)
        self.assertEqual(sorted(set(fold)), list(range(10)))
        self.assertTrue((np.diff(fold) >= 0).all())  # consecutive blocks

    def test_test_fold_never_used_for_training_or_validation(self):
        fold = make_folds(94)
        members, train, val = masks(fold, inner_rounds(), seeds=2)
        self.assertEqual(len(members), 10 * 9 * 2)
        for (k, v, _), tr, va in zip(members, train, val):
            self.assertFalse((tr & va).any())
            self.assertFalse(tr[fold == k].any() or va[fold == k].any())
            self.assertTrue(va[fold == v].all())

    def test_selection_is_one_member_per_outer_fold(self):
        fold = make_folds(40)
        members, train, val = masks(fold, inner_rounds(), seeds=1)
        rng = np.random.default_rng(0)
        chosen = select(members, rng.random(len(members)), rng.random(len(members)),
                        train, val, 60)
        self.assertEqual([members[i][0] for i in chosen], list(range(10)))


class CognitiveChecks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.actions = rng.integers(0, 2, size=(5, 30))
        self.rewards = rng.integers(0, 2, size=(5, 30))

    def test_prediction_is_causal(self):
        for name, params in (("mf1", (0.3, 2)), ("mf2", (0.3, 2)),
                             ("bayes", (3, 0.05, 0.7)), ("mf1b", (0.3, 2, 0.2)),
                             ("bayesb", (3, 0.05, 0.7, 0.2)),
                             ("mfp", (0.3, 2, 0.2, 0.5, 0.8))):
            a2, r2 = self.actions.copy(), self.rewards.copy()
            r2[:, 10] = 1 - r2[:, 10]  # (flipping action+reward is a no-op for Bayes)
            l1 = cognitive.logits(name, params, self.actions, self.rewards)
            l2 = cognitive.logits(name, params, a2, r2)
            np.testing.assert_allclose(l1[:, :11], l2[:, :11])
            self.assertFalse(np.allclose(l1[:, 11], l2[:, 11]))

    def test_simulation_follows_the_task(self):
        rng = np.random.default_rng(0)
        acts, rews = cognitive.simulate("mf1", (0.4, 5.0), np.zeros(400, int),
                                        np.full(400, 30), 60, rng)
        self.assertEqual(acts.shape, (400, 60))
        # A learner should mostly pick the better option late in each phase.
        self.assertGreater((acts[:, 20:30] == 0).mean(), 0.6)
        self.assertGreater((acts[:, 50:60] == 1).mean(), 0.6)
        better = np.where(np.arange(60) < 30, 0, 1)
        hit = rews[acts == better].mean()
        miss = rews[acts != better].mean()
        self.assertAlmostEqual(hit, 0.7, delta=0.05)
        self.assertAlmostEqual(miss, 0.3, delta=0.05)

    def test_phase_curve_matches_trial_update(self):
        for name, params in (("mf1", (0.3, 2.0)), ("bayes", (3.0, 0.05, 0.7)),
                             ("mf1b", (0.3, 2.0, 0.3)), ("bayesb", (3.0, 0.05, 0.7, 0.3))):
            L = cognitive.logits(name, params, self.actions, self.rewards)
            for t in range(3):
                a, r = int(self.actions[0, t]), int(self.rewards[0, t])
                x, y = cognitive.phase_curve(name, params, a, r, grid=20001)
                i = np.argmin(abs(x - L[0, t]))
                self.assertAlmostEqual(y[i], L[0, t + 1] - L[0, t], places=2)


try:
    import torch
    from monkey_reversal.ensemble import EnsembleGRU, fit_ensemble
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed in this runtime")
class EnsembleChecks(unittest.TestCase):
    def test_member_copy_matches_ensemble(self):
        a = torch.randint(0, 2, (4, 12))
        r = torch.randint(0, 2, (4, 12))
        for units, switching in ((1, True), (2, False), (3, False)):
            ens = EnsembleGRU(3, units, switching, torch.Generator().manual_seed(1))
            with torch.no_grad():
                self.assertTrue(torch.allclose(ens(a, r)[2], ens.member(2)(a, r)))

    def test_members_train_independently(self):
        # Fixed data: with some random draws member 1's best validation epoch is
        # epoch 0, so both fits return the untrained snapshot and look identical.
        torch.manual_seed(0)
        a = torch.randint(0, 2, (6, 10))
        r = torch.randint(0, 2, (6, 10))
        train = np.array([[1, 1, 0, 0, 0, 0], [0, 0, 0, 1, 1, 0]], dtype=bool)
        val = np.array([[0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 1]], dtype=bool)
        fit = fit_ensemble(a, r, train, val, 1, True, seed=0, max_epochs=30,
                           patience=1000, log_every=0)
        # Changing data only used by member 1 must not affect member 0.
        a2 = a.clone()
        a2[3] = 1 - a2[3]
        fit2 = fit_ensemble(a2, r, train, val, 1, True, seed=0, max_epochs=30,
                            patience=1000, log_every=0)
        self.assertNotEqual(fit.validation_nll[1], fit2.validation_nll[1])
        self.assertTrue(torch.allclose(fit.model.weight_hh[0], fit2.model.weight_hh[0]))


if __name__ == "__main__":
    unittest.main()
