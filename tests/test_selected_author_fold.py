"""Check selected Fig. 1f fits match the authors' indexed CV split."""

from pathlib import Path
import sys
import unittest

import numpy as np
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_author_fig1f_scores import FIG1F_MODEL
from train_author_fig1f_selected import selected_indices


class SelectedFoldChecks(unittest.TestCase):
    def test_paper_selected_folds_match_original_nested_cv(self):
        for who, (exp, outer, inner, seed) in FIG1F_MODEL.items():
            self.assertEqual(seed, 0)
            for batch_size in (96, 94):
                train, val, test = selected_indices(batch_size, outer, inner)
                self.assertEqual(len(train) + len(val) + len(test), batch_size)
                np.testing.assert_array_equal(
                    np.sort(np.concatenate((train, val, test))), np.arange(batch_size))
                outer_trainval, original_test = list(
                    KFold(10, shuffle=True, random_state=1).split(range(batch_size)))[outer]
                relative_train, relative_val = list(
                    KFold(9, shuffle=True, random_state=outer).split(outer_trainval))[inner]
                np.testing.assert_array_equal(train, outer_trainval[relative_train])
                np.testing.assert_array_equal(val, outer_trainval[relative_val])
                np.testing.assert_array_equal(test, original_test)


if __name__ == "__main__":
    unittest.main()
