"""Catch author-checkout portability regressions after an interrupted Mac run."""

from contextlib import contextmanager
import pathlib
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from configure_author_checkout import (author_cpu_inference_fix,
                                       author_macos_path_fix,
                                       author_numba_integer_fix)


class AuthorCheckoutPortabilityChecks(unittest.TestCase):
    def test_numba_scalar_fix_keeps_bartolo_choice_dtype_and_is_idempotent(self):
        original = """@jit(nopython=True)
def _compute_loglik(choice_probs, c):
    if isinstance(c, (int, np.integer, np.uint8, np.int32)): # c is single choice
        return protected_log(choice_probs[c])
    return np.sum(protected_log(choice_probs) * c)
"""
        patched = author_numba_integer_fix(original)
        self.assertEqual(patched, author_numba_integer_fix(patched))
        self.assertEqual(patched.count("np.int64"), 1)
        self.assertNotIn("np.integer", patched)
        self.assertIn("np.uint8, np.int32", patched)
        self.assertTrue(isinstance(np.int64(1), (int, np.int64, np.uint8, np.int32)))
        self.assertFalse(isinstance(np.array([0, 1]), (int, np.int64, np.uint8, np.int32)))
        with self.assertRaises(ValueError):
            author_numba_integer_fix(original + original)

    def test_rerunning_setup_does_not_duplicate_cpu_patch(self):
        original = "    if best_device:\n        config['device'] = 'cuda'\n"
        once = author_cpu_inference_fix(original)
        self.assertEqual(once, author_cpu_inference_fix(once))
        self.assertEqual(once.count("__import__('torch').cuda.is_available()"), 1)
        duplicated = once.replace(" else 'cpu'", " else 'cpu' if __import__('torch').cuda.is_available() else 'cpu'")
        self.assertEqual(once, author_cpu_inference_fix(duplicated))

    def test_macos_uses_posix_pickle_path_mapping_and_restores_it(self):
        original = """@contextmanager
def set_os_path_auto():
    if sys.platform == 'win32':
        yield
    elif sys.platform == 'linux':
        backup = pathlib.WindowsPath
        try:
            pathlib.WindowsPath = pathlib.PosixPath
            yield
        finally:
            pathlib.WindowsPath = backup
    else:
        raise NotImplementedError
"""
        patched = author_macos_path_fix(original)
        self.assertEqual(patched, author_macos_path_fix(patched))
        globals_for_test = {"contextmanager": contextmanager, "pathlib": pathlib,
                            "sys": SimpleNamespace(platform="darwin")}
        exec(patched, globals_for_test)
        original_windows_path = pathlib.WindowsPath
        with globals_for_test["set_os_path_auto"]():
            self.assertIs(pathlib.WindowsPath, pathlib.PosixPath)
        self.assertIs(pathlib.WindowsPath, original_windows_path)


if __name__ == "__main__":
    unittest.main()
