"""Read this project's saved double-precision GRU weights without PyTorch.

The narrow checkpoint reader accepts only CPU tensors and the objects emitted
by our own ``torch.save`` calls. Use it with project-generated checkpoints.
The NumPy GRU equations match ``ChoiceGRU.step``; training still needs PyTorch.
"""

from collections import OrderedDict
import io
import pickle
from pathlib import Path
import zipfile

import numpy as np
from scipy.special import expit


def load_checkpoint(path: str | Path, units: int, switching: bool, seed: int) -> "NumpyGRU":
    """Load an existing project checkpoint using a restricted pickle reader."""
    with zipfile.ZipFile(path) as archive:
        members = archive.namelist()
        metadata = [name for name in members if name.endswith("/data.pkl")]
        if len(metadata) != 1:
            raise ValueError("Expected one PyTorch checkpoint metadata file")
        root = metadata[0].removesuffix("/data.pkl")

        def rebuild(storage, offset, shape, stride, *unused):
            if len(shape) != len(stride) or any(n < 0 for n in shape):
                raise ValueError("Invalid tensor shape")
            itemsize = storage.dtype.itemsize
            return np.ndarray(tuple(shape), dtype=storage.dtype, buffer=storage,
                              offset=offset * itemsize,
                              strides=tuple(s * itemsize for s in stride)).copy()

        class RestrictedUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                allowed = {
                    ("collections", "OrderedDict"): OrderedDict,
                    ("torch._utils", "_rebuild_tensor_v2"): rebuild,
                    ("torch", "DoubleStorage"): np.dtype("<f8"),
                }
                try:
                    return allowed[(module, name)]
                except KeyError as exc:
                    raise pickle.UnpicklingError(f"Unexpected checkpoint object: {module}.{name}") from exc

            def persistent_load(self, identifier):
                if not isinstance(identifier, tuple) or len(identifier) != 5:
                    raise pickle.UnpicklingError("Unexpected storage identifier")
                tag, dtype, key, device, size = identifier
                if tag != "storage" or device != "cpu" or dtype != np.dtype("<f8"):
                    raise pickle.UnpicklingError("Expected CPU float64 weights")
                if not isinstance(key, str) or not key.isdigit() or size < 0:
                    raise pickle.UnpicklingError("Invalid storage identifier")
                raw = archive.read(f"{root}/data/{key}")
                weights = np.frombuffer(raw, dtype="<f8")
                if weights.size != size:
                    raise ValueError("Checkpoint storage size differs from metadata")
                return weights

        checkpoint = RestrictedUnpickler(io.BytesIO(archive.read(metadata[0]))).load()
    if (checkpoint.get("units"), checkpoint.get("switching"), checkpoint.get("seed")) != (units, switching, seed):
        raise ValueError("Checkpoint architecture or seed differs from saved split")
    weights = checkpoint["state_dict"]
    h = units
    shapes = ({"weight_hh": (4, 3*h, h), "bias_ih": (4, 3*h),
               "bias_hh": (4, 3*h)} if switching else
              {"cell.weight_ih": (3*h, 3), "cell.weight_hh": (3*h, h),
               "cell.bias_ih": (3*h,), "cell.bias_hh": (3*h,)})
    shapes.update({"readout.weight": (2, h), "readout.bias": (2,)})
    if set(weights) != set(shapes) or any(weights[k].shape != v or
                                         weights[k].dtype != np.float64 or
                                         not np.isfinite(weights[k]).all()
                                         for k, v in shapes.items()):
        raise ValueError("Unexpected model parameters in checkpoint")
    return NumpyGRU(weights, units, switching)


class NumpyGRU:
    def __init__(self, weights: dict, units: int, switching: bool):
        self.weights = weights
        self.units = units
        self.switching = switching

    def probability_a0(self, hidden: np.ndarray) -> np.ndarray:
        w = self.weights
        logits = hidden @ w["readout.weight"].T + w["readout.bias"]
        return expit(logits[:, 0] - logits[:, 1])

    def step(self, hidden: np.ndarray, action: np.ndarray,
             reward: np.ndarray) -> np.ndarray:
        w = self.weights
        if self.switching:
            idx = 2 * action + reward
            inputs = w["bias_ih"][idx]
            recurrence = (np.einsum("bij,bj->bi", w["weight_hh"][idx], hidden)
                          + w["bias_hh"][idx])
        else:
            x = np.stack((action, action, reward), axis=1)
            inputs = x @ w["cell.weight_ih"].T + w["cell.bias_ih"]
            recurrence = hidden @ w["cell.weight_hh"].T + w["cell.bias_hh"]
        ir, iz, inn = np.split(inputs, 3, axis=1)
        hr, hz, hn = np.split(recurrence, 3, axis=1)
        reset = expit(ir + hr)
        update = expit(iz + hz)
        candidate = np.tanh(inn + reset * hn)
        return (1 - update) * candidate + update * hidden
