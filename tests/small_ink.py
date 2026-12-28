"""A small ink model on disk, for the tests of `detour-read` and of the module that runs the models.

`ink_reference.npz` holds its weights, a window of 17 layers, and the ink that the scroll project's own network finds there: that of
villa's `make_model`, with the settings of a published model but only three stages, of 4, 6 and 8 channels.
"""

import os

import numpy as np

REFERENCE = dict(np.load(os.path.join(os.path.dirname(__file__), "ink_reference.npz")))


def small_model(folder) -> str:
    """Writes the weights as a file that is laid out like the published ones, which hold many of them once more under other names."""
    import torch

    weights = {k.split("/", 1)[1]: torch.from_numpy(v.astype(np.float32)) for k, v in REFERENCE.items() if k.startswith("weights/")}
    again = {k.replace(".conv.", ".all_modules.0."): torch.zeros_like(v) for k, v in weights.items() if ".conv." in k}
    path = os.path.join(folder, "small.pth")
    torch.save({"model": weights | again, "config": {}}, path)
    return path
