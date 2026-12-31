"""The finished steps of a long run, kept in a folder so that a run which was stopped goes on where it was."""

import json
import os

import numpy as np


class Work:
    """The folder of finished steps. It belongs to one set of inputs and refuses another."""

    def __init__(self, folder: str, inputs: dict, packed: bool = False):
        """`packed` makes the files smaller, and slower to write."""
        self.folder, self.save = folder, np.savez_compressed if packed else np.savez
        os.makedirs(folder, exist_ok=True)
        path = self.path("inputs.json")
        if os.path.exists(path):
            with open(path) as f:
                before = json.load(f)
            other = sorted(k for k in before.keys() | inputs.keys() if before.get(k) != inputs.get(k))
            if other:
                raise ValueError(f"{folder} holds a run with another {' and '.join(other)}. Choose another output folder, or delete it.")
        with open(path, "w") as f:
            json.dump(inputs, f, indent=2)

    def path(self, name: str) -> str:
        return os.path.join(self.folder, name)

    def put(self, name: str, **arrays):
        """Keeps arrays under this name. The file appears once it is complete."""
        path = self.path(f"{name}.npz")
        with open(path + ".part", "wb") as f:
            self.save(f, **arrays)
        os.replace(path + ".part", path)

    def keep(self, name: str, make) -> str:
        """The file that holds the arrays of this name, which `make` returns where there is none yet."""
        path = self.path(f"{name}.npz")
        if not os.path.exists(path):
            self.put(name, **make())
        return path

    def get(self, name: str, make=None) -> dict:
        """The arrays of this name, made if there are none yet."""
        with np.load(self.keep(name, make)) as f:
            return {k: f[k] for k in f.files}

    def part(self, name: str, key: str) -> np.ndarray:
        """One of the arrays that are kept under this name. The others are not read."""
        with np.load(self.path(f"{name}.npz")) as f:
            return f[key]

    def begun(self, name: str) -> tuple | None:
        """How far a long count was when it was stopped, if it has kept that under this name: its numbers and what its wishes carried."""
        if not os.path.exists(self.path(f"{name}.npz")):
            return None
        kept = self.get(name)
        return kept["turn"], kept["flow"]

    def drop(self, name: str):
        """Deletes what was kept under this name, if there is anything."""
        if os.path.exists(self.path(f"{name}.npz")):
            os.remove(self.path(f"{name}.npz"))

    def close(self, names: list[str]):
        """Deletes what was kept under these names once a run is complete, and the folder if nothing else lies in it."""
        for name in names:
            self.drop(name)
        os.remove(self.path("inputs.json"))
        if not os.listdir(self.folder):
            os.rmdir(self.folder)
