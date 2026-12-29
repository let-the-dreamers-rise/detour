"""Open models that see ink in scans of 8.6 to 9.6 µm a voxel, and the forward pass that runs them.

They share the architecture that the Vesuvius Challenge team calls `vesuvius_unet_3d_stem_2d` (villa repository, ink-detection, MIT
License, (c) 2024 Vesuvius Challenge): two 3D convolutions look through 17 layers of papyrus and squeeze them into one, in which a
flat residual U-Net then finds the letters. It is written out here from the names of the published weights alone, so that reading
takes PyTorch and one file.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import re
import sys
import time
from dataclasses import dataclass

import numpy as np

from .volume import download

try:
    import torch
    from torch.nn import functional as F
except ModuleNotFoundError:  # only reading ink needs it, so the other commands do without
    torch = None

LAYERS = 17  # of papyrus that the models look through
SIDE = 384  # pixels of the windows that they were taught on
PIECES = "network.shared_encoder.stages.{}.blocks.{}"


@dataclass(frozen=True)
class Published:
    """A model that anybody may use, under the MIT License."""

    author: str
    address: str
    sha256: str


MODELS = {
    "argus-v3": Published(
        "ruiconte",
        "https://huggingface.co/ruiconte/argus-v3/resolve/0a61197da9e9c1188d2c6c7f286c03de4970eb9e/argus-v3.pth",
        "2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3",
    ),
    "reader-v4": Published(
        "Domenico Russo",
        "https://huggingface.co/domenicor046/reader-v4/resolve/56c942feb458384fc0c7848934f67f3c6d393aaf/reader-v4.pth",
        "d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb",
    ),
}


def weights_file(model: str) -> str:
    """Path of a model's weights: the file itself, or a published model by its name, downloaded once and checked."""
    if model not in MODELS:
        if not os.path.isfile(model):
            raise ValueError(f"There is no model or file {model!r}. Give one of {', '.join(MODELS)}, or the path of a weights file.")
        return model
    folder = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "detour")
    path, published = os.path.join(folder, f"{model}.pth"), MODELS[model]
    if not os.path.exists(path):
        print(f"downloading the ink model {model} by {published.author} to {path}", file=sys.stderr, flush=True)
        content = download(published.address)
        if content is None or hashlib.sha256(content).hexdigest() != published.sha256:
            raise ValueError(f"{published.address} does not hold the model that was published there.")
        os.makedirs(folder, exist_ok=True)
        with open(path + ".part", "wb") as f:
            f.write(content)
        os.replace(path + ".part", path)
    return path


def middle(values: np.ndarray, counts: np.ndarray, share: float) -> float:
    """The value below which a share of all pixels lies, when `counts` pixels have each of the `values`; as numpy's quantile."""
    order = np.argsort(values, kind="stable")
    ends, at = np.cumsum(counts[order]), share * (counts.sum() - 1)
    low, high = values[order][np.searchsorted(ends, [np.floor(at), np.ceil(at)], side="right")]
    return low + (high - low) * (at - np.floor(at))


def evened(window: np.ndarray) -> np.ndarray:
    """A window of 8-bit layers on the scale that the models know: cut at its 1st and 99th percentile, its median 0, its spread 1."""
    counts, values = np.bincount(window.ravel(), minlength=256), np.arange(256.0)
    whole = np.sqrt(np.cov(values, fweights=counts, bias=True))
    low, high = (middle(values, counts, share) for share in (0.01, 0.99))
    values = np.clip(values, low, high)
    centre = middle(values, counts, 0.5)
    spreads = 1.4826 * middle(np.abs(values - centre), counts, 0.5), whole, (high - low) / 2, 1.0
    return ((values - centre) / next(s for s in spreads if s >= 1e-6)).astype(np.float32)[window]


def short_numbers(about: str = "/proc/cpuinfo") -> bool:
    """Whether the processor itself works with 16-bit numbers, as far as Linux tells. On one that doesn't, PyTorch can stop the program."""
    try:
        with open(about) as f:
            return "bf16" in f.read()
    except OSError:  # Windows and macOS have no such file
        return False


class Model:
    """The forward pass of a published model, on the graphics card if there is one, else with so many `threads`."""

    def __init__(self, path: str, device: str | None = None, threads: int | None = None):
        if torch is None:
            raise ValueError("Reading ink takes PyTorch. Install it with: pip install 'detour-tracer[read]'")
        if threads:
            torch.set_num_threads(threads)
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except (pickle.UnpicklingError, RuntimeError, EOFError):  # what it raises for a file that is broken, or no weights at all
            state = None
        names = state.get("model") if isinstance(state, dict) else None
        if not names or "depth_fusion.attention_logits.weight" not in names:
            raise ValueError(f"{path} does not hold an ink model of the kind vesuvius_unet_3d_stem_2d.")
        exact = {k: v for k, v in names.items() if ".all_modules." not in k}  # those are the same weights once more
        found = [tuple(map(int, m)) for m in re.findall(PIECES.replace(".", r"\.").replace("{}", r"(\d+)") + r"\.conv1", " ".join(exact))]
        self.blocks = [1 + max(b for s, b in found if s == stage) for stage in range(1 + max(found)[0])]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._settle(exact)

    def _settle(self, exact: dict[str, torch.Tensor]):
        """Takes the weights in the kind of number that this computer works out faster; the letters come out the same."""
        if self.device == "cpu" and not short_numbers():
            return self._take(exact, torch.float32)
        seconds, small = {}, np.random.default_rng(0).integers(0, 255, (1, LAYERS, 128, 128), np.uint8)
        for kind in (torch.float32, torch.bfloat16):
            self._take(exact, kind)
            self.read(small)
            begin = time.perf_counter()
            self.read(small)
            seconds[kind] = time.perf_counter() - begin
        self._take(exact, min(seconds, key=seconds.get))

    def _take(self, exact: dict[str, torch.Tensor], kind: torch.dtype):
        self.kind = kind
        self.weights = {k: v.to(self.device, kind) for k, v in exact.items()}

    def read(self, windows: np.ndarray) -> np.ndarray:
        """How likely each pixel is ink, 0 to 1, for 8-bit windows of layers (windows x layers x rows x columns), the highest layer nearest to the reader."""
        with torch.inference_mode():
            x = torch.from_numpy(np.stack([evened(w) for w in windows])[:, None]).to(self.device, self.kind)
            return torch.sigmoid(self._flat(self._through(x))[:, 0].float()).cpu().numpy()

    def _layer(self, x: torch.Tensor, conv: str, norm: str, bend: bool = True, stride: int = 1) -> torch.Tensor:
        w = self.weights
        kernel = w[f"{conv}.weight"]
        x = (F.conv3d if kernel.ndim == 5 else F.conv2d)(x, kernel, w.get(f"{conv}.bias"), stride=stride, padding=kernel.shape[-1] // 2)
        x = F.instance_norm(x, weight=w[f"{norm}.weight"], bias=w[f"{norm}.bias"])
        return F.leaky_relu_(x, 0.01) if bend else x

    def _through(self, x: torch.Tensor) -> torch.Tensor:
        """Looks through the layers of papyrus and squeezes them into one."""
        for conv, norm in ((0, 1), (3, 4)):
            x = self._layer(x, f"depth_fusion.features.{conv}", f"depth_fusion.features.{norm}")
        look = "depth_fusion.attention_logits"
        share = torch.softmax(F.conv3d(x, self.weights[f"{look}.weight"], self.weights[f"{look}.bias"]).float(), 2)
        return torch.cat([(x * share.to(x.dtype)).sum(2), x.amax(2)], 1)

    def _block(self, x: torch.Tensor, name: str, stride: int) -> torch.Tensor:
        """A residual block; its first convolution makes the picture smaller where `stride` is 2."""
        y = self._layer(x, f"{name}.conv1.conv", f"{name}.conv1.norm", stride=stride)
        y = self._layer(y, f"{name}.conv2.conv", f"{name}.conv2.norm", bend=False)
        if stride > 1:
            x = F.avg_pool2d(x, stride)
        if f"{name}.skip.1.conv.weight" in self.weights:
            x = self._layer(x, f"{name}.skip.1.conv", f"{name}.skip.1.norm", bend=False)
        return F.leaky_relu_(y + x, 0.01)

    def _flat(self, x: torch.Tensor) -> torch.Tensor:
        """The residual U-Net."""
        x, w = self._layer(x, *(f"network.shared_encoder.stem.convs.0.{k}" for k in ("conv", "norm"))), self.weights
        kept = []
        for stage, blocks in enumerate(self.blocks):
            for block in range(blocks):
                x = self._block(x, PIECES.format(stage, block), 2 if stage and not block else 1)
            kept.append(x)
        for step, finer in enumerate(kept[-2::-1]):
            up = f"network.shared_decoder.transpconvs.{step}"
            x = torch.cat([F.conv_transpose2d(x, w[f"{up}.weight"], w[f"{up}.bias"], stride=2), finer], 1)
            x = self._layer(x, *(f"network.shared_decoder.stages.{step}.convs.0.{k}" for k in ("conv", "norm")))
        return F.conv2d(x, w["network.task_heads.ink.weight"], w["network.task_heads.ink.bias"])
