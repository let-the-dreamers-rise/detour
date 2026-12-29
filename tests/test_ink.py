"""The forward pass of the published ink models."""

import hashlib

import numpy as np
import pytest
from small_ink import REFERENCE, small_model

from detour import ink

torch = pytest.importorskip("torch")


def plainly(window):
    """What `evened` does in the words of the scroll project's `normalize_robust`."""
    a = window.astype(float)
    whole, (low, high) = a.std(), np.percentile(a, (1, 99))
    a = a.clip(low, high)
    scale = 1.4826 * np.median(np.abs(a - np.median(a)))
    for other in (whole, (high - low) / 2, 1.0):
        scale = other if scale < 1e-6 else scale
    return (a - np.median(a)) / scale


def windows():
    rng = np.random.default_rng(2)
    noise = rng.integers(0, 255, (17, 40, 48), np.uint8)
    narrow = np.clip(rng.normal(90, 7, noise.shape), 0, 255).astype(np.uint8)
    mostly_empty = np.where(np.arange(48) < 10, noise, 0).astype(np.uint8)
    return {"noise": noise, "narrow": narrow, "mostly empty": mostly_empty, "plain": np.full_like(noise, 7), "empty": np.zeros_like(noise)}


@pytest.mark.parametrize("name", windows())
def test_windows_are_evened_as_the_models_know_them(name):
    window = windows()[name]
    assert np.abs(ink.evened(window) - plainly(window)).max() < 1e-5


SHORT = pytest.param("bfloat16", marks=pytest.mark.skipif(not ink.short_numbers(), reason="this processor has no 16-bit numbers"))


@pytest.mark.parametrize("kind", ["float32", SHORT])
def test_the_forward_pass_gives_what_the_scroll_projects_own_network_gives(tmp_path, monkeypatch, kind):
    monkeypatch.setattr(ink.Model, "_settle", lambda self, exact: self._take(exact, getattr(torch, kind)))
    window, expected = REFERENCE["window"], REFERENCE["ink"]
    model = ink.Model(small_model(tmp_path), device="cpu")
    found = model.read(np.stack([window, window[:, ::-1], window]))
    assert model.blocks == [1, 2, 1] and expected.std() > 0.05
    assert np.abs(found[[0, 2]] - expected).max() < (1e-5 if kind == "float32" else 0.02)
    assert np.abs(found[1] - expected).max() > 0.1  # so the reference would show it if rows were mixed up


@pytest.mark.parametrize("has", [True, False])
def test_16_bit_numbers_are_tried_only_on_a_processor_that_has_them(tmp_path, monkeypatch, has):
    """On a Windows machine of GitHub's they stopped the whole program with an illegal instruction."""
    tried, take = [], ink.Model._take
    monkeypatch.setattr(ink, "short_numbers", lambda: has)
    monkeypatch.setattr(ink.Model, "_take", lambda self, exact, kind: tried.append(kind) or take(self, exact, torch.float32))
    ink.Model(small_model(tmp_path), device="cpu")
    assert torch.float32 in tried and (torch.bfloat16 in tried) == has


@pytest.mark.parametrize(("flags", "has"), [("fpu avx512_bf16 amx_tile", True), ("fpu avx2 avx512f avx512_vnni", False), ("fphp bf16 i8mm", True), (None, False)])
def test_the_processor_tells_whether_it_has_16_bit_numbers(tmp_path, flags, has):
    about = tmp_path / "cpuinfo"
    if flags:
        about.write_text(f"processor : 0\nflags : {flags}\n")
    assert ink.short_numbers(str(about)) == has


def test_the_model_keeps_its_exact_weights_whichever_number_is_faster(tmp_path):
    path = small_model(tmp_path)
    model, exact = ink.Model(path, device="cpu", threads=1), torch.load(path, weights_only=True)["model"]
    assert torch.get_num_threads() == 1
    assert all(torch.equal(v, exact[k].to(model.kind)) for k, v in model.weights.items())
    assert not any(".all_modules." in k for k in model.weights)


def test_a_published_model_is_downloaded_once_and_checked(tmp_path, monkeypatch):
    asked, content = [], b"weights"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(ink, "download", lambda address: asked.append(address) or content)
    with pytest.raises(ValueError, match="does not hold the model"):
        ink.weights_file("reader-v4")
    right = ink.Published("somebody", "https://example.org/m.pth", hashlib.sha256(content).hexdigest())
    monkeypatch.setitem(ink.MODELS, "reader-v4", right)
    paths = {ink.weights_file("reader-v4") for _ in range(3)}
    assert len(paths) == 1 and (tmp_path / "detour" / "reader-v4.pth").read_bytes() == content
    assert asked == [asked[0], "https://example.org/m.pth"] and asked[0].startswith("https://huggingface.co/domenicor046/")


def test_clear_messages_for_what_is_no_model(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="argus-v3, reader-v4"):
        ink.weights_file("reader-v5")
    other = tmp_path / "other.pth"
    torch.save({"model": {"some.weight": torch.zeros(3)}}, other)
    assert ink.weights_file(str(other)) == str(other)
    with pytest.raises(ValueError, match="does not hold an ink model"):
        ink.Model(str(other))
    monkeypatch.setattr(ink, "torch", None)
    with pytest.raises(ValueError, match="pip install"):
        ink.Model(small_model(tmp_path))
