"""Tests of the letters that pictures carry, and of what stands at a picture's foot."""

import string

import numpy as np
import pytest

from detour.lettering import DEEP, HIGH, INK, SHAPES, letters, with_foot


def test_every_letter_has_its_own_shape_and_stays_on_its_line():
    drawn = {letter: letters(letter, 28) for letter in SHAPES}
    assert set(string.ascii_letters + string.digits) < set(drawn)
    assert len({mask.tobytes() + bytes(mask.shape[1]) for mask in drawn.values()}) == len(drawn) - 1  # only 0 and O look alike
    for letter, mask in drawn.items():
        assert mask.shape[0] == 28 * DEEP // HIGH and mask.min() == 0 and mask.max() == 1, letter
        assert mask[:, 0].any() and mask[:, -1].any(), letter
        assert mask[28:].any() == (letter in "gjpqy,_/"), letter
        assert not letter.isupper() or (mask[0].any() and mask[27].any()), letter


def test_a_text_looks_the_same_at_every_size():
    small, large = letters("PHerc. Paris 4", 14), letters("PHerc. Paris 4", 56)
    assert large.shape == (4 * small.shape[0], 4 * small.shape[1])
    assert abs(large.reshape(small.shape[0], 4, small.shape[1], 4).mean((1, 3)) - small).max() < 0.2


def test_the_letters_of_a_text_stand_side_by_side():
    one, text = letters("4", 28), letters("4 4ω", 28)
    assert (text[:, : one.shape[1]] == one).all() and not text[:, one.shape[1] : one.shape[1] + 4 * 4].any()  # a pixel is a quarter of a column here
    begin = one.shape[1] + 4 * 4
    assert (text[:, begin : begin + one.shape[1]] == one).all() and (text[:, -one.shape[1] :] == letters("?", 28)).all()
    assert letters("", 28).shape == (36, 0)


@pytest.mark.parametrize("wide, um", [(3000, 19.0), (300, 9.6)])
def test_the_foot_has_a_bar_of_a_centimetre_and_says_what_the_picture_shows(wide, um):
    picture = np.random.default_rng(1).integers(0, 255, (900, wide, 3), np.uint8)
    out = with_foot(picture, "PHerc. 0139, t053", um)
    assert (out[:900, :wide] == picture).all() and (out[:900, wide:] == 255).all()
    foot = out[900:]
    high = len(foot) // 3
    assert high == (54 if wide == 3000 else 16)
    bar = (foot[high + high // 2] == INK).all(-1).argmin()
    assert bar == round(10_000 / um)
    black = (255 - foot[high : high + round(high * DEEP / HIGH), :, 0].astype(float)) / (255 - INK[0])
    for text, begin in (("1 cm", bar + high), ("PHerc. 0139, t053", bar + 3 * high + letters("1 cm", high).shape[1])):
        mask = letters(text, high)
        assert abs(black[:, begin : begin + mask.shape[1]] - mask).max() < 0.01
        assert not black[:, begin - high // 2 : begin].any() and not black[:, begin + mask.shape[1] :][:, : high // 2].any()
