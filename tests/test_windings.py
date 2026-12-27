import hashlib
import json

import numpy as np
import pytest

from detour.windings import fingerprint, write_windings

RAYS, ROWS, TURNS = 48, 40, 5


def spiral():
    """Radius (turn, row, ray) of one sheet rolled inwards against the ray number, with a hole and an empty corner."""
    j = np.arange(RAYS)
    r = 100 + 20 * (np.arange(TURNS)[:, None, None] - j / RAYS) + 0.5 * np.arange(ROWS)[None, :, None]
    r[2, 10:20, 8:16] = np.nan
    r[1:, 30:, 40:] = np.nan  # one turn left: such rays say nothing about turns
    zs, angle = 1000 + 8 * np.arange(ROWS), 2 * np.pi * j / RAYS
    return r, zs, np.c_[500 + 0.1 * np.arange(ROWS), 700 - 0.2 * np.arange(ROWS)], angle


def read(folder):
    """Points (z, y, x) and turns, as the fitter reads them."""
    with open(folder / "manifest.json") as f:
        manifest = json.load(f)
    points, turns = [], []
    for shard in manifest["shards"]:
        v = {k: np.load(folder / shard["name"] / a["file"]) for k, a in shard["arrays"].items()}
        ray = np.repeat(np.arange(shard["num_retained_rays"]), np.diff(v["crossing_offsets"]))
        points.append(v["ray_origin_zyx"][ray] + v["crossing_t"][:, None] * v["ray_step_zyx"][ray])
        turns.append(v["crossing_level"])
        assert (v["seed_winding"] == v["crossing_level"][v["crossing_offsets"][:-1]]).all()
        for k, a in shard["arrays"].items():
            assert hashlib.sha256((folder / shard["name"] / a["file"]).read_bytes()).hexdigest() == a["sha256"]
            assert (list(v[k].shape), v[k].dtype.str) == (a["shape"], a["dtype"])
    return manifest, np.concatenate(points), np.concatenate(turns)


@pytest.mark.parametrize("scale", [1.0, 4.0])
def test_every_point_keeps_its_place_and_its_turn(tmp_path, scale):
    r, zs, centre, angle = spiral()
    manifest = write_windings(str(tmp_path / "w"), r, zs, centre, angle, first_turn=7, scale=scale, every=(2, 3))
    saved, points, turns = read(tmp_path / "w")
    assert saved == manifest and saved["fingerprint"] == fingerprint(saved)
    part = r[:, ::2, ::3]
    seen = np.isfinite(part) & (np.isfinite(part).sum(0) >= 2)
    t, i, j = np.nonzero(seen)
    want = np.c_[zs[::2][i], centre[::2, 1][i] + part[t, i, j] * np.sin(angle[::3][j]), centre[::2, 0][i] + part[t, i, j] * np.cos(angle[::3][j])]
    order = np.lexsort((t, j, i))
    assert np.allclose(points, want[order] * scale, atol=2e-3 * scale)
    assert np.array_equal(turns, t[order] + 7)
    assert saved["num_crossings"] == seen.sum() and saved["num_rays"] == (seen.sum(0) > 0).sum()


def test_nothing_to_say_is_refused(tmp_path):
    r, zs, centre, angle = spiral()
    with pytest.raises(ValueError, match="twice"):
        write_windings(str(tmp_path / "w"), r[:1], zs, centre, angle)
