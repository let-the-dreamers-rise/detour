import http.client
import json
import os
import time
import types
import urllib.error
import uuid
from concurrent.futures import ThreadPoolExecutor

import numcodecs
import numpy as np
import pytest
import scipy.sparse as sp
import tifffile
from scipy.ndimage import map_coordinates
from scipy.sparse.csgraph import dijkstra

from detour import Prediction, join, trace, tracer
from detour.axis import Axis, fit_axis, load_axis
from detour.cli import main
from detour.links import link_risk
from detour.scan import sample
from detour.tifxyz import even_columns, smoothed, surface_area, write_tifxyz
from detour.tracer import MARGIN, Crossings, Window

BOX = ((0, 192), (0, 512), (0, 512))
CENTRE = (256.0, -400.0)
RADII = 520 + 16 * np.arange(10)


def sheet_radius(k, angle, z):
    """Sheet k of a rolled stack. Sheets 4 and 5 are pressed together in a patch in the middle."""
    r = RADII[k] + 5 * np.sin(6 * angle) + 0.02 * z
    if k in (4, 5):
        press = np.exp(-(((angle - np.pi / 2) / 0.08) ** 2) - ((z - 96) / 30) ** 2)
        r = r + (6.5 if k == 4 else -6.5) * press
    return r


def write_zarr(folder, box, chunk=64):
    shape = [b for _, b in box]
    codec = numcodecs.Blosc(cname="zstd", clevel=1)
    for level in (0, 1):
        f = 2**level
        z, y, x = np.meshgrid(*[np.arange(0, n, f) for n in shape], indexing="ij", sparse=True)
        r, a = np.hypot(x - CENTRE[0], y - CENTRE[1]), np.arctan2(y - CENTRE[1], x - CENTRE[0])
        vol = np.zeros(np.broadcast_shapes(z.shape, r.shape), "u1")
        for k in range(len(RADII)):
            vol |= (np.abs(r - sheet_radius(k, a, z)) < 2.2).astype("u1")
        vol *= 255
        os.makedirs(f"{folder}/{level}", exist_ok=True)
        meta = {"zarr_format": 2, "shape": vol.shape, "chunks": [chunk] * 3, "dtype": "|u1", "order": "C", "filters": None}
        meta |= {"compressor": codec.get_config(), "fill_value": 0, "dimension_separator": "/"}
        with open(f"{folder}/{level}/.zarray", "w") as h:
            json.dump(meta, h)
        for i in np.ndindex(*[-(-n // chunk) for n in vol.shape]):
            block = vol[tuple(slice(c * chunk, (c + 1) * chunk) for c in i)]
            if not block.any():
                continue
            full = np.zeros([chunk] * 3, "u1")
            full[tuple(slice(n) for n in block.shape)] = block
            path = f"{folder}/{level}/" + "/".join(map(str, i))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as h:
                h.write(codec.encode(full))


@pytest.fixture(scope="session")
def zarr(tmp_path_factory):
    folder = str(tmp_path_factory.mktemp("prediction"))
    write_zarr(folder, BOX)
    return folder


def write_scan(folder, prediction, fill):
    """A one-level scan of the prediction's shape whose voxels are `fill`(z, y, x)."""
    z, y, x = np.meshgrid(*[np.arange(n) for n in prediction.shape], indexing="ij", sparse=True)
    vol = np.broadcast_to(fill(z, y, x), prediction.shape).astype("u1")
    os.makedirs(f"{folder}/0/0/0")
    meta = {"zarr_format": 2, "shape": vol.shape, "chunks": vol.shape, "dtype": "|u1", "order": "C", "filters": None}
    with open(f"{folder}/0/.zarray", "w") as h:
        json.dump(meta | {"compressor": None, "fill_value": 0, "dimension_separator": "/"}, h)
    with open(f"{folder}/0/0/0/0", "wb") as h:
        h.write(vol.tobytes())


def on_sheet(k, angle=np.pi / 2 + 0.15, z=96):
    r = sheet_radius(k, angle, z)
    return [CENTRE[0] + r * np.cos(angle), CENTRE[1] + r * np.sin(angle), z]


def nearest_sheet(p):
    a = np.arctan2(p[:, 1] - CENTRE[1], p[:, 0] - CENTRE[0])
    d = np.abs([np.hypot(p[:, 0] - CENTRE[0], p[:, 1] - CENTRE[1]) - sheet_radius(k, a, p[:, 2]) for k in range(len(RADII))])
    return d.argmin(0), d.min(0)


AXIS = Axis([0.0], [CENTRE[0]], [CENTRE[1]], "test")


def test_model_matches_the_trained_one():
    ref = np.load(os.path.join(os.path.dirname(__file__), "risk_reference.npz"))
    assert np.abs(link_risk(ref["X"]) - ref["p"]).max() < 1e-12


@pytest.mark.parametrize("scale", [0.004, 0.1, 6.0])
def test_path_costs_equal_those_of_dijkstra(scale):
    rng, n = np.random.default_rng(3), 4000
    a, b = np.sort(rng.integers(0, n, (2, 9000)), axis=0)
    a, b = np.unique(np.c_[a, b][a != b], axis=0).T
    graph = sp.csr_matrix((rng.exponential(scale, len(a)) + 1e-6, (a, b)), (n, n))
    both = (graph + graph.T).tocsr()
    for starts in ([7], [7, 7, 900, 3999]):
        found = tracer._path_costs(both.indptr, both.indices, both.data, np.array(starts), 14.0)
        assert np.array_equal(found, dijkstra(graph, directed=False, indices=starts, min_only=True, limit=14.0))
    assert np.isinf(tracer._path_costs(both.indptr, both.indices, both.data, np.array([], int), 14.0)).all()


def test_box_reads_equal_the_whole_volume(zarr):
    p = Prediction(zarr)
    whole = p.read(0, tuple((0, n) for n in p.shape))
    box = ((50, 131), (100, 257), (-9, 77))
    part = p.read(0, box)
    assert part.shape == (81, 157, 86)
    assert not part[:, :, :9].any()
    np.testing.assert_array_equal(part[:, :, 9:], whole[50:131, 100:257, :77])
    assert part.any()


def test_a_dropped_download_is_tried_again_and_a_missing_chunk_is_empty(zarr, monkeypatch):
    calls = {}

    def urlopen(url, timeout):
        calls[url] = calls.get(url, 0) + 1
        file = url.replace("https://store", zarr)
        if not os.path.exists(file):
            raise urllib.error.HTTPError(url, 404, "missing", None, None)
        if calls[url] == 1:
            raise http.client.IncompleteRead(b"x", 10)
        return open(file, "rb")

    monkeypatch.setattr("detour.volume.urllib.request.urlopen", urlopen)
    monkeypatch.setattr("detour.volume.time.sleep", lambda s: None)
    box = ((0, 100), (0, 200), (0, 200))
    np.testing.assert_array_equal(Prediction("https://store").read(0, box), Prediction(zarr).read(0, box))
    assert max(calls.values()) == 2


def test_threads_that_want_the_same_chunk_share_one_download(zarr, monkeypatch):
    calls = []

    def urlopen(url, timeout):
        calls.append(url)
        time.sleep(0.02)
        file = url.replace("https://store", zarr)
        if not os.path.exists(file):
            raise urllib.error.HTTPError(url, 404, "missing", None, None)
        return open(file, "rb")

    monkeypatch.setattr("detour.volume.urllib.request.urlopen", urlopen)
    far, box = Prediction("https://store"), ((0, 100), (0, 200), (0, 200))
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(lambda _: far.read(0, box), range(4)))
    assert len(calls) == len(set(calls)) > 4
    for volume in found:
        np.testing.assert_array_equal(volume, Prediction(zarr).read(0, box))


def test_a_download_that_fails_for_good_fails_for_all_who_wait_and_can_be_tried_again(zarr, monkeypatch):
    down = [True]

    def urlopen(url, timeout):
        if down[0] and not url.endswith(".zarray"):
            time.sleep(0.02)
            raise OSError("no network")
        file = url.replace("https://store", zarr)
        if not os.path.exists(file):
            raise urllib.error.HTTPError(url, 404, "missing", None, None)
        return open(file, "rb")

    monkeypatch.setattr("detour.volume.urllib.request.urlopen", urlopen)
    monkeypatch.setattr("detour.volume.time", types.SimpleNamespace(sleep=lambda s: None, monotonic=time.monotonic))
    far, box = Prediction("https://store"), ((0, 60), (60, 120), (60, 120))
    with ThreadPoolExecutor(4) as pool:
        for one in [pool.submit(far.read, 0, box) for _ in range(4)]:
            with pytest.raises(ConnectionError):
                one.result(timeout=30)
    down[0] = False
    np.testing.assert_array_equal(far.read(0, box), Prediction(zarr).read(0, box))


def test_an_axis_can_come_from_the_web(tmp_path, monkeypatch):
    file = tmp_path / "axis.json"
    file.write_text(json.dumps({"control_points": [{"x": 40, "y": 80, "z": 0}, {"x": 60, "y": 80, "z": 100}]}))

    def urlopen(url, timeout):
        if url != "https://bucket.s3.amazonaws.com/some/axis.json":
            raise urllib.error.HTTPError(url, 404, "missing", None, None)
        return open(file, "rb")

    monkeypatch.setattr("detour.volume.urllib.request.urlopen", urlopen)
    for path in (str(file), "s3://bucket/some/axis.json", "https://bucket.s3.amazonaws.com/some/axis.json"):
        np.testing.assert_allclose(load_axis(path, 2.0).at(25.0), [[25.0, 40.0]])
    with pytest.raises(FileNotFoundError, match="no axis at https://bucket.s3.amazonaws.com/other.json"):
        load_axis("s3://bucket/other.json")


def test_each_chunk_is_downloaded_once_and_only_where_the_sheet_runs(zarr, monkeypatch, capsys):
    calls = []

    def urlopen(url, timeout):
        file = url.replace("https://store", zarr)
        if not url.endswith(".zarray"):
            calls.append(url)
        if not os.path.exists(file):
            raise urllib.error.HTTPError(url, 404, "missing", None, None)
        return open(file, "rb")

    monkeypatch.setattr("detour.volume.urllib.request.urlopen", urlopen)
    monkeypatch.setattr("detour.volume.REPORT_SECONDS", -1)
    far, local = Prediction("https://store"), Prediction(zarr)
    z, x = np.meshgrid(np.arange(20.0, 180), np.arange(20.0, 180), indexing="ij")
    points = np.dstack([x, 0.9 * x + 7.3, z])  # a slanted sheet, so its box holds chunks that it never enters
    directions = np.broadcast_to(np.array([0.67, -0.74, 0.0]), points.shape)
    offsets = range(-3, 4)
    values = sample(far, 0, points, directions, offsets)
    x2, y2, z2 = np.moveaxis(points + 2 * directions, -1, 0)
    direct = map_coordinates(local.read(0, ((0, 200), (0, 200), (0, 200))), [z2, y2, x2], order=1, output="f4")
    np.testing.assert_allclose(values[5], direct, atol=1e-3)
    assert values.max() > 0
    assert len(calls) == len(set(calls)) < 3 * 3 * 3  # the sheet's box touches 27 chunks
    before = len(calls)
    sample(far, 0, points, directions, offsets)
    assert len(calls) == before
    assert "MB so far" in capsys.readouterr().err


@pytest.mark.parametrize("k", [4, 5])
def test_trace_stays_on_its_sheet_across_a_contact(zarr, k):
    (s,) = trace(Prediction(zarr), [on_sheet(k)], BOX, AXIS)
    p = s.points[np.isfinite(s.points[..., 0])]
    owner, far = nearest_sheet(p)
    # inside the pressed patch the two sheets are under 5 voxels apart, so only points outside it have one owner
    a = np.arctan2(p[:, 1] - CENTRE[1], p[:, 0] - CENTRE[0])
    clear = np.abs(sheet_radius(5, a, p[:, 2]) - sheet_radius(4, a, p[:, 2])) > 6
    assert (owner[clear] == k).mean() > 0.995
    assert np.median(far) < 1.5
    left = p[:, 0] < CENTRE[0] - 120
    assert left.sum() > 200, "the trace never got past the contact"


def test_stack_gives_no_point_to_two_sheets(zarr):
    c = Crossings(Prediction(zarr), BOX, AXIS)
    sheets = c.stack(c.nearest(on_sheet(2)), bridge=0)
    assert len(sheets) == len(RADII)
    kept = np.concatenate([(np.round(s.points[np.isfinite(s.radius)], 3)) for s in sheets])
    assert len(np.unique(kept, axis=0)) == len(kept)
    for k, s in enumerate(sheets):
        owner, _ = nearest_sheet(s.points[np.isfinite(s.radius)])
        assert (owner == k).mean() > 0.97


def test_stack_drops_points_where_two_sheets_change_places(zarr, monkeypatch):
    c = Crossings(Prediction(zarr), BOX, AXIS)
    start = c.nearest(on_sheet(2))
    before = c.stack(start, bridge=0)
    patch = (slice(0, 8), slice(None))
    original = Crossings.sheet

    def jumped(self, node, **options):
        s = original(self, node, **options)
        for k, other in ((2, 3), (3, 2)):
            if np.array_equal(s.seed, before[k].seed):
                s.radius[patch] = before[other].radius[patch]
        return s

    monkeypatch.setattr(Crossings, "sheet", jumped)
    after = c.stack(start, bridge=0)
    crossed = np.isfinite(before[2].radius[patch] - before[3].radius[patch])
    assert crossed.sum() > 100
    for k in (2, 3):
        assert not np.isfinite(after[k].radius[patch][crossed]).any()
        assert np.isfinite(after[k].radius[8:]).sum() == np.isfinite(before[k].radius[8:]).sum()
    assert np.array_equal(after[0].radius, before[0].radius, equal_nan=True)


def test_stack_drops_a_jump_that_no_neighbour_confirms(zarr, monkeypatch):
    """Sheet 2 slides onto sheet 3 where sheet 3 itself was not traced, so the two never coincide."""
    c = Crossings(Prediction(zarr), BOX, AXIS)
    start = c.nearest(on_sheet(2))
    before = c.stack(start, bridge=0)
    patch = (slice(0, 8), slice(None))
    original = Crossings.sheet

    def jumped(self, node, **options):
        s = original(self, node, **options)
        if np.array_equal(s.seed, before[2].seed):
            s.radius[patch] = before[3].radius[patch]
        if np.array_equal(s.seed, before[3].seed):
            s.radius[patch] = np.nan
        return s

    monkeypatch.setattr(Crossings, "sheet", jumped)
    loose, strict = (c.stack(start, bridge=0, confirm=k) for k in (False, True))
    assert np.isfinite(loose[2].radius[patch]).sum() > 100
    assert np.isfinite(strict[2].radius[:6]).sum() == 0
    assert np.isfinite(strict[2].radius[12:]).sum() > 0.95 * np.isfinite(loose[2].radius[12:]).sum()
    assert np.isfinite(strict[7].radius).sum() > 0.95 * np.isfinite(loose[7].radius).sum()


def test_a_sheet_is_cut_at_a_thin_neck_and_not_at_a_wide_one():
    kept = np.zeros((40, 60), bool)
    kept[5:35, 2:30] = kept[10:30, 33:58] = True
    kept[20:22, 30:33] = True
    left, right = tracer._parts(kept)
    assert left[5:35, 2:30].all() and right[10:30, 33:58].all()
    assert not (left & right).any() and np.array_equal(left | right, kept)
    kept[18:24, 30:33] = True
    whole, = tracer._parts(kept)
    assert np.array_equal(whole, kept)


def test_stack_gives_the_far_side_of_a_neck_as_a_sheet_of_its_own(zarr, monkeypatch):
    c = Crossings(Prediction(zarr), BOX, AXIS)
    start = c.nearest(on_sheet(2))
    before = c.stack(start, bridge=0)
    middle = before[2].radius.shape[1] // 2
    original = Crossings.sheet

    def pinched(self, node, **options):
        s = original(self, node, **options)
        if np.array_equal(s.seed, before[2].seed):
            s.radius[2:, middle] = np.nan
        return s

    monkeypatch.setattr(Crossings, "sheet", pinched)
    monkeypatch.setattr(tracer, "LEAST_PART", 1000.0)
    after = c.stack(start, bridge=0)
    halves = [s for s in after if np.array_equal(s.seed, before[2].seed)]
    assert len(after) == len(before) + 1 and len(halves) == 2
    columns = [np.flatnonzero(np.isfinite(s.radius).any(0)) for s in halves]
    assert min(columns[0].max(), columns[1].max()) <= middle <= max(columns[0].min(), columns[1].min())
    monkeypatch.setattr(tracer, "LEAST_PART", 1e9)
    assert len(c.stack(start, bridge=0)) == len(before)


def test_jobs_do_not_change_the_result(zarr):
    c = Crossings(Prediction(zarr), BOX, AXIS)
    start = c.nearest(on_sheet(2))
    for a, b in zip(c.stack(start), c.stack(start, jobs=2), strict=True):
        assert np.array_equal(a.points, b.points, equal_nan=True) and a.support == b.support


def test_a_split_sheet_is_not_its_own_rival(zarr):
    """A sheet predicted as two skins 3 voxels apart must still be traced."""
    c = Crossings(Prediction(zarr), BOX, AXIS)
    n = c.nearest(on_sheet(2))
    w = Window(c, (0, 0), (c.rows, c.cols))
    twin = n + 1
    w.r = w.r.copy()
    w.r[twin] = w.r[n] + 3.0
    k, s = w.contest(n)
    assert (s <= MARGIN).sum() > 0.5 * len(k)


def test_a_trace_the_repeats_do_not_confirm_is_refused(zarr, monkeypatch):
    c = Crossings(Prediction(zarr), BOX, AXIS)
    n = c.nearest(on_sheet(2))
    assert not c.sheet(n).refused
    real = Window.contest

    def disagree(self, start):
        k, s = real(self, start)
        return (k, s) if self.nodes[start] == n else (k[:0], s[:0])

    monkeypatch.setattr(Window, "contest", disagree)
    s = c.sheet(n)
    assert s.refused and not np.isfinite(s.radius).any()


def test_growing_reaches_past_one_window_and_stays_on_the_sheet(zarr, monkeypatch):
    monkeypatch.setattr(tracer, "WINDOW", (96.0, 200.0))
    c = Crossings(Prediction(zarr), BOX, AXIS)
    n = c.nearest(on_sheet(4))
    one, grown = c.sheet(n, grow=False, bridge=0), c.sheet(n, bridge=0)
    assert grown.windows > 6
    assert np.isfinite(grown.radius).sum() > 3 * np.isfinite(one.radius).sum()
    p = grown.points[np.isfinite(grown.radius)]
    a = np.arctan2(p[:, 1] - CENTRE[1], p[:, 0] - CENTRE[0])
    clear = np.abs(sheet_radius(5, a, p[:, 2]) - sheet_radius(4, a, p[:, 2])) > 6
    assert (nearest_sheet(p)[0][clear] == 4).mean() > 0.995


def test_margin_trades_area_for_safety(zarr):
    c = Crossings(Prediction(zarr), BOX, AXIS)
    n = c.nearest(on_sheet(4))
    loose, strict = (np.isfinite(c.sheet(n, margin=m, bridge=0, check=False).radius) for m in (MARGIN, -0.5))
    assert 0 < strict.sum() < loose.sum()
    assert not (strict & ~loose).any()


def test_fitted_axis_faces_the_sheets(zarr):
    mask = Prediction(zarr).read(1, tuple((a // 2, b // 2) for a, b in BOX))
    axis, error = fit_axis(mask, BOX)
    assert error < 8
    assert abs(axis.x[0] - CENTRE[0]) < 200


def test_cli_writes_a_surface_that_lies_on_the_sheet(zarr, tmp_path, capsys):
    seed = [str(4 * v) for v in on_sheet(3)]
    out = tmp_path / "out"
    args = [zarr, "-o", str(out), "--seed", *seed, "--box", "0", "192", "0", "512", "0", "512", "--coords", "4", "--voxel-um", "2.4"]
    assert main(args) == 0
    x, y, z = (tifffile.imread(out / "sheet_000" / f"{c}.tif") for c in "xyz")
    ok = x > 0
    assert x.dtype == np.float32 and x.shape == y.shape == z.shape and ok.sum() > 500
    p = np.c_[x[ok], y[ok], z[ok]] / 4
    owner, far = nearest_sheet(p)
    assert (owner == 3).mean() > 0.995 and np.median(far) < 1.5
    meta = json.loads((out / "sheet_000" / "meta.json").read_text())
    assert str(uuid.UUID(meta["uuid"])) == meta["uuid"] and meta["name"] == "sheet_000"  # VC3D refuses any other id
    q = np.where(ok[..., None], np.stack([x, y, z], -1), np.nan)
    spacing = np.nanmedian(np.linalg.norm(np.diff(q, axis=1), axis=-1))
    assert spacing == pytest.approx(1 / meta["scale"][0], rel=0.1)
    quads = np.isfinite(q[1:, 1:, 0] + q[:-1, 1:, 0] + q[1:, :-1, 0] + q[:-1, :-1, 0]).sum()
    assert meta["area_vx2"] == pytest.approx(quads / meta["scale"][0] ** 2, rel=0.15)
    assert "cm2" in capsys.readouterr().out


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--seed", "5", "5", "5", "--box", "0", "192", "0", "512", "0", "512"], "nearest is"),
        (["--seed", "5", "5", "9000"], "outside the prediction"),
        ([], "start point"),
    ],
)
def test_cli_explains_bad_starts(zarr, tmp_path, capsys, extra, message):
    assert main([zarr, "-o", str(tmp_path / "o"), *extra]) == 1
    assert message in capsys.readouterr().err


def test_missing_prediction_is_explained(tmp_path, capsys):
    assert main([str(tmp_path / "nothing"), "-o", str(tmp_path / "o"), "--seed", "1", "1", "1"]) == 1
    assert "version 2" in capsys.readouterr().err


def test_scan_gives_a_flat_image_and_drops_the_mask_edge(zarr, tmp_path, capsys):
    """Sheet 3 is papyrus with stripes along z; the scan is blank from sheet 6 outwards, so sheet 6 is only the mask's edge."""

    def fill(z, y, x):
        r, a = np.hypot(x - CENTRE[0], y - CENTRE[1]), np.arctan2(y - CENTRE[1], x - CENTRE[0])
        return np.where(r < sheet_radius(6, a, z) + 3, 100 + 60 * (z // 16 % 2), 0)

    write_scan(tmp_path / "scan", Prediction(zarr), fill)
    seeds = [{"xyz": on_sheet(k), "name": f"s{k}"} for k in (3, 6)]
    (tmp_path / "seeds.json").write_text(json.dumps(seeds))
    out = tmp_path / "out"
    assert main([zarr, "-o", str(out), "--seeds", str(tmp_path / "seeds.json"), "--box", "0", "192", "0", "512", "0", "512", "--scan", str(tmp_path / "scan")]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["s3"]
    assert "mask" in capsys.readouterr().err
    flat = tifffile.imread(out / "s3" / "flat.tif")
    x = tifffile.imread(out / "s3" / "x.tif")
    assert flat.shape == tuple(n * 8 for n in x.shape)  # VC3D refuses anything but a whole multiple
    line = np.array([np.median(r[r > 0]) for r in flat[4:140]])
    assert (np.abs(np.diff(line)) > 60).sum() in range(6, 28)
    assert line.max() > 200 and line.min() < 50


def test_scan_of_another_size_is_refused(zarr, tmp_path, capsys):
    other = tmp_path / "other"
    os.makedirs(other / "0")
    (other / "0" / ".zarray").write_text(json.dumps({"shape": [10, 10, 10]}))
    seed = [str(v) for v in on_sheet(3)]
    assert main([zarr, "-o", str(tmp_path / "o"), "--seed", *seed, "--scan", str(other)]) == 1
    assert "shape" in capsys.readouterr().err


def test_a_spike_is_removed(zarr):
    c = Crossings(Prediction(zarr), BOX, AXIS)
    n = c.nearest(on_sheet(2))
    k, _, _ = Window(c, (0, 0), (c.rows, c.cols)).checked(n, MARGIN, False)
    chosen, score = np.full(c.rows * c.cols, -1), np.zeros(c.rows * c.cols)
    chosen[c.cell[k]] = k
    cell = 12 * c.cols + c.cols // 2
    chosen[cell] = c.column(chosen[cell])[-1]
    sheet = c._finish(n, chosen, score, 0)
    assert np.isnan(sheet.radius.ravel()[cell])
    assert np.isfinite(sheet.radius).sum() >= len(k) - 5


def test_no_row_without_a_point_is_written_at_the_edge():
    z, x = np.meshgrid(np.arange(6.0), np.arange(9.0) * 0.4, indexing="ij")
    points = np.dstack([x, np.ones_like(x), z])
    points[[0, 1, 5], 1:] = np.nan  # rows with a single point each, of which the first two lie between the columns that are written
    points[:2] = np.roll(points[:2], 1, 1)
    points[3] = np.nan
    out = even_columns(points, 1.6)
    np.testing.assert_array_equal(np.nanmax(out[..., 2], 1, initial=-1, where=np.isfinite(out[..., 2])), [2, -1, 4, 5])
    assert even_columns(points, 1.6, crop=False).shape == (6, *out.shape[1:])


def bent(rows=40, columns=60):
    """A sheet that bends along its rows and across them, 8 voxels from point to point."""
    z, x = np.mgrid[:rows, :columns] * 8.0
    return np.dstack([x, 2e-3 * (x - 240) ** 2 + 1e-3 * x * z - 3e-3 * z**2, z])


def test_smoothing_takes_the_noise_and_leaves_the_bends():
    sheet, inside = bent(), np.s_[8:-8, 8:-8]
    np.testing.assert_allclose(smoothed(sheet, 8, 2.0), sheet, atol=1e-6)
    rough = sheet + np.random.default_rng(3).normal(0, 0.6, sheet.shape) * [1, 1, 0]
    before, after = (np.linalg.norm(p - sheet, axis=-1)[inside].mean() for p in (rough, smoothed(rough, 8, 2.0)))
    assert before > 0.7 and after < before / 5


def test_smoothing_moves_no_point_far():
    sheet = bent()
    sheet[20, 30, 1] += 10
    moved = smoothed(sheet, 8, 2.0) - sheet
    assert moved[20, 30] == pytest.approx([0, -2, 0], abs=1e-6)
    assert np.linalg.norm(moved, axis=-1).max() == pytest.approx(2)


def test_smoothing_needs_every_point_around():
    sheet = bent(10, 40) + np.random.default_rng(4).normal(0, 0.6, (10, 40, 3)) * [1, 1, 0]
    sheet[:5, 20] = np.nan
    out = smoothed(sheet, 8, 2.0)
    np.testing.assert_array_equal(np.isnan(out), np.isnan(sheet))
    moved = np.linalg.norm(np.nan_to_num(out - sheet), axis=-1) > 0
    ends, beside_the_hole = np.r_[:8, 32:40], np.r_[12:29]
    assert not moved[:, ends].any() and not moved[:5, beside_the_hole].any()  # ten rows are too few to smooth across them
    assert moved[5:, 8:32].all() and moved[:5, 8:12].all() and moved[:5, 29:32].all()


def write_block(folder, zarr, z, sheets=(2, 4, 5, 7)):
    """Trace some sheets in one slab of the stack and write them as `detour -o` does."""
    for k in sheets:
        (s,) = trace(Prediction(zarr), [on_sheet(k, z=sum(z) // 2)], (z, *BOX[1:]), AXIS)
        write_tifxyz(s, os.path.join(folder, f"sheet_{k}"))
    return folder


def test_join_puts_the_halves_of_each_sheet_together(zarr, tmp_path, capsys):
    low = write_block(str(tmp_path / "low"), zarr, (0, 96))
    high = write_block(str(tmp_path / "high"), zarr, (96, 192))
    assert join.main([low, high, "-o", str(tmp_path / "out")]) == 0
    report = json.loads((tmp_path / "out" / "joins.json").read_text())
    names = sorted(sorted(os.path.basename(p) for p in s["pieces"]) for s in report["sheets"])
    assert names == [[f"sheet_{k}"] * 2 for k in (2, 4, 5, 7)] and not report["refused"]
    for s in report["sheets"]:
        k = int(s["pieces"][0][-1])
        joined, parts = join.load_piece(str(tmp_path / "out" / s["name"])), [join.load_piece(p) for p in s["pieces"]]
        p = joined.points[np.isfinite(joined.points[..., 0])]
        which, off = nearest_sheet(p)
        assert (which == k).mean() > 0.99 and np.median(off) < 1
        assert np.nanmin(joined.points[..., 2]) < 20 and np.nanmax(joined.points[..., 2]) > 172
        assert s["area_vx2"] == pytest.approx(sum(surface_area(q.points) for q in parts), rel=0.08)


def test_sheets_name_the_scan_they_belong_to(zarr, tmp_path):
    """VC3D opens a sheet only if its meta.json gives the scan's id and how fine the coordinates are in that scan."""
    name = "https://host/PHercX/surfaces/20250521115057-surface-20260413222639-surface-m7-L{}-th0.2.zarr/"
    halves = [trace(Prediction(zarr), [on_sheet(2, z=sum(z) // 2)], (z, *BOX[1:]), AXIS)[0] for z in ((0, 96), (96, 192))]
    for level, coords, scale in ((0, 1, 1), (2, 4, 1), (2, 1, 0.25)):
        folder = tmp_path / f"level{level}_coords{coords}"
        for block, s in zip("ab", halves):
            write_tifxyz(s, str(folder / block / "sheet"), coords, source=name.format(level))
        assert join.main([str(folder / "a"), str(folder / "b"), "-o", str(folder / "out")]) == 0
        for f in ("a/sheet", "out/joined_000"):
            frame = json.loads((folder / f / "meta.json").read_text())["coordinates"]
            assert frame == {"volume_uuid": "20250521115057", "scale_factor": pytest.approx(scale)}
    assert "coordinates" not in write_tifxyz(halves[0], str(tmp_path / "own"), source="my_prediction.zarr")


def test_join_counts_an_overlap_once(zarr, tmp_path):
    a = write_block(str(tmp_path / "a"), zarr, (0, 128), sheets=(2,))
    b = write_block(str(tmp_path / "b"), zarr, (64, 192), sheets=(2,))
    whole = write_block(str(tmp_path / "whole"), zarr, (0, 192), sheets=(2,))
    assert join.main([a, b, "-o", str(tmp_path / "out")]) == 0
    (s,) = json.loads((tmp_path / "out" / "joins.json").read_text())["sheets"]
    assert s["area_vx2"] == pytest.approx(surface_area(join.load_piece(f"{whole}/sheet_2").points), rel=0.05)


def test_join_leaves_out_an_overlap_where_the_pieces_disagree(zarr, tmp_path):
    a = join.load_piece(write_block(str(tmp_path / "a"), zarr, (0, 128), sheets=(2,)) + "/sheet_2")
    b = join.load_piece(write_block(str(tmp_path / "b"), zarr, (64, 192), sheets=(2,)) + "/sheet_2")
    jumped = b.points[..., 2] < 112
    b.points[jumped, :2] += 16 * np.array([np.cos(np.pi / 2), np.sin(np.pi / 2)])
    b = join.Piece("b", "b", b.points, 1.0, "")
    z = join.merge([a, b])[..., 2]
    low, disputed, high = (((z > k) & (z < k + 24)).sum() for k in (20, 82, 130))
    assert disputed < 0.1 * min(low, high) and min(low, high) > 0.8 * max(low, high)


def test_join_trusts_the_inside_of_a_piece_over_the_rim_of_another():
    angle, z = np.meshgrid(np.pi / 2 + np.arange(-25, 26) * 8 / 600, np.arange(0, 160, 8.0))

    def piece(name, cols, bend=0):
        r = 600 + bend * (np.arange(cols.stop - cols.start) < 1)
        p = np.dstack([r * np.cos(angle[:, cols]), r * np.sin(angle[:, cols]), z[:, cols]])
        return join.Piece(name, name, p, 1.0, "")

    whole = join.merge([piece("a", slice(0, 30)), piece("b", slice(20, 51), bend=9)])
    r = np.hypot(whole[..., 0], whole[..., 1])
    assert np.isfinite(r).mean() > 0.97 and np.nanmax(np.abs(r - 600)) < 1


def test_join_leaves_no_stripes_where_the_pieces_are_sampled_coarsely():
    angle, z = np.meshgrid(np.pi / 2 + np.arange(-25, 26) * 30 / 600, np.arange(0, 320, 8.0))
    p = np.dstack([600 * np.cos(angle), 600 * np.sin(angle), z])
    whole = join.merge([join.Piece(n, n, p[:, c], 1.0, "") for n, c in (("a", slice(0, 30)), ("b", slice(20, 51)))])
    assert np.isfinite(whole[..., 0]).mean() > 0.97


def test_join_spaces_its_columns_evenly_where_the_sheet_turns_along_the_scroll():
    # the sheet's own centre moves 1200 voxels along z, so no fixed centre sees all of it squarely
    z, turn = np.meshgrid(np.arange(0, 2400, 8.0), np.arange(-30, 31) * 8 / 700, indexing="ij")
    p = np.dstack([z / 2 + 700 * np.sin(turn), 700 * np.cos(turn), z])
    pieces = [join.Piece(n, n, p[k], 1.0, "") for n, k in (("a", slice(0, 160)), ("b", slice(140, 300)))]
    whole = join.merge(pieces)
    step = np.linalg.norm(np.diff(whole, axis=1), axis=-1)
    rows = [np.nanmedian(step[k : k + 30]) for k in range(0, 300, 30)]
    assert np.allclose(rows, 8, rtol=0.05)
    assert np.nanmedian(np.linalg.norm(np.diff(whole, axis=0), axis=-1)) < 8 * 1.1  # the columns do not run askew
    p = whole[np.isfinite(whole[..., 0])]
    assert np.abs(np.hypot(p[:, 0] - p[:, 2] / 2, p[:, 1]) - 700).max() < 1
    assert surface_area(whole) == pytest.approx(surface_area(np.dstack([z / 2 + 700 * np.sin(turn), 700 * np.cos(turn), z])), rel=0.03)


def test_join_spaces_its_rows_evenly_where_the_sheet_leans_along_the_scroll():
    z, turn = np.meshgrid(np.arange(0, 1200, 5.0), np.arange(-30, 31) * 8 / 700, indexing="ij")
    r = 700 + z  # a cone: 8 voxels of height are 11 on the surface
    p = np.dstack([r * np.sin(turn), r * np.cos(turn), z])
    whole = join.merge([join.Piece(n, n, p[k], 1.0, "") for n, k in (("a", slice(0, 130)), ("b", slice(110, 240)))])
    for axis in (0, 1):
        assert np.nanmedian(np.linalg.norm(np.diff(whole, axis=axis), axis=-1)) == pytest.approx(8, rel=0.03)
    assert surface_area(whole) == pytest.approx(surface_area(p), rel=0.03)


def test_join_follows_a_sheet_that_bends_both_ways():
    s = np.arange(0, 2400, 8.0)
    turn = 1.9 * np.sin(s / 2400 * 2 * np.pi)  # the direction of the sheet, so that no centre sees all of it
    x, y = np.cumsum(8 * np.cos(turn)), np.cumsum(8 * np.sin(turn))
    z = np.arange(0, 400, 8.0)
    p = np.dstack([*np.broadcast_arrays(x[None], y[None], z[:, None])])
    a, b = join.Piece("a", "a", p[:, :170], 1.0, ""), join.Piece("b", "b", p[:, :129:-1], 1.0, "")  # b is seen from behind
    whole = join.merge([a, b])
    kept = whole[np.isfinite(whole[..., 0])]
    assert np.isfinite(whole[..., 0]).mean() > 0.95
    assert surface_area(whole) == pytest.approx(surface_area(p), rel=0.03)
    assert np.abs(join.cKDTree(np.c_[x, y]).query(kept[:, :2])[0]).max() < 4.2
    for axis in (0, 1):
        assert np.nanpercentile(np.linalg.norm(np.diff(whole, axis=axis), axis=-1), [1, 99]) == pytest.approx([8, 8], rel=0.05)


def test_join_drops_the_points_beside_a_jump():
    x, y = np.meshgrid(np.arange(0, 160, 8.0), np.arange(0, 160, 8.0))
    p = np.dstack([x, y, np.where(x < 80, 0, 50)])
    kept = np.isfinite(join._cut_jumps(p)[..., 0])
    assert not kept[:, 9:11].any() and kept[:, :9].all() and kept[:, 11:].all()


def test_neighbouring_sheets_are_not_joined(zarr, tmp_path, capsys):
    low = write_block(str(tmp_path / "low"), zarr, (0, 96), sheets=(2,))
    high = write_block(str(tmp_path / "high"), zarr, (96, 192), sheets=(3,))
    assert join.main([low, high, "-o", str(tmp_path / "out")]) == 1
    assert "no two pieces" in capsys.readouterr().err


def test_a_join_that_would_merge_two_sheets_of_a_block_is_refused():
    flat = np.dstack([*np.meshgrid(np.arange(0, 80, 8.0), np.arange(0, 80, 8.0)), np.zeros((10, 10))])
    pieces = [join.Piece(n, n[0], flat, 1.0, "") for n in ("a1", "b1", "c1", "a2")]
    groups, refused = join.group(pieces, [(0, 1, 90, 1.0), (1, 2, 80, 1.0), (2, 3, 70, 1.0)])
    assert sorted(groups) == [[0, 1, 2], [3]] and refused == [(2, 3)]


def test_join_explains_one_block_and_a_missing_folder(tmp_path, capsys):
    assert join.main([str(tmp_path), "-o", str(tmp_path / "out")]) == 1
    assert "two different block folders" in capsys.readouterr().err
    assert join.main([str(tmp_path), str(tmp_path / "none"), "-o", str(tmp_path / "out")]) == 1
    assert "none" in capsys.readouterr().err
