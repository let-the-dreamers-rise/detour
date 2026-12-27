# DETOUR

DETOUR traces single papyrus sheets through a CT scan of a rolled scroll. It reads a surface prediction (where a model thinks papyrus is) and writes each sheet as a surface that VC3D can open.

Where two sheets touch, a tracer can slide from one onto the other and never notice. DETOUR scores every step by how likely it is to change sheet, takes the safer way round a contact, and keeps a point only if its own sheet reaches it more cheaply than any neighbour does. It then traces the sheet again from 12 of its own points and refuses the result if they disagree.

With `--stack` the sheets also check each other. Two sheets keep the same number of layers between them for as long as neither slides, so a point is kept only where the count to a neighbour is the usual one. On eight areas of PHerc. MAN B with public reference layers this took the wrong share from 3.6% to 2.3% and cost 5% of the right area. In no area did it raise the wrong share, and in half of them it changed little.

Where a sheet hangs together only by a thin neck, the far side is often on another layer. DETOUR cuts the sheet there and writes the parts as separate sheets. This took PHerc. MAN B from 2.5% to 1.3% wrong, where the rule was found, and PHerc. 0139 from 4.3% to 4.0%, where it was only tested. It drops about 3 to 6% of the area, in parts too small to keep.

## Results

![A level cut through PHerc. 175A, and the same cut with the traced sheets](docs/unread_scroll_level_cut.jpg)

Scan and surface prediction: Vesuvius Challenge open data.

- **PHerc. MAN B, 70 starts beside contacts:** 7.7% of DETOUR's area was on the wrong layer, against 21.9% for `vc_grow_seg_from_seed` on its default settings from the same starts. Both kept about the same right area (19.2 and 20.5 cm²). DETOUR refused 13 of the 70 starts. Two of the four areas were used for tuning; on the other two it was 6.8% against 31.5%.
- **PHerc. 175A, unread:** 273 joined sheets, 890 cm² in all, the largest 15.8 cm², with at most 0.9 cm² counted twice. Another 62 ragged sheets (60 cm²) are left out. All 335 import into VC3D, open in its window and render with `vc_render_tifxyz`.
- **How much of that is on the wrong layer** is not measured, because this scroll has no reference. The same version was measured on two scrolls that have one: 1.3% wrong on PHerc. MAN B and 4.0% on six random blocks of PHerc. 0139, where single blocks ran from 1.5% to 16%. Joining four of those blocks left the share the same (4.1%).

![The largest joined sheet of PHerc. 175A, open in VC3D](docs/vc3d_window.jpg)

In VC3D: the largest sheet flat on the left, and all sheets drawn over the scan on the right.

## Install

```bash
pip install .
```

Python 3.10 or newer. No GPU is needed.

## Trace a sheet

```bash
detour https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercMANBp/representations/predictions/surfaces/20251216152116-surface-20260413222639-surface-m7-L2-th0.2.zarr \
    --scan https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercMANBp/volumes/20251216152116-2.399um-0.2m-78keV-masked.zarr \
    --seed 1703 1695 2181 --stack --voxel-um 9.596 -o sheets
```

This traces every sheet that crosses one ray of PHerc. MAN B, in under a minute on four CPU cores and a fast connection. It downloads about 250 MB of the scan, each part once, and says how far it is every 15 seconds, so on a slow line expect to wait for that (without `--scan` it needs only 3 MB). The seed is a point on a sheet, as x y z in voxels of the prediction. Pick a clear spot, away from contacts. Each sheet goes to its own folder with `x.tif`, `y.tif`, `z.tif` (the tifxyz format), a `score.tif` that shows how clearly the sheet won each point, and `meta.json`, whose id is a real UUID, as VC3D's importer requires. For the published predictions `meta.json` also names the scan and the scale, both read from the prediction's file name. For a prediction of your own, give VC3D these two in its import window ("Bind to the active volume" and "Scale"); without them it lists the sheets and opens none.

| Option | What it does |
|---|---|
| `--stack` | traces every sheet that crosses the ray through the first seed, drops points where two of them coincide or cross, keeps only points that a neighbouring sheet confirms, and cuts sheets at thin necks |
| `--keep-unconfirmed` | with `--stack`, also keeps the points that no neighbour confirms |
| `--jobs 4` | with `--stack`, traces four sheets at once |
| `--size Z Y X` or `--box Z0 Z1 Y0 Y1 X0 X1` | sets the region; the default is 512 by 1024 by 1024 voxels around the seed |
| `--axis umbilicus.json` | uses a known scroll axis; without it a centre is fitted to the sheets |
| `--scan URL` | reads the CT scan too: leaves out surfaces that only follow the edge of the scan's mask, and writes `flat.tif`, the sheet laid flat, so you can check its fibres. This is most of the download |
| `--coords 4` | seeds and output are in the full scan's voxels, 4 times finer than the prediction |
| `--margin -0.5` | keeps only points won more clearly |
| `--bridge 0` | leaves small holes open |
| `--no-grow` | stays in one window around the seed |
| `--keep-refused` | also writes sheets that failed the self-check |

## Count the turns of a whole scroll

A scroll is one long sheet, so what a traced piece still lacks is the number of its turn. `detour-roll` gives every line of a surface map its turn, all lines at once, and writes the scroll as one numbered strip:

```bash
S=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139
detour-roll $S/representations/predictions/surfaces/20260102150214-surface-20260203205514-surface-recto-2um-ps192-L0-th0.5.zarr \
    --scan $S/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr \
    --axis $S/representations/umbilicus/20260102150214-umbilicus-20260826112529.json \
    --z0 11900 --z1 19600 -o strip
```

It needs a surface map, the scan it was made from and the scroll's axis. All three are public for this scroll and need no marks by hand. The command works in four steps:

1. **Lines.** 1,440 rays leave the axis at every height. Each place where a ray meets the map is a line, and lines that touch from ray to ray and from height to height are grouped into small patches.
2. **Judge.** Between two neighbouring lines lies one turn, or none (a split sheet), or two (a sheet that the map missed). A small model reads the gap, the weight of the papyrus and what lies around the place, and gives each answer its odds.
3. **Count.** One exact optimisation finds the turns of all patches that fit those odds and break the fewest links. No line is numbered before the others, so a mistake at one place cannot run on through the scroll.
4. **Barcode.** Each place along the strip has its own amount of papyrus and its own brightness over the whole height of the scroll. A scroll is counted in slabs of 19 mm. Where a slab has lost a turn, its barcode no longer lines up with that of the other slabs, and the slab is counted again with that hint.

| In the output folder | What it holds |
|---|---|
| `turns/t000`, `t001`, … | one surface for every turn, from the inside out (tifxyz, opens in VC3D) |
| `strip/` | the whole scroll as one surface, outermost turn on the left |
| `windings/` | the turn numbers as input for the official spiral fitter (`input_use_winding_inference`) |
| `turns.csv` | area, covered share and radius of every turn, and the share of its places where the other slabs confirm its number |
| `roll.json` | what was read, the total area, and how well each slab agrees with the others |

Turn 0 is the innermost one that was found, so the numbers differ from another count of the same scroll by a constant. A run that was stopped goes on where it was. `--z0` and `--z1` pick the heights, `--winds in` or `out` sets which way the papyrus winds if the command cannot tell, `--voxel-um` is for scans whose name does not hold the voxel size, and `--workers` sets the threads.

## Lay turns flat for the ink models

```bash
detour-layers strip/turns/t058 strip/turns/t059 --scan $S/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr -o flat
```

This writes `flat/t058.zarr` and so on: 21 layers, one pixel apart, at the level of the scan nearest to 9.6 µm, in the layer order of the published flat volumes. The public ink models read them as they are. For the 2.4 µm models add `--um 2.4 --layers 64`. It takes any tifxyz surface in the scan's voxels, also a published one.

## Join blocks

A large region is traced block by block. Write each block to its own folder, let neighbouring blocks overlap by about 100 voxels, and join them:

```bash
detour-join block1 block2 block3 --voxel-um 9.596 -o joined
```

Two pieces are joined only where at least 30 of their points meet, 80% of those lie on the same layer, and no other piece comes close. Two pieces of one block are always different sheets, so a join that would bring them together is refused. Each joined sheet is laid flat as a whole, so its grid stays even however the sheet bends, and is written as one surface. An overlap is counted once, and points where two pieces disagree or where the grid would bridge a gap are left out. `joins.json` lists every join and what it rests on.

From Python:

```python
from detour import Prediction, trace
sheet, = trace(Prediction("prediction.zarr"), [(x, y, z)], ((z0, z1), (y0, y1), (x0, x1)))
sheet.points      # rows x columns x (x, y, z), NaN where nothing was kept
```

## Limits

- It can only follow what the surface prediction shows. Large holes in the prediction stay holes.
- It fails near the ends of a scroll, where the sheets break up.
- The self-check catches many bad starts, not all of them, and a neighbour can confirm a wrong point if both are wrong together.
- Two traces that agree prove little. On PHerc. MAN B, traces of the same place from different starts agreed even where both were on the wrong layer, because they read the same prediction.
- A join does not repair a trace that changed sheet inside its block; it carries the mistake along.
- A sheet that folds back on itself crosses a ray twice, and only one crossing is kept.

## Tests

```bash
pip install -e ".[test]" && pytest
```
