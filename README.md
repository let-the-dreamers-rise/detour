# DETOUR

DETOUR counts the turns of a rolled scroll. From a CT scan, a surface prediction and the scroll's axis it gives every piece of papyrus the number of its turn. It needs no marks made by hand and no graphics card. It writes the turns as surfaces that VC3D opens, everything that the official spiral fitter asks for on a new scroll, and flat layers for the ink models.

![A cross-section of PHerc. 0125: the scan, and the same scan with every turn in its own colour](docs/sealed.jpg)

*PHerc. 0125, one of the sealed scrolls of the 2027 Grand Prize, pressed flat. DETOUR numbered 85 turns in 18.5 mm of its height, 797 cm² of papyrus, in about 25 minutes on four CPU cores. Six colours repeat, so that neighbouring turns differ. The thin lines outside the papyrus are the wall of its holder. Nobody can check these numbers yet. The next section shows how DETOUR does where people can.*

- **Over ten turns, 97.5% of its turn numbers are right** on a hand-checked sheet of PHerc. Paris 4. The official winding model, which was trained on this scroll, gets 85.8%.
- **Its surfaces put 95.6% of that sheet on the right turn,** with no hand marks and no graphics card. The two official spiral fits, which had both, reach 96.8% and 99.3%, and run through air five times as often.
- **All 37 published layers of PHerc. 0139** get the right number.
- **It runs on four CPU cores:** 8 to 25 minutes for one to two centimetres of a scroll.
- **The official import and spiral fitter take its files as they are.** They give the fitter what it lacks for a new scroll.

A scroll is one long sheet, wound up. Good tools already trace pieces of it, but a piece alone does not say where in the text it belongs. For that it needs the number of its turn. So far these numbers came from marks that people set by hand, or from a neural model that runs on a graphics card and starts from an earlier fit of the same scroll.

| Command | What it does |
|---|---|
| [`detour-roll`](#count-the-turns-of-a-scroll) | numbers the turns of a scroll, or of a part of its height, and writes the numbered strip and the [input for the spiral fitter](#start-the-official-spiral-fitter-on-a-new-scroll) |
| [`detour-layers`](#lay-turns-flat-for-the-ink-models) | lays turns flat, as the layers that the public ink models take |
| [`detour`](#trace-single-sheets) | traces single sheets round the places where two of them touch |
| [`detour-join`](#join-blocks) | joins sheets that were traced block by block |

## Results

All scans, surface predictions, axes, marks and hand-checked sheets here are Vesuvius Challenge open data. DETOUR has one learned part, a small model that judges how many turns lie between two lines. In every test below where the answer is known, the judge had never seen that scroll. The two judges used are in [`judges/`](judges), and the [tests can be repeated](#repeat-the-tests). A handful of fixed settings, such as the price of a broken link, are the same for all scrolls. They were chosen while we worked on PHerc. 0139 and PHerc. Paris 4.

### Turn numbers, against the official winding model

On its default settings the official [spiral fitter](https://github.com/ScrollPrize/villa/tree/main/spiral-fitting) refuses to start without turn numbers (`winding_inference`). It has another mode that does without them, and its tutorial calls a fit in that mode the usual first step, because making the numbers "takes a winding model and an existing spiral fit". In the public bucket only PHerc. Paris 4 has them. [windcon](https://github.com/praysimanjuntak/windcon) has published a set for PHerc. 0332, made with the official model on a rented graphics card after a first fit. `detour-roll` makes them for any scroll that has an axis, with no first fit.

PHerc. Paris 4 also has a sheet of 48 turns that people checked by hand. Two crossings of one ray with this sheet should differ by as many turns as lie between them:

![Share of right pairs, by the number of turns between the two crossings](docs/turn_numbers.png)

| Turns between the two | 1 | 2 | 3 | 5 | 10 | 15 |
|---|---|---|---|---|---|---|
| **DETOUR** | **99.3%** | **98.5%** | **98.2%** | **97.9%** | **97.5%** | **96.9%** |
| official winding model | 98.5% | 96.2% | 94.7% | 92.1% | 85.8% | 78.1% |

The official model was trained on this scroll. Making its numbers took 11 hours on seven graphics cards for 96 mm of the scroll; DETOUR's took 8 minutes on four CPU cores for 9.5 mm.

In this table each tool answers at its own crossings. The official ones are a little denser (1.67 against 1.33 million in the tested 9.4 mm), and they include hard places where DETOUR leaves a gap. Asked at the official crossings, DETOUR answers about 87% of the pairs. Of those it has 96.7% right one turn apart and 91.3% ten turns apart, where the official model has 98.3% and 85.5%. So from one turn to the next the official model is the better one, and over a distance DETOUR loses fewer turns.

### Surfaces, against the official spiral fits

A spiral fit is one smooth surface through the whole scroll, and it fills gaps on purpose. This is how the two official fits of PHerc. Paris 4 and DETOUR do on the same sheet of 48 turns. A point counts as right if a surface lies within 56 µm of it and has the right turn.

| In the same 9.4 mm of height | DETOUR | official fit, Sept 2026 | official fit, July 2026 |
|---|---|---|---|
| marks set by hand | none | yes | yes |
| was given this sheet as input | no | yes | most likely |
| graphics card | none | RTX 5090 | yes |
| **points on the right turn** | **95.6%** | **99.3%** | **96.8%** |
| the same, within 280 µm | 97.7% | 99.8% | 98.8% |
| **surface on papyrus** | **989 cm²** | 861 cm² | 822 cm² |
| **surface in air**, inside the scan's mask | **3.1%** | 17.6% | 15.0% |

The fits win on the right turn, and they should: the one of September was given this very sheet and hand marks all over the scroll. DETOUR comes within a few points of them with neither, covers more papyrus, and hardly leaves it.

![The hand-checked sheet on a cross-section of PHerc. Paris 4: the scan, DETOUR, and the two official fits](docs/comparison.jpg)

*One height of the 48-turn sheet. Blue: the right turn. Orange: a wrong one. White: no surface within 56 µm. The numbers in the pictures are for this height.*

![Eight millimetres of the sharp folds at the same height, every turn in its own colour](docs/folds.jpg)

*Sharp folds at the same height. Dotted: holes in the surface prediction that DETOUR filled. The fits run on smoothly, partly through air. DETOUR follows the papyrus and leaves a gap where the sheets are broken over a longer way.*

### PHerc. 0139, where 37 layers are published

In 17.9 mm of the height of PHerc. 0139, DETOUR gave all 37 published layers (w023 to w059) the right number: on most of the surface of every layer, DETOUR's turn less the layer's own number is the same. It wrote 109 turns, 838 cm², and the largest piece without a gap has 456 cm².

![The numbered strip of PHerc. 0139 laid flat in the scan, and a part of it enlarged](docs/strip.jpg)

*These turns as one strip, laid flat in the scan: 9.1 m long and 18 mm high, in twelve rows. Black: no sheet. The outer turns of this scroll survive only on a part of their way round. Below, 69 mm of the strip enlarged, where the fibres of the papyrus run on across the whole piece.*

The judge that comes with DETOUR has learned from this scroll too. With it the 37 layers are right as well, and there are 118 turns: two more inside the first published layer and seven more outside the last one, where nothing can be checked. So take the outermost turns of this scroll as uncertain.

### Sealed scrolls of the 2027 Grand Prize

Seven of the 13 sealed scrolls have the three public files that `detour-roll` needs. None of them is an easy roll. PHerc. 0125, in the picture at the top, was pressed flat, to about 68 by 36 mm, and both ends are folded over.

![13 mm of a fold of PHerc. 0125: the scan, and the turns](docs/sealed_fold.jpg)

*13 × 13 mm of the right-hand fold. The turns run through it without a break in their order.*

### Where it still fails

- **Near the core.** In PHerc. Paris 4 a thick sheet splits in two near the core for half a turn, and DETOUR counts it twice. All turns outside it are then one too high on that side.
- **Broken papyrus.** Where a fold has ground the sheets to pieces the surface prediction breaks up, and DETOUR leaves a gap. In PHerc. 0125 the dense fan at the upper left and the tip at the lower left are empty.
- **Where nothing can check it.** DETOUR compares different heights of a scroll with each other (see step 5 below). That shows whether they agree. It does not prove that they are right.

## Install

```bash
pip install .
```

Python 3.10 or newer. Tested on Linux and on Windows 11, not yet on macOS. No graphics card is needed.

## Count the turns of a scroll

```bash
S=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139
detour-roll $S/representations/predictions/surfaces/20260102150214-surface-20260203205514-surface-recto-2um-ps192-L0-th0.5.zarr \
    --scan $S/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr \
    --axis $S/representations/umbilicus/20260102150214-umbilicus-20260826112529.json \
    --z0 11900 --z1 19600 -o strip
```

This numbers 18 mm of the height of PHerc. 0139, in about 10 minutes on four CPU cores. Leave out `--z0` and `--z1` for the whole scroll. It needs three public files: a surface prediction, the scan it was made from, and the scroll's axis. A run that was stopped goes on where it was.

| In the output folder | What it holds |
|---|---|
| `turns/t000`, `t001`, … | one surface for every turn, from the inside out (tifxyz, opens in VC3D). `filled.tif` marks the points where the prediction shows nothing and DETOUR filled a hole |
| `strip/` | the whole scroll as one surface, outermost turn on the left |
| `turns.csv` | area, filled area, covered share and radius of every turn, and the area whose number other heights confirm |
| `roll.json` | what was read, the areas, the largest piece without a gap, and how well the count of every slab fits the evidence |
| `windings/`, `abs_winding.json`, `outer_shell/`, `umbilicus.json`, `spiral-inputs.json`, `spiral-settings.json` | what the [spiral fitter](#start-the-official-spiral-fitter-on-a-new-scroll) asks for |

Turn 0 is the innermost one that was found, so the numbers differ from another count of the same scroll by a constant.

| Option | What it does |
|---|---|
| `--z0`, `--z1` | the heights to number, in voxels of the scan |
| `--winds in` or `out` | which way the papyrus winds, if the command says that it cannot tell |
| `--straight` | sends straight rays out from the axis. That is faster, and as good on a roll that was never crushed |
| `--voxel-um` | the voxel size, for a scan whose name does not hold it |
| `--judge` | another judge |
| `--workers` | threads |

### How it works

1. **Rays that bend.** A crushed roll is not round, and a straight ray from its axis runs along some sheets instead of across them. DETOUR treats the scan as something that conducts heat well along the papyrus and badly from sheet to sheet, keeps the core cold and the outside warm, and sends 1,440 rays from the core outwards so that they cross the lines of equal heat. They meet the sheets squarely, in folds too.

   ![A cross-section of PHerc. 0125 with straight rays from its axis, and with DETOUR's rays](docs/rays.jpg)

2. **Lines.** Each place where a ray meets the surface prediction is a line. The rays also say how far out a sheet should be on the next ray and on the next height, and lines are linked where they are found there. Linked lines form small patches.
3. **Judge.** Between two lines that follow each other lies one turn, or none (one sheet that has split), or two (a sheet that the prediction missed). A small model of boosted trees reads the gap, the amount of papyrus and what lies around the place, and gives each answer its odds.
4. **Count.** One exact optimisation gives every patch in the scroll its turn, at all heights together, so that the numbers fit the odds and break the fewest links. No place is numbered before another, so a crushed part cannot drag the rest along.
5. **Barcode.** Every place along the strip has its own amount of papyrus and its own brightness, and keeps them over the whole height of the scroll. Where one height has lost a turn, its barcode no longer lines up with the others. That goes into the count as a weak hint. After the count it is used once more, as a check: a place is confirmed if other heights show the same papyrus under its number, and as many turns between its neighbours. A run of less than about 20 mm is one slab, which has nothing to be compared with, so there nothing is confirmed.

### What is new in it

Counting turns is not new. The official pipeline has neural winding models and a spiral fitter, windcon has fitted PHerc. 0332 with them and no hand marks, and people here have published solvers for turn numbers: winding-field, HercUnwrap, lattice-unroll, winding-sync and `vc_tifxyz_winding`. As far as we know, no other tool does these three things:

- **It counts along rays that bend.** winding-field and the official flattening code solve a smooth field over the scroll as well, and take the turns from the field. DETOUR uses its field only to aim the rays. The turns are counted on the sheets that the rays cross.
- **It counts every line of the surface prediction at once.** lattice-unroll and winding-sync also solve for whole turn numbers in one optimisation. DETOUR does it for 30.5 million lines in 965 thousand patches at a time (PHerc. 0125), on four CPU cores, and lets every pair of lines be none, one or two turns apart at a learned price.
- **It checks the count with a barcode.** The same turn has the same pattern of papyrus at every height, so heights can test each other, with no marks and no second model.

## Start the official spiral fitter on a new scroll

The [spiral fitter](https://github.com/ScrollPrize/villa/tree/main/spiral-fitting) has to be told which way the papyrus winds, how many turns there are, where the outermost one lies, and which turn is which. In its tutorial a person reads the first off the CT data, or takes it from an earlier fit or from the scan's catalog entry. Once DETOUR has counted the turns, all of that is known, and it writes it down:

| In the output folder | What it is for the fitter |
|---|---|
| `spiral-inputs.json` | the input file: the scan, its voxel size, which way the papyrus winds, the number of turns, and the next two |
| `windings/` | the turn numbers (`winding_inference`), in the fitter's own format |
| `umbilicus.json` | the axis |
| `turns/` | every turn as a patch |
| `abs_winding.json` | the number of every turn, as points on its patch with absolute winding numbers |
| `outer_shell/` | the outermost turn, closed all the way round |
| `spiral-settings.json` | the heights to fit, the level of the scan to work at, and the switches for inputs that a new scroll does not have |

With the fitter and its object store built as [its README](https://github.com/ScrollPrize/villa/tree/main/spiral-fitting) says:

```bash
vc_object_ingest --db scroll.vcobj --author me --surface strip/turns --point-collections strip/abs_winding.json
vc_object_ingest --db scroll.vcobj --author me --tag spiral-outer-shell --surface strip/outer_shell
FIT_SPIRAL_OUT_DIR=fit FIT_SPIRAL_CONFIG_OVERRIDES="$(cat strip/spiral-settings.json)" \
    python fit_spiral.py --inputs strip/spiral-inputs.json --object-store scroll.vcobj --object-store-author me
```

We ran these commands on PHerc. Paris 4. The import took all 144 turns, their numbers and the outer shell without a complaint, and the fitter started from these files alone. So far we have only let it run for 40 steps on 1 mm of the scroll, on a CPU. A full fit takes 30,000 steps and a graphics card, and has not been tried yet.

## Lay turns flat for the ink models

```bash
detour-layers strip/turns/t058 strip/turns/t059 --scan $S/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr -o flat
```

This writes `flat/t058.zarr` and so on: 21 layers, one pixel apart, at the level of the scan nearest to 9.6 µm, in the layer order of the published flat volumes. The public ink models read them as they are. For the 2.4 µm models add `--um 2.4 --layers 64`. It takes any tifxyz surface in the scan's voxels, also a published one.

## Trace single sheets

`detour` traces one sheet at a time, from a point on it. Where two sheets touch, a tracer can slide from one onto the other and never notice. DETOUR scores every step by how likely it is to change sheet, takes the safer way round a contact, and keeps a point only if its own sheet reaches it more cheaply than any neighbour does. It then traces the sheet again from 12 of its own points and refuses the result if they disagree.

```bash
detour https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercMANBp/representations/predictions/surfaces/20251216152116-surface-20260413222639-surface-m7-L2-th0.2.zarr \
    --scan https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercMANBp/volumes/20251216152116-2.399um-0.2m-78keV-masked.zarr \
    --seed 1703 1695 2181 --stack --voxel-um 9.596 -o sheets
```

This traces every sheet that crosses one ray of PHerc. MAN B, in under a minute on four CPU cores and a fast connection. It downloads about 250 MB of the scan, each part once, and says how far it is every 15 seconds. The seed is a point on a sheet, as x y z in voxels of the prediction. Pick a clear spot, away from contacts. Each sheet goes to its own folder with `x.tif`, `y.tif`, `z.tif` (the tifxyz format), a `score.tif` that shows how clearly the sheet won each point, and `meta.json`. For the published predictions `meta.json` also names the scan and the scale, both read from the prediction's file name. For a prediction of your own, give VC3D these two in its import window ("Bind to the active volume" and "Scale"); without them it lists the sheets and opens none.

- **On PHerc. MAN B, from 70 starts beside contacts,** 7.7% of DETOUR's area was on the wrong layer, against 21.9% for `vc_grow_seg_from_seed` on its default settings from the same starts. Both kept about the same right area (19.2 and 20.5 cm²). DETOUR refused 13 of the 70 starts. Two of the four areas were used for tuning; on the other two it was 6.8% against 31.5%.
- **On PHerc. 175A, a scroll nobody has read,** it traced 273 joined sheets, 890 cm² in all, the largest 15.8 cm². How much of that is on the wrong layer is not known, because this scroll has no reference. On two scrolls that have one it was 1.3% (PHerc. MAN B) and 4.0% (six random blocks of PHerc. 0139, where single blocks ran from 1.5% to 16%).

![A level cut through PHerc. 175A, and the same cut with the traced sheets](docs/unread_scroll_level_cut.jpg)

![The largest joined sheet of PHerc. 175A, open in VC3D](docs/vc3d_window.jpg)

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

From Python:

```python
from detour import Prediction, trace
sheet, = trace(Prediction("prediction.zarr"), [(x, y, z)], ((z0, z1), (y0, y1), (x0, x1)))
sheet.points      # rows x columns x (x, y, z), NaN where nothing was kept
```

## Join blocks

A large region is traced block by block. Write each block to its own folder, let neighbouring blocks overlap by about 100 voxels, and join them:

```bash
detour-join block1 block2 block3 --voxel-um 9.596 -o joined
```

Two pieces are joined only where at least 30 of their points meet, 80% of those lie on the same layer, and no other piece comes close. Two pieces of one block are always different sheets, so a join that would bring them together is refused. Each joined sheet is laid flat as a whole and written as one surface. An overlap is counted once, and points where two pieces disagree are left out. `joins.json` lists every join and what it rests on.

## Repeat the tests

This numbers the piece of PHerc. Paris 4 in the tables above with a judge that never saw that scroll, in about 8 minutes on four CPU cores:

```bash
P=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4
detour-roll $P/representations/predictions/surfaces/20260411134726-surface-20260413141734-surface-recto-2um-ps256-L0-th0.45.zarr \
    --scan $P/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr \
    --axis $P/representations/umbilicus/20260411134726-umbilicus-20260524235033.json \
    --z0 60500 --z1 64540 --winds out --judge judges/without_paris4.npz -o paris4
```

The hand-checked sheet is the folder `verified_patches/0000_top_band` of the [spiral dataset of this scroll](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/?prefix=PHercParis4/representations/spiral/20260411134726-spiral-dataset-20261019084150/), and the official turn numbers are its folder `winding_inference`. Download both, and score:

```bash
SHEET="--axis $P/representations/umbilicus/20260411134726-umbilicus-20260524235033.json --sheet 0000_top_band --scale 4 --voxel-um 2.4 --z0 60532 --z1 64430"
python benchmarks/known_windings.py paris4/windings winding_inference $SHEET
python benchmarks/known_turns.py paris4/turns $SHEET
```

For PHerc. 0139 add `--judge judges/without_pherc0139.npz` to the command [above](#count-the-turns-of-a-scroll). That judge has learned from the 48-turn sheet of PHerc. Paris 4 alone. The judge that comes with DETOUR has learned from both scrolls.

## Limits

- All commands can only follow what the surface prediction shows. `detour-roll` fills holes up to about 3 mm high or an eighteenth of a turn wide, by letting the sheet settle between its neighbours. On the hand-checked sheet 73% of the filled points lie within 56 µm of the right place and 92% within 140 µm, against 97% and 99% of the seen ones. Every filled point is marked and gets no turn number. Larger holes stay holes, and a sheet that the prediction misses for a long way costs `detour-roll` a turn there.
- `detour-roll` needs the scroll's axis as an input. The axis may lie anywhere inside the innermost turn.
- The barcode compares heights with each other. If all heights make the same mistake at the same place, it confirms the mistake.
- The ends of a scroll, where the sheets break up, and its charred outermost turns come out in small pieces.
- The self-check of `detour` catches many bad starts, not all of them, and a neighbour can confirm a wrong point if both are wrong together.
- Two traces that agree prove little. On PHerc. MAN B, traces of the same place from different starts agreed even where both were on the wrong layer, because they read the same prediction.
- `detour-join` does not repair a trace that changed sheet inside its block; it carries the mistake along.

## Tests

```bash
pip install -e ".[test]" && pytest
```
