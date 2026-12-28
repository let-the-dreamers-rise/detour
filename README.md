# DETOUR

DETOUR takes a rolled scroll from its CT scan to its text, in three commands. It counts the turns of the roll, finds the papyrus that nobody has traced yet, and reads the ink on it. It needs no marks made by hand and no graphics card.

```bash
detour-roll $MAP --scan $SCAN -o strip                    # give every piece of papyrus the number of its turn
detour-where strip --published --missing -o addresses     # which papyrus has nobody traced yet?
detour-read addresses/missing --scan $SCAN -o ink         # what is written on it?
```

`$SCAN` is the public CT scan of a scroll and `$MAP` the public surface prediction made from it. The turns come out as surfaces that VC3D opens, together with everything that the official spiral fitter asks for on a new scroll.

![One turn of PHerc. 0139. As the 37 published layers show it, most of it is missing. As DETOUR found and read it, it holds a column of about eleven lines of Greek letters. Below, five of the lines larger](docs/gap.jpg)

*A column of Greek writing in PHerc. 0139 that none of the 37 published layers has. a: one turn of the scroll, 76 by 57 mm, as those layers show it. Blue: no layer lies there. b: the same turn as DETOUR found it, read with two open ink models, [Argus V3](https://huggingface.co/ruiconte/argus-v3) by ruiconte and [Reader V4](https://huggingface.co/domenicor046/reader-v4) by Domenico Russo. c: the frame in b, larger. No papyrologist has looked at the letters yet. [How it was found and checked](#what-nobody-has-traced-yet).*

- **Over ten turns, 97.5% of its turn numbers are right** on a hand-checked sheet of PHerc. Paris 4. The official winding model, which was trained on this scroll, gets 85.8%.
- **Its surfaces put 95.6% of that sheet on the right turn,** with no hand marks and no graphics card. The two official spiral fits, which had both, reach 96.8% and 99.3%, and run through air five times as often.
- **On PHerc. 0139 its numbers run in step with all 37 published layers,** from the first to the last and over their whole height of 5.7 cm. 36 of them lie mostly on the turn of their own number. The other one has [slid onto its neighbour's sheet](#pherc-0139-where-37-layers-are-published).
- **It finds what nobody has traced yet, and reads it.** [One command](#what-nobody-has-traced-yet) lists the papyrus that no published piece of a scroll covers, and hands it over as surfaces. [The next](#read-the-ink) reads the ink on them with open models, straight from the scan. That is how the column above came to light.
- **It needs two public files,** the scan and its surface prediction. All 13 sealed scrolls have both. Six of them have no official axis file, and DETOUR [finds the axis](#the-axis-without-hand-marks) about as well as people do by hand.
- **It runs on four CPU cores:** 8 to 25 minutes for one to two centimetres of a scroll.
- **The official import and spiral fitter take its files as they are.** They give the fitter what it lacks for a new scroll.

A scroll is one long sheet, wound up. Good tools already trace pieces of it, but a piece alone does not say where in the text it belongs. For that it needs the number of its turn. So far these numbers came from marks that people set by hand, or from a neural model that runs on a graphics card and starts from an earlier fit of the same scroll.

| Command | What it does |
|---|---|
| [`detour-roll`](#count-the-turns-of-a-scroll) | numbers the turns of a scroll, or of a part of its height, and writes the numbered strip and the [input for the spiral fitter](#start-the-official-spiral-fitter-on-a-new-scroll) |
| [`detour-axis`](#find-the-axis-alone) | finds the axis of a scroll (umbilicus) in its surface prediction. `detour-roll` does this by itself |
| [`detour-where`](#give-any-piece-its-turn) | says on which turns of a numbered scroll any traced piece lies, where it slides onto another sheet, which pieces are the same papyrus twice, and [what nobody has traced yet](#what-nobody-has-traced-yet) |
| [`detour-read`](#read-the-ink) | reads the ink on turns, or on any other surfaces, straight from the scan, and draws the writing |
| [`detour-layers`](#lay-turns-flat-for-the-ink-models) | lays turns flat, as the layers that other ink models take |
| [`detour`](#trace-single-sheets) | traces single sheets round the places where two of them touch |
| [`detour-join`](#join-blocks) | joins sheets that were traced block by block |

## Results

All scans, surface predictions, axes, marks and hand-checked sheets here are Vesuvius Challenge open data. DETOUR has one learned part, a small model that judges how many turns lie between two lines. In every test below where the answer is known, the judge had never seen that scroll. The two judges used are in [`judges/`](judges), and the [tests can be repeated](#repeat-the-tests). A handful of fixed settings, such as the price of a broken link, are the same for all scrolls. They were chosen while we worked on PHerc. 0139 and PHerc. Paris 4.

### Turn numbers, against the official winding model

On its default settings the official [spiral fitter](https://github.com/ScrollPrize/villa/tree/main/spiral-fitting) refuses to start without turn numbers (`winding_inference`). It has another mode that does without them, and its tutorial calls a fit in that mode the usual first step, because making the numbers "takes a winding model and an existing spiral fit". In the public bucket only PHerc. Paris 4 has them. [windcon](https://github.com/praysimanjuntak/windcon) has published a set for PHerc. 0332, made with the official model on a rented graphics card after a first fit. `detour-roll` makes them for any scroll that has a surface prediction, with no first fit.

PHerc. Paris 4 also has a sheet of 48 turns that people checked by hand. Two crossings of one ray with this sheet should differ by as many turns as lie between them:

![Share of right pairs, by the number of turns between the two crossings](docs/turn_numbers.png)

| Turns between the two | 1 | 2 | 3 | 5 | 10 | 15 |
|---|---|---|---|---|---|---|
| **DETOUR** | **99.3%** | **98.5%** | **98.2%** | **97.9%** | **97.5%** | **96.9%** |
| official winding model | 98.5% | 96.2% | 94.7% | 92.1% | 85.8% | 78.1% |

The official model was trained on this scroll. Making its numbers took 11 hours on seven graphics cards for 96 mm of the scroll; DETOUR's took 8 minutes on four CPU cores for 9.5 mm.

In this table each tool answers at its own crossings. The official ones are a little denser (1.67 against 1.33 million in the tested 9.4 mm), and they include hard places where DETOUR leaves a gap. Asked at the official crossings, DETOUR answers about 87% of the pairs. Of those it has 96.7% right one turn apart and 91.3% ten turns apart, where the official model has 98.3% and 85.5%. So from one turn to the next the official model is the better one, and over a distance DETOUR loses fewer turns.

### With less to go on

The tables above and below use the official axis and the finest surface prediction. The sealed scrolls have less, so this is the same part of PHerc. Paris 4 with the same judge once more:

| PHerc. Paris 4, 9.4 mm | Turn numbers right, ten turns apart | Points on the right turn, within 56 µm |
|---|---|---|
| official axis, finest surface prediction | 97.5% | 95.6% |
| **axis and winding direction found by DETOUR itself** | **97.7%** | **95.6%** |
| **the kind of surface prediction that all sealed scrolls have** (`m7`) | **97.3%** | **95.1%** |

So neither the axis nor the prediction is what holds DETOUR back on a new scroll. One difference stays: both predictions here come from a 2.4 µm scan, and the sealed scrolls were scanned at 8.6 to 9.4 µm.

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

Of this scroll 37 layers are published, w023 to w059, numbered from the inside out, over 5.7 cm of its height. DETOUR numbered that whole height in 24 minutes on four CPU cores: 111 turns with 3,382 cm² of papyrus. [`detour-where`](#give-any-piece-its-turn) says on which of these turns each published layer lies:

- **The numbers run in step from the first layer to the last,** 36 turns further out. 36 of the 37 layers lie mostly on the turn of their own number.
- **One layer, w046, lies mostly on the turn of w045.** It is the layer that has slid onto its neighbour's sheet, not DETOUR: the two are the same papyrus on 87% of their area. So are w041 and w042 on 80%.
- **Point by point,** 74% of the 1,417 cm² of the layers lie on the turn of their own number, 20% on another turn, and 7% near no turn.

![The numbered strip of PHerc. 0139 laid flat in the scan, and a part of it enlarged](docs/strip.jpg)

*18 mm of this height as one strip, laid flat in the scan: 9.1 m long, in twelve rows. Black: no sheet. The outer turns of this scroll survive only on a part of their way round. Below, 69 mm of the strip enlarged, where the fibres of the papyrus run on across the whole piece.*

The judge that comes with DETOUR has learned from this scroll too. In a count of these 18 mm with either judge the numbers run in step with the layers. But the one that comes with DETOUR finds 118 turns there and the other 109: two more inside the first published layer and seven more outside the last one, where nothing can be checked. So take the outermost turns of this scroll as uncertain.

### The axis, without hand marks

Every tool that counts turns has to know where the core of the roll is, at every height. The official axis files (umbilicus) were made by hand, with 49 to 391 points per scroll, and six of the 13 sealed scrolls have no official one. DETOUR finds the axis in the surface prediction, in at most three minutes per scroll. It warms the papyrus of a cross-section evenly in the computer and keeps the outside cold. Heat runs easily along a sheet and badly from one sheet to the next, so a place gets the warmer, the more turns lie around it, whatever shape the roll was pressed into. The axis is the smoothest path through the warmest places of all heights.

![The 13 sealed scrolls, coloured by warmth, with the axis that DETOUR found and the one made by hand](docs/cores.jpg)

*The 13 sealed scrolls of the 2027 Grand Prize at the middle of their height, all at one scale. The redder, the warmer. Cross: the axis that DETOUR found. Circle: the official one. Square: one that a volunteer, [Aleksei Drobkov](https://github.com/AlexeyDrobkovStrikesBack/herculaneum-umbilici), made by hand.*

From the middle of a roll a straight ray meets as many sheets as the ray that runs the other way. [`benchmarks/known_axis.py`](benchmarks/known_axis.py) counts them every 10 mm of the height, in the inner half of the roll. Half of the difference says how many sheets an axis lies off the middle:

| 16 scrolls | made by hand | DETOUR | official automatic tool |
|---|---|---|---|
| sheets off the middle, typical scroll | 5.0 | 4.5 | 4.3 |
| the same, worst scroll | 22.5 | 9.5 | 21.0 |
| distance from the hand-made axis, typical scroll | | 1.3 mm | 1.4 mm |

So DETOUR's axis is about as good as one made by hand, and about as good as that of the official automatic tool. That tool, `vc_gen_umbilicus`, reads the scan's normal grids, which are one more set of files. DETOUR reads only the map that it counts on. The measure takes the inner half of the roll from DETOUR's own heat map, which may favour DETOUR a little.

<details>
<summary>All 16 scrolls</summary>

Median over the heights, and in brackets the value that 90% of the heights stay under. "∞": at more than a tenth of the heights the axis lies outside the inner half of the roll. By its construction DETOUR's axis cannot lie there. The official tool ran with `--uncrush 1.5 --zfit 500` on every 256th slice.

| Scroll | Heights | Sheets off: by hand | DETOUR | official tool | mm from the hand-made axis: DETOUR | official tool |
|---|---|---|---|---|---|---|
| PHerc. 0125 | 17 | 3.0 (10.0) | 2.5 (8.0) | 2.5 (8.2) | 0.8 (1.2) | 0.7 (2.3) |
| PHerc. 0191 ★ | 16 | 6.2 (∞) | 5.9 (12.0) | 7.5 (∞) | 1.8 (8.0) | 2.9 (5.9) |
| PHerc. 0211 | 16 | 5.9 (14.2) | 4.2 (10.5) | 3.0 (10.0) | 1.0 (5.9) | 0.7 (6.5) |
| PHerc. 0257 ★ | 14 | 5.4 (11.8) | 4.9 (9.0) | 4.8 (7.0) | 1.0 (2.9) | 1.4 (3.9) |
| PHerc. 0268 ★ | 7 | 22.5 (∞) | 9.5 (18.0) | 21.0 (∞) | 6.5 (16.4) | 3.5 (6.6) |
| PHerc. 0332 | 7 | 1.5 (2.5) | 1.5 (4.5) | 1.2 (2.2) | 0.7 (1.5) | 0.5 (0.5) |
| PHerc. 0358 | 11 | 9.0 (15.5) | 5.0 (14.8) | 5.2 (14.0) | 1.5 (4.4) | 1.4 (5.2) |
| PHerc. 0800 | 18 | 9.4 (∞) | 8.4 (16.2) | 5.8 (18.5) | 1.7 (5.0) | 1.4 (3.6) |
| PHerc. 0813 | 14 | 10.1 (21.5) | 7.2 (14.2) | 6.6 (12.8) | 2.3 (6.7) | 1.7 (7.8) |
| PHerc. 0826 | 13 | 3.0 (9.2) | 4.5 (7.0) | 3.0 (21.8) | 1.7 (2.5) | 2.1 (6.3) |
| PHerc. 1203 | 16 | 5.9 (21.0) | 4.6 (11.0) | 4.2 (9.8) | 1.0 (3.0) | 1.5 (2.5) |
| PHerc. 1218 ★ | 18 | 4.6 (11.5) | 4.2 (10.5) | 3.5 (11.5) | 0.8 (2.0) | 1.2 (3.3) |
| PHerc. 1447 ★ | 18 | 3.4 (19.8) | 3.6 (15.0) | 3.6 (18.8) | 2.0 (3.1) | 1.1 (3.3) |
| PHerc. 1451 | 13 | 2.0 (5.0) | 1.5 (2.0) | 1.5 (5.2) | 1.1 (2.0) | 0.5 (1.5) |
| PHerc. 1545 ★ | 16 | 4.6 (10.5) | 4.5 (10.8) | 4.4 (9.5) | 0.9 (2.5) | 1.0 (1.7) |
| PHerc. MAN B | 16 | 1.5 (2.2) | 1.5 (3.8) | 17.1 (∞) | 2.8 (4.7) | 4.2 (18.9) |

The hand-made axis is the official one, or Aleksei Drobkov's (marked with a star).

</details>

### Which way the papyrus winds

A count has to know whether the papyrus runs inwards or outwards as one goes round the core, and the spiral fitter asks for it too. The team's catalog says so for most scans, and DETOUR looks it up. It can also see it by itself: it joins the pieces of papyrus into sheets, the surest links first, and never joins two pieces that lie on each other. A sheet that has gone once round and comes to lie next to itself shows the direction.

On six scrolls enough sheets can be followed that far: PHerc. 0139, 0211, 0800, 0826, 1447 and Paris 4. On every one of them at least 95% of what was followed agrees with the catalog. In PHerc. 0125, 1218 and 1545 the sheets are too broken, and the command says that it cannot tell. For PHerc. 0125 the catalog does not say either.

### Sealed scrolls of the 2027 Grand Prize

All 13 sealed scrolls have the two public files that `detour-roll` needs. None of them is an easy roll. PHerc. 0125 was pressed flat, to about 68 by 36 mm, and both ends are folded over.

![A cross-section of PHerc. 0125: the scan, and the same scan with every turn in its own colour](docs/sealed.jpg)

*PHerc. 0125 with every turn in its own colour: 85 turns in 18.5 mm of its height, 797 cm² of papyrus, numbered in about 25 minutes on four CPU cores. Six colours repeat, so that neighbouring turns differ. The thin lines outside the papyrus are the wall of its holder. Nobody can check these numbers yet, and [which way this scroll winds](#which-way-the-papyrus-winds) is not known.*

![13 mm of a fold of PHerc. 0125: the scan, and the turns](docs/sealed_fold.jpg)

*13 × 13 mm of the right-hand fold. The turns run through it without a break in their order.*

On two other sealed scrolls published pieces test the count, and DETOUR knew nothing of them:

- **PHerc. 0800:** six small surfaces that the scroll team's software grew by itself. In a count of 5 mm they come out on six turns in a row, with 68% to 98% of each on one sheet.
- **PHerc. 1447:** three published wraps of it with letters on them, w058, w060 and w062, are two turns apart by their names. In a count of 3.2 cm (104 turns, 1,899 cm², 36 minutes) DETOUR puts them on its turns 44, 46 and 48. But only 36% to 44% of each wrap lies on one of its sheets, because this roll is torn at two places. We also read turns 43, 45, 47 and 49, which nobody has traced, with [Argus V3](https://huggingface.co/ruiconte/argus-v3). It finds the known letters on the wraps, and on these four turns only a few dark strokes, nothing that we would call a letter.

### Where it still fails

- **Near the core.** In PHerc. Paris 4 a thick sheet splits in two near the core for half a turn, and DETOUR counts it twice. All turns outside it are then one too high on that side.
- **Where whole turns are pressed together.** The upper part of PHerc. 0139 is crushed. We counted 3.8 cm there by themselves (z 26,500 to 42,200). Where that part meets the published layers its numbers fall behind them, by two turns near w034 and by one or two more near w050. The [barcode check](#how-it-works) did not notice.
- **Broken papyrus.** Where a fold has ground the sheets to pieces the surface prediction breaks up, and DETOUR leaves a gap. In PHerc. 0125 the dense fan at the upper left and the tip at the lower left are empty.
- **Where nothing can check it.** DETOUR compares different heights of a scroll with each other (see step 7 below). That shows whether they agree. It does not prove that they are right.

## Install

```bash
pip install .
```

Python 3.10 or newer. Tested on Linux and on Windows 11, not yet on macOS. No graphics card is needed. Only [`detour-read`](#read-the-ink) needs PyTorch, which `pip install ".[read]"` adds.

## Count the turns of a scroll

```bash
S=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139
detour-roll $S/representations/predictions/surfaces/20260102150214-surface-20260203205514-surface-recto-2um-ps192-L0-th0.5.zarr \
    --scan $S/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr \
    --axis $S/representations/umbilicus/20260102150214-umbilicus-20260826112529.json \
    --z0 11900 --z1 19600 -o strip
```

This numbers 18 mm of the height of PHerc. 0139, in about 10 minutes on four CPU cores. Leave out `--z0` and `--z1` for the whole scroll. Leave out `--axis` too, and DETOUR finds the scroll's axis itself: the command then needs only the surface prediction and the scan it was made from. A run that was stopped goes on where it was, also in the middle of the longest step, the count of all heights together, which says every five minutes how far it is.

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
| `--axis` | an umbilicus file to use instead of the axis that the command finds |
| `--winds in` or `out` | whether the papyrus runs inwards or outwards as the angle round the axis grows. Needed only if the command says that neither the team's catalog nor the sheets can tell |
| `--straight` | sends straight rays out from the axis. That is faster, and as good on a roll that was never crushed |
| `--voxel-um` | the voxel size, for a scan whose name does not hold it |
| `--judge` | another judge |
| `--workers` | threads |

### How it works

1. **Axis.** Unless an axis is given, DETOUR [finds it](#the-axis-without-hand-marks) as the warmest place of the evenly heated roll.
2. **Rays that bend.** A crushed roll is not round, and a straight ray from its axis runs along some sheets instead of across them. DETOUR treats the scan as something that conducts heat well along the papyrus and badly from sheet to sheet, keeps the core cold and the outside warm, and sends 1,440 rays from the core outwards so that they cross the lines of equal heat. They meet the sheets squarely, in folds too.

   ![A cross-section of PHerc. 0125 with straight rays from its axis, and with DETOUR's rays](docs/rays.jpg)

3. **Lines.** Each place where a ray meets the surface prediction is a line. The rays also say how far out a sheet should be on the next ray and on the next height, and lines are linked where they are found there. Linked lines form small patches.
4. **Judge.** Between two lines that follow each other lies one turn, or none (one sheet that has split), or two (a sheet that the prediction missed). A small model of boosted trees reads the gap, the amount of papyrus and what lies around the place, and gives each answer its odds.
5. **Direction.** [Which way the papyrus winds](#which-way-the-papyrus-winds) comes from the team's catalog, and from the sheets that can be followed once round.
6. **Count.** One exact optimisation gives every patch in the scroll its turn, at all heights together, so that the numbers fit the odds and break the fewest links. No place is numbered before another, so a crushed part cannot drag the rest along.
7. **Barcode.** Every place along the strip has its own amount of papyrus and its own brightness, and keeps them over the whole height of the scroll. Where one height has lost a turn, its barcode no longer lines up with the others. That goes into the count as a weak hint. After the count it is used once more, as a check: a place is confirmed if other heights show the same papyrus under its number, and as many turns between its neighbours. A run of less than about 20 mm is one slab, which has nothing to be compared with, so there nothing is confirmed.

### What is new in it

Counting turns is not new. The official pipeline has neural winding models and a spiral fitter, windcon has fitted PHerc. 0332 with them and no hand marks, and people here have published solvers for turn numbers: winding-field, HercUnwrap, lattice-unroll, winding-sync and `vc_tifxyz_winding`. As far as we know, no other tool does these four things:

- **It counts along rays that bend.** winding-field and the official flattening code solve a smooth field over the scroll as well, and take the turns from the field. DETOUR uses its field only to aim the rays. The turns are counted on the sheets that the rays cross.
- **It counts every line of the surface prediction at once.** lattice-unroll and winding-sync also solve for whole turn numbers in one optimisation. DETOUR does it for 30.5 million lines in 965 thousand patches at a time (PHerc. 0125), on four CPU cores, and lets every pair of lines be none, one or two turns apart at a learned price.
- **It checks the count with a barcode.** The same turn has the same pattern of papyrus at every height, so heights can test each other, with no marks and no second model.
- **It finds the axis with heat.** Other ways to find it exist: `vc_gen_umbilicus`, improved by Jude Wallis, follows the scan's normal grids, and in James Darby's Umbilicus Maker a person clicks it. DETOUR's needs no data but the surface prediction, and works on rolls that are pressed flat or broken open.

## Start the official spiral fitter on a new scroll

The [spiral fitter](https://github.com/ScrollPrize/villa/tree/main/spiral-fitting) has to be told which way the papyrus winds, how many turns there are, where the outermost one lies, and which turn is which. In its tutorial a person reads the first off the CT data, or takes it from an earlier fit or from the scan's catalog entry. Once DETOUR has counted the turns, all of that is known, and it writes it down:

| In the output folder | What it is for the fitter |
|---|---|
| `spiral-inputs.json` | the input file: the scan, its voxel size, which way the papyrus winds, with the catalog's two flags that say the same, the number of turns, and the next two |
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

We ran these commands on PHerc. Paris 4. The import took all 146 turns, their numbers and the outer shell without a complaint, and the fitter started from these files alone. So far we have only let it run for 40 steps on 1 mm of the scroll, on a CPU. A full fit takes 30,000 steps and a graphics card, and has not been tried yet.

## Give any piece its turn

```bash
detour-where strip $S/segments/20260108000000-w041_2026010816/mesh/20260108000000-on-20260102150214-2.399um.tifxyz \
    $S/segments/20260206000000-w042_2026020613/mesh/20260206000000-on-20260102150214-2.399um.tifxyz -o addresses
```

In a numbered scroll every place on the papyrus has an address: its turn, and how far round that turn it is. `detour-where` finds the address of any tifxyz surface in the voxels of the same scan, whoever traced it: a patch from VC3D, a published layer, a sheet from `detour`. This command asks about two published layers of PHerc. 0139.

```
20260108000000-w041_2026010816: 37.7 cm2, 35% of it at heights that were numbered. Of that part
    60% on one sheet, turn 46.72 to 47.82
    35% elsewhere, mostly 1 turn further out. It leaves the sheet near 17902, 10584, 14440
    5% with no turn near
    89% the same papyrus as 20260206000000-w042_2026020613
20260206000000-w042_2026020613: 36.1 cm2, 36% of it at heights that were numbered. Of that part
    51% on one sheet, turn 46.73 to 47.79
    45% elsewhere, mostly 1 turn further out. It leaves the sheet near 17476, 10207, 16462
    4% with no turn near
    92% the same papyrus as 20260108000000-w041_2026010816
```

- **Which turns.** Turn 46.72 is on `t046`, 72% of the way out to `t047`. A piece may go round the scroll many times.
- **Where it leaves its sheet.** A piece that stays on one sheet comes one turn further each time it has gone round. Where that breaks, the piece has slid onto another sheet, or DETOUR has miscounted, and that is the place to look at.
- **The same papyrus twice.** These two layers are almost the same papyrus, and w045 and w046 are to about 80%. Of the other neighbours among the 37 published layers none share more than about a third.

`addresses/where.csv` holds the same for every piece, and `addresses/abs_winding.json` holds points on the pieces with their absolute winding numbers. So the spiral fitter can take patches of any origin and know the turn of each one. `--at 11352 16563 15285` says on which turn a single point of the scan lies.

### What nobody has traced yet

```bash
detour-where strip --published --missing -o addresses
```

`--published` takes every surface of this scroll that the scroll team's catalog lists in the voxels of the same scan. `--missing` turns the question round: which papyrus lies on none of the pieces? For PHerc. 0139 the command reads the 37 published layers and ends with

```
Missing: 619.4 of 1050.1 cm2 lie on none of these pieces
    none lies on turns 6 to 26, 68 to 123
    turn 65.19 to 68.05: 38.5 cm2, beside 20250223000000-w059_2025022312, 20260210000000-w058_2026021020
    turn 50.39 to 52.76: 15.7 cm2, beside 20260206000001-w047_2026020613, 20260325000000-w046_20260325, 20260126000000-w045_2026012619, 20260115000000-w044_2026011522 and 1 more
    turn 26.96 to 29.01: 15.3 cm2, beside 20260311000000-w023_202603112281
    turn 47.09 to 47.51: 1.5 cm2, beside 20260108000000-w041_2026010816, 20260206000000-w042_2026020613, 20260112000000-w043_2026011217, 20250831000000-w040_2025083102
    turn 46.09 to 46.39: 1.5 cm2, beside 20250831000000-w040_2025083102, 20260108000000-w041_2026010816, 20260206000000-w042_2026020613, 20260302000000-w039_2026030210
    9 smaller gaps
```

- **`addresses/missing/`** holds the papyrus of the gaps, one surface for every turn that has one, cut out of the turns of `strip` and reaching 2 mm onto the pieces beside it, ready for [`detour-read`](#read-the-ink).
- **`addresses/missing.csv`** says for every turn how much of it is missing, from where to where, which pieces cover the rest, and which surface holds the missing part. For a turn that no piece touches that is the turn itself, in `strip/turns/`.

The gap of 15.7 cm² beside w047 and w046 is part of a larger one. (The judge that never saw this scroll finds the same gap, with 14.0 cm².) Counted over the whole 5.7 cm that the published layers are high, the turn that runs through it has 44.9 cm² of papyrus, and 29.4 cm² of it lie in no published layer. The picture at the top shows what [`detour-read`](#read-the-ink) finds there: a column of about eleven lines, the margin on its left, and beyond that the ends of the lines of another column. In all, 377 cm² are missing between the first and the last published layer. Three checks:

- **Does a model read DETOUR's surface as it reads a published one?** On a place that w046 has too, the scroll team's [ink model for 2.4 µm scans](https://huggingface.co/scrollprize/ink_canonical_2um) gives the letters of the team's own ink picture of w046: the two have a correlation of 0.92 and say the same on 95% of the pixels. Round the column, where published layers do cover this turn, the two open models agree with the team's ink pictures as well as they do on a published turn, with 0.69 against 0.72.
- **Is it really in no layer?** If a layer counts as having this papyrus from 150 µm away instead of 56 µm, 28.6 cm² are still missing.
- **Is the writing really new?** We cut the column into 32 pieces of 15 by 11 mm and searched for each of them in the ink pictures of all 37 published layers. The pieces of a copy would turn up side by side in one layer. No two of these do. To test the search we did the same with 19 pieces of a published turn beside it, and 17 of them were found at their right place.

Name your own pieces as well, `detour-where strip my_patches --published --missing -o addresses`, and the answer is what is left after them: where to trace next.

## Lay turns flat for the ink models

`detour-read` needs no flat layers. For other ink models, or to look at the papyrus layer by layer:

```bash
detour-layers strip/turns/t058 strip/turns/t059 --scan $S/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr -o flat
```

This writes `flat/t058.zarr` and so on: 21 layers, one pixel apart, at the level of the scan nearest to 9.6 µm, in the layer order of the published flat volumes. The public ink models read them as they are. For the 2.4 µm models add `--um 2.4 --layers 64`. It takes any tifxyz surface in the scan's voxels, also a published one.

## Read the ink

```bash
pip install ".[read]"
detour-read strip/turns/t052 --scan $S/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr -o ink
```

This reads the turn with the gap in it. `detour-read` takes any tifxyz surfaces in the scan's voxels, or whole folders of them, such as `strip/turns` and `addresses/missing`.

| In the output folder | What it holds |
|---|---|
| `t052.jpg` | the writing as a picture: ink in black on the papyrus as the scan shows it, white where there is none |
| `t052.tif` | how likely every pixel is ink, from 0 to 255, in the pixels that `detour-layers` writes (9.6 µm) |
| `read.csv` | the size of every surface, its area of papyrus, and how much of it is ink |

The models look through 17 layers of papyrus at a time. `detour-read` lays these flat in memory, window by window, and writes only the pictures, while the flat layers of the example's 18 mm of scroll would fill about 19 GB. A turn of 75 by 18 mm takes 4 to 6 minutes on four CPU cores. A run that was stopped goes on where it was. PyTorch takes a graphics card if there is one, but we have not been able to try that.

| Option | What it does |
|---|---|
| `--model` | `argus-v3` by ruiconte (the default), `reader-v4` by Domenico Russo, or a weights file of the same kind. Several with commas between them give the mean of what they see. The two named ones are open models (MIT License) for scans of 8.6 to 9.6 µm, and are downloaded and checked when they are first used |
| `--step` | pixels from window to window (256). Fewer are slower and a little better |
| `--reverse` | reads the sheet from its other side |
| `--z0`, `--z1`, `--um`, `--voxel-um`, `--workers` | the heights to read, the pixel size, the scan's voxel size if its name does not hold it, and threads |
| `--device` | where PyTorch works, such as `cuda` or `cpu` |

- **It gives the answer of the scroll team's own ink program.** We ran both on the same 1.1 cm² with Reader V4: 95% of the pixels differ by at most 1 of 255, and none by more than 8.
- **On a published turn it finds the published writing.** This is the turn beside the gap, held against the team's own ink picture, which comes from a model for 2.4 µm scans:

  | | Correlation | Best overlap (F1) |
  |---|---|---|
  | Argus V3 | 0.69 | 0.67 |
  | Reader V4 | 0.68 | 0.63 |
  | **both, `--model argus-v3,reader-v4`**, in twice the time | **0.72** | **0.68** |

- **A dark stroke is not yet a letter.** The models also mark cracks and dirt now and then, and they have learned from published layers of PHerc. 0139, though not from the papyrus in the gap. What is written there a papyrologist has to say.

## Find the axis alone

```bash
detour-axis $S/representations/predictions/surfaces/20260102150214-surface-20260203205514-surface-recto-2um-ps192-L0-th0.5.zarr \
    --scan $S/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr -o umbilicus.json
```

This writes the axis of PHerc. 0139 in the format of the official umbilicus files, in voxels of the scan, for any tool that asks for one: the spiral fitter, the winding models, VC3D. It takes up to three minutes per scroll.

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
    --z0 60500 --z1 64540 --judge judges/without_paris4.npz -o paris4
```

The hand-checked sheet is the folder `verified_patches/0000_top_band` of the [spiral dataset of this scroll](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/?prefix=PHercParis4/representations/spiral/20260411134726-spiral-dataset-20261019084150/), and the official turn numbers are its folder `winding_inference`. Download both, and score:

```bash
SHEET="--axis $P/representations/umbilicus/20260411134726-umbilicus-20260524235033.json --sheet 0000_top_band --scale 4 --voxel-um 2.4 --z0 60532 --z1 64430"
python benchmarks/known_windings.py paris4/windings winding_inference $SHEET
python benchmarks/known_turns.py paris4/turns $SHEET
```

For PHerc. 0139 add `--judge judges/without_pherc0139.npz` to the command [above](#count-the-turns-of-a-scroll). That judge has learned from the 48-turn sheet of PHerc. Paris 4 alone. The judge that comes with DETOUR has learned from both scrolls. Then see where the 37 published layers lie, in about three minutes and with a download of 0.8 GB:

```bash
detour-where strip $(cat benchmarks/pherc0139_layers.txt) -o layers
```

The axes are compared by [`benchmarks/known_axis.py`](benchmarks/known_axis.py), which takes a surface prediction, its scan and any number of umbilicus files.

## Limits

- All commands can only follow what the surface prediction shows. `detour-roll` fills holes up to about 3 mm high or an eighteenth of a turn wide, by letting the sheet settle between its neighbours. On the hand-checked sheet 73% of the filled points lie within 56 µm of the right place and 92% within 140 µm, against 97% and 99% of the seen ones. Every filled point is marked and gets no turn number. Larger holes stay holes, and a sheet that the prediction misses for a long way costs `detour-roll` a turn there.
- DETOUR takes one axis per height. PHerc. 0268 has two cores side by side, about 22 mm apart, and the axis of PHerc. 0800 doubles back near one end (both found by Aleksei Drobkov). There the turns round the second core are counted wrong. In the frayed first and last centimetre of a scroll the axis that DETOUR finds can be 5 to 15 mm off.
- The axis has to lie inside the innermost turn. If it does not, the turns between it and the true core are counted wrong.
- The barcode compares heights with each other. If all heights make the same mistake at the same place, it confirms the mistake.
- The ends of a scroll, where the sheets break up, and its charred outermost turns come out in small pieces.
- The self-check of `detour` catches many bad starts, not all of them, and a neighbour can confirm a wrong point if both are wrong together.
- Two traces that agree prove little. On PHerc. MAN B, traces of the same place from different starts agreed even where both were on the wrong layer, because they read the same prediction.
- `detour-join` does not repair a trace that changed sheet inside its block; it carries the mistake along.

## Tests

```bash
pip install -e ".[test]" && pytest
```
