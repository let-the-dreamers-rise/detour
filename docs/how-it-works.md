# How DETOUR counts the turns

1. **Axis.** Unless an axis is given, DETOUR [finds it](results.md#the-axis-without-hand-marks) as the warmest place of the evenly heated roll, in one cross-section every 5 mm. Where the core runs more to the side than upwards it looks closer, down to every 0.6 mm.
2. **Rays that bend.** A crushed roll is not round, and a straight ray from its axis runs along some sheets instead of across them. DETOUR treats the scan as something that conducts heat well along the papyrus and badly from sheet to sheet, keeps the core cold and the outside warm, and sends 1,440 rays from the core outwards so that they cross the lines of equal heat. They meet the sheets squarely, in folds too. They are drawn in a cross-section every 1.2 mm, and closer together where the axis runs fast to the side.

   ![A cross-section of PHerc. 0125 with straight rays from its axis, and with DETOUR's rays](rays.jpg)

3. **Lines.** Each place where a ray meets the surface prediction is a line. The rays also say how far out a sheet should be on the next ray and on the next height, and lines are linked where they are found there. Linked lines form small patches.
4. **Judge.** Between two lines that follow each other lies one turn, or none (one sheet that has split), or two (a sheet that the prediction missed). A small model of boosted trees reads the gap, the amount of papyrus and what lies around the place, and gives each answer its odds.
5. **Direction.** [Which way the papyrus winds](results.md#which-way-the-papyrus-winds) comes from the team's catalog, and from the sheets that can be followed once round.
6. **Count.** One exact optimisation gives every patch in the scroll its turn, at all heights together, so that the numbers fit the odds and break the fewest links. No place is numbered before another, so a mistake is not simply handed on from one height to the next. But all heights pull at each other, and [a crushed one can pull a good one off by a turn](results.md#where-it-still-fails).
7. **Barcode.** Every place along the strip has its own amount of papyrus and its own brightness, and keeps them over the whole height of the scroll. Where one height has lost a turn, its barcode no longer lines up with the others. That goes into the count as a weak hint. After the count it is used once more, as a check: a place is confirmed if other heights show the same papyrus under its number, and as many turns between its neighbours. A run of less than about 20 mm is one slab, which has nothing to be compared with, so there nothing is confirmed.
8. **Doubts.** At the end DETOUR looks for what the count says against itself: heights at which the roll begins with another turn, rows of points from one to the next of which most sheets change their number, and turns whose barcode is that of other turns at most other heights. It [names these places](commands.md#count-the-turns-of-a-scroll). No answer key is needed for that, so it works on scrolls that nobody has opened.

## What is new in it

Counting turns is not new. The official pipeline has neural winding models and a spiral fitter, windcon has fitted PHerc. 0332 with them and no hand marks, and people here have published solvers for turn numbers: winding-field, HercUnwrap, lattice-unroll, winding-sync and `vc_tifxyz_winding`. As far as we know, no other tool does these six things:

- **It says what is missing.** Once every turn has its number, DETOUR can lay all published pieces of a scroll on them and hand over what is left, as surfaces that an ink model can read.
- **It puts every reading of a scroll in its place** on one strip of text. There it finds the columns of writing, and since a scribe writes them evenly, their row checks the count.
- **It counts along rays that bend.** winding-field and the official flattening code solve a smooth field over the scroll as well, and take the turns from the field. DETOUR uses its field only to aim the rays. The turns are counted on the sheets that the rays cross.
- **It counts every line of the surface prediction at once.** lattice-unroll and winding-sync also solve for whole turn numbers in one optimisation. DETOUR does it for 30.5 million lines in 965 thousand patches at a time (PHerc. 0125), on four CPU cores, and lets every pair of lines be none, one or two turns apart at a learned price.
- **It checks the count with a barcode.** The same turn has the same pattern of papyrus at every height, so heights can test each other, with no marks and no second model.
- **It finds the axis with heat.** Other ways to find it exist: `vc_gen_umbilicus`, improved by Jude Wallis, follows the scan's normal grids, and in James Darby's Umbilicus Maker a person clicks it. DETOUR's needs no data but the surface prediction, and works on rolls that are pressed flat or broken open.

The barcode has also shown [where a closed roll was glued together from sheets](results.md#the-sheets-it-was-glued-from): where two sheets overlap there is more papyrus, at every height. In PHerc. 0139 these joins are typically 16.9 cm apart, and out to turn 56 they lie on the same turns at every height of the scroll. [`benchmarks/joins.py`](../benchmarks/joins.py) finds them in any count that `detour-roll` wrote. It is a test, not a command of DETOUR yet.

## Limits

- All commands can only follow what the surface prediction shows. `detour-roll` fills holes up to about 3 mm high or an eighteenth of a turn wide, by letting the sheet settle between its neighbours. On the hand-checked sheet 73% of the filled points lie within 56 µm of the right place and 92% within 140 µm, against 97% and 99% of the seen ones. Every filled point is marked and gets no turn number. Larger holes stay holes, and a sheet that the prediction misses for a long way costs `detour-roll` a turn there.
- DETOUR takes one axis per height. PHerc. 0268 has two cores side by side, about 22 mm apart, and the axis of PHerc. 0800 doubles back near one end (both found by Aleksei Drobkov). There the turns round the second core are counted wrong. In the frayed first and last centimetre of a scroll the axis that DETOUR finds can be 5 to 15 mm off.
- The axis has to lie inside the innermost turn. If it does not, the turns between it and the true core are counted wrong.
- The barcode compares heights with each other. If all heights make the same mistake at the same place, it confirms the mistake.
- The ends of a scroll, where the sheets break up, and its charred outermost turns come out in small pieces.
- The self-check of `detour` catches many bad starts, not all of them, and a neighbour can confirm a wrong point if both are wrong together.
- Two traces that agree prove little. On PHerc. MAN B, traces of the same place from different starts agreed even where both were on the wrong layer, because they read the same prediction.
- `detour-join` does not repair a trace that changed sheet inside its block; it carries the mistake along.
