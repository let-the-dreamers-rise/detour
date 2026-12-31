# The commands

## Count the turns of a scroll

```bash
detour-roll PHerc0139 --z0 11900 --z1 19600 -o strip
```

This numbers 18 mm of the height of PHerc. 0139, in about 10 minutes on four CPU cores. Leave out `--z0` and `--z1` for the whole scroll. A run that was stopped goes on where it was, also in the middle of its longest steps, the counts, which say every five minutes how far they are.

DETOUR works from two files, the CT scan of a scroll and the surface prediction made from it, and looks them up in the scroll team's catalog. That has both for 36 scrolls, and a name it does not know is answered with the whole list. Where a scroll has several, DETOUR takes a `recto-2um` prediction if there is one, and otherwise the one from the finest scan. It says at the start which files it took. For any others give their paths or web addresses, `detour-roll PREDICTION --scan SCAN -o strip`.

| In the output folder | What it holds |
|---|---|
| `turns/t000`, `t001`, … | one surface for every turn, from the inside out (tifxyz, opens in VC3D). `filled.tif` marks the points where the prediction shows nothing and DETOUR filled a hole |
| `strip/` | the whole scroll as one surface, outermost turn on the left |
| `cuts/` | a picture for every 19 mm of the height, a cut through the roll on the CT scan: every turn in its colour, every tenth with its number, and fainter where a hole was filled. The quickest way to see where the count follows the papyrus and where it doesn't |
| `turns.csv` | area, filled area, covered share and radius of every turn, and the area whose number other heights confirm |
| `roll.json` | what was read, the areas, the largest piece without a gap, and for every 19 mm of the height how well its count fits the evidence, which turns are its innermost and its outermost, what share of its points keep their number in the next row, and with `--fibres` what share of the fibres' ties the count breaks (`fibres_parted`). `mended` says what the command put right by itself: how well the heights agreed before and after, what the count pays for torn sheets, and which turns got another number where. `torn_apart` holds the heights where most points don't keep their number, and `at_odds` the turns that look like other turns at most of the other heights |
| `windings/`, `abs_winding.json`, `outer_shell/`, `umbilicus.json`, `spiral-inputs.json`, `spiral-settings.json` | what the [spiral fitter](#start-the-official-spiral-fitter-on-a-new-scroll) asks for |

Turn 0 is the innermost one that was found, so the numbers differ from another count of the same scroll by a constant.

Where sheets are pressed together a count can lose a turn. A turn keeps its amount of papyrus and its brightness from the top of the scroll to the bottom, so the other heights can show which one is missing. From about 29 mm of height on the command compares all heights once the count is done. Where most of them show that a group of turns should have another number, and the sheets are torn clearly less with it, these turns get it. Then the command says how much of the papyrus has changed, and names the largest places. Far outside the heights can look too different to be compared, and there it changes little. In PHerc. 0139 that begins at turn 68. [How well this works](results.md#how-well-detour-mends-its-own-count)

At the end the command says by itself where its numbers still don't fit together. It asks three questions that need no answer key:

- **Does the roll begin with the same turn at every height?** A scroll has one inner end, which runs along its whole height. Where the innermost turn has another number, by more than a torn edge would explain, that height was numbered wrong as a whole. The command names it, and says by how much its numbers are probably off.
- **Does a sheet keep its number on its way up?** The next row of points lies 75 µm higher, and there every sheet is still where it was. In the counts that agree with published surfaces, at least 88% of the points in every row find their own number again right above them. Where fewer than half do, the rows are torn apart, and the command names these heights. A turn may have another number on either side of them.
- **Does a turn look the same at every height?** The command compares every 9.6 mm of the height with all the others. Where a group of turns looks like other turns at most other heights, it names them, and says by how much their numbers are probably off. It needs three such parts, so about 29 mm of a scroll. It misses mistakes that stay within a part of the circle, and further out than turn 67 or so it can be wrong itself. [How well it finds mistakes](results.md#how-well-detour-finds-its-own-mistakes)

A mistake that goes through all heights alike breaks none of these rules. So if the command says nothing, that is a good sign and no proof.

| Option | What it does |
|---|---|
| `--z0`, `--z1` | the heights to number, in voxels of the scan |
| `--mm 5` | numbers 5 mm in the middle of the roll. That is the quickest look at a scroll |
| `--scan` | the CT scan, where the prediction is given as a file and not by the scroll's name |
| `--axis` | an umbilicus file to use instead of the axis that the command finds |
| `--winds in` or `out` | whether the papyrus runs inwards or outwards as the angle round the axis grows. Needed only if the command says that neither the team's catalog nor the sheets can tell |
| `--straight` | sends straight rays out from the axis. That is faster, and as good on a roll that was never crushed |
| `--no-mend` | leaves the count as it is where the heights disagree, and only says so |
| `--fibres` | also follows the papyrus fibres, in the scroll team's map of them. A fibre lies in one sheet, so it ties the pieces of that sheet together, over holes and tears too. There are such maps for PHerc. 0139, 0332, 1299 and 1451, PHerc. MAN B and PHerc. Paris 4. It loads 2 to 3 GB more for every 19 mm of the height. [What it brings, and where it doesn't](results.md#what-we-took-over-from-these-tools) |
| `--fibre-map MAP` | the same with another map of the fibres: its `.lasagna.json` file, or the address of one |
| `--voxel-um` | the voxel size, for a scan whose name does not hold it |
| `--judge` | another judge |
| `--workers` | threads |

## Load a scroll that is numbered already

```bash
detour-get PHerc0139 -o whole
```

Counting the turns of a whole scroll takes hours. Its numbers fit into a few files, so nobody has to count it twice. There are two:

| Name | What it is | To load |
|---|---|---|
| `PHerc0139` | the scroll with the 37 published layers, from its upper edge to its lower one: 111 turns over 17.3 cm of height, 10,332 cm² of papyrus. [How sure the numbers are](results.md#the-whole-scroll-from-edge-to-edge) | 125 MB |
| `PHerc0211` | a sealed scroll of the 2027 Grand Prize: 110 turns over 15.6 of its 17 cm of height, 8,506 cm². [Nobody can check these numbers yet](results.md#pherc-0211-nearly-the-whole-scroll) | 98 MB |

`detour-get` without a name lists them, with what is known about their numbers.

The folder is like one that `detour-roll` wrote, and the other commands take it. On which turns do your own pieces of this scroll lie, and which papyrus do they leave out? And what does an ink model see on turn 64, which is in none of the published layers? Reading all of that turn would take four CPU cores about an hour, so this reads 14 mm of its height:

```bash
detour-where whole my_patches --published --missing -o addresses
detour-read whole/turns/t064 --z0 20000 --z1 26000 -o ink
```

- **What comes along.** Every turn as a surface, `turns.csv`, `roll.json`, `umbilicus.json`, `spiral-inputs.json` and `abs_winding.json`, as [above](#count-the-turns-of-a-scroll), and `README.txt` with a note on how far the numbers can be trusted. The cuts, the strip and the fitter's largest input, `windings/`, stay behind. Whoever wants to start the spiral fitter runs `detour-roll`.
- **How exact it is.** Of most turns only every other row and column of points is loaded, each place rounded to half a voxel, and `detour-get` puts the points between in again, on a curve through their neighbours. In PHerc. 0139 half of all points come back within 1 µm of their place and 95% within 13 µm, and in PHerc. 0211, whose scan is coarser, within 3 and 30 µm. The turns lie 0.22 and 0.34 mm apart on average. About 2% and 4% of the points, all at the edges of holes, get lost. Held against the papyrus that people have traced in PHerc. 0139, the loaded turns do as well as those that were packed: 67.7% of it lies on the right turn, and it was 67.8%. The packed turns of that scroll come from version 0.3.1, which [smoothed them more than DETOUR does now](results.md#against-the-raw-scan-itself).
- **Without DETOUR.** The [zip files](https://let-the-dreamers-rise.github.io/detour/data/index.json) hold ordinary tifxyz surfaces, one point every 0.15 mm. The official import takes all of them as they are.

A run that was stopped goes on where it was. `--site` loads from another address, or from a folder on your computer.

### Pass a numbered scroll on

```bash
detour-give strip -o scrolls --note "From z 11900 to 19600, counted with DETOUR 0.3.0. Not held against any published layer yet."
```

This packs a scroll that you have numbered into zip files of at most 45 MB, and lists it in `scrolls/index.json`. Put the folder on the web as it is, for example on GitHub Pages, and everybody can load the scroll with `detour-get NAME --site https://...`. More scrolls packed into the same folder join the list. What you say with `--note` is shown to everybody who loads it, so say there how far the numbers can be trusted. No path of your computer goes along.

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
S=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139
detour-where strip $S/segments/20260108000000-w041_2026010816/mesh/20260108000000-on-20260102150214-2.399um.tifxyz \
    $S/segments/20260206000000-w042_2026020613/mesh/20260206000000-on-20260102150214-2.399um.tifxyz -o addresses
```

In a numbered scroll every place on the papyrus has an address: its turn, and how far round that turn it is. `detour-where` finds the address of any tifxyz surface in the voxels of the same scan, whoever traced it: a patch from VC3D, a published layer, a sheet from `detour`. This command asks about two published layers of PHerc. 0139.

```
20260108000000-w041_2026010816: 37.7 cm2, 35% of it at heights that were numbered. Of that part
    60% on one sheet, turn 41.72 to 42.81
    35% elsewhere, mostly 1 turn further out. It leaves the sheet near 8757, 13430, 14347
    5% with no turn near
    89% the same papyrus as 20260206000000-w042_2026020613
20260206000000-w042_2026020613: 36.1 cm2, 36% of it at heights that were numbered. Of that part
    51% on one sheet, turn 41.73 to 42.79
    45% elsewhere, mostly 1 turn further out. It leaves the sheet near 17759, 10310, 16462
    4% with no turn near
    91% the same papyrus as 20260108000000-w041_2026010816
```

- **Which turns.** Turn 41.72 is on `t041`, 72% of the way out to `t042`. A piece may go round the scroll many times.
- **Where it leaves its sheet.** A piece that stays on one sheet comes one turn further each time it has gone round. Where that breaks, the piece has slid onto another sheet, or DETOUR has miscounted, and that is the place to look at.
- **The same papyrus twice.** These two layers are almost the same papyrus, and w045 and w046 are to about 80%. Of the other neighbours among the 37 published layers none share more than about a third.

`addresses/where.csv` holds the same for every piece, and `addresses/abs_winding.json` holds points on the pieces with their absolute winding numbers. So the spiral fitter can take patches of any origin and know the turn of each one. `--at 11352 16563 15285` says on which turn a single point of the scan lies.

## What the published pieces leave out

```bash
detour-where strip --published --missing -o addresses
```

`--published` takes every surface of this scroll that the scroll team's catalog lists in the voxels of the same scan. `--missing` turns the question round: which papyrus lies on none of the pieces? For PHerc. 0139 the command reads the 37 published layers and ends with

```
Missing: 616.6 of 1044.7 cm2 lie on none of these pieces
    none lies on turns 1 to 21, 64 to 118
    turn 60.19 to 64.04: 52.1 cm2, beside 20250223000000-w059_2025022312, 20260210000000-w058_2026021020
    turn 45.39 to 47.76: 15.8 cm2, beside 20260206000001-w047_2026020613, 20260325000000-w046_20260325, 20260126000000-w045_2026012619, 20260115000000-w044_2026011522 and 1 more
    turn 21.97 to 23.99: 15.2 cm2, beside 20260311000000-w023_202603112281
    turn 42.10 to 42.52: 1.5 cm2, beside 20260108000000-w041_2026010816, 20260206000000-w042_2026020613, 20260112000000-w043_2026011217, 20250831000000-w040_2025083102
    turn 41.08 to 41.40: 1.4 cm2, beside 20250831000000-w040_2025083102, 20260108000000-w041_2026010816, 20260206000000-w042_2026020613, 20260302000000-w039_2026030210
    9 smaller gaps
```

- **`addresses/missing/`** holds the papyrus of the gaps, one surface for every turn that has one, cut out of the turns of `strip`, reaching 2 mm onto the pieces beside it, and [laid flat](#lay-surfaces-flat-true-to-size), ready for [`detour-read`](#read-the-ink).
- **`addresses/missing.csv`** says for every turn how much of it is missing, from where to where, which pieces cover the rest, and which surface holds the missing part. For a turn that no piece touches that is the turn itself, in `strip/turns/`.

The gap of 15.8 cm² beside w047 and w046 is part of a larger one, with [a whole column of writing on it](results.md#papyrus-that-no-published-layer-has).

Name your own pieces as well, `detour-where strip my_patches --published --missing -o addresses`, and the answer is what is left after them: where to trace next.

## Lay surfaces flat, true to size

```bash
detour-flat strip/turns -o flat
```

Papyrus doesn't stretch, but the grid of a surface may. Where a sheet runs aslant or bends, the points of a turn lie further apart in one place and closer together in another. Drawn on that grid, a letter comes out too wide or too narrow. `detour-flat` finds a new grid with even steps along the papyrus, and writes every surface on it, under its own name and in its true shape. It takes any tifxyz surface, whoever traced it, and says how much of it is true to size:

```
t053: 97% of it within 5% of its true size, 4% before
```

A turn of 75 by 57 mm takes about 5 seconds on one CPU core.

- **How.** The surface becomes a net of small triangles. The net is laid into the plane so that every triangle keeps its shape and size as well as its neighbours let it. This is a known method, "as rigid as possible" (Liu and others 2008), and VC3D has flattening tools of its own.
- **Tears.** A place that cannot be laid flat is torn, or has slipped to another sheet. DETOUR lets such places count for less and less, so the sound papyrus beside them keeps its size.
- **When you need it.** `detour-where --missing` and `detour-book` lay their surfaces flat by themselves. The turns in `strip/turns` stay as they were counted, because they join without a seam: the last column of points of one turn is the first of the next. An ink model reads a flat surface [a little better](results.md#flat-and-true-to-size).

## Set surfaces onto their papyrus

```bash
detour-snap strip/turns -o set
```

However a surface was made, by hand or by a program, it waves to and fro beside its sheet by a few hundredths of a millimetre. The scan itself shows where the sheet lies: the side that was written on is an edge, with air in front of it and papyrus behind it. `detour-snap` looks for that edge beside every place of a surface, or for the one at the back where the scan shows that one better. Then it moves the surface along its normals until it keeps one distance from the edge, the one that it has on the whole already. It takes any tifxyz surface that lies in the voxels of its scan, whoever made it, and writes it under its own name, on the same grid of points:

```
w050: strayed by 12 µm from its papyrus, 89% of which has a clear edge; 95% of it moved by less than 24 µm
```

- **What it brings.** PHerc. 0139 has two scans. We set surfaces in one of them and measured them in the other. There the 37 published layers, which people made by hand, stray by 18.5 µm from their papyrus before and by 8.0 µm after, and other tools' surfaces come out as exact. [The test](results.md#surfaces-set-onto-their-papyrus). Ink reads the same on them, not better: an ink model looks at 0.2 mm of depth at once. What works layer by layer gains more.
- **Where the scan shows no edge,** because two sheets touch or the papyrus is worn, a surface moves as its surroundings do, or stays where it is. If less than a tenth of it has a clear edge, it stays as it was, and the command says so.
- **What it does not do.** It moves nothing by more than 56 µm, so it can't bring a surface from the wrong sheet to the right one. It knows nothing of turn numbers either. A surface that runs through air or cuts across to the next sheet still does.
- **Cost.** It needs no graphics card. It reads the scan at 19 µm, and surfaces that lie side by side share what they load: a piece 5 mm high of each of the 37 published layers, 0.9 GB of the scan in all, takes a minute and a half on four cores. `--um 9.6` reads it twice as fine. That is eight times as much to load, and on PHerc. 0139 it made the surfaces only about 1 µm more exact.
- **How to go on.** Give the folder `set` to `detour-read`, `detour-layers` or `detour-flat`. For the commands that take the whole folder `strip`, put the set turns in the place of `strip/turns`.
- **The scroll team's own tool.** VC3D can refine a surface too, with a program named `vc_objrefine`. It moves every point by itself, by what a small patch of the scan in front of it looks like. [We measured both](results.md#surfaces-set-onto-their-papyrus) on the same pieces of the published layers: `vc_objrefine` brought 22.4 µm down to 14.6, and `detour-snap` to 7.2.

## Layers for other ink models

`detour-read` needs no layers. For other ink models, or to look at the papyrus layer by layer:

```bash
detour-layers strip/turns/t053 strip/turns/t054 -o layers
```

This writes `layers/t053.zarr` and so on: 21 layers, one pixel apart, at the level of the scan nearest to 9.6 µm, in the layer order of the published flat volumes. The public ink models read them as they are. For the 2.4 µm models add `--um 2.4 --layers 64`. It takes any tifxyz surface in the scan's voxels, also a published one. The scan is the one that the surfaces themselves name. `--scan` gives it for surfaces that name none.

## Read the ink

```bash
pip install ".[read]"
detour-read strip/turns/t047 -o ink
```

This reads the turn with the gap in it. `detour-read` takes any tifxyz surfaces in the scan's voxels, or whole folders of them, such as `strip/turns` and `addresses/missing`, and finds their scan as `detour-layers` does.

| In the output folder | What it holds |
|---|---|
| `t047.jpg` | the writing as a picture: ink in black on the papyrus as the scan shows it, white where there is none. Below it a bar of 1 cm and the names of the scroll and the surface |
| `t047.tif` | how likely every pixel is ink, from 0 to 255, in the pixels that `detour-layers` writes (9.6 µm) |
| `read.csv` | the size of every surface, its area of papyrus, and how much of it is ink |

The models look through 17 layers of papyrus at a time. `detour-read` lays these flat in memory, window by window, and writes only the pictures, while the flat layers of the example's 18 mm of scroll would fill about 19 GB. It downloads only the parts of the scan beside the surface, but these add up: 10 GB for a column of 76 by 57 mm in the 2.4 µm scan of PHerc. 0139. That column and its three neighbours together take 13 GB, since they lie side by side in the roll, so give neighbours together. A turn of 75 by 18 mm takes 4 to 6 minutes on four CPU cores. A run that was stopped goes on where it was. PyTorch takes a graphics card if there is one, but we have not been able to try that.

| Option | What it does |
|---|---|
| `--model` | `argus-v3` by ruiconte (the default), `reader-v4` by Domenico Russo, or a weights file of the same kind. Several with commas between them give the mean of what they see. The two named ones are open models (MIT License) for scans of 8.6 to 9.6 µm, and are downloaded and checked when they are first used |
| `--step` | pixels from window to window (256). Fewer are slower and a little better |
| `--reverse` | reads the sheet from its other side |
| `--z0`, `--z1` | the heights to read, in voxels of the scan. `t047.tif` keeps the shape of the whole surface and is 0 outside these heights, so `detour-book` takes it too |
| `--um`, `--voxel-um`, `--workers` | the pixel size, the scan's voxel size if its name does not hold it, and threads |
| `--device` | where PyTorch works, such as `cuda` or `cpu` |

- **It gives the answer of the scroll team's own ink program.** We ran both on the same 1.1 cm² with Reader V4: 95% of the pixels differ by at most 1 of 255, and none by more than 8.
- **On a published turn it finds the published writing.** This is the turn beside the gap, held against the team's own ink picture, which comes from a model for 2.4 µm scans:

  | | Correlation | Best overlap (F1) |
  |---|---|---|
  | Argus V3 | 0.69 | 0.67 |
  | Reader V4 | 0.68 | 0.63 |
  | **both, `--model argus-v3,reader-v4`**, in twice the time | **0.72** | **0.68** |

- **A dark stroke is not yet a letter.** The models also mark cracks and dirt now and then, and they have learned from published layers of PHerc. 0139, though not from the papyrus in the gap. What is written there a papyrologist has to say.

## Make the scroll a book

```bash
detour-book strip --published --read addresses/missing ink -o book
```

A scroll was written in columns, side by side along one sheet. So its columns are the pages of a book. `detour-book` puts everything that was read of a scroll in its place on the numbered turns, finds the columns, and writes them as a PDF, one page per column, in the order in which they were written.

`--published` takes the ink pictures that the scroll team has published of this scroll, with their surfaces. `--read` takes what `detour-read` has read: the folder with the surfaces, and the folder with their pictures. It may be given several times. A piece may lie across many turns, slide from one to another, or lie on papyrus that another piece has too: every pixel goes to the turn it lies on, a published reading before one of your own.

| In the output folder | What it holds |
|---|---|
| `book.pdf` | first the whole strip in rows, with the number of every column above it, then the columns, one on a page, 56 µm a pixel |
| `index.html` | [the whole strip in your browser](#walk-along-it-in-your-browser), with the place of every letter in the scan. Its pictures are in the folder `browser` |
| `pages/column_01.tifxyz`, … | the surface of every column, [flat and true to size](#lay-surfaces-flat-true-to-size) |
| `pages/column_01.jpg`, … | the column as a picture, on the same grid with four pixels from point to point (19 µm a pixel), and below it a bar of 1 cm and the name of the scroll. There is none for a column of which less than 2% was read |
| `banner.jpg` | the whole strip in one long picture, with the number of every column above it |
| `columns.csv` | from which turn to which every column runs, how wide it is, how much of its papyrus was read on published surfaces, on others only, or not at all, and how much of its surface is true to size |
| `readings.csv` | every reading, the turns it lies on, and how much the book takes from it |
| `turns/t047.tif`, … | the ink on every turn: 0 where nothing was read, and from 1 to 255 how likely it is ink |
| `turns/t047-reading.tif`, … | whose reading every pixel is: 0 where there is no papyrus, 1 where no reading covers it, and from 2 on the number in `readings.csv` |

On the pages published readings lie on beige, your own on blue, and papyrus that is not read yet is grey.

- **How it finds the columns.** Where the ink begins after a blank strip from top to bottom, a column may begin. DETOUR looks for the distance at which such places follow each other most evenly along the strip, and for the most even row of them. A column that has not been read gets its place from its neighbours, and its number stands in thin type.
- **If there is no such rhythm,** the command says so and gives every turn a page, `pages/turn_47.tifxyz` and so on. It also cuts the strip into short pieces and joins them in random order, 40 times. If one of these has as even a row as the real strip, the row could be chance, and counts as none.

| Option | What it does |
|---|---|
| `--papyrus` | shows the papyrus itself under the ink in the browser, and on the rolled scroll what the scan shows at that height. This reads the scan: about 250 MB and two minutes for 5.7 cm of PHerc. 0139 |
| `--open 25` | the column at which the browser opens. Without it, the one of which most has been read |
| `--note "…"` | a line about this scroll for the first page of the book and for *About this page* in the browser. It may be given several times |
| `--near` | how far from a turn a surface may lie and still count as lying on it (56 µm) |

### The form that the Grand Prize asks for

The [2027 Grand Prize](https://scrollprize.org/prizes) is for a scroll that is unrolled as a whole, and its rules say how it has to be handed in: one flat surface for every column, `column_01.tifxyz` and so on in the order of the windings, one picture for each under the same name, with a bar of 1 cm and the name of the scroll, and a banner of the whole scroll with the number of each column. `detour-book` writes just that.

Its pictures show every reading there is, also the published ones, which were made on other surfaces. For pictures that come straight from the scan and from the very surface they are named after, read the pages themselves:

```bash
detour-read book/pages -o images
```

This is only the form. The rules also ask for the scroll's whole surface, and for columns in which 70% of the letters can be read, and no sealed scroll is that far yet.

### Walk along it in your browser

Open `book/index.html`. It works from the disk, without a server and without the internet, and on any web server as it is. [This is the page of PHerc. 0139](https://let-the-dreamers-rise.github.io/detour/).

- **Walk along the strip** by dragging it, with the arrow keys, the wheel, or two fingers. A drawing of the rolled scroll shows where on the roll you are. A click on one of its turns takes you there.
- **Click on a letter,** and the page says on which turn it stands, how far below the top, whose reading it is, and where in the scan it lies: x, y and z in voxels of the scan, as VC3D and the surfaces in `strip/turns` count them. *Open in scan* shows that place of the public scan in [Neuroglancer](https://github.com/google/neuroglancer). *Copy link* gives an address that leads back to the letter.
- **Take the ink away** with the slider. With `--papyrus` the bare papyrus stays, so you can see for yourself what the ink model had to go by.

Nine in ten of the places that the page gives are within 0.02 mm of those in `strip/turns`.

## Find the axis alone

```bash
detour-axis PHerc0139 -o umbilicus.json
```

This writes the axis of PHerc. 0139 in the format of the official umbilicus files, in voxels of the scan, for any tool that asks for one: the spiral fitter, the winding models, VC3D. It takes up to three minutes per scroll. Files of your own are given as for `detour-roll`.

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

![A level cut through PHerc. 175A, and the same cut with the traced sheets](unread_scroll_level_cut.jpg)

![The largest joined sheet of PHerc. 175A, open in VC3D](vc3d_window.jpg)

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
