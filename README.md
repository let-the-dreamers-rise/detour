# DETOUR

<img src="docs/logo.svg" alt="The sign of DETOUR: a rolled sheet, seen from its end, that goes round a place where two sheets touch" width="96" align="right">

**From a CT scan to a book.** A scroll is one long sheet, wound up, and its text stands on that sheet in columns. DETOUR takes the CT scan of a scroll that is still rolled up, counts the turns of the roll, finds the papyrus that the published layers leave out, and reads the ink on it. Then it puts everything that was ever read of this scroll in its place and writes it as a book, one page for each column, and as a page on which you can walk along the scroll in your browser. It needs no marks made by hand and no graphics card.

```bash
detour-roll PHerc0139 -o strip                            # give every piece of papyrus the number of its turn
detour-where strip --published --missing -o addresses     # which papyrus is in no published layer?
detour-read addresses/missing -o ink                      # what is written on it?
detour-book strip --published --read addresses/missing ink -o book    # everything that was read, in its place
```

`PHerc0139` is the name of a scroll. DETOUR finds its files in the scroll team's public catalog, which has what it needs for 36 scrolls.

[![A film: the burnt roll of PHerc. 0139 unrolls into a strip of 3.4 metres, covered with Greek letters. Its outer turns are blue, found and read by DETOUR. Then come the beige turns that the scroll team has published, with a blue column in the middle](docs/unrolling.webp)](https://let-the-dreamers-rise.github.io/detour/unrolling.mp4)

*PHerc. 0139 unrolls. The roll has the shape that its CT scan shows, its end shows the scan itself, and every letter stands where it was found on the strip of 3.4 m. Beige: the ink pictures that the scroll team has published, each in its place. Blue: papyrus that none of the 37 published layers has, found by DETOUR and read with the open ink model [Argus V3](https://huggingface.co/ruiconte/argus-v3) by ruiconte. Grey: not read yet. No papyrologist has looked at the blue parts yet.*

**[Walk along the scroll in your browser](https://let-the-dreamers-rise.github.io/detour/)**, and click on a letter to see where in the scan it lies · [The film in full size](https://let-the-dreamers-rise.github.io/detour/unrolling.mp4) · [The scroll as a book](https://let-the-dreamers-rise.github.io/detour/PHerc0139.pdf), one page for each column

- **It finds writing that the published layers miss.** In PHerc. 0139 a whole column stands on papyrus that none of the scroll team's 37 layers has, and the turns just outside the last layer are full of writing. A second ink model shows the same letters. Others had noticed before us [that a sheet is missing there](docs/results.md#a-column-between-two-layers). [How we checked this](docs/results.md#papyrus-that-no-published-layer-has)
- **It has numbered a whole scroll, from edge to edge.** The published layers show the top 6.7 cm of PHerc. 0139. DETOUR's strip runs over all of its 17.3 cm, counted in one piece: 10,332 cm² of papyrus, more than a square metre. On the 29 turns that we have read at the bottom edge, the strokes stand in rows at the line distance of the published text. The places where the roll was once glued together from sheets lie on the same turns at every height, so there the papyrus itself confirms the count. It took two repairs. The second one `detour-roll` now makes by itself. The first one, which leads through the crushed middle, is still a script of ours. [How we checked this](docs/results.md#the-whole-scroll-from-edge-to-edge)
- **Its turn numbers hold over a distance.** On a hand-checked sheet of PHerc. Paris 4 they are right for 97.5% of the pairs ten turns apart. The official winding model, which was trained on this scroll, gets 85.8%.
- **Its surfaces stay on the papyrus.** They put 95.6% of that sheet on the right turn. The two official spiral fits, which had hand marks and a graphics card, reach 96.8% and 99.3%, and run through air five times as often. The raw CT scan itself shows that they follow the papyrus more steadily than surfaces that people made by hand: at four heights of that scroll their distance from its edge varies by 13 to 15 µm, and that of the hand-made ones by 25 to 29 µm. [How we measured this](docs/results.md#against-the-raw-scan-itself)
- **It sets anybody's surfaces onto their papyrus.** What the raw scan can measure it can also mend. [`detour-snap`](docs/commands.md#set-surfaces-onto-their-papyrus) moves a surface until it keeps one distance from the edge of its sheet, whoever made it. PHerc. 0139 has two scans, so we set surfaces in one and measured them in the other. There the 37 published layers stray by 18.5 µm before and by 8.0 µm after, and the surfaces of sheetwalk, pherc139-unrolled and DETOUR by 10 to 12 µm before and by 6 after. The scroll team's own refining tool brings pieces of the layers from 22 to 15 µm, and `detour-snap` brings the same pieces to 7. Ink reads the same on them, not better. [The test](docs/results.md#surfaces-set-onto-their-papyrus)
- **Another unrolling agrees with it.** AndreasHad04 unrolled PHerc. 0139 by another way and read it with other ink models. On the turns 5 to 65, 89% of the papyrus has the same number in both, from the upper edge of the scroll to the lower. And on all 93 pieces that we read below the published layers, [both show the same strokes at the same places](docs/results.md#another-unrolling-shows-the-same-strokes).
- **It is measured beside the other new tools, also where it loses.** Several came out in the last days of December 2026. By the strict rule that the author of one of them published, DETOUR is second among them at one height of PHerc. Paris 4, and third at three more heights and on PHerc. 0139, there 0.4 points behind the second. Fibres that people traced by hand through all of PHerc. 0139 change their turn more often on DETOUR's strip than on the two other unrollings of the whole scroll. That ruler is rough, though: on 2.4 m of such fibres in PHerc. Paris 4 the scroll team's own hand-made sheets keep 50% of the length to within a quarter turn, and DETOUR's keep 62%. [Side by side](docs/results.md#side-by-side-with-other-tools)
- **It learns from them, and says so.** Papyrus fibres as threads that tie torn sheets together, an idea of SpiraFolia, is an option of `detour-roll` now. By that strict rule it lifts DETOUR from 67% to 74% at one height of PHerc. Paris 4 and by up to two points at the three others. On PHerc. 0139 it brings nothing. Another idea raised the score as well, but the raw scan showed that the surfaces then followed the papyrus less exactly, so DETOUR does without it. [What helped, and what did not](docs/results.md#what-we-took-over-from-these-tools)
- **The name of a scroll is all it needs.** For 36 scrolls the catalog has the CT scan and the surface prediction that DETOUR works from, and all 13 sealed scrolls of the 2027 Grand Prize are among them. The axis of the roll and the direction in which the papyrus winds it finds by itself. One to two centimetres of a scroll take 8 to 25 minutes on four CPU cores.
- **It fits into the pipeline.** VC3D opens its surfaces. The official import and spiral fitter take its files as they are, and it writes [all that the fitter asks for on a new scroll](docs/commands.md#start-the-official-spiral-fitter-on-a-new-scroll).
- **It writes what the 2027 Grand Prize asks for.** Each column of the text gets one surface, flat and true to size, and one picture with a scale bar, named and numbered as [the rules](https://scrollprize.org/prizes) say. [A banner](https://let-the-dreamers-rise.github.io/detour/banner.jpg) shows the whole strip. When DETOUR lays the 37 published layers of PHerc. 0139 flat again, [every one of them comes out truer to size](docs/results.md#flat-and-true-to-size).

## Try it

**In your browser, with nothing to install:** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/let-the-dreamers-rise/detour/blob/main/docs/try_it.ipynb) [The notebook](docs/try_it.ipynb) numbers 10 mm of PHerc. 0139, finds two lines of letters there that no published layer has, and then takes the name of any other scroll. You can also just read it: it shows what every step gives.

**On your computer:** get this repository with `git clone --single-branch https://github.com/let-the-dreamers-rise/detour`, and in its folder run:

```bash
pip install ".[read]"
```

Python 3.10 or newer, on Linux, Windows or macOS. Without `[read]` everything but `detour-read` works, and PyTorch is not installed. The commands below number 18 mm of the height of PHerc. 0139, find the papyrus there that no published layer has, read one turn of it, and bind everything into a book. On GitHub's free machines, which have no graphics card, all four together took 17 minutes on Linux, 19 on Windows and 36 on a Mac, with the same numbers on all three. They download about 10 GB:

```bash
detour-roll PHerc0139 --z0 11900 --z1 19600 -o strip
detour-where strip --published --missing -o addresses
detour-read addresses/missing/t047 -o ink
detour-book strip --published --read addresses/missing ink -o book
```

Look at `strip/cuts` first: cuts through the roll with every turn in its colour show at once where the count follows the papyrus. Open `book/index.html` to walk along the strip in your browser, `book/book.pdf` for the book, `ink/t047.jpg` to see that turn alone, and the surfaces in `strip/turns` with VC3D. Leave out `--z0` and `--z1` for the whole scroll. A run that was stopped goes on where it was.

One command more sets these turns closer to their papyrus, by the edge of the sheets that the raw scan shows. It does the same for anybody's surfaces, and loads about 5 GB more for the turns of this example:

```bash
detour-snap strip/turns -o set
```

To try another scroll, give its name: `detour-roll PHerc0211 --mm 5 -o sealed` counts 5 mm in the middle of a scroll that is still sealed. For files of your own it is `detour-roll PREDICTION --scan SCAN -o strip`, with paths or web addresses.

**Or start from a whole scroll that is numbered already.** Counting one takes hours, loading it a few minutes:

```bash
detour-get PHerc0139
detour-where PHerc0139 --published -o addresses139
```

This is PHerc. 0139 from its upper edge to its lower one: 111 turns with 10,332 cm² of papyrus, over 17.3 cm of height, in 125 MB. The second command says on which of its turns the pieces lie that the scroll team has published. Name pieces of your own instead, and add `--missing` to see which papyrus they leave out. `detour-get PHerc0211` loads a sealed scroll of the 2027 Grand Prize, 110 turns with 8,506 cm², over 15.6 of its 17 cm of height. What is known about the numbers: [PHerc. 0139](docs/results.md#the-whole-scroll-from-edge-to-edge), [PHerc. 0211](docs/results.md#pherc-0211-nearly-the-whole-scroll).

| Command | What it does |
|---|---|
| [`detour-roll`](docs/commands.md#count-the-turns-of-a-scroll) | numbers the turns of a scroll, or of a part of its height, and writes one surface for each turn and the numbered strip |
| [`detour-get`](docs/commands.md#load-a-scroll-that-is-numbered-already) | loads a whole scroll that is numbered already, ready for all the commands below. [`detour-give`](docs/commands.md#pass-a-numbered-scroll-on) packs one that you have numbered, so that others can load it |
| [`detour-where`](docs/commands.md#give-any-piece-its-turn) | says on which turns any traced piece lies, where it slides onto another sheet, which pieces are the same papyrus twice, and [which papyrus none of them has](docs/commands.md#what-the-published-pieces-leave-out) |
| [`detour-read`](docs/commands.md#read-the-ink) | reads the ink on turns, or on any other surfaces, straight from the scan |
| [`detour-book`](docs/commands.md#make-the-scroll-a-book) | puts all readings of a scroll in their place, finds the columns, and writes them as a PDF and as [a page for your browser](docs/commands.md#walk-along-it-in-your-browser) |
| [`detour-flat`](docs/commands.md#lay-surfaces-flat-true-to-size) | lays any surface flat and true to size, so that the letters on it keep their shape. `detour-where` and `detour-book` do this by themselves |
| [`detour-snap`](docs/commands.md#set-surfaces-onto-their-papyrus) | sets any surfaces, whoever made them, onto the edge of their papyrus that the raw scan shows |
| [`detour-layers`](docs/commands.md#layers-for-other-ink-models) | writes the papyrus on and under a surface as the layers that other ink models take |
| [`detour-axis`](docs/commands.md#find-the-axis-alone) | finds the axis of a scroll (umbilicus) in its surface prediction. `detour-roll` does this by itself |
| [`detour`](docs/commands.md#trace-single-sheets), [`detour-join`](docs/commands.md#join-blocks) | trace single sheets round the places where two of them touch, and join them block by block |

## What it found in PHerc. 0139

DETOUR numbered 5.7 cm of the height of this scroll in 24 minutes: 111 turns with 3,382 cm² of papyrus. At these heights lies 93% of the papyrus of its 37 published layers. The numbers run in step with the layers from the first to the last. 36 of the 37 lie mostly on the turn of their own number. The other one, w046, has slid onto the sheet of its neighbour w045: the two are the same papyrus on 87% of their area.

![PHerc. 0139 as one strip of text in eight rows. Most of it is beige, read on published layers. Two large parts are blue, found and read by DETOUR: seven turns at the outer end, and one column in the middle](docs/book.jpg)

*The whole strip, 3.4 m long and 5.7 cm high, from the outside of the roll (top left) to the inside. The numbers count its columns of writing. DETOUR found them by itself, one every 7.4 cm.*

Then we asked what the layers leave out.

![One turn of PHerc. 0139. As the 37 published layers show it, most of it is missing. As DETOUR found and read it, it holds a column of about eleven lines of Greek letters. Below, five of the lines larger](docs/gap.jpg)

*Column 25. a: the turn that holds it, 76 by 57 mm, as the published layers show it. Blue: no layer lies there. b: the same turn as DETOUR found it, read with two open ink models, Argus V3 by ruiconte and [Reader V4](https://huggingface.co/domenicor046/reader-v4) by Domenico Russo. c: the frame in b, larger.*

Outside the last layer the roll goes on for some 50 turns. The seven next to it are read so far, 64 cm of the strip, and there is writing all along them.

![One of these turns, 101 by 57 mm, with about a dozen lines of Greek letters on papyrus, and three places larger, each as two ink models read it: they show the same letters](docs/outer.jpg)

*a: one of the seven turns, read with both models. b and c: the frames in a, larger, as each model reads them alone. d: a line on another of the seven.*

- **Between the first layer and the last, 377 cm² of papyrus lie in none of them.** 29.4 cm² of that are the turn with column 25, about eleven lines of writing. The seven turns outside the last layer add 337 cm². We were not the first to see that a sheet is missing between two layers, and [pherc139-unrolled](https://github.com/AndreasHad04/pherc139-unrolled), an unrolling of the whole scroll by AndreasHad04, shows both places too. It came out four days before our finds. [Who saw what](docs/results.md#a-column-between-two-layers)
- **None of this is a copy.** We cut the column into 32 pieces and the outer turns into 168, and searched for each of them in the ink pictures of all 37 layers. Of a copy, neighbouring pieces would turn up side by side in one layer. Of these no two do. In the same search 17 of 19 pieces of a published turn were found at their right place.
- **The writing checks the count.** On the turns that the layers cover its columns follow each other every 7.4 cm, far more evenly than chance would have them. In more than half of all places a turn that was lost or counted twice would break that row, and [we see no break](docs/results.md#the-scroll-as-one-strip-of-text).

### The whole scroll, from edge to edge

![Six neighbouring columns of writing of PHerc. 0139, 43 cm wide, from the top edge of the scroll to its bottom edge. Rows of dark strokes stand on them from top to bottom. The upper 6.6 cm are beige, from the published layers, everything below is blue, papyrus of no published layer](docs/columns.jpg)

*Six neighbouring columns, 43 cm of the strip, from the top edge of the scroll to its bottom edge. Beige: the ink pictures that the scroll team has published, each in its place. Here they end 6.6 cm below the top. Blue: papyrus of no published layer, found by DETOUR and read with Argus V3 by ruiconte. No papyrologist has looked at the blue part yet, and we claim rows of strokes there, not letters. [More about it](docs/results.md#the-whole-scroll-from-edge-to-edge)*

The 37 layers end 6.7 cm below the top of a scroll that is 17 cm tall. So we counted it again, from nothing but its name, and went on further down. In the top 7.7 cm DETOUR gave 97% of the points on the turns of the layers the same number as the first time.

The other 9.6 cm were harder. Below the layers the roll is crushed for nearly four centimetres, and sheets that are pressed together cost the count turns there. So we compared the barcodes of all heights with each other, gave the places where they disagree back to the count, and counted again, twice. Then we looked at every 1.2 mm of the height, found 22 patches where the count was still one or two turns off, and counted again with these as hints. Now the heights agree better, and the sheets are torn less, although they had no say in where the patches are. At the end we counted all nine slabs of the scroll together, in one piece. So now it is numbered from its upper edge to the lower: 111 turns with **10,332 cm² of papyrus**, of which 2,209 cm² are holes that DETOUR filled in. `detour-roll` now makes the last of these repairs [by itself](docs/results.md#how-well-detour-mends-its-own-count). The first one, which leads through the crushed middle, is still a script of ours. At the height where two earlier counts met, 7.7 cm below the top, the numbers now go straight on. The scroll's title crosses that height, and 97% of it lies on one sheet. [How sure these numbers are](docs/results.md#the-whole-scroll-from-edge-to-edge)

![Nine level cuts through the whole roll of PHerc. 0139, from its upper edge to its lower one. In each, every turn is a line in its own colour, and the lines follow the crushed sheets round every bend](docs/nine_cuts.jpg)

*Nine level cuts through the scroll, 1.0 to 16.3 cm below its upper edge, all to one scale. The colours follow each other from turn to turn. Grey: papyrus on no turn. The published layers end at 6.7 cm.*

![One turn of the lowest part, down to the bottom edge of the scroll: rows of dark strokes, and below them a zone of one centimetre with hardly any. Beside it, how much of the papyrus carries strong ink at each height, on five turns](docs/bottom.jpg)

*a: a turn at the bottom of the scroll, 86 by 69 mm, read with Argus V3. b: how much of the papyrus carries strong ink, by height, on the first five turns that we read there.*

- **Rows of strokes in the crushed middle.** From 7.7 to 11.6 cm below the top the roll is crushed. We read 20 turns there, 18 of them as a blind test: their strokes stand in rows 4.7 mm apart, and chance never did as well in 100,000 tries. Two of the 18 don't pass alone. We claim no letters. [Two of these turns in a picture, and the test](docs/results.md#the-crushed-middle)
- **Rows of strokes at the bottom, and less ink below them.** On the 29 turns that we have read there, the strokes stand in rows 4.7 mm apart, as the published lines do. For 24 of them that was a blind test, and in 100,000 random tries chance never did as well. One of the 24 shows no rows by itself, and three only weakly. From 1 to 2 cm above the bottom edge half as much of the papyrus carries strong ink as further up, as in the lower margin of a book roll. We claim no letters: [the evidence, and what it does not show](docs/results.md#the-lowest-part-of-the-scroll).
- **The writing goes on below the layers.** We read the papyrus just below them on 44 turns. The left and right margins of the columns run straight on: none of 1,328 other positions fits as well. The lines stand where the lines above them say, which chance does 3 times in 1,000. We had fixed both tests before this ink went into them. [What they show, and what they don't](docs/results.md#below-the-published-layers)
- **The roll confirms the count by itself.** It was glued together from sheets, and where two of them overlap there is more papyrus. In the top part a script finds 19 such joins, typically 17 cm apart. Everything below it has more papyrus at the same places of the strip, and in 200,000 tries random places never agree as well. [What that proves](docs/results.md#the-sheets-it-was-glued-from)

![The amount of papyrus along the strip, at every height from the upper edge of the scroll to the lower: dark vertical lines that run through all of its 17.3 cm, typically 17 cm apart](docs/sheets.jpg)

*The amount of papyrus along the strip, dark where there is more, at the height where it lies in the scroll. Marks: the 19 joins that the script finds in the top 7.7 cm. The dark lines go on from there, through the crushed middle and down to the lower edge. Below: the mean of the top 7.7 cm, and of the 9.6 cm under them.*

## How good it is where the answer is known

All data here are Vesuvius Challenge open data. DETOUR has one learned part, a small model that judges how many turns lie between two lines. Wherever the answer is known, that judge had never seen the scroll. [All results in full, and how to repeat them](docs/results.md)

**Turn numbers.** On its default settings the official [spiral fitter](https://github.com/ScrollPrize/villa/tree/main/spiral-fitting) refuses to start without them. In the public bucket only PHerc. Paris 4 has them, from a neural model that was trained on this scroll and took 11 hours on seven graphics cards for 96 mm of it. DETOUR makes them for any scroll that has a surface prediction, in 8 minutes on four CPU cores for 9.5 mm of this one. Two crossings of a ray with the hand-checked sheet of 48 turns should differ by as many turns as lie between them:

![Share of right pairs, by the number of turns between the two crossings](docs/turn_numbers.png)

| Turns between the two | 1 | 2 | 3 | 5 | 10 | 15 |
|---|---|---|---|---|---|---|
| **DETOUR** | **99.3%** | **98.5%** | **98.2%** | **97.9%** | **97.5%** | **96.9%** |
| official winding model | 98.5% | 96.2% | 94.7% | 92.1% | 85.8% | 78.1% |

Here each tool answers at its own crossings. At the official ones DETOUR answers 87% of the pairs. From one turn to the next the official model is then the better one (98.3% against 96.7%), and over ten turns DETOUR is (91.3% against 85.5%).

**Surfaces.** The same sheet, 9.4 mm of its height:

| | DETOUR | official fit, Sept 2026 | official fit, July 2026 |
|---|---|---|---|
| marks set by hand, graphics card | neither | both | both |
| was given this sheet as input | no | yes | most likely |
| **points on the right turn**, within 56 µm | **95.6%** | **99.3%** | **96.8%** |
| **surface on papyrus** | **989 cm²** | 861 cm² | 822 cm² |
| **surface in air**, inside the scan's mask | **3.1%** | 17.6% | 15.0% |

The fits win on the right turn, and they should: the one of September was given this very sheet and hand marks all over the scroll. DETOUR comes within a few points of them with neither, covers more papyrus, and hardly leaves it.

![The hand-checked sheet on a cross-section of PHerc. Paris 4: the scan, DETOUR, and the two official fits](docs/comparison.jpg)

*One height of that sheet. Blue: the right turn. Orange: a wrong one. White: no surface within 56 µm. The numbers in the pictures are for this height.*

**Side by side with other tools.** In the last days of December 2026 several people published tools that number a scroll without a graphics card. The author of one, SpiraFolia, compared them by a strict rule: a surface has to lie within 28 µm of the papyrus that people traced, with the right turn. We wrote this test anew and held DETOUR against it:

| | PHerc. 0139: covered | right where covered | right, of all | PHerc. Paris 4: covered | right where covered | right, of all |
|---|---|---|---|---|---|---|
| [pherc139-unrolled](https://github.com/AndreasHad04/pherc139-unrolled) 1.1 | 77.6% | 91.9% | **71.3%** | | | |
| [sheetwalk](https://github.com/musicowololo-source/sheetwalk) 1.1.0 | 67.7% | 88.8% | 60.1% | 79.6% | 97.9% | **77.9%** |
| **DETOUR 0.4.0** | 74.2% | 91.6% | 68.0% | 76.4% | **98.7%** | 75.4% |
| [SpiraFolia](https://github.com/saksham-loonker/SpiraFolia) 0.5.0 | 74.8% | 91.5% | 68.4% | 79.0% | 95.1% | 75.1% |
| [turncount](https://github.com/YKZidan/turncount) | 65.8% | 61.6% | 40.5% | 73.0% | 94.3% | 68.8% |
| official fit, Sept 2026, with hand marks and a graphics card | | | | 78.3% | 99.0% | 77.5% |

The numbers of the other tools are from SpiraFolia's page, those of DETOUR and of the official fit are ours. Ten of the layers of PHerc. 0139 have been corrected by a volunteer who did not use DETOUR. On their published form DETOUR has the right turn at 73% of the points that it covers, and on the corrected one at 96%.

Two harder tests put DETOUR behind the best:

| | sheetwalk | SpiraFolia | pherc139-unrolled | DETOUR | turncount | official fit |
|---|---|---|---|---|---|---|
| PHerc. Paris 4 at three more heights: right, of all | 66.5% to 77.8% | 66.1% to 78.5% | | **53.9% to 69.5%** | 43.2% to 67.5% | |
| the same, with the option `--fibres` | | | | **54.8% to 73.5%** | | |
| PHerc. 0139, most of its height: length of hand-traced fibres that keeps its turn | 46.1% | | 49.6% | **37.4%** | | 31.5% |

The program behind the last row cuts every turn at a straight line, and DETOUR's turns begin at a bent one. Cut at the straight line, they keep 39.6%. [The whole comparison, and what goes wrong there](docs/results.md#side-by-side-with-other-tools)

**What the raw scan says.** These tests take papyrus that people traced as the truth. The CT scan can judge the traces too, and it takes no work by hand: the written side of a sheet is an edge in the scan, and a surface that follows its sheet exactly keeps one distance from that edge. At the four heights of PHerc. Paris 4 the distance varies by 13 to 15 µm on DETOUR's surfaces, by 19 to 23 µm on those of sheetwalk and by 25 to 29 µm on the segments that people made by hand. The test says nothing about turn numbers. And it found a fault in DETOUR, which is mended now. [The test, its limits and the fault](docs/results.md#against-the-raw-scan-itself)

![A cut through the raw CT scan along 17 mm of one sheet of papyrus, in three rows. The bright sheet rises and falls in small waves. The surface that people traced by hand, a dashed orange line, runs straight through some of them. DETOUR's, a blue line, goes along with most](docs/edge.jpg)

*One sheet of PHerc. Paris 4, cut across and laid straight. Its written side is the lower edge of the bright band. We took the stretch on which the surfaces scatter most nearly as they do in the whole test at this height, and the numbers are those of the whole test. Scan: Vesuvius Challenge, CC BY-NC 4.0.*

**What the raw scan can mend.** `detour-snap` uses the same edge to set a surface right. It needs no numbers and no marks, and it takes the surfaces of any tool:

![Above, two strips of the raw CT scan along 18 mm of a published layer, which is drawn as a straight line. As published, the bright papyrus rises and falls across the line. After detour-snap it lies along the line. Below, dots show how far the surfaces of four makers stray from their papyrus, as made and after detour-snap](docs/snap.jpg)

*PHerc. 0139, always measured in the scan that had no part in the setting. Above: layer w032, one of those that people made by hand. The written side of its papyrus is the upper edge of the bright band. We drew twelve pieces of the layers at random, and of all their stretches this is the one whose numbers come nearest to those of the whole test. Scan: Vesuvius Challenge, CC BY-NC 4.0.*

## Sealed scrolls

All 13 sealed scrolls of the 2027 Grand Prize have the two files that DETOUR needs. It has numbered one of them over nearly its whole height, and a part of 11 more. None is an easy roll. [What it makes of each](docs/results.md#sealed-scrolls-of-the-2027-grand-prize)

![A cut through the sealed scroll PHerc. 0211, crushed to a wedge: every turn is a line in its own colour, and the lines follow the sheets round every corner. Below, eight cuts through the whole height, coloured like the rings of a tree, ten turns to a colour](docs/sealed_0211.jpg)

*PHerc. 0211, a scroll that nobody has opened, over 15.6 of its 17 cm of height: 110 turns in one numbered strip, 8,506 cm² of papyrus, of which 2,733 cm² are holes that DETOUR filled in. It ran on four CPU cores, without a graphics card, and with the scroll team's axis file. Every run of `detour-roll` draws such cuts.*

**Nobody can check these numbers yet**, but a count can contradict itself, and `detour-roll` looks for that and says what it finds. A scroll has one inner end, so the innermost turn must have the same number at every height. Over the first 13.4 cm it is number 22 to 24, but in the last 2.2 cm it is 14, so the numbers there are about eight too low. And a sheet must keep its number from one row of points to the next. It does, except at two heights, 11.8 and 14.4 cm down, where the axis file jumps to the side. With the axis that DETOUR now finds by itself the upper one has closed. [More on this scroll](docs/results.md#pherc-0211-nearly-the-whole-scroll)

On two other sealed scrolls published pieces test the count, and DETOUR knew nothing of them. In PHerc. 0800 six small surfaces that the scroll team's software grew by itself come out on six turns in a row. In PHerc. 1447 three published wraps with letters on them, w058, w060 and w062, come out two turns apart, as their names say, but only 36% to 44% of each lies on one of DETOUR's sheets, because this roll is torn at two places.

PHerc. 0211 has a published piece too. In November Priyank Aranke won a First Letters prize with three lines of letters on 8 cm² of it. DETOUR read the turns on which that piece lies, 3.8 cm high. Rows of strokes go on above and below it, on papyrus that no published piece covers:

![Two turns of PHerc. 0211, each read by two ink models: rows of strokes above and below the published piece, and two places larger](docs/next_lines.jpg)

*Sand: the published piece. Blue: what DETOUR adds. The three known lines alone say where the next rows should stand (rings), and the strokes do stand there. Shifted at random, they fit that well only once in about 190 times. They are candidates for a papyrologist to judge, not letters that we claim. [What speaks for them, and what does not](docs/results.md#pherc-0211-rows-of-strokes-beside-the-first-letters)*

## Where it still fails

- **Near the core.** In PHerc. Paris 4 a thick sheet splits in two near the core for half a turn, and DETOUR counts it twice. All turns outside it are then one too high on that side.
- **In sectors.** Where the count goes wrong it does so on a part of the way round. At three more heights of PHerc. Paris 4 it has the right turn at 70% to 91% of the points that it covers when [all hand-made segments are tied together](docs/results.md#side-by-side-with-other-tools), and with `--fibres` at 73% to 93%. At one of them most of the errors are one turn too many, some 40 to 65 turns from the core.
- **Far out.** Outside turn 70 of PHerc. 0139 no two unrollings agree. DETOUR counts 111 turns in the whole roll, pherc139-unrolled 118, SpiraFolia 120 and sheetwalk 129. Nobody has counted these turns by hand, and some of our own checks say that DETOUR has one or two too few.
- **Where whole turns are pressed together.** The middle of PHerc. 0139 is crushed. Counted by itself, its numbers fall behind those of the published layers by up to four turns. Counted together with the good part above, it even pulled a part of that off by a turn. The lowest part of the scroll looks regular again, and there it lost two to five turns further out. `detour-roll` now compares all heights with each other and [puts right what most of them show](docs/results.md#how-well-detour-mends-its-own-count). It can't help where most heights have made the same mistake, and it needs about 29 mm of height.
- **Where a roll is crushed from end to end.** DETOUR follows the sheets in level cuts through the scan. 14 cm down, PHerc. 0211 is folded like an accordion: whole stretches of its sheets lie almost level there, no level cut can follow them, and the count loses its place. DETOUR says so by itself.
- **Broken papyrus.** Where a fold has ground the sheets to pieces the surface prediction breaks up, and DETOUR leaves a gap.
- **Where nothing can check it.** DETOUR compares different heights of a scroll with each other. That shows whether they agree. It does not prove that they are right.

## How it works

1. **Axis.** DETOUR warms the papyrus of a cross-section evenly in the computer and keeps the outside cold. Heat runs easily along a sheet and badly from one sheet to the next, so the warmest place is the core, whatever shape the roll was pressed into.
2. **Rays that bend.** A straight ray from the axis runs along some sheets of a crushed roll instead of across them. DETOUR lets heat flow from the core to the outside and sends 1,440 rays along with it. They meet the sheets squarely, in folds too.

   ![A cross-section of PHerc. 0125 with straight rays from its axis, and with DETOUR's rays](docs/rays.jpg)

3. **Lines and a judge.** Each place where a ray meets the surface prediction is a line. Between two lines that follow each other lies one turn, or none (one sheet that has split), or two (a sheet that the prediction missed). A small model gives each answer its odds.
4. **One count.** One exact optimisation gives every piece of the prediction its turn, at all heights together, so that the numbers fit the odds and break the fewest links.
5. **Barcode.** Every place along the strip has its own amount of papyrus and its own brightness, and keeps them over the whole height of the scroll. So the heights can check each other, and where one has lost a turn the others can put it right.

[The steps in full, and their limits](docs/how-it-works.md)

## What is new in it

Counting turns is not new. The official pipeline has neural winding models and a spiral fitter, [windcon](https://github.com/praysimanjuntak/windcon) has fitted PHerc. 0332 with them and no hand marks, and people here have published solvers for turn numbers: winding-field, HercUnwrap, lattice-unroll, winding-sync and `vc_tifxyz_winding`. Numbering a whole scroll without a graphics card is not new either. [turncount](https://github.com/YKZidan/turncount), [SpiraFolia](https://github.com/saksham-loonker/SpiraFolia) and [sheetwalk](https://github.com/musicowololo-source/sheetwalk) came out in the same days as DETOUR, [pherc139-unrolled](https://github.com/AndreasHad04/pherc139-unrolled) has unrolled all of PHerc. 0139 and found 127 columns on it, and [scrollturns](https://github.com/NikhilGogu/scrollturns) counts with a neural network. Setting surfaces onto the scan is not new either: VC3D has a program for it, `vc_objrefine`, and [we measured both](docs/results.md#surfaces-set-onto-their-papyrus). As far as we know, no other tool does these five things:

- **It says what is missing:** the papyrus of a scroll that no published piece has, handed over as surfaces that an ink model can read.
- **It puts every reading of a scroll in its place,** the published ones and its own, on one strip, and writes each column as a page in the form that the 2027 Grand Prize asks for.
- **It counts along rays that bend,** so the turns are counted on the sheets themselves, also where the roll is crushed.
- **It checks the count with a barcode, and mends it,** with no marks and no second model.
- **It finds the axis with heat,** from the surface prediction alone.

Its barcode has also carried the count of PHerc. 0139 [through the crushed middle of the roll](docs/results.md#the-whole-scroll-from-edge-to-edge), and shown [where a closed roll was glued together from sheets](docs/results.md#the-sheets-it-was-glued-from), join after join. As far as we know nobody has seen such joins before in a roll that is still closed, or checked a count with them. The scroll team's code has an experiment that looks for them along traced fibres. In DETOUR neither is a command yet.

[What others do instead](docs/how-it-works.md#what-is-new-in-it)

## More

- [The commands](docs/commands.md), with all their options and what they write
- [All results](docs/results.md), and how to repeat them
- [How DETOUR counts the turns](docs/how-it-works.md), and its limits

```bash
pip install -e ".[test]" && pytest     # the tests
```

## Licence

The code is under the [MIT License](LICENSE). The scans, the surface predictions and the published ink pictures are data of the [Vesuvius Challenge](https://github.com/ScrollPrize/villa) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The pictures in `docs`, the film, the book and the browser page are made from them, so they are under CC BY-NC 4.0 too, with the credit "Vesuvius Challenge". The ink on the papyrus that DETOUR found was read with Argus V3 by ruiconte and Reader V4 by Domenico Russo.
