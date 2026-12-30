# Results, and how to repeat them

All scans, surface predictions, axes, marks and hand-checked sheets here are Vesuvius Challenge open data. DETOUR has one learned part, a small model that judges how many turns lie between two lines. In every test below where the answer is known, the judge had never seen that scroll. The two judges used are in [`judges/`](../judges), and the [tests can be repeated](#repeat-the-tests). A handful of fixed settings, such as the price of a broken link, are the same for all scrolls. They were chosen while we worked on PHerc. 0139 and PHerc. Paris 4. Most areas on this page are from versions before 0.3.1, which writes smoother surfaces. A smooth surface measures about half a percent less than a rough one on the same papyrus.

## Turn numbers, against the official winding model

On its default settings the official [spiral fitter](https://github.com/ScrollPrize/villa/tree/main/spiral-fitting) refuses to start without turn numbers (`winding_inference`). It has another mode that does without them, and its tutorial calls a fit in that mode the usual first step, because making the numbers "takes a winding model and an existing spiral fit". In the public bucket only PHerc. Paris 4 has them. [windcon](https://github.com/praysimanjuntak/windcon) has published a set for PHerc. 0332, made with the official model on a rented graphics card after a first fit. `detour-roll` makes them for any scroll that has a surface prediction, with no first fit. Since December 2026 some [other tools](#side-by-side-with-other-tools) do so too.

PHerc. Paris 4 also has a sheet of 48 turns that people checked by hand. Two crossings of one ray with this sheet should differ by as many turns as lie between them:

![Share of right pairs, by the number of turns between the two crossings](turn_numbers.png)

| Turns between the two | 1 | 2 | 3 | 5 | 10 | 15 |
|---|---|---|---|---|---|---|
| **DETOUR** | **99.3%** | **98.5%** | **98.2%** | **97.9%** | **97.5%** | **96.9%** |
| official winding model | 98.5% | 96.2% | 94.7% | 92.1% | 85.8% | 78.1% |

The official model was trained on this scroll. Making its numbers took 11 hours on seven graphics cards for 96 mm of the scroll; DETOUR's took 8 minutes on four CPU cores for 9.5 mm.

In this table each tool answers at its own crossings. The official ones are a little denser (1.67 against 1.33 million in the tested 9.4 mm), and they include hard places where DETOUR leaves a gap. Asked at the official crossings, DETOUR answers about 87% of the pairs. Of those it has 96.7% right one turn apart and 91.3% ten turns apart, where the official model has 98.3% and 85.5%. So from one turn to the next the official model is the better one, and over a distance DETOUR loses fewer turns.

## With less to go on

The tables above and below use the official axis and the finest surface prediction. The sealed scrolls have less, so this is the same part of PHerc. Paris 4 with the same judge once more:

| PHerc. Paris 4, 9.4 mm | Turn numbers right, ten turns apart | Points on the right turn, within 56 µm |
|---|---|---|
| official axis, finest surface prediction | 97.5% | 95.6% |
| **axis and winding direction found by DETOUR itself** | **97.7%** | **95.6%** |
| **the kind of surface prediction that all sealed scrolls have** (`m7`) | **97.3%** | **95.1%** |

So neither the axis nor the prediction is what holds DETOUR back on a new scroll. One difference stays: both predictions here come from a 2.4 µm scan, and the sealed scrolls were scanned at 8.6 to 9.4 µm.

## Surfaces, against the official spiral fits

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

![The hand-checked sheet on a cross-section of PHerc. Paris 4: the scan, DETOUR, and the two official fits](comparison.jpg)

*One height of the 48-turn sheet. Blue: the right turn. Orange: a wrong one. White: no surface within 56 µm. The numbers in the pictures are for this height.*

![Eight millimetres of the sharp folds at the same height, every turn in its own colour](folds.jpg)

*Sharp folds at the same height. Dotted: holes in the surface prediction that DETOUR filled. The fits run on smoothly, partly through air. DETOUR follows the papyrus and leaves a gap where the sheets are broken over a longer way.*

## Side by side with other tools

In the last days of December 2026 several people published tools that number a scroll without a graphics card, as DETOUR does. The author of one of them, [SpiraFolia](https://github.com/saksham-loonker/SpiraFolia), compared them by one strict rule: does a surface lie within 3 voxels (28 µm) of the papyrus that people have traced, and does it carry the right turn there? We wrote [this test](../benchmarks/traced_papyrus.py) anew from its description and held DETOUR against it.

**PHerc. 0139,** a block of 46 by 35 by 26 mm. The papyrus is that of the scroll team's published layers, without w041 to w046, which have slid:

| | Covered | Right where covered | At most one turn off | Right, of all points |
|---|---|---|---|---|
| [pherc139-unrolled](https://github.com/AndreasHad04/pherc139-unrolled) 1.1 | 77.6% | 91.9% | 99.3% | 71.3% |
| **DETOUR 0.3.1** | **75.1%** | **91.7%** | **99.4%** | **68.9%** |
| SpiraFolia 0.5.0 | 74.8% | 91.5% | 99.3% | 68.4% |
| [sheetwalk](https://github.com/musicowololo-source/sheetwalk) 1.1.0 | 67.7% | 88.8% | 99.1% | 60.1% |
| [turncount](https://github.com/YKZidan/turncount) | 65.8% | 61.6% | 98.9% | 40.5% |

**PHerc. Paris 4,** 7.4 mm of its height. The papyrus is that of 22 segments made by hand, at the places where the surface prediction shows them clearly:

| | Covered | Right where covered | At most one turn off | Right, of all points |
|---|---|---|---|---|
| sheetwalk 1.1.0 | 79.6% | 97.9% | 99.9% | 77.9% |
| **DETOUR 0.3.1** | **76.4%** | **98.7%** | **99.9%** | **75.4%** |
| SpiraFolia 0.5.0 | 79.0% | 95.1% | 99.8% | 75.1% |
| turncount | 73.0% | 94.3% | 99.9% | 68.8% |
| official fit, Sept 2026, with hand marks and a graphics card | 78.3% | 99.0% | 100.0% | 77.5% |

The numbers of the other tools are from SpiraFolia's page. Those of DETOUR and of the official fit are ours. On both scrolls DETOUR's judge had never seen the scroll.

- **Where DETOUR has a surface, its turn is right.** On PHerc. Paris 4 it is so more often than with the other three, and nearly as often as with the official fit. On PHerc. 0139 the best three are close together. Of all points DETOUR has right only a little more than SpiraFolia, on both scrolls.
- **It covers less than the best.** Most of the papyrus that it misses by this rule it passes a little further away: it comes within 77 µm of 98.3% of the points on PHerc. Paris 4.
- **In another test of that page it lies between the others.** That test takes two points and asks whether the number of turns between them is right. For neighbouring turns DETOUR has 98.5% right, and 97.7% for points two or three turns apart. turncount has 99.0% and 98.9%, sheetwalk 98.7% and 99.1%, SpiraFolia 97.6% and 93.9%.
- **Smoother surfaces helped.** Those of version 0.3.0 were rougher, and with them DETOUR reached 66.9% and 74.9%. How far a surface is smoothed, 0.6 mm to each side, we chose on PHerc. 0139 by this test. PHerc. Paris 4 had no say in it. Ink reads the same on both kinds: over four pairs of a turn and a published layer the correlation with the published ink is 0.58 on the smooth surfaces and 0.59 on the rough ones, and chance makes differences of that size.
- **Some of the errors are in the layers.** Published layers slide from one sheet to the next. A volunteer, cwklurks, has built [a tool that undoes this](https://github.com/cwklurks/layerslip) and published [ten layers of PHerc. 0139 in a corrected form](https://huggingface.co/datasets/connaaa/PHerc0139-windings-40-49-layerslip), w040 to w049, made without DETOUR. On the published form of these ten DETOUR has the right turn at 73% of the points that it covers, and on the corrected one at 96%.
- **Is our copy of the test the same?** SpiraFolia's page scores the official fit too, by a softer form of the rule, where a surface may lie up to 20 voxels away: 92.9% on the right turn, 99.9% at most one off. Our copy gives it 93.2% and 99.8%. One thing favours DETOUR a little. The layers of PHerc. 0139 were traced on the 2.4 µm scan, where DETOUR works too. The others work on the 9.4 µm scan, and the official map from one scan to the other is typically off by 7 µm.

## PHerc. 0139, where 37 layers are published

Of this scroll 37 layers are published, w023 to w059, numbered from the inside out. DETOUR numbered 5.7 cm of its height, where 93% of their papyrus lies, in 24 minutes on four CPU cores: 111 turns with 3,382 cm² of papyrus. [`detour-where`](commands.md#give-any-piece-its-turn) says on which of these turns each published layer lies:

- **The numbers run in step from the first layer to the last,** 36 turns further out. 36 of the 37 layers lie mostly on the turn of their own number.
- **One layer, w046, lies mostly on the turn of w045.** It is the layer that has slid onto its neighbour's sheet, not DETOUR: the two are the same papyrus on 87% of their area. So are w041 and w042 on 80%.
- **Point by point,** 74% of the 1,417 cm² of the layers lie on the turn of their own number, 20% on another turn, and 7% near no turn.

![The numbered strip of PHerc. 0139 laid flat in the scan, and a part of it enlarged](strip.jpg)

*18 mm of this height as one strip, laid flat in the scan: 9.1 m long, in twelve rows. Black: no sheet. The outer turns of this scroll survive only on a part of their way round. Below, 69 mm of the strip enlarged, where the fibres of the papyrus run on across the whole piece.*

The judge that comes with DETOUR has learned from this scroll too. In a count of these 18 mm with either judge the numbers run in step with the layers. But the one that comes with DETOUR finds 118 turns there and the other 109: two more inside the first published layer and seven more outside the last one, where nothing can be checked. So take the outermost turns of this scroll as uncertain.

## Papyrus that no published layer has

`detour-where strip --published --missing` (see [what nobody has traced yet](commands.md#what-nobody-has-traced-yet)) lays the 37 published layers of PHerc. 0139 on these 111 turns, and lists what is left. Between the first layer and the last one 377 cm² of papyrus lie in none of them. Outside the last one some 50 more turns follow.

### A column between two layers

The largest gap is beside w047 and w046. The turn that runs through it has 44.9 cm² of papyrus, and 29.4 cm² of that are in no published layer. The judge that comes with DETOUR and the one that never saw this scroll both find it.

**We were not the first to see that a sheet is missing here.** [rotem4997](https://github.com/rotem4997/pherc0139-missing-sheet-ink) lists who noticed it. nerln and EconLearn reported that w046 repeats w045, and mrluker that an untraced sheet lies before w047. nerln and CanadaApollo6 found signs of it in the distances between the sheets. andreaenea0 made a candidate trace, and Jay Carter read ink on a strip of it. On December 23, 2026 rotem4997 published an ink map of 32 cm² of this sheet, and AndreasHad04 an [unrolling of the whole scroll](https://github.com/AndreasHad04/pherc139-unrolled) that has it as turn 44. DETOUR came upon it four days later, from its count alone, and hands it over as one surface with the turns around it.

![The turn as the 37 published layers show it, and as DETOUR found and read it](gap.jpg)

[`detour-read`](commands.md#read-the-ink) finds a column of about eleven lines on it, 4.6 mm apart, the margin on its left, and beyond that the ends of the lines of another column. Five checks:

- **Is the papyrus really in no layer?** If a layer counts as having it from 150 µm away instead of 56 µm, 28.6 cm² are still missing.
- **Does an ink model read DETOUR's surface as it reads a published one?** On a place that w046 has too, the scroll team's [ink model for 2.4 µm scans](https://huggingface.co/scrollprize/ink_canonical_2um) gives the letters of the team's own ink picture of w046: the two have a correlation of 0.92 and say the same on 95% of the pixels.
- **Do the two open models agree with the team's ink pictures?** Round the column, where published layers do cover this turn, as well as they do on a published turn: with 0.69 against 0.72.
- **Does a second model see the same letters?** We laid the turn flat and read it twice, once with Argus V3 alone and once with Reader V4 alone. Both show the same letters in the same places. The two pictures have a correlation of 0.82, as on the published turn beside this one. It falls to 0.02 once one of them is moved by 1.5 mm down and 1.5 mm to the right.
- **Is the writing really new?** We cut the column into 32 pieces of 15 by 11 mm and searched for each of them in the ink pictures of all 37 published layers. The pieces of a copy would turn up side by side in one layer. No two of these do. To test the search we did the same with 19 pieces of a published turn beside it, and 17 of them were found at their right place.

![The found column as each of the two ink models reads it alone, and four of its lines larger](two_models.jpg)

*The turn laid flat, 81 by 66 mm, as each model reads it alone, and four of its lines larger. Dark is ink. No stroke was drawn or mended by hand.*

### The turns outside the last layer

The last published layer, w059, runs from turn 65.2 to 66.3 of DETOUR's count. Outside it we have read the rest of turn 66 and the turns 67 to 72 so far: 64 cm of the strip, with 337 cm² of papyrus that is in no layer. Argus V3 finds line after line of writing all along them (columns 2 to 10 in [this picture](book.jpg)), with more noise on the two outermost. The unrolling by AndreasHad04 has these turns too.

![One of these turns, and three places larger, each as two ink models read it](outer.jpg)

*a: turn 70, 101 by 57 mm, read with both models. b and c: the frames in a, larger, as Argus V3 and Reader V4 read them alone. d: a line on turn 67. No stroke was drawn or mended by hand.*

- **Are these different turns?** We cut them into 168 pieces with writing on them and searched for each in the pictures of the other turns. Of 7,953 pairs of pieces that do not overlap 15 point to the same place, which is what chance gives. Each of the 168 pieces was found in its own picture.
- **Are they turns that a layer has too?** The same search in the ink pictures of all 37 layers: of 1,916 pairs none agree.
- **Do other counts give them the same numbers?** Two counts of 18 mm of this height, one with the judge that comes with DETOUR and one with the judge used here, put the turns 67 to 70 on four turns in a row as well, with 64% to 91% of each on one sheet. Further out the two begin to differ by a turn.
- **Does a second model see the same letters?** Reader V4 has read two of these turns too, 67 and 70. Its pictures and those of Argus V3 have a correlation of 0.76 and 0.79, and of less than 0.1 once one of them is moved by 1.5 mm. On the published turn beside the gap the two agree with 0.82. The models are not independent: Argus V3 has learned from labels that the author of Reader V4 published.

The models have learned from published layers of PHerc. 0139, though not from the papyrus in these two places. What is written on it a papyrologist has to say.

## The same scroll, counted again and further down

None of the 37 layers reaches further than 6.7 cm below the top of this scroll, which is about 17 cm tall. So we counted it again, over more of its height, and gave DETOUR nothing but the scroll's name. The first count took the scroll team's axis file. This time the axis is DETOUR's own, and so are the winding direction and the cuts between the slabs. It numbered the top 7.7 cm (z 3,000 to 34,938 in the 2.4 µm scan), all of the height that the layers have and one to two centimetres more: 110 turns with 4,502 cm² of papyrus, of which 798 cm² are holes that it filled in.

- **In step with the layers again.** 36 of the 37 lie mostly on the turn of their own number. The other one is w046 again, which has 89% of its area on the papyrus of w045. Point by point 73% of the 1,522 cm² of the layers lie on the turn of their own number, 20% on another turn, and 7% near no turn.
- **Two counts, the same numbers.** On the turns where the layers lie, the two counts give the same papyrus the same number at 97% of the points.

The new count begins at another turn near the core, so its numbers are those of the first one less 5. This section uses the new numbers. The rest of this page and the book use the first ones.

### The whole scroll, from edge to edge

Below the layers one more piece is published, the title of the scroll. It ends 8.7 cm below the top, and further down nothing is published. Nearly four centimetres of the roll are crushed there, and then it is regular again down to its lower edge. We have numbered all of that too:

| | Height | Turns | Papyrus | Of it filled in |
|---|---|---|---|---|
| the upper part, above | 7.7 cm | 110 | 4,496 cm² | 796 cm² |
| the rest, down to the lower edge (z 34,992 to 74,922) | 9.6 cm | 109 | 5,847 cm² | 1,381 cm² |
| **the whole scroll** | **17.3 cm** | | **10,343 cm²** | 2,177 cm² |

That is more than a square metre of papyrus. (Before the second repair below, the upper part had 4,502 cm².) Another [unrolling of this whole scroll](https://github.com/AndreasHad04/pherc139-unrolled), by AndreasHad04, came out on December 23, 2026. It has 118 turns with 11,853 cm², in the 9.4 µm scan.

**It took two repairs.** Counted slab by slab, the crushed part loses turns where sheets are pressed together, and the parts below it were one to five turns off as well. The checks that DETOUR had then did not notice. But a turn keeps its amount of papyrus over the whole height of a scroll, so the [barcode](how-it-works.md) can say which turn at one height is which turn at another. We took off what all turns have in common in the same direction, compared the heights with each other, and gave the places where they disagree back to the count, as links between them. We did that twice.

That left patches where the count was one or two turns off on a part of the circle only. Neighbouring heights often share such a mistake, and then they hide it from each other. So we judged every block of heights only by the heights outside it. Then we looked at the scroll in 144 steps of 1.2 mm, and solved for all of them at once where the numbers should change: in 22 larger patches, and in some small ones. With these as hints we counted every slab again from its sheets, twice. Now all heights together agree better: their score is 18,509, and it was 16,704. And the sheets are torn less: what the count pays for torn sheets fell from 106.4 to 104.7 million, although the sheets had no say in where the patches are. The published layers lie on the turns as they did before.

The first repair is a script of ours. The second one `detour-roll` now makes by itself, and we have measured [how well](#how-well-detour-mends-its-own-count).

**How sure are these numbers?** Hardly any published piece can check them down there, so the scroll has to do it itself.

- **Every centimetre of height against every other one.** With this comparison `detour-roll` now checks every count, and we [tried it where the mistakes are known](#how-well-detour-finds-its-own-mistakes). On the turns 8 to 67 of the final count it names nothing. That alone is not enough, because it had named nothing there before the second repair either. But our finer look at every 1.2 mm now asks for no more changes, except at three tiny places next to the core. Only the lowest 2 cm are less sure. There the heights agree on the turns 12 to 43, and mostly to turn 55.
- **Further out it doubts two places:** the turns 68 to 75 in the lowest 3.8 cm, and 68 to 71 in the top 1.9 cm. It says that they are numbered one too low. We counted these slabs again, once with the numbers that it proposes and once without. With its numbers the sheets are torn more, and all heights together agree less. So these are probably false alarms.
- **Is a whole turn missing at every height?** Around turn 70 the next sheet is further away than usual in most slabs, so DETOUR might have lost a turn there. If it did so at every height, no comparison of the heights would show it. So we counted all nine slabs again with one more turn somewhere between the turns 62 and 84, and with two. Taken together the sheets are torn more, and the heights agree less (a score of 18,240 against 18,401). Two of the nine slabs would rather take the extra turn. Further out than turn 84 neither the sheets nor the heights can say much.
- **Step by step from edge to edge.** We also compared every 5 mm of height with the next 5 mm, in 35 steps. On the turns 8 to 90 the barcode can tell at 89% of the places, and 99.6% of these keep their number.
- **The [glued joins](#the-sheets-it-was-glued-from)** stand at the same places of the strip at every height, out to turn 56. The barcode reads the amount of papyrus too, so this check is not fully independent.
- **The title** is the only published piece that crosses from the upper part into the lower. It lies on the turns 11.5 to 13.9. Below the border 95% of the points that we can place lie on one sheet. Above it, in the last 5 mm of the upper part, only 39% have the number that fits. 48% are one turn too low there, and 13% two. So near the core the two parts do not fit together everywhere, and this place was too small for the comparison of the heights to notice.
- **The border between the two parts.** They were laid out one by one, and the comparison above works in steps of 5 mm. So we also followed the sheets straight over the border, 7.7 cm below the top. On the turns 8 to 67 89% of the papyrus keeps its number there. 11% gets one that is one too high or too low, most often on the turns 33 to 38 and 44 to 67. On the turns 68 to 74 more than half of it does. This is the weakest place of the strip.
- **Where it is weak.** Beyond turn 75 the comparison can tell less and less, and from turn 96 on hardly anything. And where the crushed part is tangled, lines are missing or were filled in.

### Below the published layers

A column of writing runs from near the top of a scroll to near its bottom. So every column that the layers show must go on below them. `detour-where --missing` cut out the papyrus between their lower edge and the end of the count, on 44 turns, and laid it flat. Argus V3 has read all 44 pieces.

![Two turns of PHerc. 0139 from 5 to 7.7 cm below the top of the scroll: above, the published ink; below it, the ink that was read here, with rows of strokes that go on](below.jpg)

*Two turns, from 5 to 7.7 cm below the top of the scroll. Sand: ink that the scroll team has published. Blue: read here, on papyrus that no published layer has. Grey: not read yet. White: holes. No stroke was drawn or mended by hand.*

Is that the same text? We fixed two tests before any of this ink went into them, and tried both on published ink alone. There they find what is there (r = 0.62 for the margins, 31 of 34 columns for the lines). Then we ran them twice without changing anything: once on the 22 pieces that were read first, every second turn, and once more on all 44. These are the numbers of the second and last time:

- **Do the columns keep their margins?** Yes. The left and right margins of the published columns go straight on below the layers. On the first 12 mm the two agree with r = 0.52, over 175 cm of the strip. We moved the lower part to 1,328 other places along the strip, and none fits as well: 0.40 at most, so chance is below 1 in 1,000. On the next 12 mm it is 0.33, against 0.29 at most. The first time it was 0.52 and 0.32.
- **Do the lines stand where the lines above them say?** Yes, but this sign is weaker. We gave every column the lower part of another one, 5,000 times, and only 14 times the lines fitted as well as they do in their own places (p = 0.003). Column by column it is less clear: in 23 of 35 the ink is less than a quarter of a line from its place, and chance would give 18. On the next 12 mm p is 0.02. After the first 22 pieces this was still open (p = 0.14), so count it as two tries: 6 in 1,000.

The innermost of these turns show only blotches, as the published ink does there. We claim no words, and no papyrologist has looked.

### The crushed middle

Between 7.7 and 11.6 cm below the top the roll is crushed, and no published layer reaches that far. Argus V3 has read 20 turns there, the turns 47 to 66 of our count, over all of that height. The sheets lie aslant, so 3.9 cm of height hold more than 5 cm of papyrus.

![Two turns of the crushed middle side by side, 85 and 104 mm wide: about nine rows of dark, letter-like strokes run across each of them, between tears](crushed.jpg)

*Turn 47, and turn 63, which lies outside all published layers. Black is what Argus V3 takes for ink, grey is papyrus, white are holes. Nothing was drawn or mended by hand.*

We asked them for rows with [the same script](../benchmarks/rows.py) as the lowest part below, and changed nothing in it. We had looked at two of these turns before, 47 and 48. The other 18 are a blind test, and we ran it before we looked at any of them.

- **The strokes stand in rows here too.** The 18 turns together score 0.38. With the pieces moved up or down at random the score is 0 ± 0.02, and in 100,000 tries it never passes 0.08. The pieces agree again 4.7 mm further, which is the line distance of the published text.
- **Not every turn shows them by itself.** Taken alone, 16 of the 18 do better than chance does once in 100 tries. Turn 60 just misses that (once in 99), and turn 59 shows no rows (once in 11). Six of them agree again only at 5.0 to 5.4 mm, and that is where blotches without writing do so too.
- **By eye** the turns 47, 49 and 61 to 64 show plain lines of letter-like strokes across their whole width. The turns 56, 58 and 59 show mostly blotches.
- **What to keep in mind.** The surfaces were cut before the second repair of the count. On the turns up to 56 it has moved some patches since, so at both ends of these pictures, 9.7 to 10.6 cm below the top, a strip belongs to the next turn. The strokes there are real ink readings, but on the wrong turn.

We claim no letters here, and no papyrologist has looked. Nor is this the first ink from that height: AndreasHad04's [unrolling](https://github.com/AndreasHad04/pherc139-unrolled) has ink maps of every turn down to the lower edge.

### The lowest part of the scroll

Argus V3 has read 29 turns at the bottom of the scroll, one outside the other, each over the lowest 5.7 cm. They were cut before the repairs, and lie on the turns 34 to 67 of the final count.

**Is there writing on them?** When we fixed the measurements below we had looked at five of these surfaces. The other 24, read later, are a blind test.

![One turn of the lowest part, down to the bottom edge of the scroll: rows of dark strokes, and below them a zone of one centimetre with hardly any. Beside it, how much of the papyrus carries strong ink at each height, on five turns](bottom.jpg)

*a: one of the first five, 86 by 69 mm, down to its lowest papyrus. Dark is what Argus V3 takes for ink. b: the share of the papyrus with strong ink at each height, for the first five together (bars) and for each of them alone (lines). The tinted zone lies 1 to 2 cm above the lowest papyrus.*

- **The strokes stand in rows.** Pieces of a turn that lie 1 to 3 cm apart have their ink at the same heights, and again 4.7 mm further up or down. That is the line distance of the published text. The 24 blind ones together score 0.40. With the pieces moved up or down at random the score is 0 ± 0.02, and in 100,000 tries it never passes 0.08. All 29 score 0.39. The turns with plain writing in the top part, the found column and three outer turns, reach 0.57. But the score alone proves nothing: three turns with blotches and no writing reach 0.34. What they lack is the right distance: theirs is 5.3 mm.
- **Not every turn shows them by itself.** Taken alone, 24 of the 29 do better than chance does once in 100 tries. Four are weaker, at once in 26 to 64 (the turns 41, 49, 61 and 67 of the final count). One of the blind ones, turn 66, shows no rows at all.
- **Below the rows there is less ink,** as in the lower margin of a book roll. From 1 to 2 cm above the lowest papyrus 8.0% of the papyrus carries strong ink, and from 2.5 to 6.5 cm 15.9%. 27 of the 29 show it. It was plainer on the first five (2.1% against 12.2%) than it is on the 24 blind ones (9.3% against 16.7%). The four turns with plain writing, whose surfaces end in the middle of the text, show nothing of the kind: 24.7% in the same zone above their lower edge, and 22.4% further up. In the last centimetre, at the broken edge, there are dark blotches again.

We claim no letters here, and no papyrologist has looked.

### The sheets it was glued from

A papyrus roll was made of many sheets, glued side by side. Where two of them overlap there is more papyrus, from the top of the roll to the bottom. DETOUR's barcode reads the amount of papyrus at every place of the strip. So the joins should show in it, and they do:

![The amount of papyrus along the strip, at every height from the upper edge of the scroll to the lower: dark vertical lines that run through all of its 17.3 cm, typically 17 cm apart](sheets.jpg)

*The amount of papyrus along the strip, dark where there is more. Above: at the height where it lies in the scroll, from the upper edge to the lower. Below: the mean of the top 7.7 cm, and of the 9.6 cm under them. All marks stand at the 19 joins that the script finds in the top part.*

[`benchmarks/joins.py`](../benchmarks/joins.py) looks for them by one rule, over the whole strip. It takes the places where the papyrus stands out most, and asks which distance is commonest among them. A join is a place that has a neighbour at this distance and stands out at three quarters of the heights or more.

- **The top part has 19 joins,** between turns 19 and 65. 45 places stand out along its strip, and 17 pairs of them lie 170 mm apart, give or take 8. With as many places at random the commonest distance typically has 9 pairs, and in 4,000 tries never more than 14. Of the 18 gaps between the joins 15 are 169.5 ± 4 mm long. The other three are 153, 156 and 278 mm. In the long one another strong place stands 120 mm from one join and 159 mm from the other, so two of the sheets may have been narrower.
- **The rest of the scroll has them at the same places.** Below the top part, through the crushed middle and down to the lower edge, there is more papyrus at these 19 places too: by 1.13 spreads in the mean, where 19 places at random have 0.0 ± 0.12. In 200,000 tries they never come near it. The mean over the joins is above the rest in every one of the 36 bands of 5 mm between the two edges of the scroll. And if the numbers there might be off by whole turns, the joins say by how many: by none, at all 19.
- **Is that only because the barcode helped with the repairs?** It could be, since it reads the amount of papyrus too. So the script also takes the count of the lowest part as it was before any repair. There the number of a turn may be off by whole turns, but not its direction from the axis. If it may be off, the joins fit there as well, and better than at random directions in all of 20,000 tries that had the same freedom. They even say by how much that count was off: two turns too many inside turn 33, one too many from there to turn 52, one too few at turns 54 and 56. At 11 of these 14 joins that is just what the final count says. Further out, where the lowest part shows the joins less clearly, the two agree at one of five.
- **What it is good for.** The joins are a ruler inside the roll. They can check a count without ink and without any published piece, also between two parts that do not touch. The script does it for any count that `detour-roll` wrote, but DETOUR does not do it by itself yet.
- **What is open.** Further out than turn 58 the joins are not clear in the lowest 4 cm, and further out than turn 66 we do not see them at all. In the scan itself a doubled sheet is plain to see at some of them, but an automatic measurement of the thickness at ten of them did not settle it. In the sealed PHerc. 0211 a few places stand out at every height, but they are not evenly spaced.

The scroll team's code has an experiment that looks for such joins along traced fibres (`fiber_uv_kollesis.py`). As far as we know nobody has shown the joins of a closed roll in a row before, or checked a count with them.

## The scroll as one strip of text

[`detour-book`](commands.md#make-the-scroll-a-book) puts the published ink pictures of the 37 layers, and what `detour-read` has read beside them, on the numbered turns. Side by side in reading order the turns are [one strip](book.jpg) of 3.4 m. [The book](https://let-the-dreamers-rise.github.io/detour/PHerc0139.pdf) has a page for each of its columns, and [in your browser](https://let-the-dreamers-rise.github.io/detour/) you can walk along all of it.

The scribe wrote columns of nearly the same width. So if the turns are in the right order and none is lost, the columns should follow each other evenly along the whole strip, across every seam. They do: on the turns 68 to 29 that the layers cover, `detour-book` finds 38 columns, one every 7.4 cm (nine in ten between 7.2 and 7.6 cm).

- **Is that more than chance?** The best even row stands out from the strip by 5.9 standard errors. We cut the strip into pieces of 15 to 35 mm and joined them in random order, 40 times. The best row then typically reaches 2.9 standard errors, and 3.8 at most. `detour-book` makes this test on every scroll, and names no columns if the strip fails it.
- **Would a wrong count show?** A lost turn puts the columns on its two sides out of step, so the row fits better if it may break there. On the strip as DETOUR counted it no break helps much: by 0.25 at most, where the clear beginning of one column counts 1. Then we took the turns out one at a time, and put them in twice. For 17 turns the writing shows the loss in 14 cases and the doubling in 15, at the right place and with more gain than any break in the real strip has.
- **Where it is blind.** Another 13 turns are nearly as long as the columns are apart. A turn more or less there moves the columns by about one whole place, so it shows in only 3 and 2 cases. Within four columns of either end of the strip the check cannot say anything. And it is weaker where less is clear: with the outer turns that DETOUR read, no break helps by more than 0.35, but only 11 of 24 lost turns show, and 15 of 24 doubled ones.

`python benchmarks/columns.py strip book` repeats both tests on any scroll, in under a minute.

## Flat, and true to size

Papyrus does not stretch. So on a true surface every step of the grid is as long as it is on the papyrus, in every direction, and a letter drawn on that grid has its real shape. We measure the share of a surface on which no direction is off by more than 5%:

| PHerc. 0139 | on its own grid | laid flat by [`detour-flat`](commands.md#lay-surfaces-flat-true-to-size) |
|---|---|---|
| the 37 published layers, on the 2.4 µm scan | 95.5% (74.9% to 97.9%) | **98.3%** (96.0% to 99.6%) |
| the turns 28 to 73, as DETOUR counted them | 4.3% (3.3% to 5.1%) | **97.4%** (95.3% to 98.3%) |
| the 46 columns of [the book](https://let-the-dreamers-rise.github.io/detour/PHerc0139.pdf) | | 97.4% (94.8% to 98.4%) |

*Medians, and in brackets the lowest and the highest.*

- **The published layers** have been laid flat before, by the scroll team's own tools. `detour-flat` brings every one of the 37 nearer to its true size. The one that gains most is w055, from 74.9% to 96.0%.
- **A turn as it was counted is not a picture yet.** Its columns of points are rays, and where a sheet runs aslant to them they stand far apart. On half of the papyrus some direction is off by more than a quarter. So `detour-where --missing` and `detour-book` lay every surface flat before they write it.
- **An ink model reads a flat surface a little better,** on the one turn where we tried it. It lies in 18 mm of PHerc. 0139, and the published ink of four layers covers most of it. We read it with Argus V3, once on its own grid and once laid flat, and compared both with that ink. Flat, they agree with r = 0.690 instead of 0.671, and the best F score is 0.670 instead of 0.653. We drew the turn again from blocks of 5 mm: in 95% of the draws the gain in r was between 0.005 and 0.031.
- **Crushed papyrus is harder.** Of a turn of the sealed scroll PHerc. 0211 that we laid flat, 77% is true to size, and 1% was before.

`detour-flat` prints both shares for every surface that it lays flat, whoever traced it.

## The axis, without hand marks

Every tool that counts turns has to know where the core of the roll is, at every height. The official axis files (umbilicus) were made by hand, with 49 to 391 points per scroll, and six of the 13 sealed scrolls have no official one. DETOUR finds the axis in the surface prediction, in at most three minutes per scroll. It warms the papyrus of a cross-section evenly in the computer and keeps the outside cold. Heat runs easily along a sheet and badly from one sheet to the next, so a place gets the warmer, the more turns lie around it, whatever shape the roll was pressed into. The axis is the smoothest path through the warmest places of all heights.

![The 13 sealed scrolls, coloured by warmth, with the axis that DETOUR found and the one made by hand](cores.jpg)

*The 13 sealed scrolls of the 2027 Grand Prize at the middle of their height, all at one scale. The redder, the warmer. Cross: the axis that DETOUR found. Circle: the official one. Square: one that a volunteer, [Aleksei Drobkov](https://github.com/AlexeyDrobkovStrikesBack/herculaneum-umbilici), made by hand.*

From the middle of a roll a straight ray meets as many sheets as the ray that runs the other way. [`benchmarks/known_axis.py`](../benchmarks/known_axis.py) counts them every 10 mm of the height, in the inner half of the roll. Half of the difference says how many sheets an axis lies off the middle:

| 16 scrolls | made by hand | DETOUR | official automatic tool |
|---|---|---|---|
| sheets off the middle, typical scroll | 5.0 | 4.5 | 4.3 |
| the same, worst scroll | 22.5 | 9.5 | 21.0 |
| distance from the hand-made axis, typical scroll | | 1.3 mm | 1.4 mm |

So DETOUR's axis is about as good as one made by hand, and about as good as that of the official automatic tool. That tool, `vc_gen_umbilicus`, reads the scan's normal grids, which are one more set of files. DETOUR reads only the map that it counts on. The measure takes the inner half of the roll from DETOUR's own heat map, which may favour DETOUR a little. Files made by hand have slips of their own: in that of PHerc. 0211 two points only 14 slices apart (z 16,052 and 16,066) lie 16 mm away from each other, [and that broke a count](#pherc-0211-nearly-the-whole-scroll).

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

## Which way the papyrus winds

A count has to know whether the papyrus runs inwards or outwards as one goes round the core, and the spiral fitter asks for it too. The team's catalog says so for most scans, and DETOUR looks it up. It can also see it by itself: it joins the pieces of papyrus into sheets, the surest links first, and never joins two pieces that lie on each other. A sheet that has gone once round and comes to lie next to itself shows the direction.

On six scrolls for which the catalog knows the answer enough sheets can be followed that far: PHerc. 0139, 0211, 0800, 0826, 1447 and Paris 4. On every one of them at least 95% of what was followed agrees with the catalog. In seven of the sealed scrolls the sheets are too broken, PHerc. 0125, 0191, 0257, 0358, 0813, 1218 and 1545, and the command says that it cannot tell. For PHerc. 0125 the catalog does not say either.

**Which end of a scroll is up?** By the scroll team's rule every rolled scroll shows the same spiral when one looks at it from its top. So the direction also tells whether the heights of a scan count from the top of the scroll or from its bottom, and without that a page may come out upside down. The catalog leaves this open for nine scrolls: PHerc. 0125, 0332, 0490A, 0490B, 0846A, 1203, 1451, MAN 5 and MAN Bp. In PHerc. 1203 the sheets that can be followed all wind outwards, so its heights count from the bottom up, if the team's rule holds. `roll.json` says so for every scroll whose direction is known.

## Sealed scrolls of the 2027 Grand Prize

All 13 sealed scrolls have the two public files that `detour-roll` needs. None of them is an easy roll.

### PHerc. 0211, nearly the whole scroll

![A cut through PHerc. 0211, crushed to a wedge: every turn is a line in its own colour, and the lines follow the sheets round every corner. Below, eight cuts through the whole height, coloured like the rings of a tree, ten turns to a colour](sealed_0211.jpg)

*Above: one of the cuts that `detour-roll` draws, half-way up the fourth of eight slabs. Below: one cut through each slab, from the top of the scroll to its bottom, all at one scale.*

**You can load this strip:** `detour-get PHerc0211` ([how](commands.md#load-a-scroll-that-is-numbered-already)).

We counted PHerc. 0211 from z 1,702 to 18,398, which is 15.6 of the 17 cm of papyrus that the scan holds. The axis file is the scroll team's, and it was made by hand. All other steps ran by themselves, on four CPU cores and without a graphics card. The result is 110 turns in one numbered strip: 8,506 cm² of papyrus, of which 2,733 cm² are holes that DETOUR filled in. The largest piece without a gap is 8,083 cm².

**Nobody can check these numbers yet.** This is what can be said about them:

- **The inner end.** A scroll has one inner end, so the innermost turn must have the same number at every height. At seven of the eight heights in the picture it is number 22 to 24. In the last 2.2 cm, at the bottom of the scroll, it is 14, so the numbers there are about eight too low.
- **From row to row.** A sheet must keep its number from one row of points to the next, 75 µm away. In a typical row 95% of the points do. At two heights, 11.7 to 11.9 and 14.1 to 14.6 cm below the top of the scroll, fewer than half do. So a turn may have one number above such a place and another one below it.
- **Why there.** At exactly these two heights the axis file jumps to the side, by 10 and by 17 mm, and the rays on which DETOUR counts jumped with it. The axis that DETOUR now finds by itself stays within 0.3 mm of the core at both places, where the file is up to 11.5 mm away from it. We counted about 1 cm round each of them again with that axis. **The upper place has closed:** at least 92% of the points keep their number from any row to the next, where it was 13% before. **The lower one has not.** There the core of the roll really runs 17 mm to the side within 3 to 4 mm of height, and round it, from z 14,600 to 17,200, the roll is crushed like an accordion. Whole stretches of its sheets lie almost level, so a level cut runs along them and not across. To follow them DETOUR would have to cut the scan at a slant, and it can't yet.
- **The barcode** ([step 7](how-it-works.md)) confirms 569 cm², all of it between 4.7 and 8.6 cm below the top.
- **The one published piece** of this scroll, [more on it below](#pherc-0211-rows-of-strokes-beside-the-first-letters), has 68% of its area on one of DETOUR's sheets. A count of the 3.8 cm round it alone gave the same answer.

`detour-roll` finds the first two by itself and says so when it is done. [How well it finds its own mistakes](#how-well-detour-finds-its-own-mistakes)

### The others, a few millimetres each

PHerc. 0125 was pressed flat, to about 68 by 36 mm, and both ends are folded over.

![A cross-section of PHerc. 0125: the scan, and the same scan with every turn in its own colour](sealed.jpg)

*PHerc. 0125 with every turn in its own colour: 85 turns in 18.5 mm of its height, 797 cm² of papyrus, numbered in about 25 minutes on four CPU cores, with the scroll team's axis file. Six colours repeat, so that neighbouring turns differ. The thin lines outside the papyrus are the wall of its holder. Nobody can check these numbers yet, and [which way this scroll winds](#which-way-the-papyrus-winds) is not known.*

![13 mm of a fold of PHerc. 0125: the scan, and the turns](sealed_fold.jpg)

*13 × 13 mm of the right-hand fold. The turns run through it without a break in their order.*

And 12 of the 13, each over about 5 mm in the middle of its height, with nothing but the scan and its surface prediction. PHerc. 0268, which has [two cores side by side](how-it-works.md#limits), is still to come.

| Scroll | Turns | Papyrus | of it filled holes | Largest piece without a gap | Winds |
|---|---|---|---|---|---|
| PHerc. 0125 | 86 | 310 cm² | 74 cm² | 163 cm² | not known, counted as outwards |
| PHerc. 0191 | 106 | 351 cm² | 147 cm² | 209 cm² | outwards |
| PHerc. 0211 | 71 | 220 cm² | 48 cm² | 160 cm² | inwards |
| PHerc. 0257 | 84 | 261 cm² | 97 cm² | 224 cm² | outwards |
| PHerc. 0358 | 110 | 317 cm² | 121 cm² | 108 cm² | inwards |
| PHerc. 0800 | 113 | 404 cm² | 99 cm² | 219 cm² | outwards |
| PHerc. 0813 | 110 | 253 cm² | 93 cm² | 82 cm² | outwards |
| PHerc. 0826 | 72 | 241 cm² | 81 cm² | 111 cm² | inwards |
| PHerc. 1203 | 88 | 233 cm² | 73 cm² | 41 cm² | outwards |
| PHerc. 1218 | 70 | 184 cm² | 41 cm² | 71 cm² | outwards |
| PHerc. 1447 | 98 | 296 cm² | 72 cm² | 250 cm² | inwards |
| PHerc. 1545 | 67 | 164 cm² | 40 cm² | 77 cm² | inwards |

A large piece without a gap means that the sheets hold together there. It does not mean that they are numbered right, which nobody can check yet.

On two of them published pieces test the count, and DETOUR knew nothing of them:

- **PHerc. 0800:** six small surfaces that the scroll team's software grew by itself. In a count of 5 mm they come out on six turns in a row, with 68% to 98% of each on one sheet.
- **PHerc. 1447:** three published wraps of it with letters on them, w058, w060 and w062, are two turns apart by their names. In a count of 3.2 cm (104 turns, 1,899 cm², 36 minutes) DETOUR puts them on its turns 44, 46 and 48. But only 36% to 44% of each wrap lies on one of its sheets, because this roll is torn at two places. We also read turns 43, 45, 47 and 49, which nobody has traced, with [Argus V3](https://huggingface.co/ruiconte/argus-v3). It finds the known letters on the wraps, and on these four turns only a few dark strokes, nothing that we would call a letter.

### PHerc. 0211: rows of strokes beside the first letters

One piece of this scroll is published, 57 by 16 mm, 7.9 cm². Priyank Aranke read three lines on it and won a First Letters prize for them in November 2026. DETOUR numbered the 3.8 cm of the scroll round it (z 5,798 to 9,886): 87 turns and 1,827 cm², of which 378 cm² are filled holes. It knew nothing of the piece. `detour-where` finds 68% of the piece on one of DETOUR's sheets, from turn 23.9 to 25.5, and 24% one turn further out: the two part by one sheet between two folds in which the papyrus is torn, and we can't tell which of them slipped there.

![Two turns of PHerc. 0211, each read by two ink models: rows of strokes above and below the published piece, and two places larger](next_lines.jpg)

*The right halves of turns 25 and 24, 38 mm high, read by `detour-read` with [Argus V3](https://huggingface.co/ruiconte/argus-v3) and, as a separate run, with [Reader V4](https://huggingface.co/domenicor046/reader-v4). Sand: within 56 µm of the published piece. Blue: papyrus that no published piece covers. Dots: the rows of the three known lines. Rings: the same spacing carried on, from those three lines alone.*

Where the piece lies on DETOUR's turns our readings show its letters (correlation with the published picture 0.64, 0.73 and 0.74 on turns 25, 24 and 23). What speaks for the strokes above and below it:

- **They stand where the next lines should be.** The place and the spacing of the three known lines predict the other rows. With the strokes outside the piece shifted up or down at random, 1 of about 190 tries fits as well (both models together; Argus V3 alone 1 in 480, Reader V4 alone 1 in 36).
- **The rows run on round the scroll.** On twelve turns in a row, 20 to 31, the strokes that Argus V3 sees stand in rows 4.7 mm apart. None of 1,000 shufflings comes out as even. With the turns that hold a part of the piece left out it is 4.8 mm, and 14 of 1,000 do as well.
- **Two models by two authors see the same strokes** at the two places that are drawn larger.

What does not:

- **That the two models agree is no proof.** They agree just as well (correlation 0.61 to 0.77) on turns where neither shows a clear letter as on the turns with the known lines (0.66 to 0.76). Both may simply see the same dark spots.
- Neither model's page says whether this scroll was part of its training.
- Nobody can check yet how right the turn numbers on this scroll are.
- No papyrologist has looked. The published piece is a crop of a larger one, so its author may have seen some of these rows before us.

We also read 27 turns in the 5 mm below (z 9,941 to 10,445), and there we saw only blotches.

## How well DETOUR finds its own mistakes

When `detour-roll` is done, it [asks three questions about its own count](commands.md#count-the-turns-of-a-scroll). The first two find the places where a count breaks: a slab whose innermost turn has another number, and a height across which most sheets do not keep theirs. On PHerc. 0211 they name exactly its [two bad places](#pherc-0211-nearly-the-whole-scroll). But they are blind to a mistake that creeps in over many rows, and to one that stays within a part of the roll.

The third question is for those: does a turn look the same at every height? DETOUR compares every 9.6 mm of the height with all the others. Where a group of turns looks like other turns at most of the other heights, it names them and says how many turns they are off. We tried this where the mistakes are known:

| The count | Wrong places that it names | Right places that it blames |
|---|---|---|
| PHerc. 0139, seven counts with one wrong slab each, turns 8 to 67 | 385 of 389, 367 of them with the right number of turns | 10 of 290 |
| the same, turns 68 to 79 | 11 of 59 | 1 of 17 |
| the same, from turn 80 on | none | none |
| PHerc. 1447 with 45 planted mistakes, turns 56 to 87 | most of each | none |
| the same, turns 40 to 55 | about half of each | none |
| the same, turns 8 to 39 | none | none |
| PHerc. 1447 as we counted it | | none |

A place is four turns by a quarter of the circle by 9.6 mm of height. In each of the seven counts one slab of 19 mm has the numbers that it gets when it is counted alone, moved by up to three turns, and all other heights have those of our count after [the first repair](#the-whole-scroll-from-edge-to-edge). PHerc. 1447 is a sealed scroll of which we counted 3 cm, just enough for three heights. There we moved one height at a time by one or two turns, 16 turns wide. Further in only two of its three heights can be compared, and of two that differ nobody can say which one is right. So DETOUR says nothing there. It also misses mistakes that stay within a part of the circle. In one of our trials a patch on a quarter of it, one turn off in 19 mm of the height, went unnamed. And in our count of the whole scroll it named none of the 22 patches that the second repair mended. What it knows about papyrus it has learned from PHerc. 0139.

**It can raise a false alarm, too.** On [the whole of PHerc. 0139](#the-whole-scroll-from-edge-to-edge) it names the turns 68 to 75 in the lowest 3.8 cm, and 68 to 71 in the top 1.9 cm, as one too low. At first we believed it, because the barcode of these turns does look like that of the next turn there. Then we counted these slabs again, once with the numbers that it proposes and once without. With its numbers the sheets are torn more in all three slabs, and all heights together agree less. So the numbers stay as they are. Further out than turn 67, take what it says as a question. Nothing that we have read lies in either place.

## How well DETOUR mends its own count

Since version 0.3.0 `detour-roll` [puts right by itself](how-it-works.md) what most heights of a scroll say against one of them. We held it against counts of PHerc. 0139 with known mistakes. "Final" means [our count after both repairs](#the-whole-scroll-from-edge-to-edge):

| The count that it starts from | Turns 8 to 67 with their final number, before → after | Turns 68 to 99 |
|---|---|---|
| the whole scroll as it was before our second repair | 93.0 → 97.7% | 99.3 → 99.5% |
| its top 7.7 cm alone | 97.7 → 99.3% | 99.1 → 99.1% |
| its lower 9.6 cm alone | 91.1 → 91.2% | 99.2 → 99.8% |
| the lowest 5.7 cm alone, before any repair | 52.2 → 52.2% | 0.0 → 0.0% |
| the final count, which is right by this measure | 100.00 → 99.97% | 100.00 → 100.00% |
| the final count, but the slab 0 to 1.9 cm below the top as it is when counted alone | 94.5 → 98.9% | 94.2 → 94.1% |
| the final count, but the slab 3.8 to 5.8 cm below the top as it is when counted alone | 93.6 → 99.6% | 94.1 → 94.5% |
| the final count, but the slab 5.8 to 7.7 cm below the top as it is when counted alone | 91.4 → 98.4% | 85.5 → 85.1% |
| the final count, but the slab 7.7 to 9.6 cm below the top as it is when counted alone | 91.1 → 95.7% | 82.7 → 82.6% |
| the final count, but the slab 11.5 to 13.4 cm below the top as it is when counted alone | 93.8 → 97.0% | 86.7 → 86.1% |
| the final count, but the slab 13.4 to 15.4 cm below the top as it is when counted alone | 94.0 → 94.8% | 90.4 → 89.1% |

On 3 cm of the sealed PHerc. 1447 nobody knows the right numbers, but its heights agree with each other. There the command must do no harm. It compared the innermost 36 turns, changed nothing, and wrote the same 103 turns as before.

The whole command, run anew on the top 7.7 cm, gave 1.3% of the papyrus another number. After that 36 of the 37 published layers lie mostly on the turn of their own number, and 72.7% of all their points do. That is the same as after our own repair, to the last digit that we print.

What these numbers don't show:

- **The final count is no ground truth.** We made it from the same idea with a longer chain of scripts. So the table shows that the command does that work, not that every number is true. The published layers and the [glued joins](#the-sheets-it-was-glued-from) are what speaks for the final count from outside.
- **It can't help where most heights share a mistake.** The lowest 5.7 cm before any repair are such a case: all of its three slabs had lost turns, and the command left them as they were.
- **It can make a turn worse.** A height that is right can be outvoted by others that share a mistake. Therefore an area only gets new numbers if they tear the sheets by at most 90% of what they mend. We chose this limit on PHerc. 0139 too.
- **It hardly helps far outside.** There the turns of PHerc. 0139 look too different from height to height. From turn 68 on the trials ended between 1.3 points worse and 0.7 points better than they began.
- **It needs about 29 mm of height,** since a height can only be judged by at least two others.

## Where it still fails

- **Near the core.** In PHerc. Paris 4 a thick sheet splits in two near the core for half a turn, and DETOUR counts it twice. All turns outside it are then one too high on that side.
- **Where whole turns are pressed together.** The middle of PHerc. 0139 is crushed. We counted 3.8 cm of it by themselves (z 26,500 to 42,200). Where that part meets the published layers its numbers fall behind them, by two turns near w034 and by one or two more near w050. The [barcode](how-it-works.md) of whole slabs did not notice. Nor does it help to count the good heights above along with it: in a count of all 8.3 cm (z 7,400 to 42,085) the crushed end pulled them off by a turn from w035 outwards, where the count of the upper 5.7 cm alone is in step with all 37 layers. So if a part of a scroll is crushed, leave it out with `--z0` and `--z1`. The lowest 5.7 cm, below the crushed part, look regular again, and there too DETOUR lost two to five turns. `detour-roll` now compares all heights with each other and [names the larger of these mistakes](#how-well-detour-finds-its-own-mistakes), and [mends](#how-well-detour-mends-its-own-count) what most of them show. It can't help where most heights have lost the same turns, as they had in these lowest 5.7 cm.
- **Where a roll is crushed from end to end.** DETOUR follows the sheets in level cuts through the scan. [14 cm down in PHerc. 0211](#pherc-0211-nearly-the-whole-scroll) the roll is folded like an accordion: its sheets lie almost level there, and the count loses its place.
- **Broken papyrus.** Where a fold has ground the sheets to pieces the surface prediction breaks up, and DETOUR leaves a gap. In PHerc. 0125 the dense fan at the upper left and the tip at the lower left are empty.
- **Where nothing can check it.** DETOUR compares different heights of a scroll with each other ([step 7](how-it-works.md)). That shows whether they agree. It does not prove that they are right.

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

The comparison [side by side with other tools](#side-by-side-with-other-tools) needs no download beside the strip. The file holds 100,000 points of the papyrus that people traced, so the answer can be off from the one in the table by up to about 0.3 percent of the points:

```bash
python benchmarks/traced_papyrus.py paris4 benchmarks/paris4_traced.npz
```

For PHerc. 0139 take the command [for that scroll](commands.md#count-the-turns-of-a-scroll) with `--z0 7400 --z1 31100 --judge judges/without_pherc0139.npz`, and the file `benchmarks/pherc0139_traced.npz`. That judge has learned from the 48-turn sheet of PHerc. Paris 4 alone. The judge that comes with DETOUR has learned from both scrolls. Then see where the 37 published layers lie, in about three minutes and with a download of 0.8 GB, and how evenly the columns follow each other:

```bash
detour-where strip $(cat benchmarks/pherc0139_layers.txt) -o layers
detour-book strip --published -o book
python benchmarks/columns.py strip book
```

The joins of [the glued sheets](#the-sheets-it-was-glued-from) take a few seconds and no download, because what DETOUR measured on PHerc. 0139 lies in the repository. With one or more folders that `detour-roll` wrote in place of the file, the script looks for the joins of another scroll:

```bash
python benchmarks/joins.py benchmarks/pherc0139_papyrus.npz
```

The rows of strokes [in the crushed middle](#the-crushed-middle) and [at the bottom of that scroll](#the-lowest-part-of-the-scroll) take three minutes and no download either. The file holds how much ink the 18 and the 29 turns carry at each height, and the same for the seven turns that they are compared with. With pictures that `detour-read` made in place of the file, the script asks other surfaces the same questions:

```bash
python benchmarks/rows.py benchmarks/pherc0139_rows.npz
```

The [two tests below the published layers](#below-the-published-layers) take a second. The file holds the ink of all 44 pieces and of the published layers above them. With the folder of a strip and that of its book in place of the file, the script asks another scroll:

```bash
python benchmarks/below.py benchmarks/pherc0139_below.npz
```

The axes are compared by [`benchmarks/known_axis.py`](../benchmarks/known_axis.py), which takes a surface prediction, its scan and any number of umbilicus files.
