# Results, and how to repeat them

All scans, surface predictions, axes, marks and hand-checked sheets here are Vesuvius Challenge open data. DETOUR has one learned part, a small model that judges how many turns lie between two lines. In every test below where the answer is known, the judge had never seen that scroll. The two judges used are in [`judges/`](../judges), and the [tests can be repeated](#repeat-the-tests). A handful of fixed settings, such as the price of a broken link, are the same for all scrolls. They were chosen while we worked on PHerc. 0139 and PHerc. Paris 4. Most areas on this page are from versions before 0.3.1, whose surfaces were not smoothed at the end. A smooth surface measures up to half a percent less than a rough one on the same papyrus.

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
| SpiraFolia 0.5.0 | 74.8% | 91.5% | 99.3% | 68.4% |
| **DETOUR 0.4.0** | **74.2%** | **91.6%** | **99.3%** | **68.0%** |
| [sheetwalk](https://github.com/musicowololo-source/sheetwalk) 1.1.0 | 67.7% | 88.8% | 99.1% | 60.1% |
| [turncount](https://github.com/YKZidan/turncount) | 65.8% | 61.6% | 98.9% | 40.5% |

DETOUR's row is what `detour-roll` makes of the top 7.7 cm of the scroll. When we count the [whole scroll in one piece](#the-whole-scroll-from-edge-to-edge) it gets 67.1% here.

**PHerc. Paris 4,** 7.4 mm of its height. The papyrus is that of 22 segments made by hand, at the places where the surface prediction shows them clearly:

| | Covered | Right where covered | At most one turn off | Right, of all points |
|---|---|---|---|---|
| sheetwalk 1.1.0 | 79.6% | 97.9% | 99.9% | 77.9% |
| **DETOUR 0.4.0** | **76.4%** | **98.7%** | **99.9%** | **75.4%** |
| SpiraFolia 0.5.0 | 79.0% | 95.1% | 99.8% | 75.1% |
| turncount | 73.0% | 94.3% | 99.9% | 68.8% |
| official fit, Sept 2026, with hand marks and a graphics card | 78.3% | 99.0% | 100.0% | 77.5% |

The numbers of the other tools are from SpiraFolia's page. Those of DETOUR and of the official fit are ours. On both scrolls DETOUR's judge had never seen the scroll.

**Three more heights of PHerc. Paris 4.** The same page scores the other tools at three more heights of this scroll. We counted each of them by the scroll's name alone, and the judge had never seen this scroll. Right, of all points:

| Height, in voxels of 9.6 µm | sheetwalk | SpiraFolia | DETOUR 0.4.0 | the same with `--fibres` | turncount |
|---|---|---|---|---|---|
| z 8,320 to 9,088 | 77.8% | 78.5% | **66.8%** | **73.5%** | 64.0% |
| z 9,984 to 10,752 | 66.5% | 66.1% | **53.9%** | **54.8%** | 43.2% |
| z 13,824 to 14,592 | 74.6% | 72.8% | **69.5%** | **71.2%** | 67.5% |
| z 15,232 to 16,000, the table above | 77.9% | 75.1% | **75.4%** | **75.4%** | 68.8% |

`--fibres` is an option that DETOUR has [learned from SpiraFolia](#what-we-took-over-from-these-tools).

- **DETOUR is second in one of these five tests, and third in the other four.** On PHerc. 0139 it is 0.4 points behind SpiraFolia. Version 0.3.1 was half a point ahead of it. The bullet on smoothing below says why we gave that up. At the three new heights DETOUR falls behind sheetwalk and SpiraFolia by 3 to 13 points, and with `--fibres` by 2 to 12.
- **What goes wrong there is the count.** Where DETOUR has a surface its turn is right at 98.7% of the points in the table above, but at 87.4%, 79.4% and 95.1% at the three new heights. Most of the rest is one turn off.
- **A stricter test shows where.** The rule gives every segment its own best number. So it can't see a whole segment that is numbered too high. At z 15,232 the official fit, the names of the segments and DETOUR all agree, so we tied the segments together there, and one number had to do for all of them. By this test DETOUR has the right turn at 97% of the points that it covers at z 15,232, 91% at 13,824, 83% at 8,320 and 70% at 9,984. At 8,320 most of the errors are one turn too many. They begin some 40 to 65 turns from the core, on a part of the way round.
- **Two gentler balances of the count did not mend it.** Each helped at one or two of these heights and did more harm at another. So the balance stays as it is. What did help is an idea of another tool: [papyrus fibres as threads](#what-we-took-over-from-these-tools).
- **It covers less than the best.** Most of the papyrus that it misses by this rule it passes a little further away: at z 15,232 it comes within 77 µm of 98.3% of the points. And a part of it is not DETOUR's: the traced surfaces have [waves of their own](#against-the-raw-scan-itself).
- **In another test of that page it lies between the others,** again at z 15,232. That test takes two points and asks whether the number of turns between them is right. For neighbouring turns DETOUR has 98.5% right, and 97.7% for points two or three turns apart. turncount has 99.0% and 98.9%, sheetwalk 98.7% and 99.1%, SpiraFolia 97.6% and 93.9%.
- **Smoothing wins points here, but too much of it is a fault.** The surfaces of version 0.3.0 were not smoothed at the end, and with them DETOUR reached 66.9% and 74.9%. Version 0.3.1 smoothed them over 0.6 mm to each side. We had chosen that width on PHerc. 0139 by this very test. The [raw scan](#against-the-raw-scan-itself) then showed that such a surface no longer follows the small waves of the papyrus. So version 0.4.0 smooths over 0.3 mm. At the four heights of PHerc. Paris 4 that changes next to nothing in this test: DETOUR has 66.8%, 53.9%, 69.5% and 75.4%, and it had 66.9%, 53.8%, 69.1% and 75.4%. On PHerc. 0139 it costs points: on the top 7.7 cm DETOUR had 68.9% and has 68.0% now, and on the whole of that scroll 67.8% and 67.1%. The hand-made layers that this test compares with are smooth themselves, so it rewards smooth surfaces. Ink reads the same on smooth and on rough surfaces: over four pairs of a turn and a published layer the correlation with the published ink is 0.58 on the smooth ones and 0.59 on the rough ones, and chance makes differences of that size.
- **Some of the errors are in the layers.** Published layers slide from one sheet to the next. A volunteer, cwklurks, has built [a tool that undoes this](https://github.com/cwklurks/layerslip) and published [ten layers of PHerc. 0139 in a corrected form](https://huggingface.co/datasets/connaaa/PHerc0139-windings-40-49-layerslip), w040 to w049, made without DETOUR. On the published form of these ten DETOUR has the right turn at 73% of the points that it covers, and on the corrected one at 96%.
- **Is our copy of the test the same?** SpiraFolia's page scores the official fit too, by a softer form of the rule, where a surface may lie up to 20 voxels away: 92.9% on the right turn, 99.9% at most one off. Our copy gives it 93.2% and 99.8%. One thing favours DETOUR a little. The layers of PHerc. 0139 were traced on the 2.4 µm scan, where DETOUR works too. The others work on the 9.4 µm scan, and the official map from one scan to the other is typically off by 7 µm.

### Along fibres that people traced by hand

The scroll team has traced single papyrus fibres of PHerc. 0139 by hand, from near its top to near its bottom. A fibre lies in one sheet, so along its way the turn number must not change. TAUIL-Abd-Elilah has written [a program](https://github.com/TAUIL-Abd-Elilah/spiral-fit-repair) that asks how much of the fibres' length keeps one number, to within a quarter of a turn. It is the one test from outside that covers the whole height of the scroll, the crushed middle included. We ran it unchanged on [the whole scroll as DETOUR numbered it](#the-whole-scroll-from-edge-to-edge), with the three sets of fibres that its page uses:

| Length of the fibres that keeps its turn | Most of the height, 34.8 m | 4.4 to 6.9 cm below the top, 8.6 m | 7.0 to 9.8 cm, 3.6 m |
|---|---|---|---|
| pherc139-unrolled 1.1 | 49.6% | 55.1% | 50.5% |
| sheetwalk | 46.1% | 50.8% | 49.6% |
| **DETOUR, cut at a straight line** | **39.6%** | **45.3%** | **40.0%** |
| **DETOUR, as it writes its turns** | **37.4%** | **44.5%** | **40.2%** |
| the official spiral fit, repaired by spiral-fit-repair | 39.6% | 48.4% | 51.5% |
| the official spiral fit as it is | 31.5% | 35.1% | 37.8% |

- **DETOUR does not lead here.** The two other unrollings keep more in all three sets. The repaired official fit keeps more in the two smaller ones, and in the first it is level with the better of DETOUR's two rows. Only the official fit as it is keeps less.
- **The count in two parts did better.** We tried this test first on our earlier count of the scroll, in two parts. It kept 42.1%, 48.2% and 43.9% when cut at a straight line, and 39.8%, 47.2% and 44.3% as written. Nine tenths of what the one piece loses against it lie on the turns up to 64, at all heights, and we don't know yet why. We don't choose between counts by these fibres, so the one piece stays.
- **Why two rows?** The program cuts every turn at a straight line from the axis. DETOUR's turns begin at one of its bent rays, which lies 4% of a turn away from that line on average. A fibre that crosses the strip between the two changes its number there, though the surface under it is the same. For the first of the two rows we gave these points, 4.5% of all, the number of the neighbouring turn.
- **Where it loses.** We read the same fibres ourselves, along DETOUR's bent line. On its turns 8 to 64 it keeps 47% to 56% of the length, on the turns 64 to 96 only 34%, and 44% of the length lies there. From 9.9 to 12.1 cm below the top, where most of the roll is crushed, it is 32%. At 16% of the length DETOUR has no sheet on one side of the fibre or on both, and that counts as lost. With the others it is 10% to 15%. The rest is places where the number jumps.
- **Who knew the fibres?** The author of pherc139-unrolled chose between settings with them, and says so. DETOUR has never seen them, and we don't tune it on them.
- **Do we use the program as its author does?** We ran it once on the published surfaces of pherc139-unrolled. That gave 47.6% in the first column, where the page has 49.6%. The page reads them on a finer grid, which by its own words is worth about one point.
- **How sharp is this ruler?** Less sharp than it looks. PHerc. Paris 4 has hand-traced fibres too, and sheets that the scroll team made by hand. At the four heights of the strict test above, 2.4 m of its fibres run where there are two of these sheets one turn apart and two of DETOUR's. By a simpler measure of our own we asked how much of that length lies within a quarter of a turn of its fibre's middle number. On the sheets made by hand it is 49.6%, on DETOUR's 61.8%. The gap is 12 points, and 8 to 16 when the 172 fibres are drawn again at random. Within half a turn it is 78% and 82%, and within a whole turn 96% and 95%, which is no clear difference. So even sheets made by hand keep only half of the length to within a quarter turn. This is well-kept papyrus and an eighth of the fibres there. It says nothing about the outer turns, where DETOUR loses most.

### Against the raw scan itself

All these tests take papyrus that people traced as the truth. But how exactly does such a trace follow its papyrus? The CT scan can answer that, and it takes no work by hand. The inner side of a sheet, the one that was written on, is an edge in the scan: air in front of it, papyrus behind it. A surface that follows its sheet exactly keeps one distance from this edge. So [our script](../benchmarks/papyrus_edge.py) measures how much the distance varies from place to place. It takes patches of 0.6 by 0.6 mm, the same ones for every tool, and gives the spread of the distances. Less is better. If the edge lay anywhere by chance, the spread would be 42 µm. We took two blocks of the scan at every height, 1.2 mm high each, and every patch in them. sheetwalk and pherc139-unrolled are the tools whose surfaces of these scrolls we could load.

| Spread, in µm | Traced by hand | sheetwalk 1.1.0 | pherc139-unrolled | DETOUR 0.3.2 | DETOUR 0.4.0 |
|---|---|---|---|---|---|
| PHerc. Paris 4, z 8,320 | 25.3 | 19.2 |  | 17.1 | **12.8** |
| PHerc. Paris 4, z 9,984 | 28.8 | 20.9 |  | 16.9 | **14.8** |
| PHerc. Paris 4, z 13,824 | 27.0 | 23.3 |  | 21.4 | **14.5** |
| PHerc. Paris 4, z 15,232 | 26.1 | 21.3 |  | 20.4 | **13.4** |
| PHerc. 0139, in its 2.4 µm scan | 18.6 | 11.0 | 11.8 | 15.2 | **9.7** |
| PHerc. 0139, in its 9.4 µm scan | 18.5 | 12.1 | 10.6 | 16.2 | **10.1** |

![A cut through the raw CT scan along 17 mm of one sheet of papyrus, in three rows. The bright sheet rises and falls in small waves. The surface that people traced by hand, a dashed orange line, runs straight through some of them. DETOUR's, a blue line, goes along with most](edge.jpg)

*One sheet of PHerc. Paris 4 near z 8,320, cut across and laid straight. Its written side is the lower edge of the bright band. We took the stretch on which the surfaces scatter most nearly as they do in the whole test at this height, and the numbers are those of the whole test. Scan: Vesuvius Challenge, CC BY-NC 4.0.*

- **DETOUR's surfaces follow their sheets more steadily than the others in every row,** and about twice as steadily as those that people made by hand, which the tests above take as the truth. Where a trace and DETOUR's surface part, that goes along with the waves of the trace (correlation 0.53 to 0.61 at the four heights, measured along DETOUR's rays) and hardly with those of DETOUR (0.07 to 0.13). So a part of what DETOUR "does not cover" above is not DETOUR's error.
- **The test found a fault in DETOUR.** Version 0.3.1 smoothed its surfaces over 0.6 mm to each side, because that gave the most points in the strict test on PHerc. 0139. The scan shows the price: such a surface leaves out waves that the papyrus really has. On PHerc. 0139 DETOUR 0.3.2 fell behind sheetwalk and pherc139-unrolled there. Version 0.4.0 smooths half as far.
- **What this test can't tell.** It doesn't say whether a turn has the right number. It looks only where all surfaces have the same sheet and its edge is clear under each of them, at 57% to 84% of the patches. It sees no wave that is narrower than 0.6 mm: in the narrow dents of the picture all three surfaces, DETOUR's too, lie above the bottom.
- **Does DETOUR have an advantage?** It works from a prediction that was made from the 2.4 µm scan, the one that this test reads too. That is why the last row takes the other scan of PHerc. 0139, which this prediction was not made from, and in which pherc139-unrolled was made.

### Surfaces set onto their papyrus

The raw scan can do more than judge. [`detour-snap`](commands.md#set-surfaces-onto-their-papyrus) looks for the written edge of the sheet beside every place of a surface, and moves the surface until it keeps one distance from that edge. It does so for any surface, whoever made it.

To measure the result in the same scan would prove little: we would only learn that the command does what it says. But PHerc. 0139 was scanned twice, once at 78 keV with voxels of 2.4 µm and once at 113 keV with voxels of 9.4 µm. So we set the surfaces in one scan and measured them in the other, with the script of the test above, at 1,718 and 1,605 patches. The scroll team's own map between the two scans carries them over. The command read both scans at about 19 µm, which is its default.

| How far the surface strays, in µm | The 37 published layers | sheetwalk 1.1.0 | pherc139-unrolled | DETOUR 0.4.0 |
|---|---|---|---|---|
| As made, measured in the 9.4 µm scan | 18.5 | 12.0 | 10.6 | 10.0 |
| Set in the 2.4 µm scan, measured in the 9.4 µm scan | **8.0** | **5.6** | **6.0** | **5.6** |
| As made, measured in the 2.4 µm scan | 18.4 | 11.0 | 11.5 | 9.6 |
| Set in the 9.4 µm scan, measured in the 2.4 µm scan | **7.8** | **5.8** | **6.5** | **5.5** |

![Above, two strips of the raw CT scan along 18 mm of a published layer, which is drawn as a straight line. As published, the bright papyrus rises and falls across the line. After detour-snap it lies along the line. Below, dots show how far the surfaces of four makers stray from their papyrus, as made and after detour-snap](snap.jpg)

*PHerc. 0139, always measured in the scan that had no part in the setting. Above: layer w032, one of those that people made by hand. The written side of its papyrus is the upper edge of the bright band. We drew twelve pieces of the layers at random, and of all their stretches this is the one whose numbers come nearest to those of the whole test. Scan: Vesuvius Challenge, CC BY-NC 4.0.*

- **Everybody's surfaces come out about equally exact.** As they were made they stray by 10 to 18 µm. Set onto the papyrus, all of them stray by 6 to 8. A part of the rest is the map between the two scans, which is typically off by 7 µm.
- **Surfaces of different people come to lie on one another.** Two people's surfaces of one sheet lay 8 to 19 µm apart, by the same measure. After both were set, 4 to 7. This we measured with an earlier form of the command.
- **Beside the scroll team's own tool.** `vc_objrefine`, which VC3D calls to refine a surface, has the same purpose. We ran it with VC3D's default settings on a piece of each of the 37 layers, 6 mm wide and 1.2 mm high, and measured in the scan that neither program had read, at 158 patches. As published the pieces stray by 22.4 µm, after `vc_objrefine` by 14.6, after `detour-snap` by 7.2. Other settings may suit it better. We tried only the default ones, and the opposite direction, which did worse.
- **Ink reads the same on them, not better.** We read two strips of layer w046 in both scans with Argus V3, once as published and once set. The readings of the two scans agree with r = .892 and .852 as published, and with .887 and .848 as set. The model looks at 0.2 mm of depth, so a shift by 10 or 20 µm hardly matters to it. A single layer of the scan does gain: along one of the strips the step from the brightest layer to the darkest is 41 grey levels instead of 26, since more of the sheet lies in the same layer.
- **A second scroll.** A part of PHerc. Paris 4 was scanned a second time, too, at 137 keV. We set the surfaces in the first scan and measured them in the second one, at 148 patches. The hand-made segments come from 25.9 µm to 17.3, sheetwalk's windings from 27.9 to 9.5, DETOUR's from 17.3 to 10.9. The way from scan to scan was a trap here. The team's map leads over a third scan and is off by 17 µm, as much as what we want to measure. So we laid cubes of half a millimetre of one scan over the other one at 150 places and fitted a straight map to the shifts. No surface plays a part in it. At places that it had not seen it is off by 5 µm, and by 2 µm across the sheets. It lies in [`benchmarks/paris4_137kev.json`](../benchmarks/paris4_137kev.json).
- **Limits.** The test sees only places where every surface has its sheet within 56 µm, with a clear edge. It says how closely a surface follows its sheet, and nothing of whether that is the right sheet. The command moves nothing by more than 56 µm, so a surface on the wrong sheet stays there.

### What we took over from these tools

SpiraFolia, sheetwalk, turncount and pherc139-unrolled are open source under the MIT licence. So we read how the best of them work and tried their ideas on DETOUR. We tried them on PHerc. Paris 4, at the four heights above. An idea had to help there without doing harm at any height.

**One passed: papyrus fibres as threads.** The scroll team has made maps of the papyrus fibres in six scrolls. A fibre lies in one sheet. So where one runs over two pieces of a sheet, both belong to the same turn, also when the papyrus between them is torn or missing. SpiraFolia has shown how much these maps can help a count. DETOUR follows the fibres in its way, and [`detour-roll --fibres`](commands.md#count-the-turns-of-a-scroll) turns it on.

- **It mends the count.** With all segments tied together, as in the stricter test above, the right turn goes from 82.9% of the points that DETOUR covers to 90.7% at z 8,320, from 70.4% to 72.8% at 9,984 and from 90.9% to 92.6% at 13,824. At 15,232 it stays at 97%. Fibres of this scroll that people traced by hand keep their turn on more of their length: 46.9% where it was 42.5%, 33.0% where it was 29.0%, 48.8% where it was 46.4%, and 58.6% where it was 56.1%.
- **These numbers are practice, and they flatter.** We chose the settings at these four heights, and the network that drew the fibre map had learned from this very scroll.
- **On PHerc. 0139 it brings nothing.** The network had not learned from that scroll. We counted all of it once more, with fibres. The 37 published layers keep their numbers, the title stays on one sheet, and the turns fit each other a little better. But they agree a little less with the [independent unrolling](#the-whole-scroll-from-edge-to-edge): at 83.4% of its points on the turns 5 to 65, where it was 85.2%. So every number of PHerc. 0139 on these pages is that of the count without fibres, and `--fibres` is an option and not the rule.
- **A trap had to be closed first.** A fibre that a program follows can slip onto the next sheet, and then it ties two turns together. When every tie counted, whole turns were lost at z 13,824 and on PHerc. 0139. So a tie counts only where at least 60% of the fibres around it lead to the same sheet, and where two crossings or more stand behind it. sheetwalk cleans its own links by a similar vote, and we took that over too. It brings the share of wrong ties from 2% to 8% down to 1% to 5%.
- **Half the resolution of the fibre map is enough.** At voxels of 38 µm the ties are as often right as at 19 µm, for a seventh of the download. So DETOUR reads it at 38 µm.

**One looked good and failed: pulling the finished surfaces onto a second map.** sheetwalk pulls its finished windings onto the sheets of a surface map, and SpiraFolia builds its surfaces from the crests of that map. We moved every point of DETOUR's surfaces onto the crest next to it, by at most 28 µm. By the strict rule that gave 0.3 to 2.4 points more, at all four heights. Then we asked the raw scan, in the form of the test that we had first, along DETOUR's own rays and before the surfaces are smoothed for the last time. There the pull made the spread larger at all four heights: 12 to 15 µm, where it had been 9 to 10 µm. The surfaces had only come closer to the traced ones. So DETOUR does without it.

**The rest did not pass either.** Each of these helped at one or two heights and did harm at another, or helped nowhere:

- the scroll team's map of how many sheets fit into a gap, as a second opinion on every gap (sheetwalk and windvote use it)
- the surface map that the other tools read, for the count: with it DETOUR 0.3.2 had 67.0% and 53.7% of all points right at the first two heights, and with its own map 66.9% and 53.8%
- counting a doubtful face between two sheets once, and not once for every ray that crosses it. Hand-traced fibres of PHerc. Paris 4 kept their turn on up to 4 points more of their length, but PHerc. 0139 lost some 16 of its 105 turns
- a judge that has learned from whole faces between traced sheets, a cheaper price for "one turn more", rays half-way between DETOUR's own, and a gentler way of laying out the sheets

## PHerc. 0139, where 37 layers are published

Of this scroll 37 layers are published, w023 to w059, numbered from the inside out. DETOUR numbered 5.7 cm of its height, where 93% of their papyrus lies, in 24 minutes on four CPU cores: 111 turns with 3,382 cm² of papyrus. [`detour-where`](commands.md#give-any-piece-its-turn) says on which of these turns each published layer lies:

- **The numbers run in step from the first layer to the last,** 36 turns further out. 36 of the 37 layers lie mostly on the turn of their own number.
- **One layer, w046, lies mostly on the turn of w045.** It is the layer that has slid onto its neighbour's sheet, not DETOUR: the two are the same papyrus on 87% of their area. So are w041 and w042 on 80%.
- **Point by point,** 74% of the 1,417 cm² of the layers lie on the turn of their own number, 20% on another turn, and 7% near no turn.

![The numbered strip of PHerc. 0139 laid flat in the scan, and a part of it enlarged](strip.jpg)

*18 mm of this height as one strip, laid flat in the scan: 9.1 m long, in twelve rows. Black: no sheet. The outer turns of this scroll survive only on a part of their way round. Below, 69 mm of the strip enlarged, where the fibres of the papyrus run on across the whole piece.*

The judge that comes with DETOUR has learned from this scroll too. In a count of these 18 mm with either judge the numbers run in step with the layers. But the one that comes with DETOUR finds 118 turns there and the other 109: two more inside the first published layer and seven more outside the last one, where nothing can be checked. So take the outermost turns of this scroll as uncertain.

## Papyrus that no published layer has

`detour-where strip --published --missing` (see [what the published pieces leave out](commands.md#what-the-published-pieces-leave-out)) lays the 37 published layers of PHerc. 0139 on these 111 turns, and lists what is left. Between the first layer and the last one 377 cm² of papyrus lie in none of them. Outside the last one some 50 more turns follow.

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

The new count begins at another turn near the core, so its numbers are those of the first one less 5. We call it the second count. Where the sections below give the number of a turn, they mean this count, unless they say otherwise. The rest of this page and the book use the numbers of the first.

### The whole scroll, from edge to edge

Below the layers one more piece is published, the title of the scroll. It ends 8.7 cm below the top, and further down nothing is published. Nearly four centimetres of the roll are crushed there, and then it is regular again down to its lower edge. We have numbered all of it in one count, from edge to edge (z 3,000 to 74,899): 111 turns over 17.3 cm of height, with **10,332 cm² of papyrus**, of which 2,209 cm² are holes that DETOUR filled in.

That is more than a square metre. Another [unrolling of this whole scroll](https://github.com/AndreasHad04/pherc139-unrolled), by AndreasHad04, came out on December 23, 2026. It has 118 turns with 11,853 cm², in the 9.4 µm scan.

![Nine level cuts through the whole roll of PHerc. 0139, from its upper edge to its lower one. In each, every turn is a line in its own colour, and the lines follow the crushed sheets round every bend](nine_cuts.jpg)

*Nine level cuts through the scroll, 1.0 to 16.3 cm below its upper edge, all to one scale. The colours follow each other from turn to turn. Grey: papyrus on no turn. The published layers end at 6.7 cm.*

**You can load this scroll:** `detour-get PHerc0139` ([how](commands.md#load-a-scroll-that-is-numbered-already)).

**Whole columns.** A column of this book is as tall as the scroll, and the published layers show its top 6.7 cm. We put every reading in its place on the turns 72 to 13, the scroll team's and our own. That is 3.8 m of the strip, with 51 columns of writing. Of the 5,825 cm² of papyrus there, 1,078 are read on published surfaces and 2,148 on papyrus that none of these surfaces has. 2,600 are not read yet. On the columns 8 to 25 we see rows of strokes from the top edge to the bottom edge. These are six of them:

![Six neighbouring columns of writing of PHerc. 0139, 43 cm wide, from the top edge of the scroll to its bottom edge. Rows of dark strokes stand on them from top to bottom. The upper 6.6 cm are beige, from the published layers, everything below is blue, papyrus of no published layer](columns.jpg)

*The columns 15 to 20 of the whole height, on the turns 60.8 to 55.6 of this count: 655 cm² of papyrus. Beige: the ink pictures that the scroll team has published, 203 cm². Blue: papyrus of no published layer, 309 cm², read with [Argus V3](https://huggingface.co/ruiconte/argus-v3) by ruiconte. Grey: papyrus that is not read. White: no surface.*

No papyrologist has looked at the blue parts yet. We claim rows of strokes there, not letters. AndreasHad04's unrolling shows the columns of this scroll over its whole height too.

**It took three steps.** Counted slab by slab, the crushed part loses turns where sheets are pressed together, and the parts below it were one to five turns off as well. The checks that DETOUR had then did not notice. But a turn keeps its amount of papyrus over the whole height of a scroll, so the [barcode](how-it-works.md) can say which turn at one height is which turn at another. We took off what all turns have in common in the same direction, compared the heights with each other, and gave the places where they disagree back to the count, as links between them. We did that twice.

That left patches where the count was one or two turns off on a part of the circle only. Neighbouring heights often share such a mistake, and then they hide it from each other. So we judged every block of heights only by the heights outside it. Then we looked at the scroll in 144 steps of 1.2 mm, and solved for all of them at once where the numbers should change: in 22 larger patches, and in some small ones. With these as hints we counted every slab again from its sheets, twice. Now all heights together agree better: their score is 18,509, and it was 16,704. And the sheets are torn less: what the count pays for torn sheets fell from 106.4 to 104.7 million, although the sheets had no say in where the patches are. The published layers lie on the turns as they did before.

All of that was done in two parts, the top 7.7 cm and the 9.6 cm under them, and where they met 11% of the papyrus on the turns 8 to 67 changed its number. So in the third step we laid the whole height out once more in one piece, nine slabs of 19 mm, and counted it all together, with the numbers of the two parts as hints: 4.9 million patches in one exact optimisation, with 51.6 million wishes about how many turns lie between them. Over each of the eight borders between the slabs 96% to 98% of the links now hold. 7.7 cm below the top it is 97%. Then `detour-roll` compared all heights with each other, as it does after every count, and found nothing left to mend.

The first step is a script of ours, and so is the part of the third that carries the numbers over. The second one `detour-roll` makes by itself, and we have measured [how well](#how-well-detour-mends-its-own-count).

**How sure are these numbers?** Hardly any published piece can check them down there. Two checks come from outside, and in the others the scroll checks itself.

- **Another unrolling gives the same numbers out to turn 65.** AndreasHad04's unrolling was made by another way, in the 9.4 µm scan. We laid its points on our surfaces with the official map between the two scans. Of its 1.2 million points within 28 µm of our turns 5 to 65, 89% have the same number, and 98% are at most one turn off. It is 90% to 98% in the top 9.6 cm, 77% in the next two centimetres, where the roll is crushed, 86% to 88% below them, and 66% in the lowest two.
- **Further out than turn 70 no two unrollings agree.** DETOUR counts 111 turns, pherc139-unrolled 118, SpiraFolia 120 and sheetwalk 129. Nobody has counted these turns by hand, so nobody knows who is right. Two of our own checks say that DETOUR has too few there: when we asked each slab whether one more turn near turn 70 would suit it, two of nine said yes, and a slab counted by itself finds one or two more turns outside turn 70 than the whole count does.
- **[Along fibres that people traced by hand](#along-fibres-that-people-traced-by-hand)** it keeps fewer of them on one turn than the two other unrollings do.
- **Every centimetre of height against every other one.** With this comparison `detour-roll` now checks every count, and we [tried it where the mistakes are known](#how-well-detour-finds-its-own-mistakes). It names one place: the turns 64 to 71 in the lowest 1.9 cm. There it says that they are numbered one too low, and in the last 9 mm two. The other unrolling says so too. We left it as it is, because nothing in this count is set by hand. The first 1.3 mm at the upper edge are ragged, and there most sheets don't keep their number from one row of points to the next.
- **The published layers** lie on it as they did on the second count: 36 of the 37 mostly on the turn of their own number, and 73% of their points.
- **The [glued joins](#the-sheets-it-was-glued-from)** stand at the same places of the strip above and below the height where the two parts met. At the 21 joins of the top 7.7 cm, out to turn 67, the 9.6 cm below have more papyrus too, by 0.98 spreads. At random places it was never as much in 200,000 tries. The barcode reads the amount of papyrus too, so this check is not fully independent.
- **The title** is the only published piece that crosses the height where the two parts met. It lies on the turns 13.6 to 16.0, and 97% of the points that we can place lie on one sheet, 98% below that height and 95% above it. With the two parts it was 39% above it.
- **Where the two parts met,** 7.7 cm below the top, the numbers now go straight on, as far as two witnesses can tell. The first is a slab that we counted by itself across that height. It disagrees with the whole count on 12% of the papyrus of the turns 8 to 67. The second is AndreasHad04's unrolling. Where the first two disagree it sides with the whole count on 93% of the papyrus, so most of these mistakes are the single slab's own. From just above that height to just below it, DETOUR's numbers and those of the other unrolling stay in step on 98% of the papyrus of these turns. With the two parts it was 95%. At other heights it is 91% to 100% above the crushed part and 84% to 96% below it. The worst place is in the crushed part, 10.6 cm down, with 68%.
- **Where it is weak.** Beyond turn 70, in the lowest 2 cm, and where the crushed part is tangled: there lines are missing or were filled in.

The turn that is number 50 here is 48 in the second count and 53 in the first. The next five sections use the numbers of the second count, as their pictures do.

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

Argus V3 has read 29 turns at the bottom of the scroll, one outside the other, each over the lowest 5.7 cm. They were cut before the repairs, and lie on the turns 34 to 67 of the second count.

**Is there writing on them?** When we fixed the measurements below we had looked at five of these surfaces. The other 24, read later, are a blind test.

![One turn of the lowest part, down to the bottom edge of the scroll: rows of dark strokes, and below them a zone of one centimetre with hardly any. Beside it, how much of the papyrus carries strong ink at each height, on five turns](bottom.jpg)

*a: one of the first five, 86 by 69 mm, down to its lowest papyrus. Dark is what Argus V3 takes for ink. b: the share of the papyrus with strong ink at each height, for the first five together (bars) and for each of them alone (lines). The tinted zone lies 1 to 2 cm above the lowest papyrus.*

- **The strokes stand in rows.** Pieces of a turn that lie 1 to 3 cm apart have their ink at the same heights, and again 4.7 mm further up or down. That is the line distance of the published text. The 24 blind ones together score 0.40. With the pieces moved up or down at random the score is 0 ± 0.02, and in 100,000 tries it never passes 0.08. All 29 score 0.39. The turns with plain writing in the top part, the found column and three outer turns, reach 0.57. But the score alone proves nothing: three turns with blotches and no writing reach 0.34. What they lack is the right distance: theirs is 5.3 mm.
- **Not every turn shows them by itself.** Taken alone, 24 of the 29 do better than chance does once in 100 tries. Four are weaker, at once in 26 to 64 (the turns 41, 49, 61 and 67 of the second count). One of the blind ones, turn 66, shows no rows at all.
- **Below the rows there is less ink,** as in the lower margin of a book roll. From 1 to 2 cm above the lowest papyrus 8.0% of the papyrus carries strong ink, and from 2.5 to 6.5 cm 15.9%. 27 of the 29 show it. It was plainer on the first five (2.1% against 12.2%) than it is on the 24 blind ones (9.3% against 16.7%). The four turns with plain writing, whose surfaces end in the middle of the text, show nothing of the kind: 24.7% in the same zone above their lower edge, and 22.4% further up. In the last centimetre, at the broken edge, there are dark blotches again.

We claim no letters here, and no papyrologist has looked.

### Another unrolling shows the same strokes

AndreasHad04 unrolled this scroll by another way, in the 9.4 µm scan, and read it with other ink models: the scroll team's own one on the 2.4 µm scan, Reader V3 and KALAMOS S. If the strokes in the last three sections came from our surfaces or from our ink model, that unrolling would not show them. We laid its ink maps on our surfaces by their place in the scan, and compared all 93 pieces:

![The same turn of the crushed middle from two unrollings: rows of dark strokes at the same places in both. Beside it, how fast the agreement falls when one of the two pictures is moved](two_unrollings.jpg)

*a: turn 63 in the crushed middle. Left: unrolled by DETOUR and read with Argus V3. Right: unrolled by AndreasHad04 and read with three other ink models. b: the frames in a, larger. c: how well the two agree when one is moved, up and down or along the lines. Thin lines are single turns, thick ones the medians of the three parts. Ink maps: AndreasHad04, CC BY-NC 4.0.*

| | Pieces | Correlation at the same place | Median | Moved by more than 1.5 mm, at most |
|---|---|---|---|---|
| below the published layers | 44 | 0.47 to 0.78 | 0.67 | 0.26 |
| the crushed middle | 20 | 0.54 to 0.72 | 0.67 | 0.24 |
| the lowest part | 29 | 0.59 to 0.73 | 0.69 | 0.20 |

- **The strokes stand at the same places.** We tried every shift up to 10.5 mm. On each of the 93 pieces the two pictures agree best where they lie at the same place in the scan, to within 0.11 mm. So the strokes come neither from DETOUR's surfaces nor from one ink model.
- **It is no proof of letters.** These models have all learned from the same published text, and they may take the same fibres or cracks for ink. The innermost pieces, where we see only blotches, agree nearly as well, with 0.47 to 0.63.

### The sheets it was glued from

A papyrus roll was made of many sheets, glued side by side. Where two of them overlap there is more papyrus, from the top of the roll to the bottom. DETOUR's barcode reads the amount of papyrus at every place of the strip. So the joins should show in it, and they do:

![The amount of papyrus along the strip, at every height from the upper edge of the scroll to the lower: dark vertical lines that run through all of its 17.3 cm, typically 17 cm apart](sheets.jpg)

*The amount of papyrus along the strip, dark where there is more. Above: at the height where it lies in the scroll, from the upper edge to the lower. Below: the mean of the top 7.7 cm, and of the 9.6 cm under them. All marks stand at the 19 joins that the script finds in the top part.*

[`benchmarks/joins.py`](../benchmarks/joins.py) looks for them by one rule, over the whole strip. It takes the places where the papyrus stands out most, and asks which distance is commonest among them. A join is a place that has a neighbour at this distance and stands out at three quarters of the heights or more.

- **The top part has 19 joins,** between turns 19 and 65. 45 places stand out along its strip, and 17 pairs of them lie 170 mm apart, give or take 8. With as many places at random the commonest distance typically has 9 pairs, and in 4,000 tries never more than 14. Of the 18 gaps between the joins 15 are 169.5 ± 4 mm long. The other three are 153, 156 and 278 mm. In the long one another strong place stands 120 mm from one join and 159 mm from the other, so two of the sheets may have been narrower.
- **The rest of the scroll has them at the same places.** Below the top part, through the crushed middle and down to the lower edge, there is more papyrus at these 19 places too: by 1.13 spreads in the mean, where 19 places at random have 0.0 ± 0.12. In 200,000 tries they never come near it. The mean over the joins is above the rest in every one of the 36 bands of 5 mm between the two edges of the scroll. And if the numbers there might be off by whole turns, the joins say by how many: by none, at all 19.
- **Is that only because the barcode helped with the repairs?** It could be, since it reads the amount of papyrus too. So the script also takes the count of the lowest part as it was before any repair. There the number of a turn may be off by whole turns, but not its direction from the axis. If it may be off, the joins fit there as well, and better than at random directions in all of 20,000 tries that had the same freedom. They even say by how much that count was off: two turns too many inside turn 33, one too many from there to turn 52, one too few at turns 54 and 56. At 11 of these 14 joins that is just what the second count says. Further out, where the lowest part shows the joins less clearly, the two agree at one of five.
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

**It can raise a false alarm, too.** On our second count of [the whole of PHerc. 0139](#the-whole-scroll-from-edge-to-edge) it named the turns 68 to 75 in the lowest 3.8 cm, and 68 to 71 in the top 1.9 cm, as one too low. At first we believed it, because the barcode of these turns does look like that of the next turn there. Then we counted these slabs again, once with the numbers that it proposes and once without. With its numbers the sheets are torn more in all three slabs, and all heights together agree less. So the numbers stayed as they were. But [the unrolling by AndreasHad04](#the-whole-scroll-from-edge-to-edge) has more turns than DETOUR out there, so the alarm may have been right after all. Nothing that we have read lies in either place. In the count in one piece it names only the turns 64 to 71 in the lowest 1.9 cm. Further out than turn 63, take what it says as a question.

## How well DETOUR mends its own count

Since version 0.3.0 `detour-roll` [puts right by itself](how-it-works.md) what most heights of a scroll say against one of them. We held it against counts of PHerc. 0139 with known mistakes. The numbers held to be right are those of our second count after [both repairs](#the-whole-scroll-from-edge-to-edge):

| The count that it starts from | Turns 8 to 67 with their right number, before → after | Turns 68 to 99 |
|---|---|---|
| the whole scroll as it was before our second repair | 93.0 → 97.7% | 99.3 → 99.5% |
| its top 7.7 cm alone | 97.7 → 99.3% | 99.1 → 99.1% |
| its lower 9.6 cm alone | 91.1 → 91.2% | 99.2 → 99.8% |
| the lowest 5.7 cm alone, before any repair | 52.2 → 52.2% | 0.0 → 0.0% |
| the second count, which is right by this measure | 100.00 → 99.97% | 100.00 → 100.00% |
| the second count, but the slab 0 to 1.9 cm below the top as it is when counted alone | 94.5 → 98.9% | 94.2 → 94.1% |
| the second count, but the slab 3.8 to 5.8 cm below the top as it is when counted alone | 93.6 → 99.6% | 94.1 → 94.5% |
| the second count, but the slab 5.8 to 7.7 cm below the top as it is when counted alone | 91.4 → 98.4% | 85.5 → 85.1% |
| the second count, but the slab 7.7 to 9.6 cm below the top as it is when counted alone | 91.1 → 95.7% | 82.7 → 82.6% |
| the second count, but the slab 11.5 to 13.4 cm below the top as it is when counted alone | 93.8 → 97.0% | 86.7 → 86.1% |
| the second count, but the slab 13.4 to 15.4 cm below the top as it is when counted alone | 94.0 → 94.8% | 90.4 → 89.1% |

On 3 cm of the sealed PHerc. 1447 nobody knows the right numbers, but its heights agree with each other. There the command must do no harm. It compared the innermost 36 turns, changed nothing, and wrote the same 103 turns as before.

The whole command, run anew on the top 7.7 cm, gave 1.3% of the papyrus another number. After that 36 of the 37 published layers lie mostly on the turn of their own number, and 72.7% of all their points do. That is the same as after our own repair, to the last digit that we print.

What these numbers don't show:

- **The second count is no ground truth.** We made it from the same idea with a longer chain of scripts. So the table shows that the command does that work, not that every number is true. The published layers and the [glued joins](#the-sheets-it-was-glued-from) are what speaks for the second count from outside.
- **It can't help where most heights share a mistake.** The lowest 5.7 cm before any repair are such a case: all of its three slabs had lost turns, and the command left them as they were.
- **It can make a turn worse.** A height that is right can be outvoted by others that share a mistake. Therefore an area only gets new numbers if they tear the sheets by at most 90% of what they mend. We chose this limit on PHerc. 0139 too.
- **It hardly helps far outside.** There the turns of PHerc. 0139 look too different from height to height. From turn 68 on the trials ended between 1.3 points worse and 0.7 points better than they began.
- **It needs about 29 mm of height,** since a height can only be judged by at least two others.

## Where it still fails

- **Near the core.** In PHerc. Paris 4 a thick sheet splits in two near the core for half a turn, and DETOUR counts it twice. All turns outside it are then one too high on that side.
- **In sectors.** Where the count goes wrong it does so on a part of the way round, over some turns and some of the height, and it can go wrong both ways: a turn is lost where sheets are pressed together, and one is counted twice where a sheet has split. [Four heights of PHerc. Paris 4](#side-by-side-with-other-tools) show how far this goes.
- **Far out.** Outside turn 70 of PHerc. 0139 [no two unrollings agree](#the-whole-scroll-from-edge-to-edge), and most of what we know says that DETOUR has too few turns there.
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

The test [against the raw scan](#against-the-raw-scan-itself) takes any surfaces. The first ones say where to look, `@4` marks surfaces in voxels four times as large, and a text file may stand for a list of folders. For one block of 1.2 mm of height it loads about half a gigabyte of the scan:

```bash
python benchmarks/papyrus_edge.py traced=SEGMENTS detour=paris4/turns sheetwalk=WINDINGS@4 \
    --scan $P/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr --axis paris4/umbilicus.json --heights 60928 61440
```

The test of [surfaces set onto their papyrus](#surfaces-set-onto-their-papyrus) needs two scans of one scroll. `other_scan.py` carries surfaces from the voxels of one scan into those of the other, by the map in the scroll team's catalog or by one of your own. This sets a part of the 37 published layers in the 2.4 µm scan and measures it in the 9.4 µm scan, in three and a half minutes on four CPU cores and with 3.4 GB to download. It ends with 19.2 µm for the layers as published and 7.9 µm for the set ones, at 949 patches:

```bash
S=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139
A=$S/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr
B=$S/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr
detour-snap $(cat benchmarks/pherc0139_layers.txt) --z0 15600 --z1 17800 -o set
python benchmarks/other_scan.py layers=benchmarks/pherc0139_layers.txt set=set --scan $A --to $B --heights 4864 4992 \
    --axis $S/representations/umbilicus/20260102150214-umbilicus-20260826112529.json -o carried
python benchmarks/papyrus_edge.py layers=carried/layers set=carried/set --scan $B --axis carried/umbilicus.json --heights 4864 4992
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
