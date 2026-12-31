# Protocol of version 2

Dates are 30 December 2026, Brasília time (UTC−3). The rules below were written at 0:35, before the training started at 0:40. The training, the choice and the single test ran in one private Kaggle run of 9.7 hours, with no step in between.

**Aim.** Fewer glued sheets, the criterion that version 1 failed, without losing its gain.

**What changed.** Two networks were trained for 8.5 hours, one on each T4 GPU: version 1, continued from its weights, and the public m7 network with one more output. In tight pairs, the loss now also asks for the middle of the gap between two sheets to stay empty.

**Blocks** (192³ each)

- Training: PHerc. 139, z 2880 to 5568, the list of version 1. The run had time to prepare 413 of its 700 blocks.
- Control, used only to choose: 36 blocks of PHerc. 139, z 5760 to 6144.
- Test A: 100 blocks of PHerc. 139, z 6336 to 7872, drawn with seed 20261230 from the 1,212 eligible blocks that version 1 was not tested on. No voxel is shared with that test, but it is the same region, and 65 of the 100 blocks touch one of its blocks. 99 entered the count; one had fewer than 20 pairs.
- Test B: 55 blocks of PHerc. Paris 4 at 9.6 µm. A pair counts only where the winding mesh and the public 2.4 µm model agree that there are exactly two sheets, and the position comes from the 2.4 µm model. Sheets that this model also misses are left out, so test B is easier than real use.

**Choice, automatic.** 30 settings: the two networks and their mean, two outputs, five thresholds, always with version 1's finishing step. The rule takes the most right pairs from 5 to 12 voxels, among settings with at most 1 point more glued sheets than m7, at most 2 points more extra sheets, and at most 1 point fewer right pairs above 12 voxels. It chose m7 trained further, band output, threshold −0.2: 84.3% right on the control blocks, against 64.7% for m7 and 78.2% for version 1. The full table is in `results/v2-choice.json`.

**Rules and results, pairs from 5 to 12 voxels**

| Rule | Result | |
|---|---|---|
| 1. Test A, glued sheets: at most 3 points above m7 | +2.9 (95% interval 2.1 to 3.8) | passed, by 0.1 |
| 2. Test A: at least 10 points above m7, interval above zero | +27.4 (23.6 to 30.8) | passed |
| 3. Test A, extra sheets: at most 2 points above m7; pairs over 12 voxels lose at most 2 points to m7 | +1.0; +4.5 | passed |
| 4. Test B: at least 5 points above m7, glued sheets at most 3 above | +8.7 (4.9 to 12.5); +1.2 | passed |
| 5. Both tests: fewer glued sheets than version 1, interval below zero, and at most 1 point fewer right pairs | A: −4.1 (−6.8 to −1.6); B: +0.1 (−0.9 to 1.1) | **failed** in test B |

Intervals resample whole blocks. Test A has 94,470 tight pairs in 93 blocks, test B 7,266 in 54. A pair exactly 12 voxels apart counts as wide.

Rule 3 looked at extra sheets only in tight pairs. In wider pairs of test A they are 10.2%, against 2.2% for m7 and 5.9% for version 1.

**Found by a review of the code after the run had started**

- The rates were rounded to 0.1 before they were compared with the limits. The chosen setting has 1.9% glued sheets on the control blocks, m7 has 0.9% and the limit was 1.0 point, so unrounded rates might have ruled it out. The next one in line was the mean of the two networks, band output, threshold 0.
- A refused download (HTTP 403) is treated as empty space, without a warning. All 191 blocks were built and no error was logged, but the log cannot show that this never happened.
- The predictions for the test blocks were computed before the choice was written down. They were scored only afterwards.
- The run could have gone on with a single network if the other had failed. It did not happen: all 30 settings are in the table.

Before the run, three blocks of each test were used to check that the program worked, with masks derived from m7. No version 2 network was measured on them.

## Added test: PHerc. 500P2

Written and committed to a private repository on 30 December 2026 at 11:10, before the run. An amendment at 11:41, also before it, registered two scan chunks that the public archive does not store; they are read as empty, as in version 1's test. The same 24 blocks, pairs and measure as version 1's test, and the version 2 network, output and threshold already chosen. The run ended on the same day. Test 1 is complete and will not be repeated.

| Rule, pairs from 5 to 12 voxels unless noted | Result | |
|---|---|---|
| At least 5 points above m7, interval above zero | +25.1 (20.3 to 30.0) | passed |
| Glued sheets at most 3 points above m7 | +2.5 (1.5 to 3.7) | passed |
| At most 1 point below version 1 | +12.5 (8.4 to 17.2) | passed |
| Glued sheets below version 1, interval below zero | +0.6 (−1.1 to 2.4) | **failed** |
| Pairs over 12 voxels: at most 2 points below m7 | +16.5 (12.5 to 20.4) | passed |

"Right" here also accepts an extra sheet between the pair, as version 1's test did for this scroll. Without it, version 2 is 24.0 points above m7 in tight pairs and 1.1 in wide ones (−5.0 to 6.0). In wide pairs it marks an extra sheet in 17.1%, against 7.8% for version 1 and 1.7% for m7.

The program labelled the comparison "not comparable" by its own strict check: two of version 1's 8 repeated rates differ by 0.1 point from the published ones (0.3 against 0.4 extra in tight pairs, 24.7 against 24.8 missed in wide pairs). The pairs are the same in number, and all of m7's rates match.

## Added test: ink, PHerc. 139

The rules were committed at 11:25 on 30 December 2026, and the 12 patches, chosen by geometry and by where labels exist, never by their value, at 11:27. Two uniform controls were added at 11:41, all before any ink label was read. Two earlier launches stopped before reading labels, because of a download address and a missing 3D kernel in the runtime. Neither changed a rule. The test then ran once.

Each patch of 128 × 128 points of the published surface is moved along its normal to the sheet that a mask marks, by at most 2 voxels and at most 35% of the distance to the nearest neighbouring winding. One public 9 µm ink reader scores every version. The measure is how well its scores separate labelled ink from labelled background (ROC AUC), averaged over patches with both classes: 9 of 12.

| Surface | AUC (95% interval) | version 2 minus this |
|---|---|---|
| published | 0.923 (0.796 to 0.995) | −0.166 (−0.304 to −0.071) |
| moved to m7 | 0.813 (0.704 to 0.909) | −0.056 (−0.207 to 0.066) |
| moved to version 1 | 0.803 (0.726 to 0.880) | −0.046 (−0.207 to 0.093) |
| **moved to version 2** | **0.757 (0.588 to 0.891)** | |
| whole patch, +1 voxel | 0.905 (0.781 to 0.993) | −0.148 (−0.250 to −0.072) |
| whole patch, −1 voxel | 0.915 (0.768 to 0.995) | −0.158 (−0.306 to −0.052) |
| whole patch, version 2's mean shift | 0.926 (0.793 to 0.995) | −0.169 (−0.322 to −0.065) |

**Failed.** Success needed version 2 above the published surface and all three uniform shifts. It was below the published surface in all 9 patches.

The reader was trained on these patches at their original position, so the test favours the published surface. Uniform shifts cost almost nothing, so distance alone does not explain the loss. Uneven point-by-point shifts, which the reader never saw in training, may explain it, but we did not test that. In 525 of 60,632 points version 2 proposed a shift past the midpoint to the next winding; the limit stopped all of them.
