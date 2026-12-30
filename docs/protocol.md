# Protocol

All dates are 29 December 2026, Brasília time (UTC−3).

**Data.** PHerc. 139, 9.362 µm, published meshes of windings w023 to w059. Training uses z 2880 to 5568. The test uses 60 blocks of 192³ from z 6336 to 7872, 7 mm away. A second test uses 24 blocks of PHerc. 500P2, which no part of training or choosing used. Pairs of windings with doubtful numbering are left out.

**Measure.** Rays from one sheet to its neighbour (`evaluation/rays.py`). A pair is right when the mask marks both sheets, separately, with nothing extra between. The errors are glued, missed and extra.

**Criteria, written before this network was trained**

| Criterion | Result | |
|---|---|---|
| 139, 5 to 12 voxels: at least 10 points above m7 | +14.6 (11.9 to 17.2) | passed |
| 139, 5 to 12 voxels: at least 5 points above surface-recto-090, interval above zero | +7.4 (4.5 to 10.1) | passed |
| 139, over 12 voxels: loses at most 2 points to m7 | +5.6 | passed |
| 139, glued sheets: at most 3 points above m7 | +5.6 | **failed** |
| 139, extra sheets: at most 2 points above m7 | +0.6 | passed |
| 500P2, 5 to 12 voxels: at least 5 points above m7 | +12.5 (9.0 to 15.5) | passed |
| 500P2, glued sheets: at most 3 points above m7 | +1.9 | passed |

Intervals are 95%, resampling whole blocks.

**Changes, all before the test**

- 17:33. The first plan compared two training targets. It was replaced by this one, after the public masks had been scored on the test blocks. No network of ours had been.
- 18:35. A smaller network gained about 5 points on blocks kept aside, so the single test was saved for the larger one.
- 19:20. A finishing step was added on control blocks: voxels lower than both sides, across the sheet, are removed, which separates sheets that came out glued.
- 21:05. The control blocks were rebuilt after the machine that held them was lost: 24 of the 323 eligible blocks from z 5760 to 6144, drawn with seed 20261229.

**Choice.** 24 combinations of output, threshold and finishing step were scored on the control blocks. The rule picked the band output, threshold −0.4, with the finishing step: 69.0% against 57.7% for m7. Glued sheets were 2.6 points above m7 there, inside the limit, so the failure on the test was not visible beforehand.

**Size of the test.** 60,561 tight pairs in 56 blocks of PHerc. 139 and 19,039 in 24 blocks of 500P2.
