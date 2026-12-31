# tight-sheets

Open 3D networks that find papyrus sheets the public surface prediction misses where the sheets are packed tightly.

![Close-up: sheets missing from the public mask and marked by this network](docs/close-up.png)

*Two close-ups of version 1, 0.75 mm wide, picked because the difference is easy to see. Top: two whole sheets that m7 leaves out.*

There are two versions. **Version 2** (30 December 2026) finds more of the tight sheets and is large. **Version 1** (29 December 2026) is small and also runs well without a GPU.

| | version 1 | version 2 |
|---|---|---|
| what it is | a small network that adds to a published m7 mask | the public m7 network, trained further |
| needs | CT and m7 mask | CT only |
| weights | 23 MB, in this repository | 767 MB, in the [v2.0 release](https://github.com/Caf3z1n/tight-sheets/releases/tag/v2.0) |
| training | 90 minutes on a free Colab GPU | 8.5 hours on a free Kaggle GPU |

## Version 2: results

The measure asks, for pairs of neighbouring sheets: does the mask show both sheets, separately, with nothing extra between them? Rules and block lists were written before training, on blocks that version 1 was not tested on. The test ran once.

**Pairs 5 to 12 voxels apart (about 47 to 112 µm)**

| | PHerc. 139, new blocks | PHerc. Paris 4, not used in our training |
|---|---|---|
| public m7 | 46.4% right | 73.9% right |
| public surface-recto-090 | 53.7% | not measured |
| version 1 | 63.1% | 79.9% |
| **version 2** | **73.7%** | **82.7%** |
| version 2 over m7 | +27.4 (95% interval 23.6 to 30.8) | +8.7 (4.9 to 12.5) |
| version 2 over version 1 | +10.7 (7.3 to 14.0) | +2.7 (−0.9 to 6.3) |
| sheets glued together: m7, version 1, version 2 | 1.4%, 8.5%, 4.3% | 0.9%, 2.1%, 2.2% |

**A second scroll never used in our training: PHerc. 500P2.** Version 2 was then measured once on the same 24 blocks and 19,039 tight pairs as version 1's test, with rules written before.

| Pairs 5 to 12 voxels apart | m7 | version 1 | **version 2** |
|---|---|---|---|
| right | 44.3% | 56.5% | **68.2%** |
| right, or right with an extra sheet between | 44.3% | 56.8% | **69.3%** |
| glued together | 1.8% | 3.7% | 4.3% |

By the second row, the one version 1's test used for this scroll because its meshes skip some sheets, version 2 is 25.1 points above m7 (20.3 to 30.0) and 12.5 above version 1 (8.4 to 17.2). The program marked this test "not comparable" by its own strict check, because two of version 1's repeated rates came out 0.1 point away from the published ones. That is far smaller than the differences above.

**What did not work, or is not settled**

- **One of our five rules failed.** We had asked version 2 to glue fewer sheets than version 1 in both scrolls. In PHerc. 139 it does (4.1 points fewer, interval 1.6 to 6.8). In Paris 4 the two are level, and the same rule failed again in 500P2 (+0.6, interval −1.1 to 2.4).
- **In Paris 4 the gain over version 1 may be chance:** its interval includes zero. The gain over m7 does not have that problem.
- **It marks more extra sheets where there is room.** For pairs more than 12 voxels apart in PHerc. 139, 10.2% have an extra sheet, against 5.9% for version 1 and 2.2% for m7. It is still 4.5 points better than m7 on those pairs, and not better than version 1 (−1.2, interval −3.2 to 0.9). In 500P2 it is 17.1%, against 7.8% and 1.7%; some of those may be real sheets that the meshes skip, which we cannot tell apart.
- **Our ink test failed: do not move an existing mesh onto this mask point by point.** In 12 patches of PHerc. 139 we shifted the published surface, point by point, to the sheet that each mask marks, and gave the result to one public ink reader. Ink and background got harder to tell apart, not easier: AUC 0.76 with version 2, against 0.92 with the published surface (difference −0.17, interval −0.30 to −0.07, in the 9 patches that contain both). m7 (0.81) and version 1 (0.80) lost too, while shifting a whole patch by the same average distance changed nothing (0.93). The reader was trained on these same patches at their original position, which favours the original. This says nothing for or against meshes traced from the mask, which we have not tried.
- **Two weak points of the procedure**, found by a separate review of the code. The setting that was chosen sits exactly on the limit for glued sheets on the control blocks, with rates rounded to 0.1, so unrounded rates might have picked another one. And a refused download would have been read as empty space without a warning. All blocks were built, but the log cannot show that this never happened.

`docs/protocol-v2.md` has the rules, each result and the limits of every test.

## Version 1

It takes two things that the Vesuvius Challenge already publishes for many scrolls, the CT scan and the `surface-m7` mask, and returns a fuller mask. It has 11.5 million weights (23 MB), was trained for 90 minutes on a free Google Colab GPU, and also runs without a GPU: about 10 seconds for a 192³ block on four CPU cores.

### Results of version 1

This is version 1's own test, on other blocks than the table above, so the two tables should not be compared line by line. The test blocks were set aside before training and used once.

**Pairs 5 to 12 voxels apart (about 47 to 112 µm)**

| | PHerc. 139, held-out range | PHerc. 500P2, never seen in training |
|---|---|---|
| public m7 | 45.6% right | 44.3% right |
| public surface-recto-090 | 52.8% | not published for this scan |
| **version 1** | **60.2%** | **56.5%** |
| gain over m7 | +14.6 (95% interval 11.9 to 17.2) | +12.5 (9.0 to 15.5) |
| sheets glued together, m7 → ours | 1.4% → 7.0% | 1.8% → 3.7% |

For pairs more than 12 voxels apart it is 5.6 points better than m7 on PHerc. 139 and 9.0 on 500P2.

What a typical block looks like, the one with the median gain in each scroll:

![Median block of each scroll in the scan, the public mask and this network](docs/example.png)

**One of our own criteria failed.** We had asked for at most 3 more points of glued sheets than m7. On PHerc. 500P2 it is 1.9, but on PHerc. 139 it is 5.6. If two sheets joined by mistake cost you more than a sheet left out, keep m7 there.

## Use it

Version 1:

```
pip install -r requirements.txt
V=PHerc0500P2
python predict.py --origin 4992 1536 1728 --out mask.npy \
  --ct $V/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr/0 \
  --m7 $V/representations/predictions/surfaces/20250820143440-surface-20260413222639-surface-m7-L0-th0.2.zarr/0
```

It reads only the pieces it needs from the public bucket. From Python: `predict(load("weights/tight_sheets.pt"), ct, m7)`.

Version 2, after saving `tight_sheets_v2.pt` from the release in `weights/`:

```
pip install -r requirements-v2.txt
python predict_v2.py --origin 4992 1536 1728 --out mask.npy \
  --ct PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr/0
```

A GPU is recommended for version 2.

## Limits

- Tested near 9.4 µm only: PHerc. 139 and 500P2 (both versions) and Paris 4 (version 2's test). Other resolutions are untested.
- Both versions return a mask. We have not traced a mesh from one or read any text, and our one ink test failed.
- The published meshes are the reference, and they have errors of their own. In 500P2 they skip some sheets, so there an extra sheet between the pair is not counted as wrong.
- In the 10% most curved places version 1 still beats m7, by 10.2 points on PHerc. 139, and version 2 by 24.6 on its own test. Against surface-recto-090 version 1's difference there is not clear (−6.4, interval −19.1 to 3.2).
- m7 may have seen PHerc. 139 or Paris 4 in its own training, and version 2 starts from m7. We only compared with m7 and surface-recto-090, not with other recent models.

## What is here

- `weights/`: version 1. `predict.py` and `predict_v2.py`: use either version on any block.
- `training/`: the Colab notebook, the code and the exact block lists.
- `evaluation/`: the measure and the code that made the choice and ran the test. `results/`: the full numbers.
- `training/v2/` and `evaluation/v2/`: the same for version 2, with its Kaggle notebook. `evaluation/v2/check.py` repeats one test block and compares it with the saved scores. `evaluation/v2/extra-tests/` has the programs of the 500P2 and ink tests, mostly written by OpenAI Codex.
- `docs/protocol.md` and `docs/protocol-v2.md`: the rules, when each was written, and what changed.

## Credits and AI use

Built on Vesuvius Challenge open data: the scans, the published meshes of PHerc. 139, 500P2 and Paris 4, and the m7 surface prediction, which version 1 needs as input. Version 2 is a modified copy of the [m7 network](https://huggingface.co/scrollprize/surface_m7_nnunet) (Apache 2.0). Others work on sheet and winding models too, among them the challenge team ([villa 2922](https://github.com/ScrollPrize/villa/pull/2922)). We do not claim to be first.

AI agents (Anthropic Claude) designed the networks, wrote the code and most of the text, and ran the measurements. Another AI agent (OpenAI Codex) reviewed the version 2 code and wrote most of the 500P2 and ink tests. The author proposed training a model for the tight, curved places and the training ran on his Google and Kaggle accounts.

Code: MIT. Weights and images derive from the challenge's open data and are shared under CC BY-NC 4.0.
