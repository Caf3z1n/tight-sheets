# tight-sheets

A small 3D network that finds papyrus sheets the public surface prediction misses where the sheets are packed tightly.

![Close-up: sheets missing from the public mask and marked by this network](docs/close-up.png)

*Two close-ups, 0.75 mm wide, picked because the difference is easy to see. Top: two whole sheets that m7 leaves out.*

It takes two things that the Vesuvius Challenge already publishes for many scrolls, the CT scan and the `surface-m7` mask, and returns a fuller mask. It has 11.5 million weights (23 MB), was trained for 90 minutes on a free Google Colab GPU, and also runs without a GPU: about 10 seconds for a 192³ block on four CPU cores.

## Results

The measure asks, for pairs of neighbouring sheets in the published meshes: does the mask show both sheets, separately, with nothing extra between them? The test blocks were set aside before training and used once.

**Pairs 5 to 12 voxels apart (about 47 to 112 µm)**

| | PHerc. 139, held-out range | PHerc. 500P2, never seen in training |
|---|---|---|
| public m7 | 45.6% right | 44.3% right |
| public surface-recto-090 | 52.8% | not published for this scan |
| **this network** | **60.2%** | **56.5%** |
| gain over m7 | +14.6 (95% interval 11.9 to 17.2) | +12.5 (9.0 to 15.5) |
| sheets glued together, m7 → ours | 1.4% → 7.0% | 1.8% → 3.7% |

For pairs more than 12 voxels apart it is 5.6 points better than m7 on PHerc. 139 and 9.0 on 500P2.

What a typical block looks like, the one with the median gain in each scroll:

![Median block of each scroll in the scan, the public mask and this network](docs/example.png)

**One of our own criteria failed.** We had asked for at most 3 more points of glued sheets than m7. On PHerc. 500P2 it is 1.9, but on PHerc. 139 it is 5.6. If two sheets joined by mistake cost you more than a sheet left out, keep m7 there.

## Use it

```
pip install -r requirements.txt
V=PHerc0500P2
python predict.py --origin 4992 1536 1728 --out mask.npy \
  --ct $V/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr/0 \
  --m7 $V/representations/predictions/surfaces/20250820143440-surface-20260413222639-surface-m7-L0-th0.2.zarr/0
```

It reads only the pieces it needs from the public bucket. From Python: `predict(load("weights/tight_sheets.pt"), ct, m7)`.

## Limits

- Tested on two scrolls, both scanned near 9.36 µm. Other resolutions are untested.
- It repairs a mask. We have not traced a mesh from it, measured ink with it, or read any text.
- The published meshes are the reference, and they have errors of their own. In 500P2 they skip some sheets, so there an extra sheet between the pair is not counted as wrong.
- In the 10% most curved places it still beats m7, by 10.2 points on PHerc. 139. Against surface-recto-090 the difference there is not clear (−6.4, interval −19.1 to 3.2).
- m7 may have seen PHerc. 139 in its own training. We only compared with m7 and surface-recto-090, not with other recent models.

## What is here

- `weights/`: the network. `predict.py`: use it on any block.
- `training/`: the Colab notebook, the code and the exact block lists.
- `evaluation/`: the measure and the code that made the choice and ran the test. `results/`: the full numbers.
- `docs/protocol.md`: the rules, when each was written, and what changed.

## Credits and AI use

Built on Vesuvius Challenge open data: the scans, the published meshes of PHerc. 139 and 500P2, and the m7 surface prediction, which this network needs as input. Others work on sheet and winding models too, among them the challenge team ([villa 2922](https://github.com/ScrollPrize/villa/pull/2922)). We do not claim to be first.

AI agents (Anthropic Claude) designed the network, wrote the code and most of the text, and ran the measurements. The author proposed training a model for the tight, curved places and the training ran on his Google account.

Code: MIT. Weights and images derive from the challenge's open data and are shared under CC BY-NC 4.0.
