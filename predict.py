"""Add the sheets that the public m7 surface prediction misses where papyrus is tightly packed.

python predict.py --ct <zarr path> --m7 <zarr path> --origin Z Y X --size 192 192 192 --out mask.npy
Paths are inside the public Vesuvius Challenge bucket, level 0, near 9.36 um per voxel. Runs on a CPU; uses a GPU if there is one."""
import argparse, os, sys, numpy as np, torch
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), d) for d in ("training", "evaluation")]
import cab
from ridge2 import cut
THRESHOLD = -.4   # chosen on the control blocks, before the test

def load(path):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    c = torch.load(path, map_location="cpu", weights_only=True); m = cab.nets()[0](tuple(c["widths"]))
    m.load_state_dict({k: v.float() for k, v in c["ema"].items()}); return m.to(dev).eval(), c["norm"], dev

@torch.no_grad()
def predict(model, ct, m7):
    """ct uint8 and m7 bool arrays of one shape, each side at least 128; returns a bool mask"""
    m, norm, dev = model; C = 128; n = ct.shape; assert min(n) >= C and m7.shape == n
    X = torch.from_numpy(np.stack([cab.normalize(ct, norm), m7.astype(np.float32) * 2 - 1])).float()
    w = np.hanning(C + 2)[1:-1]; G = torch.tensor((w[:, None, None] * w[None, :, None] * w[None, None] + 1e-3).astype(np.float32))
    out = torch.zeros(n); ww = torch.zeros(n); start = [sorted(set(list(range(0, k - C, 64)) + [k - C])) for k in n]
    for a in start[0]:
        for b in start[1]:
            for c in start[2]:
                s = (slice(a, a + C), slice(b, b + C), slice(c, c + C))
                with torch.autocast(dev, torch.float16 if dev == "cuda" else torch.bfloat16): y = m(X[(slice(None),) + s][None].to(dev))[0, 0]
                out[s] += (torch.sigmoid(y.float().cpu()) * 2 - 1) * G; ww[s] += G
    return cut((out / ww).numpy(), THRESHOLD, 3.)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ct", required=True); p.add_argument("--m7", required=True); p.add_argument("--origin", type=int, nargs=3, required=True)
    p.add_argument("--size", type=int, nargs=3, default=[192] * 3); p.add_argument("--out", default="mask.npy")
    p.add_argument("--weights", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "tight_sheets.pt")); a = p.parse_args()
    ct = cab.Z(a.ct).get(a.origin, a.size); m7 = cab.Z(a.m7).get(a.origin, a.size) > 0
    o = predict(load(a.weights), ct, m7); np.save(a.out, o); print(f"m7 marks {m7.mean():.2%} of the block, this network {o.mean():.2%}; saved {a.out}")
