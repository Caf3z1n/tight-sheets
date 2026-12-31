"""Version 2: the public m7 network, trained further so that it also finds the sheets it misses where papyrus is tightly packed.

python predict_v2.py --ct <zarr path> --origin Z Y X --size 192 192 192 --out mask.npy
The path is inside the public Vesuvius Challenge bucket, level 0, near 9.36 um per voxel. It needs the CT only, not a published m7 mask.
Weights: tight_sheets_v2.pt from this repository's v2.0 release, saved in weights/. The first run also downloads one small file (plans.json) that
describes the m7 network, from huggingface.co/scrollprize/surface_m7_nnunet. A GPU is recommended; a CPU works, slowly."""
import argparse, json, os, sys, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, d) for d in ("training", "evaluation")]
import cab
from ridge2 import cut
THRESHOLD = -.2   # chosen by the written rule on the control blocks, before the test

def architecture(plans=None):
    """the m7 network, empty: the weights come from the version 2 file"""
    import pydoc
    if plans is None:
        from huggingface_hub import hf_hub_download, list_repo_files
        r = "scrollprize/surface_m7_nnunet"; plans = hf_hub_download(r, [f for f in list_repo_files(r) if f.endswith("plans.json")][0])
    a = json.load(open(plans))["configurations"]["3d_fullres"]["architecture"]; k = dict(a["arch_kwargs"])
    for i in a["_kw_requires_import"]:
        if k.get(i) is not None: k[i] = pydoc.locate(k[i])
    return pydoc.locate(a["network_class_name"])(input_channels=1, num_classes=2, deep_supervision=False, **k)

def load(path, plans=None, net=None):
    dev = "cuda" if torch.cuda.is_available() else "cpu"; c = torch.load(path, map_location="cpu", weights_only=True)
    m = cab.nets()[1](net or architecture(plans), c["norm"]); m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in c["ema"].items()})
    return m.to(dev).eval(), c["norm"], dev

@torch.no_grad()
def predict(model, ct):
    """ct is a uint8 array, each side at least 128; returns a bool mask"""
    m, norm, dev = model; C = 128; n = ct.shape; assert min(n) >= C
    X = torch.from_numpy(cab.normalize(ct, norm)).float()[None]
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
    p.add_argument("--ct", required=True); p.add_argument("--origin", type=int, nargs=3, required=True); p.add_argument("--size", type=int, nargs=3, default=[192] * 3)
    p.add_argument("--out", default="mask.npy"); p.add_argument("--plans", help="a local copy of plans.json")
    p.add_argument("--weights", default=os.path.join(HERE, "weights", "tight_sheets_v2.pt")); a = p.parse_args()
    o = predict(load(a.weights, a.plans), cab.Z(a.ct).get(a.origin, a.size)); np.save(a.out, o); print(f"the mask covers {o.mean():.2%} of the block; saved {a.out}")
