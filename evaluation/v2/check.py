"""Does predict_v2.py give back the published test result? Runs one test block and compares it, ray by ray, with the scores saved by the Kaggle run.
python evaluation/v2/check.py --notes results/v2-rays-p4.npz [--block 0] [--plans plans.json]
This repeats the calculation of a block that was already tested. It chooses nothing."""
import argparse, base64, json, os, sys, zlib, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); sys.path[:0] = [R, os.path.join(R, "training"), os.path.join(R, "evaluation")]
import cab, predict_v2, rays
P4 = "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2"

def block(i):
    d = json.load(open(os.path.join(R, "evaluation", "v2", "p4.json"))); k = sorted(d, key=lambda k: k + ".npz")[i]
    a = np.frombuffer(zlib.decompress(base64.b64decode(d[k])), np.uint16).reshape(-1, 7).astype(np.float32)
    r = np.concatenate([a[:, :6] / 256, np.linalg.norm(a[:, 3:6] / 256 - a[:, :3] / 256, axis=1, keepdims=True), a[:, :1] * 0, a[:, 6:] / 65535], 1)
    return [int(x) for x in k.split("_")], r

def score(mask, r): return rays.score(rays.profile(mask.astype(np.float32), r), r, .5)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--notes", required=True); p.add_argument("--block", type=int, default=0); p.add_argument("--plans")
    p.add_argument("--weights", default=os.path.join(R, "weights", "tight_sheets_v2.pt")); a = p.parse_args()
    o, r = block(a.block); d = np.load(a.notes); k = d["bl"] == a.block
    assert k.sum() == len(r) and np.allclose(d["g"][k], r[:, 6], atol=.01), "the saved scores are of other rays"
    s = score(predict_v2.predict(predict_v2.load(a.weights, a.plans), cab.Z(P4).get(o, [192] * 3)), r); e = (s == d["v2"][k]).mean()
    print(f"block {o}: {e:.1%} of {len(r)} rays agree with the saved test"); sys.exit(int(e < .97))
