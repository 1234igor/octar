"""Judge accuracy on REAL voxelized training objects per category = the ceiling the eval
metric can reach at this resolution (a model can't beat its own data).

  python -m vm.ceiling --per 6
"""
from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np

from vm.cap3d import densify
from vm.data import VoxelSet
from vm.evaluate import CATEGORIES, Judge, two_view


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cap3d")
    ap.add_argument("--per", type=int, default=6)
    ap.add_argument("--colour", action="store_true")
    ap.add_argument("--res", type=int, default=32, help="any-pool the real objects down to this grid")
    ap.add_argument("--palette", help="quantise colours to this palette (direct-token models)")
    ap.add_argument("--colour-res", type=int, default=0, help="colour resolution if coarser than --res (16^3 model: 8)")
    a = ap.parse_args()
    ds = VoxelSet(a.data, max_words=30)
    out = "runs/eval/ceiling" + ("_colour" if a.colour else "") + (f"_r{a.res}" if a.res != 32 else "") + ("_pal" if a.palette else "") + (f"_c{a.colour_res}" if a.colour_res else "")
    pal = np.load(a.palette).astype(np.float32) if a.palette else None
    os.makedirs(f"{out}/img", exist_ok=True)
    picks = []
    for c, thin in CATEGORIES:
        pat = re.compile(rf"^(a|an|the)?\s*([\w-]+\s+){{0,3}}{re.escape(c)}s?\b", re.I)
        hits = [i for i, t in enumerate(ds.texts) if pat.search(t)][: a.per]
        picks += [(c, thin, i) for i in hits]
    judge = Judge()
    choices = [c for c, _ in CATEGORIES]
    items = []
    for k, (c, thin, i) in enumerate(picks):
        a_, e_ = ds.offs[i], ds.offs[i + 1]
        occ, col = densify(ds.idx[a_:e_], None, ds.rgb[a_:e_])
        if a.res != 32:  # same reduction as VoxelSet.dense: any-pooling, colour = mean of filled
            def pool(occ, col, r):
                f = 32 // r
                o = (occ > 0).reshape(r, f, r, f, r, f)
                c = col.astype(np.float32).reshape(r, f, r, f, r, f, 3) * o[..., None]
                n = o.sum((1, 3, 5))
                return n > 0, (c.sum((1, 3, 5)) / np.maximum(n, 1)[..., None]).round().astype(np.uint8)
            o2, c2 = pool(occ, col, a.res)
            if a.colour_res:  # block colour, as the 16^3 next-token model draws it
                _, cc = pool(occ, col, a.colour_res)
                k = a.res // a.colour_res
                c2 = np.repeat(np.repeat(np.repeat(cc, k, 0), k, 1), k, 2)
            occ, col = o2, c2
        if pal is not None:
            d = ((col.reshape(-1, 1, 3).astype(np.float32) - pal[None]) ** 2).sum(-1)
            col = pal[d.argmin(1)].reshape(col.shape).astype(np.uint8)
        p = f"{out}/img/{k:04d}.png"
        two_view(occ > 0, col if a.colour else None).save(p)
        pred, raw = judge.classify(p, choices)
        items.append({"category": c, "thin": bool(thin), "caption": ds.texts[i], "pred": pred,
                      "pass": pred == c})
    def acc(sel):
        return round(float(np.mean([x["pass"] for x in sel])), 3) if sel else None
    rep = {"n": len(items), "acc": acc(items), "thin": acc([x for x in items if x["thin"]]),
           "bulky": acc([x for x in items if not x["thin"]]),
           "missing": [c for c, _ in CATEGORIES if not any(x["category"] == c for x in items)]}
    json.dump({"report": rep, "items": items}, open(f"{out}/report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
