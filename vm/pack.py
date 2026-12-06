"""Build the training pack: only the objects the filter keeps, without point counts.

  python -m vm.pack --shards data/cap3d --out data/pack
Writes data/pack/voxels.npz (idx uint16, rgb uint8, offs int64) + data/pack/meta.json
(uids, captions, mirror_ok). This is what the pods download.

Streams one shard at a time (raw files on disk, then memmapped into the npz), so peak
memory is about one shard (~2 GB), not the whole dataset.
"""
from __future__ import annotations

import argparse
import json
import os
import zipfile

import numpy as np

from vm.data import _NO_MIRROR, keep_reason, load_captions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="data/cap3d")
    ap.add_argument("--out", default="data/pack")
    ap.add_argument("--max-words", type=int, default=30)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    caps = load_captions()
    pp = json.load(open("data/objaverse_pp_min.json"))
    shards = sorted(f for f in os.listdir(a.shards) if f.endswith(".npz") and not f.endswith(".tmp.npz"))
    raw_idx, raw_rgb = f"{a.out}/idx.raw", f"{a.out}/rgb.raw"
    offs, uids, texts, scanned = [0], [], [], 0
    with open(raw_idx, "wb") as fi, open(raw_rgb, "wb") as fr:
        for f in shards:
            z = np.load(f"{a.shards}/{f}")
            idx, rgb, so = z["idx"], z["rgb"], z["offs"]
            su = json.load(open(f"{a.shards}/{f[:-4]}.json"))["uids"]
            kept = 0
            for j, uid in enumerate(su):
                s, e = so[j], so[j + 1]
                if keep_reason(uid, e - s, caps, pp, "pp", a.max_words):
                    continue
                fi.write(idx[s:e].astype(np.uint16).tobytes())
                fr.write(np.ascontiguousarray(rgb[s:e], dtype=np.uint8).tobytes())
                offs.append(offs[-1] + (e - s)); uids.append(uid); texts.append(caps[uid])
                kept += 1
            scanned += len(su)
            print(f"[pack] {f}: kept {kept} of {len(su)}", flush=True)
            del z, idx, rgb, so
    n = offs[-1]
    mi = np.memmap(raw_idx, np.uint16, "r", shape=(n,))
    mr = np.memmap(raw_rgb, np.uint8, "r", shape=(n, 3))
    with zipfile.ZipFile(f"{a.out}/voxels.npz", "w", zipfile.ZIP_STORED, allowZip64=True) as zf:
        for name, arr in (("idx", mi), ("rgb", mr), ("offs", np.array(offs, np.int64))):
            with zf.open(f"{name}.npy", "w", force_zip64=True) as fp:
                np.lib.format.write_array(fp, arr, allow_pickle=False)
    del mi, mr
    os.remove(raw_idx); os.remove(raw_rgb)
    json.dump({"uids": uids, "captions": texts,
               "mirror_ok": [_NO_MIRROR.search(t.lower()) is None for t in texts],
               "source_shards": shards}, open(f"{a.out}/meta.json", "w"))
    sz = sum(os.path.getsize(f"{a.out}/{f}") for f in os.listdir(a.out))
    print(f"pack: {len(uids)} of {scanned} objects, {n} voxels, {sz/1e9:.2f} GB -> {a.out}")


if __name__ == "__main__":
    main()
