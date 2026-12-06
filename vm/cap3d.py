"""Stream Cap3D coloured point clouds straight out of the remote zips and voxelize them.

Nothing but the voxel result touches disk: each object is fetched with one HTTP range
request (~395 KB), voxelized in memory and dropped.

Per object we keep a sparse 32^3 record:
  idx   uint16  linear voxel index (z*1024 + y*32 + x) of every occupied voxel
  cnt   uint8   points that landed in the voxel (capped at 255) -> soft occupancy later
  rgb   uint8x3 mean colour of those points
Output: data/cap3d/shard_XX.npz (+ .json with uids), one per source zip, resumable.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import struct
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
import torch

BASE = "https://huggingface.co/datasets/tiange/Cap3D/resolve/main/PointCloud_pt_zips/"
N_ZIPS = 9  # compressed_pcs_pt_00..08 (Objaverse)
RES = 32

_tls = threading.local()


def _session():
    s = getattr(_tls, "s", None)
    if s is None:
        s = _tls.s = requests.Session()
        s.headers["User-Agent"] = "voxel-data-builder/0.1"
    return s


def zip_url(k):
    return f"{BASE}compressed_pcs_pt_{k:02d}.zip"


def list_members(k, cache_dir="data"):
    path = f"{cache_dir}/cap3d_members_{k:02d}.json"
    if os.path.exists(path):
        return [tuple(m) for m in json.load(open(path))]
    from remotezip import RemoteZip  # only needed when building data, not on training pods
    z = RemoteZip(cdn_url(zip_url(k)))
    out = [(i.filename, i.header_offset, i.compress_size, i.compress_type)
           for i in z.infolist() if i.filename.endswith(".pt")]
    z.close()
    json.dump(out, open(path, "w"))
    return out


_cdn = {}
_cdn_lock = threading.Lock()


def cdn_url(url, force=False):
    """Resolve the HF URL once (authenticated: 5000/5min instead of 3000 anon) and reuse
    the signed CDN URL until shortly before it expires. CDN range reads are not counted
    against the resolver limit."""
    import re
    from huggingface_hub import get_token
    with _cdn_lock:
        ent = _cdn.get(url)
        if ent and not force and time.time() < ent[1] - 600:
            return ent[0]
        h = {"Range": "bytes=0-0"}
        tok = get_token()
        if tok:
            h["Authorization"] = f"Bearer {tok}"
        r = requests.get(url, headers=h, allow_redirects=False, timeout=60)
        if r.status_code == 429:
            time.sleep(int(r.headers.get("Retry-After", "60")) + 1)
            r = requests.get(url, headers=h, allow_redirects=False, timeout=60)
        loc = r.headers["location"]
        m = re.search(r"Expires=(\d+)", loc)
        exp = int(m.group(1)) if m else time.time() + 1800
        _cdn[url] = (loc, exp)
        return loc


def fetch_member(url, off, csize, ctype, tries=5):
    rng = f"bytes={off}-{off + 30 + 512 + csize}"
    for a in range(tries):
        try:
            r = _session().get(cdn_url(url, force=a > 0 and a % 2 == 0), headers={"Range": rng},
                               timeout=60)
            r.raise_for_status()
            b = r.content
            n, m = struct.unpack("<HH", b[26:30])
            data = b[30 + n + m: 30 + n + m + csize]
            if ctype == 8:
                data = zlib.decompressobj(-15).decompress(data)
            return data
        except Exception:
            if a == tries - 1:
                raise
            time.sleep(1.5 * (a + 1))


def voxelize(pts, res=RES):
    """pts (N,6) float: xyz in a unit box, rgb in [-1,1]. Returns sparse idx/cnt/rgb.

    Cap3D/Objaverse point clouds are Z-up; we store Y-up (grid axes z,y,x with y vertical)
    so the renderer and v1 conventions agree."""
    xyz = pts[:, :3].astype(np.float32)
    rgb = ((pts[:, 3:6] + 1) * 127.5).clip(0, 255)
    # Z-up -> Y-up: (x, y, z) -> (x, z, -y)
    xyz = np.stack([xyz[:, 0], xyz[:, 2], -xyz[:, 1]], 1)
    lo, hi = xyz.min(0), xyz.max(0)
    ext = float((hi - lo).max())
    if ext <= 0:
        return None
    centre = (lo + hi) / 2
    g = np.floor((xyz - centre) / ext * (res - 0.5) + res / 2).astype(np.int64).clip(0, res - 1)
    lin = g[:, 0] * res * res + g[:, 1] * res + g[:, 2]   # axis0=x, axis1=y(up), axis2=z
    uniq, inv, cnt = np.unique(lin, return_inverse=True, return_counts=True)
    col = np.zeros((len(uniq), 3), np.float64)
    np.add.at(col, inv, rgb)
    col /= cnt[:, None]
    return uniq.astype(np.uint16), np.minimum(cnt, 255).astype(np.uint8), col.round().astype(np.uint8)


def densify(idx, cnt=None, rgb=None, res=RES):
    occ = np.zeros(res ** 3, np.uint8)
    occ[idx] = 1 if cnt is None else cnt
    occ = occ.reshape(res, res, res)
    if rgb is None:
        return occ
    col = np.zeros((res ** 3, 3), np.uint8)
    col[idx] = rgb
    return occ, col.reshape(res, res, res, 3)


def process(args):
    url, (name, off, csize, ctype) = args
    try:
        b = fetch_member(url, off, csize, ctype)
        pts = torch.load(io.BytesIO(b), weights_only=True).numpy()
        v = voxelize(pts)
        uid = os.path.basename(name)[:-3]
        return uid, v
    except Exception as e:
        return os.path.basename(name)[:-3], e


def build_shard(k, out_dir, workers=32, limit=None):
    out = f"{out_dir}/shard_{k:02d}"
    if os.path.exists(out + ".npz"):
        print(f"[shard {k:02d}] exists, skip", flush=True)
        return
    url = zip_url(k)
    members = list_members(k)
    if limit:
        members = members[:limit]
    print(f"[shard {k:02d}] {len(members)} objects", flush=True)
    uids, idx_all, cnt_all, rgb_all, offs = [], [], [], [], [0]
    fails, empty = 0, 0
    t0 = time.time()
    todo = list(members)
    for rnd in range(3):  # main pass + two retry passes over transient failures
        retry = []
        with ThreadPoolExecutor(workers if rnd == 0 else max(4, workers // 4)) as ex:
            for i, ((uid, v), m) in enumerate(zip(ex.map(process, [(url, m) for m in todo]), todo)):
                if isinstance(v, Exception):
                    retry.append(m)
                    continue
                if v is None:
                    empty += 1
                    continue
                uids.append(uid)
                idx_all.append(v[0]); cnt_all.append(v[1]); rgb_all.append(v[2])
                offs.append(offs[-1] + len(v[0]))
                if (i + 1) % 5000 == 0:
                    el = time.time() - t0
                    print(f"[shard {k:02d}] pass {rnd} {i+1}/{len(todo)} "
                          f"{len(uids)/el:.1f} obj/s retry-queue {len(retry)}", flush=True)
        todo = retry
        if not todo:
            break
        print(f"[shard {k:02d}] {len(todo)} to retry", flush=True)
    fails = len(todo)
    np.savez(out + ".tmp.npz", idx=np.concatenate(idx_all), cnt=np.concatenate(cnt_all),
             rgb=np.concatenate(rgb_all), offs=np.array(offs, np.int64))
    json.dump({"uids": uids, "fails": fails}, open(out + ".json", "w"))
    os.replace(out + ".tmp.npz", out + ".npz")
    print(f"[shard {k:02d}] done {len(uids)} ok, {fails} failed, {time.time()-t0:.0f}s", flush=True)


class Shards:
    """Random access to all built shards: get(i) -> (uid, idx, cnt, rgb)."""

    def __init__(self, out_dir="data/cap3d"):
        self.parts = []
        for f in sorted(os.listdir(out_dir)):
            if f.endswith(".npz") and not f.endswith(".tmp.npz"):
                z = np.load(f"{out_dir}/{f}")
                meta = json.load(open(f"{out_dir}/{f[:-4]}.json"))
                self.parts.append(({k: z[k] for k in z.files}, meta["uids"]))
        self.index = [(p, j) for p, (_, u) in enumerate(self.parts) for j in range(len(u))]

    def __len__(self):
        return len(self.index)

    def get(self, i):
        p, j = self.index[i]
        d, uids = self.parts[p]
        a, b = d["offs"][j], d["offs"][j + 1]
        return uids[j], d["idx"][a:b], d["cnt"][a:b], d["rgb"][a:b]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", default="0-8")
    ap.add_argument("--out", default="data/cap3d")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lo, hi = map(int, a.zips.split("-")) if "-" in a.zips else (int(a.zips),) * 2
    for k in range(lo, hi + 1):
        build_shard(k, a.out, a.workers, a.limit or None)
