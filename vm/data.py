"""Training data: Cap3D voxel shards + captions + filter + augmentation."""
from __future__ import annotations

import csv
import json
import os
import re
import sys

import numpy as np
import torch

from vm.cap3d import Shards

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "v1"))
from caption_filter import reject_reason  # noqa: E402  (v1's single-object filter)

_NO_MIRROR = re.compile(r"\b(text|letter|letters|word|words|logo|sign|number|left|right|written)\b")


def load_captions(path="data/cap3d_captions.csv"):
    csv.field_size_limit(10 ** 8)
    return {r[0]: r[1] for r in csv.reader(open(path))}


def short_ok(caption, max_words=None):
    """v1 filter, with an adjustable word cap (Cap3D's newer captions are longer)."""
    import caption_filter as cf
    old = cf.MAX_WORDS
    if max_words:
        cf.MAX_WORDS = max_words
    try:
        return reject_reason(caption) is None
    finally:
        cf.MAX_WORDS = old


def keep_reason(uid, n_vox, caps, pp, filt="pp", max_words=30, min_vox=8, min_score=2):
    """None if the object is kept, else why it is dropped (shared by VoxelSet and the packer)."""
    c = caps.get(uid)
    if c is None:
        return "no caption"
    if n_vox < min_vox:
        return "too few voxels"
    tag = pp.get(uid) if pp is not None else None
    if tag is not None:
        if tag[0] < min_score:
            return "low quality"
        if tag[1] or tag[2]:
            return "multi-object/scene"
        if len(c.split()) > max_words:
            return "caption too long"
        if filt == "both" and not short_ok(c, max_words):
            return "caption filter"
    elif not short_ok(c, max_words):  # untagged (Objaverse-XL) or filt='caption'
        return "caption filter"
    return None


class VoxelSet:
    """Holds a filtered subset in memory as flat sparse arrays; densifies batches on demand."""

    def __init__(self, shard_dir="data/cap3d", captions=None, max_words=20, limit=None,
                 min_vox=8, colour=False, filt="pp", min_score=2, keep_uids=False):
        """filt: 'pp'      Objaverse++ tags: score >= min_score, not multi-object, not scene
                 'caption' v1's caption heuristic only
                 'both'    both"""
        self.colour = colour
        if os.path.exists(os.path.join(shard_dir, "voxels.npz")):  # a pack: already filtered
            z = np.load(os.path.join(shard_dir, "voxels.npz"))
            meta = json.load(open(os.path.join(shard_dir, "meta.json")))
            self.idx, self.rgb, self.offs = z["idx"], z["rgb"], z["offs"]  # idx stays uint16 (32^3 fits)
            self.texts, self.uids = meta["captions"], meta["uids"]
            self.mirror_ok = np.array(meta["mirror_ok"])
            if limit:
                self.texts, self.uids = self.texts[:limit], self.uids[:limit]
                self.offs = self.offs[:limit + 1]
                self.mirror_ok = self.mirror_ok[:limit]
            print(f"[data] pack {shard_dir}: {len(self.texts)} objects", flush=True)
            return
        S = Shards(shard_dir)
        caps = captions or load_captions()
        pp = json.load(open("data/objaverse_pp_min.json")) if filt in ("pp", "both") else None
        idx, cnt, rgb, offs, texts, uids = [], [], [], [0], [], []
        for i in range(len(S)):
            uid, ix, cn, rg = S.get(i)
            if keep_reason(uid, len(ix), caps, pp, filt, max_words, min_vox, min_score):
                continue
            c = caps[uid]
            idx.append(ix); cnt.append(cn); rgb.append(rg); texts.append(c); uids.append(uid)
            offs.append(offs[-1] + len(ix))
            if limit and len(texts) >= limit:
                break
        self.idx = np.concatenate(idx).astype(np.int64)
        self.cnt = np.concatenate(cnt)
        self.rgb = np.concatenate(rgb)
        self.offs = np.array(offs)
        self.texts = texts
        self.uids = uids
        self.mirror_ok = np.array([_NO_MIRROR.search(t.lower()) is None for t in texts])
        print(f"[data] {len(texts)} objects kept of {len(S)} scanned", flush=True)

    def __len__(self):
        return len(self.texts)

    res = 32  # set to 16 for the 16^3 model: each 2x2x2 block is filled if any voxel is

    def dense(self, ids, res=None):
        res = res or self.res
        B = len(ids)
        ch = 4 if self.colour else 1
        out = np.full((B, ch, res ** 3), -1.0, np.float32)
        if self.colour:
            out[:, 1:] = 0.0
        for b, i in enumerate(ids):
            a, e = self.offs[i], self.offs[i + 1]
            ix = self.idx[a:e].astype(np.int64)
            rgb = self.rgb[a:e]
            if res != 32:  # downsample: any-pooling keeps thin parts, colour = block mean
                f = 32 // res
                x, y, z = ix // 1024 // f, ix // 32 % 32 // f, ix % 32 // f
                ix, inv, n = np.unique((x * res + y) * res + z, return_inverse=True, return_counts=True)
                if self.colour:
                    acc = np.zeros((len(ix), 3), np.float32)
                    np.add.at(acc, inv, rgb.astype(np.float32))
                    rgb = acc / n[:, None]
            out[b, 0, ix] = 1.0
            if self.colour:
                out[b, 1:, ix] = rgb / 127.5 - 1  # adv. index dims go first: (n, 3)
        return out.reshape(B, ch, res, res, res)

    def batch(self, ids, rng, augment=True, device="cpu"):
        """Dense batch on `device`; yaw x4 / mirror applied per group on the device."""
        x = torch.from_numpy(self.dense(ids)).to(device, non_blocking=True)
        if augment:
            k = rng.integers(0, 4, len(ids))
            flip = (rng.random(len(ids)) < 0.5) & self.mirror_ok[ids]
            out = torch.empty_like(x)
            for kk in range(4):
                for ff in (False, True):
                    sel = np.nonzero((k == kk) & (flip == ff))[0]
                    if len(sel) == 0:
                        continue
                    xs = torch.rot90(x[sel], kk, (2, 4))  # grid axes (x, y-up, z): yaw in (2, 4)
                    if ff:
                        xs = torch.flip(xs, (2,))
                    out[torch.as_tensor(sel, device=x.device)] = xs
            x = out
        return x, [self.texts[i] for i in ids]
