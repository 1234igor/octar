"""Build clean coarse-to-fine octree voxel dataset (data/octar) for octar8 and octar16.

Improvements over data/lowres:
  1. Drops ~11.4k broken pitch-black objects (brightness < 30 without dark-colour words) and
     degenerate specks (<4 8^3 voxels) / giant solid blocks (>1350 16^3 voxels).
  2. Perceptually uniform 255-colour OKLab palette (-31% p95 perceptual error vs RGB k-means).
  3. Lossless hierarchical octree tokens for BOTH 8^3 and 16^3 with FULL per-voxel 16^3 colour:
       l1:  (N, 64)   uint8  4^3 -> 8^3 2x2x2 occupancy patterns (bit = sy*4 + sx*2 + sz)
       c8:  (sum_N8,) uint8  per-voxel 8^3 OKLab palette index (1..255) in (y, x, z) order
       l2:  (sum_N8,) uint8  8^3 -> 16^3 2x2x2 occupancy patterns (1..255) for occupied 8^3 cells
       c16: (sum_N16,) uint8 per-voxel 16^3 OKLab palette index (1..255) in (y, x, z) order
  4. Quality-weighted sampling using Objaverse++ scores (3 -> 1.5, 2 -> 1.0, untagged -> 0.5)
     combined with generic-shape caption down-weighting (x0.2).
  5. Best single mirror-plane symmetry scores at 8^3 and 16^3 (no extra credit for 2+ planes).

Usage:
  python -m vm.octdata build --data data/pack_all --out data/octar
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from vm.lowres import GENERIC, best_plane, generic

_DARK_WORDS = re.compile(
    r"\b(black|dark|shadow|silhouette|obsidian|charcoal|ebony|onyx|night|burnt|coal|ink|jet|pitch)\b",
    re.I,
)


def srgb_to_oklab(rgb_u8: np.ndarray) -> np.ndarray:
    c = np.asarray(rgb_u8, np.float32) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_, m_, s_ = np.cbrt(np.maximum(l, 0.0)), np.cbrt(np.maximum(m, 0.0)), np.cbrt(np.maximum(s, 0.0))
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack([L, a, b_], axis=-1).astype(np.float32)


def oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b_ = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    lin = np.stack([r, g, b_], axis=-1).clip(0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)
    return (srgb * 255.0).round().clip(0, 255).astype(np.uint8)


def fit_oklab_palette(ds, valid_ids, k=255, n_objects=25000, iters=35):
    rng = np.random.default_rng(0)
    picks = rng.choice(valid_ids, min(n_objects, len(valid_ids)), replace=False)
    cols = []
    for s in range(0, len(picks), 256):
        x = ds.dense(picks[s:s + 256], res=16)
        occ = x[:, 0] > 0
        rgb = ((x[:, 1:].transpose(0, 2, 3, 4, 1)[occ] + 1.0) * 127.5).round().clip(0, 255)
        cols.append(rgb.astype(np.uint8))
    rgb_all = np.concatenate(cols)
    lab_all = torch.from_numpy(srgb_to_oklab(rgb_all))
    print(f"[octdata] fitting {k}-colour OKLab palette on {len(lab_all):,} 16^3 voxels", flush=True)
    g = torch.Generator().manual_seed(0)
    cent = lab_all[torch.randperm(len(lab_all), generator=g)[:k]].clone()
    for it in range(iters):
        sub = lab_all[torch.randint(len(lab_all), (min(len(lab_all), 1_000_000),), generator=g)]
        lab = torch.cdist(sub, cent).argmin(1)
        new = torch.zeros_like(cent).index_add_(0, lab, sub)
        cnt = torch.bincount(lab, minlength=k).float()
        dead = cnt == 0
        cent = torch.where(
            dead[:, None],
            sub[torch.randint(len(sub), (k,), generator=g)],
            new / cnt.clamp(min=1)[:, None],
        )
        if it % 10 == 0 or it == iters - 1:
            de = torch.cdist(sub, cent).min(1).values.mean().item()
            print(f"[octdata] palette iter {it:2d}: mean OKLab dE={de:.4f}, dead={int(dead.sum())}", flush=True)
    pal_u8 = oklab_to_srgb(cent.numpy())
    pal_lab = srgb_to_oklab(pal_u8)
    # Sort palette smoothly by quantized lightness then hue for clean embeddings
    hue = np.arctan2(pal_lab[:, 2], pal_lab[:, 1])
    order = np.lexsort((hue, (pal_lab[:, 0] * 16).round()))
    return pal_u8[order], pal_lab[order]


# ---- Exact encoding / decoding helpers (shared with vm/octar.py) ----

def encode_l1(occ8_yxz: np.ndarray) -> np.ndarray:
    """(B, 8, 8, 8) bool in (y, x, z) -> (B, 64) uint8 in (y4, x4, z4), bit = sy*4 + sx*2 + sz."""
    B = occ8_yxz.shape[0]
    o = occ8_yxz.reshape(B, 4, 2, 4, 2, 4, 2)
    l1 = np.zeros((B, 4, 4, 4), np.uint8)
    for sy in range(2):
        for sx in range(2):
            for sz in range(2):
                l1 |= o[:, :, sy, :, sx, :, sz].astype(np.uint8) << (sy * 4 + sx * 2 + sz)
    return l1.reshape(B, 64)


def decode_l1(l1: np.ndarray) -> np.ndarray:
    """(B, 64) uint8 -> (B, 8, 8, 8) bool in (y, x, z)."""
    B = l1.shape[0]
    p = l1.reshape(B, 4, 4, 4)
    o = np.zeros((B, 4, 2, 4, 2, 4, 2), bool)
    for sy in range(2):
        for sx in range(2):
            for sz in range(2):
                o[:, :, sy, :, sx, :, sz] = ((p >> (sy * 4 + sx * 2 + sz)) & 1).astype(bool)
    return o.reshape(B, 8, 8, 8)


def encode_l2_dense(occ16_yxz: np.ndarray) -> np.ndarray:
    """(B, 16, 16, 16) bool in (y, x, z) -> (B, 8, 8, 8) uint8 pattern (bit = sy*4 + sx*2 + sz)."""
    B = occ16_yxz.shape[0]
    o = occ16_yxz.reshape(B, 8, 2, 8, 2, 8, 2)
    l2 = np.zeros((B, 8, 8, 8), np.uint8)
    for sy in range(2):
        for sx in range(2):
            for sz in range(2):
                l2 |= o[:, :, sy, :, sx, :, sz].astype(np.uint8) << (sy * 4 + sx * 2 + sz)
    return l2


def decode_l2_dense(l2_yxz: np.ndarray) -> np.ndarray:
    """(B, 8, 8, 8) uint8 -> (B, 16, 16, 16) bool in (y, x, z)."""
    B = l2_yxz.shape[0]
    o = np.zeros((B, 8, 2, 8, 2, 8, 2), bool)
    for sy in range(2):
        for sx in range(2):
            for sz in range(2):
                o[:, :, sy, :, sx, :, sz] = ((l2_yxz >> (sy * 4 + sx * 2 + sz)) & 1).astype(bool)
    return o.reshape(B, 16, 16, 16)


def build(a):
    from vm.data import VoxelSet

    t0 = time.time()
    ds = VoxelSet(a.data, colour=True, limit=a.limit or None)
    n_raw = len(ds)
    br = np.load(os.path.join(a.data, "brightness.npy"))[:n_raw]
    pp_path = os.path.join(os.path.dirname(a.data.rstrip("/")), "objaverse_pp_min.json")
    pp = json.load(open(pp_path)) if os.path.exists(pp_path) else {}

    # 1. Pre-filter broken dark objects
    dark_word = np.array([bool(_DARK_WORDS.search(t)) for t in ds.texts])
    broken_dark = (br < 30.0) & ~dark_word
    cand_ids = np.nonzero(~broken_dark)[0]
    print(f"[octdata] {n_raw:,} raw -> dropped {int(broken_dark.sum()):,} broken dark -> {len(cand_ids):,} candidates", flush=True)

    os.makedirs(a.out, exist_ok=True)
    pal_u8, pal_lab = fit_oklab_palette(ds, cand_ids, k=255)
    np.save(f"{a.out}/palette_u8.npy", pal_u8)
    np.save(f"{a.out}/palette_oklab.npy", pal_lab)
    pal_lab_t = torch.from_numpy(pal_lab)

    # 2. Process candidates in chunks on thread pool
    chunk_sz = 1024
    chunks = [cand_ids[s:s + chunk_sz] for s in range(0, len(cand_ids), chunk_sz)]

    def process_chunk(ids):
        x8 = ds.dense(ids, res=8)    # (B, 4, x, y, z)
        x16 = ds.dense(ids, res=16)  # (B, 4, x, y, z)
        occ8_xyz = x8[:, 0] > 0
        occ16_xyz = x16[:, 0] > 0
        # Filter degenerate objects (<4 8^3 voxels or >max_n16 16^3 voxels)
        n8_arr = occ8_xyz.reshape(len(ids), -1).sum(1)
        n16_arr = occ16_xyz.reshape(len(ids), -1).sum(1)
        keep = (n8_arr >= a.min_n8) & (n16_arr <= a.max_n16)
        if not keep.any():
            return None
        ids_k = ids[keep]
        occ8_xyz = occ8_xyz[keep]
        occ16_xyz = occ16_xyz[keep]
        # Transpose to (B, y, x, z) for sequence order!
        occ8_yxz = occ8_xyz.transpose(0, 2, 1, 3)
        occ16_yxz = occ16_xyz.transpose(0, 2, 1, 3)
        rgb8_yxz = ((x8[keep, 1:].transpose(0, 3, 2, 4, 1) + 1.0) * 127.5).round().clip(0, 255).astype(np.uint8)
        rgb16_yxz = ((x16[keep, 1:].transpose(0, 3, 2, 4, 1) + 1.0) * 127.5).round().clip(0, 255).astype(np.uint8)

        l1 = encode_l1(occ8_yxz)
        l2_dense = encode_l2_dense(occ16_yxz)
        assert (decode_l1(l1) == occ8_yxz).all()
        assert ((l2_dense > 0) == occ8_yxz).all()

        # Quantize ONLY occupied voxels in OKLab!
        lab8 = torch.from_numpy(srgb_to_oklab(rgb8_yxz[occ8_yxz]))
        c8 = (torch.cdist(lab8, pal_lab_t).argmin(1) + 1).numpy().astype(np.uint8)
        lab16 = torch.from_numpy(srgb_to_oklab(rgb16_yxz[occ16_yxz]))
        c16 = (torch.cdist(lab16, pal_lab_t).argmin(1) + 1).numpy().astype(np.uint8)
        l2 = l2_dense[occ8_yxz].astype(np.uint8)

        n8_k = occ8_yxz.reshape(len(ids_k), -1).sum(1).astype(np.int64)
        n16_k = occ16_yxz.reshape(len(ids_k), -1).sum(1).astype(np.int64)
        s8 = best_plane(occ8_xyz).astype(np.float16)
        s16 = best_plane(occ16_xyz).astype(np.float16)
        return ids_k, l1, l2, c8, c16, n8_k, n16_k, s8, s16

    ids_all, l1_all, l2_all, c8_all, c16_all, n8_all, n16_all, s8_all, s16_all = ([] for _ in range(9))
    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for res in ex.map(process_chunk, chunks):
            if res is None:
                continue
            ids_k, l1, l2, c8, c16, n8_k, n16_k, s8, s16 = res
            ids_all.append(ids_k); l1_all.append(l1); l2_all.append(l2)
            c8_all.append(c8); c16_all.append(c16)
            n8_all.append(n8_k); n16_all.append(n16_k)
            s8_all.append(s8); s16_all.append(s16)
            done += len(ids_k)
            if len(ids_all) % 50 == 0:
                print(f"[octdata] {done:,}/{len(cand_ids):,} kept ({time.time()-t0:.0f}s)", flush=True)

    ids_cat = np.concatenate(ids_all)
    l1_cat = np.concatenate(l1_all)
    l2_cat = np.concatenate(l2_all)
    c8_cat = np.concatenate(c8_all)
    c16_cat = np.concatenate(c16_all)
    n8_cat = np.concatenate(n8_all)
    n16_cat = np.concatenate(n16_all)
    s8_cat = np.concatenate(s8_all)
    s16_cat = np.concatenate(s16_all)

    off8 = np.zeros(len(ids_cat) + 1, np.int64)
    np.cumsum(n8_cat, out=off8[1:])
    off16 = np.zeros(len(ids_cat) + 1, np.int64)
    np.cumsum(n16_cat, out=off16[1:])
    assert off8[-1] == len(c8_cat) == len(l2_cat)
    assert off16[-1] == len(c16_cat)

    caps = [ds.texts[i] for i in ids_cat]
    mirror_ok = ds.mirror_ok[ids_cat]
    # Quality weights: Objaverse++ score (3 -> 1.5, 2 -> 1.0, untagged -> 0.5) * (0.2 if generic else 1.0)
    q_map = {3: 1.5, 2: 1.0}
    q_w = np.array([q_map.get((pp.get(ds.uids[i]) or [-1])[0], 0.5) for i in ids_cat], np.float32)
    gen_flag = np.array([generic(t) for t in caps], bool)
    weights = q_w * np.where(gen_flag, 0.2, 1.0)

    np.save(f"{a.out}/l1.npy", l1_cat)
    np.save(f"{a.out}/l2.npy", l2_cat)
    np.save(f"{a.out}/c8.npy", c8_cat)
    np.save(f"{a.out}/c16.npy", c16_cat)
    np.save(f"{a.out}/off8.npy", off8)
    np.save(f"{a.out}/off16.npy", off16)
    np.save(f"{a.out}/sym8.npy", s8_cat)
    np.save(f"{a.out}/sym16.npy", s16_cat)
    np.save(f"{a.out}/weight.npy", weights)
    np.save(f"{a.out}/mirror_ok.npy", mirror_ok)
    json.dump({"n": int(len(ids_cat)), "captions": caps, "data": a.data}, open(f"{a.out}/meta.json", "w"))

    total_mb = sum(os.path.getsize(os.path.join(a.out, f)) for f in os.listdir(a.out)) / 1e6
    print(f"[octdata] DONE: {len(ids_cat):,} objects in {time.time()-t0:.0f}s, total {total_mb:.1f} MB", flush=True)
    print(f"[octdata] mean N8={n8_cat.mean():.1f}, mean N16={n16_cat.mean():.1f}, max N16={n16_cat.max()}, generic={gen_flag.mean():.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--data", default="data/pack_all")
    ap.add_argument("--out", default="data/octar")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-n8", type=int, default=4)
    ap.add_argument("--max-n16", type=int, default=1350)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    build(a)


if __name__ == "__main__":
    main()
