"""Next-token models at 8^3 and 16^3 with direct voxel tokens: no autoencoder, one EMPTY token.

  python -m vm.lowres build --data data/pack_all --palette data/palette8.npy --out data/lowres   # Mac CPU, once
  python -m vm.lowres train --name lr8  --tokens data/lowres --res 8
  python -m vm.lowres train --name lr16 --tokens data/lowres --res 16
  python -m vm.lowres gen --ckpt runs/lr8/best.pt --out gen.npz --cfg 5 --best-of 4       # CUDA pod
  then on the Mac: python -m vm.evaluate --grids gen.npz --name lr8

Both models have 512 positions, one per 8^3 cell, in y (up), x, z order:
  8^3:  token = colour, 0 = empty, 1..255 = palette colour (mean colour of the 4x4x4 block).
  16^3: the same colour token plus the cell's 2x2x2 occupancy pattern (1..255), predicted by a
        second head that sees the chosen colour. The 16^3 colour is the 8^3 colour (block colour).
Sequence: [41 CLIP tokens] [BOS] [symmetry bucket] [512 cells]. The bucket is the object's best
single mirror-plane score (vm.sym), cut at 0.6 / 0.9 / 0.98. Only the best plane counts: a second
symmetric plane never changes it (one axis is rewarded, more earn nothing extra). At sampling the
top bucket gets a logit bonus, and best-of-n keeps the sample with the best single-plane score.
Research behind this design: runs/research/next_token_2026-11-27.md.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vm.ar import Block, RMSNorm, rope

SEQ, N_COL, N_PAT, SYM_CUTS = 512, 256, 256, (0.6, 0.9, 0.98)

# Captions that only describe an abstract shape ("A flat rectangular panel", "A tall thin prism"):
# 14% of the pack. They are sampled at a quarter of the normal rate.
_SHAPE = (r"(surface|prism|shape|object|block|slab|panel|plane|structure|cube|cuboid|cylinder|sphere|cone|form|piece|plate|"
          r"sheet|strip|rectangle|square|disc|disk|bar|frame|platform|wall|beam|rod|tube|pillar|column|ring|polygon|polyhedron|"
          r"mesh|model|geometry|box|tile|board|stick|hexagon|pyramid)s?")
_ADJ = (r"(flat|rectangular|square|cylindrical|spherical|cubic|cube-shaped|geometric|abstract|simple|thin|thick|long|short|"
        r"large|small|tiny|big|wide|narrow|white|gray|grey|black|tall|curved|hollow|triangular|circular|round|rounded|wooden|"
        r"metal|metallic|blue|red|green|brown|yellow|orange|pink|purple|beige|vertical|horizontal|upright|low-poly|3d|basic|"
        r"plain|smooth|textured|stone|concrete|dark|light|elongated|hexagonal|octagonal|irregular|irregularly|shaped|"
        r"oval|angular|solid|single|transparent|translucent|glossy|shiny|matte|slightly|very|two|three|four)")
GENERIC = re.compile(rf"^(an?|the)?\s*({_ADJ},?\s+(and\s+)?)*{_SHAPE}\b(?![^.]*\b(resembl|shaped like|depict|represent|like an?\b))", re.I)


def generic(caption):
    return bool(GENERIC.search(" ".join(caption.split()[:14])))


def sym_bucket(score):
    return np.searchsorted(np.array(SYM_CUTS), score, side="right")


def best_plane(occ):
    """(B,R,R,R) bool/float grid in x,y,z -> (B,) best single mirror-plane score."""
    from vm.sym import scores
    return scores(torch.as_tensor(occ).float()).max(1).values.numpy()


# ---------------------------------------------------------------- tokens <-> grids

def to_seq(g):  # (B,8,8,8) in x,y,z -> (B,512) in y,x,z
    return g.transpose(0, 2, 1, 3).reshape(len(g), SEQ)


def from_seq(s):  # (B,512) -> (B,8,8,8) in x,y,z
    return s.reshape(-1, 8, 8, 8).transpose(0, 2, 1, 3)


def grids(col, pat, pal, res):
    """col (B,512) colour tokens, pat (B,512) patterns or None -> occ bool (B,R,R,R), rgb uint8 (B,R,R,R,3)."""
    c = from_seq(np.asarray(col))
    lut = np.concatenate([np.zeros((1, 3), np.uint8), pal])
    rgb8 = lut[c]
    if res == 8:
        return c > 0, rgb8
    p = from_seq(np.asarray(pat)).astype(np.int64)
    B = len(c)
    occ = np.zeros((B, 8, 2, 8, 2, 8, 2), bool)
    for sx in range(2):
        for sy in range(2):
            for sz in range(2):
                occ[:, :, sx, :, sy, :, sz] = (p >> (sx * 4 + sy * 2 + sz)) & 1
    occ = occ.reshape(B, 16, 16, 16) & np.repeat(np.repeat(np.repeat(c > 0, 2, 1), 2, 2), 2, 3)
    rgb = np.repeat(np.repeat(np.repeat(rgb8, 2, 1), 2, 2), 2, 3)
    return occ, rgb


def build(a):
    """Tokenise the whole pack once on the CPU: colour tokens (8^3 block colour), 16^3 patterns,
    best-plane symmetry at both sizes, generic-caption flags."""
    from concurrent.futures import ThreadPoolExecutor
    from vm.data import VoxelSet
    ds = VoxelSet(a.data, colour=True, limit=a.limit or None)
    n = len(ds)
    pal = torch.from_numpy(np.load(a.palette)).float()
    os.makedirs(a.out, exist_ok=True)
    col = np.lib.format.open_memmap(f"{a.out}/col8.npy", "w+", np.uint8, (n, SEQ))
    pat = np.lib.format.open_memmap(f"{a.out}/pat16.npy", "w+", np.uint8, (n, SEQ))
    sym8, sym16 = np.zeros(n, np.float16), np.zeros(n, np.float16)

    def work(s):
        ids = np.arange(s, min(n, s + 1024))
        x8, x16 = ds.dense(ids, res=8), ds.dense(ids, res=16)
        occ8, occ16 = x8[:, 0] > 0, x16[:, 0] > 0
        rgb = torch.from_numpy((x8[:, 1:].transpose(0, 2, 3, 4, 1) + 1) * 127.5)  # (B,8,8,8,3)
        c = (torch.cdist(rgb.reshape(-1, 3), pal).argmin(1) + 1).view(occ8.shape).numpy().astype(np.uint8)
        c[~occ8] = 0
        o = occ16.reshape(len(ids), 8, 2, 8, 2, 8, 2)
        p = np.zeros(occ8.shape, np.int64)
        for sx in range(2):
            for sy in range(2):
                for sz in range(2):
                    p |= o[:, :, sx, :, sy, :, sz].astype(np.int64) << (sx * 4 + sy * 2 + sz)
        assert ((p > 0) == occ8).all()
        col[ids] = to_seq(c); pat[ids] = to_seq(p.astype(np.uint8))
        sym8[ids], sym16[ids] = best_plane(occ8), best_plane(occ16)
        return len(ids)

    t0, done = time.time(), 0
    with ThreadPoolExecutor(a.workers) as ex:
        for k in ex.map(work, range(0, n, 1024)):
            done += k
            if done // 1024 % 50 == 0:
                print(f"[build] {done}/{n} {time.time() - t0:.0f}s", flush=True)
    col.flush(); pat.flush()
    np.save(f"{a.out}/sym8.npy", sym8); np.save(f"{a.out}/sym16.npy", sym16)
    gen = np.array([generic(t) for t in ds.texts])
    np.save(f"{a.out}/generic.npy", gen)
    np.save(f"{a.out}/mirror_ok.npy", ds.mirror_ok[:n])
    np.save(f"{a.out}/palette.npy", np.load(a.palette))
    json.dump({"n": n, "order": "y,x,z", "captions": ds.texts, "data": a.data}, open(f"{a.out}/meta.json", "w"))
    for r, s in ((8, sym8), (16, sym16)):
        print(f"[build] {r}^3 symmetry buckets:", np.bincount(sym_bucket(s.astype(np.float32)), minlength=4) / n, flush=True)
    print(f"[build] generic captions {gen.mean():.3f}, fill 8^3 {(col > 0).mean():.3f}", flush=True)
    print("BUILD DONE", flush=True)


# ---------------------------------------------------------------- augmentation as permutations

def dihedral(dev):
    """The 8 yaw x mirror ops as (8,512) position permutations (sequence order) and (8,256)
    pattern tables. Ops 4-7 are mirrored (used only when the caption allows it)."""
    seq_idx = torch.arange(SEQ).view(8, 8, 8).permute(1, 0, 2)  # grid x,y,z holding sequence index
    bits = torch.arange(8).view(2, 2, 2)  # sub-voxel (sx,sy,sz) -> bit
    perms, luts = [], []
    for f in (False, True):
        for k in range(4):
            def op(t):
                t = torch.rot90(t, k, (0, 2))
                return t.flip(0) if f else t
            perms.append(op(seq_idx).permute(1, 0, 2).reshape(-1))
            gb = op(bits).reshape(-1)  # new bit j takes old bit gb[j]
            p = torch.arange(N_PAT)
            luts.append(sum(((p >> gb[j]) & 1) << j for j in range(8)))
    return torch.stack(perms).to(dev), torch.stack(luts).to(dev)


# ---------------------------------------------------------------- model

class LowAR(nn.Module):
    def __init__(self, d=768, depth=16, heads=12, text_dim=512, pattern=False, n_sym=4):
        super().__init__()
        self.cfg = dict(d=d, depth=depth, heads=heads, text_dim=text_dim, pattern=pattern, n_sym=n_sym)
        self.pattern, self.n_sym = pattern, n_sym
        self.text = nn.Linear(text_dim, d)
        self.ce = nn.Embedding(N_COL + 1, d)  # last id = BOS
        self.se = nn.Embedding(n_sym, d)
        self.pos = nn.Parameter(torch.zeros(SEQ, d))  # learned position of the cell being predicted
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(depth)])
        self.norm = RMSNorm(d)
        self.head_c = nn.Linear(d, N_COL, bias=False)
        self.head_s = nn.Linear(d, n_sym, bias=False)
        if pattern:
            self.pe = nn.Embedding(N_PAT, d)
            self.cp = nn.Embedding(N_COL, d)  # the chosen colour, seen by the pattern head
            self.norm_p = RMSNorm(d)
            self.head_p = nn.Linear(d, N_PAT, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        for b in self.blocks:
            nn.init.normal_(b.o.weight, std=0.02 / math.sqrt(2 * depth)); nn.init.normal_(b.w2.weight, std=0.02 / math.sqrt(2 * depth))
        if pattern:
            nn.init.zeros_(self.pe.weight)

    def prefix(self, seq, pool):
        return self.text(torch.cat([seq, pool[:, None]], 1))

    def cell_in(self, c, p):
        e = self.ce(c)
        return e + self.pe(p) if self.pattern else e

    def pat_logits(self, hn, c):
        return self.head_p(self.norm_p(hn + self.cp(c)))

    def forward(self, seq, pool, sym, col, pat=None):
        B, dev = col.shape[0], col.device
        bos = self.ce(torch.full((B, 1), N_COL, device=dev, dtype=torch.long))
        cells = self.cell_in(col[:, :-1], pat[:, :-1] if self.pattern else None)
        x = torch.cat([self.prefix(seq, pool), bos, torch.cat([self.se(sym)[:, None], cells], 1) + self.pos], 1)
        cos, sin = rope(x.shape[1], x.shape[2] // self.blocks[0].h, dev)
        for b in self.blocks:
            x = b(x, cos, sin)
        hn = self.norm(x[:, -SEQ - 1:])
        out = {"sym": self.head_s(hn[:, 0]), "col": self.head_c(hn[:, 1:])}
        if self.pattern:
            out["pat"] = self.pat_logits(hn[:, 1:], col)
        return out

    @staticmethod
    def _pick(lg, temp, top_p, gen):
        lg = lg.float() / max(temp, 1e-4)
        if top_p < 1:
            sp, si = lg.softmax(-1).sort(-1, descending=True)
            drop = sp.cumsum(-1) - sp > top_p
            lg = lg.scatter(-1, si, torch.where(drop, torch.full_like(sp, -1e9), lg.gather(-1, si)))
        return torch.multinomial(F.softmax(lg, -1), 1, generator=gen).squeeze(1) if temp > 0 else lg.argmax(-1)

    @torch.no_grad()
    def sample(self, seq, pool, null_seq, null_pool, cfg=5.0, temp=1.0, top_p=1.0, sym_bias=2.0,
               force_sym=None, gen=None):
        """KV-cached, conditional and empty-prompt rows together for guidance on the logits.
        Returns colour tokens (B,512), patterns (B,512) or None, chosen symmetry buckets (B,)."""
        B, dev = seq.shape[0], seq.device
        x = torch.cat([self.prefix(seq, pool), self.prefix(null_seq.expand(B, -1, -1), null_pool.expand(B, -1))])
        x = torch.cat([x, self.ce(torch.full((2 * B, 1), N_COL, device=dev, dtype=torch.long))], 1)
        cos, sin = rope(x.shape[1] + SEQ, x.shape[2] // self.blocks[0].h, dev)
        caches = [dict() for _ in self.blocks]
        col = torch.zeros(B, SEQ, dtype=torch.long, device=dev)
        pat = torch.zeros(B, SEQ, dtype=torch.long, device=dev) if self.pattern else None
        guide = lambda lg: lg[B:] + cfg * (lg[:B] - lg[B:])
        h, pos, sym = x, 0, None
        for i in range(SEQ + 1):
            T = h.shape[1]
            c_, s_ = cos[:, :, pos:pos + T], sin[:, :, pos:pos + T]
            for b, cache in zip(self.blocks, caches):
                h = b(h, c_, s_, cache)
            pos += T
            hn = self.norm(h[:, -1])
            if i == 0:  # symmetry bucket: the model's choice, nudged toward the top bucket
                lg = guide(self.head_s(hn).float())
                lg[:, -1] += sym_bias
                sym = torch.full((B,), force_sym, device=dev) if force_sym is not None else self._pick(lg, temp, 1.0, gen)
                h = (self.se(torch.cat([sym, sym])) + self.pos[0])[:, None]
                continue
            j = i - 1
            c = self._pick(guide(self.head_c(hn).float()), temp, top_p, gen)
            col[:, j] = c
            p = None
            if self.pattern:
                lp = guide(self.pat_logits(hn, torch.cat([c, c])).float())
                lp[:, 0] = -1e9  # a filled cell has at least one filled sub-voxel
                p = torch.where(c > 0, self._pick(lp, temp, top_p, gen), torch.zeros_like(c))
                pat[:, j] = p
            if j + 1 < SEQ:
                h = (self.cell_in(torch.cat([c, c]), torch.cat([p, p]) if self.pattern else None) + self.pos[j + 1])[:, None]
        return col, pat, sym


# ---------------------------------------------------------------- training

PROMPTS = ["a wooden chair", "a red sports car", "a sword", "a mushroom", "a table", "a tree", "a key", "a sailboat"]


def train(a):
    from vm.render import sheet
    from vm.text import make_text
    dev = a.device
    torch.manual_seed(0); rng = np.random.default_rng(0)
    T = a.tokens
    meta = json.load(open(f"{T}/meta.json"))
    caps = meta["captions"]
    n = a.limit or meta["n"]
    col_all = torch.from_numpy(np.load(f"{T}/col8.npy", mmap_mode="r")[:n].copy()).to(dev)
    pat_all = torch.from_numpy(np.load(f"{T}/pat16.npy", mmap_mode="r")[:n].copy()).to(dev) if a.res == 16 else None
    symsc = np.load(f"{T}/sym{a.res}.npy")[:n].astype(np.float32)
    sym_all = torch.from_numpy(sym_bucket(symsc)).to(dev)
    mirror_ok = torch.from_numpy(np.load(f"{T}/mirror_ok.npy")[:n]).to(dev)
    w = np.where(np.load(f"{T}/generic.npy")[:n], a.generic_weight, 1.0)
    pal = np.load(f"{T}/palette.npy")
    perm = rng.permutation(n); val, tr = perm[:1024], perm[1024:]
    p_tr = w[tr] / w[tr].sum()
    perms, luts = dihedral(dev)
    text = make_text("clip", dev); ns, npl = text.null
    m = LowAR(d=a.dim, depth=a.depth, heads=a.heads, pattern=a.res == 16).to(dev)
    if a.init:  # continue from a finished run's EMA weights with a fresh optimizer and a new warmup + cosine
        ck0 = torch.load(a.init, map_location="cpu", weights_only=False)
        m.load_state_dict(ck0["model"])
        print(f"[lowres] initialised from {a.init} (step {ck0['step']}, val {ck0['val']:.4f})", flush=True)
    print(f"[lowres] {a.res}^3, {sum(p.numel() for p in m.parameters())/1e6:.1f}M params, {n} objects, "
          f"generic weight {a.generic_weight}", flush=True)
    import copy
    ema = copy.deepcopy(m).eval().requires_grad_(False)
    fwd = torch.compile(m) if a.compile else m
    decay = [p for p in m.parameters() if p.dim() >= 2]
    no_decay = [p for p in m.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95))
    out_dir = f"runs/{a.name}"; os.makedirs(out_dir, exist_ok=True)
    json.dump({"args": vars(a), "cfg": m.cfg}, open(f"{out_dir}/config.json", "w"), indent=1)
    log = open(f"{out_dir}/log.jsonl", "a")
    ac = torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.amp)

    def batch(ids, drop, augment):
        it = torch.as_tensor(ids, device=dev)
        col, sym = col_all[it].long(), sym_all[it]
        pat = pat_all[it].long() if pat_all is not None else None
        if augment:
            op = torch.randint(0, 4, (len(ids),), device=dev) + 4 * ((torch.rand(len(ids), device=dev) < 0.5) & mirror_ok[it])
            pm = perms[op]
            col = col.gather(1, pm)
            if pat is not None:
                pat = luts[op[:, None], pat.gather(1, pm)]
        s, p = text.encode([caps[i] for i in ids])
        if drop:
            d = torch.rand(len(ids), device=dev) < drop
            s = torch.where(d[:, None, None], ns, s); p = torch.where(d[:, None], npl, p)
        return s, p, sym, col, pat

    def losses(model, b):
        s, p, sym, col, pat = b
        with ac:
            o = model(s, p, sym, col, pat)
        l_s = F.cross_entropy(o["sym"].float(), sym)
        l_c = F.cross_entropy(o["col"].float().reshape(-1, N_COL), col.reshape(-1))
        parts = {"sym": l_s.item(), "col": l_c.item()}
        tot = (l_s + SEQ * l_c)
        if pat is not None:
            filled = col.reshape(-1) > 0
            lp = F.cross_entropy(o["pat"].float().reshape(-1, N_PAT)[filled], pat.reshape(-1)[filled], reduction="sum") / len(col)
            parts["pat"] = lp.item() / max(1.0, filled.float().sum().item() / len(col))  # per filled cell
            tot = tot + lp
        return tot / SEQ, parts  # nats per cell

    def draw():
        return rng.choice(tr, a.batch, p=p_tr)

    while True:  # fit the batch to memory
        try:
            for _ in range(a.accum):
                (losses(fwd, batch(draw(), 0.1, True))[0] / a.accum).backward()
            opt.zero_grad(set_to_none=True); break
        except torch.OutOfMemoryError:
            opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
            a.batch //= 2; a.accum *= 2
            print(f"[lowres] out of memory, now batch {a.batch} x accum {a.accum}", flush=True)
            if a.batch < 8: raise
    print(f"[lowres] training at batch {a.batch} x accum {a.accum}", flush=True)
    best, t0 = 1e9, time.time()
    for step in range(a.steps):
        lr = a.lr * min(1, (step + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        for g in opt.param_groups: g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            loss, parts = losses(fwd, batch(draw(), 0.1, True))
            (loss / a.accum).backward()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), m.parameters()): pe.lerp_(pm, 1 - a.ema)
        if (step + 1) % 50 == 0:
            rec = {"step": step + 1, "loss": loss.item(), **parts, "gnorm": float(gn), "lr": lr, "s_per_step": (time.time() - t0) / 50}
            if dev == "cuda": rec["gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush(); t0 = time.time()
        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            tot, agg = 0.0, {}
            with torch.no_grad():
                for i in range(0, len(val), 128):
                    l, parts = losses(ema, batch(val[i:i + 128], 0, False))
                    k = len(val[i:i + 128]); tot += l.item() * k
                    for key, v in parts.items(): agg[key] = agg.get(key, 0) + v * k
            vl = tot / len(val)
            rec = {"step": step + 1, "val": vl, **{f"val_{k}": v / len(val) for k, v in agg.items()}}
            ck = {"model": ema.state_dict(), "cfg": m.cfg, "step": step + 1, "val": vl, "res": a.res, "palette": pal, "args": vars(a)}
            torch.save(ck, f"{out_dir}/last.pt")
            if vl < best:
                best = vl; torch.save(ck, f"{out_dir}/best.pt"); rec["best"] = True
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            if a.sample_every and ((step + 1) % a.sample_every == 0 or step + 1 == a.steps):
                s, p = text.encode(PROMPTS)
                g = torch.Generator(device=dev).manual_seed(0)
                with ac:
                    col, pat, sym = ema.sample(s, p, ns, npl, cfg=a.cfg, gen=g)
                occ, rgb = grids(col.cpu().numpy(), None if pat is None else pat.cpu().numpy(), pal, a.res)
                sc = best_plane(occ)
                sheet(occ, [f"{q[:18]} {o.mean()*100:.0f}% s{int(b)} {x:.2f}" for q, o, b, x in zip(PROMPTS, occ, sym.tolist(), sc)],
                      size=200, colors=rgb, cols=4).save(f"{out_dir}/samples_{step+1:06d}.png")
            t0 = time.time()
    print("TRAIN DONE", flush=True)  # the pod pipeline prints DONE after eval generation


# ---------------------------------------------------------------- eval generation (CUDA pod)

def gen(a):
    from vm.evaluate import prompt_set
    from vm.text import make_text
    dev = a.device
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    m = LowAR(**ck["cfg"]).to(dev).eval(); m.load_state_dict(ck["model"])
    res, pal = ck["res"], ck["palette"]
    text = make_text("clip", dev); ns, npl = text.null
    prompts = [it["prompt"] for it in prompt_set()]
    G, C, S, K = [], [], [], []
    for s in range(a.seed0, a.seed0 + a.seeds):
        for i in range(0, len(prompts), a.batch):
            ps = prompts[i:i + a.batch]
            st, p = text.encode(ps)
            best = None
            for r in range(a.best_of):
                g = torch.Generator(device=dev).manual_seed(1000 * s + i + 100003 * r)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                    col, pat, sym = m.sample(st, p, ns, npl, cfg=a.cfg, temp=a.temp, top_p=a.top_p,
                                             sym_bias=a.sym_bias, force_sym=a.force_sym, gen=g)
                occ, rgb = grids(col.cpu().numpy(), None if pat is None else pat.cpu().numpy(), pal, res)
                sc = best_plane(occ)
                if best is None:
                    best = [occ, rgb, sc, sym.cpu().numpy()]
                else:  # keep the sample with the better single-plane score
                    k = sc > best[2]
                    best[0][k], best[1][k], best[2][k], best[3][k] = occ[k], rgb[k], sc[k], sym.cpu().numpy()[k]
            G.append(best[0]); C.append(best[1]); S.append(best[2]); K.append(best[3])
            print(f"seed {s} {i + len(ps)}/{len(prompts)}", flush=True)
    np.savez_compressed(a.out, grids=np.concatenate(G), cols=np.concatenate(C), sym=np.concatenate(S),
                        bucket=np.concatenate(K), step=ck["step"], cfg=a.cfg, temp=a.temp, top_p=a.top_p,
                        sym_bias=a.sym_bias, best_of=a.best_of)
    print("GEN DONE", a.out, f"mean best-plane {np.concatenate(S).mean():.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "train", "gen"])
    ap.add_argument("--data", default="data/pack_all")
    ap.add_argument("--palette", default="data/palette8.npy")
    ap.add_argument("--out", default="data/lowres")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--name", default="lr8")
    ap.add_argument("--tokens", default="data/lowres")
    ap.add_argument("--res", type=int, default=8, choices=[8, 16])
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--depth", type=int, default=16)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--generic-weight", type=float, default=0.25)
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--sample-every", type=int, default=5000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--ckpt")
    ap.add_argument("--init", help="start from this checkpoint's weights (e.g. init.pt shipped with VM_INIT)")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--sym-bias", type=float, default=2.0)
    ap.add_argument("--force-sym", type=int, default=None)
    ap.add_argument("--best-of", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a)
    elif a.cmd == "train":
        train(a)
    else:
        if a.out == "data/lowres":
            raise SystemExit("--out gen.npz")
        gen(a)


if __name__ == "__main__":
    main()
