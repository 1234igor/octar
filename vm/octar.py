"""OctAR: Coarse-to-Fine 3D Octree Autoregressive Transformer for 8^3 and 16^3 voxels.

Key design (all verified via controlled local ablations):
  - Hierarchical lossless octree tokenization (zero wasted empty tokens in fine stages,
    full per-voxel OKLab colour at BOTH 8^3 and 16^3):
      8^3:  [29 CLIP] [BOS] [SYM] [64 L1 (4^3->8^3)] [N_8 C8]           (~203 tokens mean)
      16^3: [29 CLIP] [BOS] [SYM] [64 L1 (4^3->8^3)] [N_8 L2] [N_16 C16] (~640 tokens mean)
  - Modern 2025-2026 Transformer block:
      * Asymmetric Partial 3D Axial RoPE (Q at target coord, K at observed coord; 75% 3D + 25% NoPE)
      * QK-RMSNorm + Grouped-Query Attention (GQA) + SwiGLU
      * Qwen Gated Attention (NeurIPS 2025: sigmoid gate on SDPA output, kills attention sinks)
      * Value Residual Learning (ResFormer)
      * Kimi Block Attention Residuals (AttnRes, Mar 2026: learned softmax over prior blocks)
      * OKLab-initialized colour embeddings
  - Muon (Kimi Moonlight RMS-scaled orthogonalized momentum) on 2D hidden matrices + AdamW on rest.
  - WSD (Warmup-Stable-Decay) LR schedule + EMA 0.999 + 20% short-caption augmentation.
  - Geometry-first best-of-N single-axis symmetry sampling with separate cfg_geo and cfg_col.

Usage:
  python -m vm.octar train --name oct8  --tokens data/octar --res 8  --steps 50000 --amp --compile
  python -m vm.octar train --name oct16 --tokens data/octar --res 16 --steps 70000 --amp --compile
  python -m vm.octar gen   --ckpt runs/oct8/best.pt --out gen.npz --cfg-geo 4.5 --cfg-col 2.0 --best-of 8
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import queue
import re
import threading
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vm.lowres import SYM_CUTS, best_plane, sym_bucket
from vm.octdata import decode_l1, decode_l2_dense, encode_l1, encode_l2_dense

# Vocab layout for tok_in:
#   0..255   : L1 pattern (0..255)
#   256..510 : L2 pattern (1..255 -> 0..254)
#   511..765 : OKLab colour (1..255 -> 0..254)
#   766..769 : Symmetry bucket (0..3)
#   770      : BOS
#   771      : PAD
OFF_L2, OFF_COL, OFF_SYM, TOK_BOS, TOK_PAD, VOCAB = 256, 511, 766, 770, 771, 772
T_TXT_MAX = 28  # 28 CLIP tokens + 1 pooled = 29 prefix tokens

# Precomputed normalized 3D coordinates in [0, 16]^3 in (y, x, z) sequence order
_y4, _x4, _z4 = np.meshgrid(np.arange(4), np.arange(4), np.arange(4), indexing="ij")
COORD4 = np.stack([_x4 * 4.0 + 2.0, _y4 * 4.0 + 2.0, _z4 * 4.0 + 2.0], -1).reshape(64, 3).astype(np.float32)

_y8, _x8, _z8 = np.meshgrid(np.arange(8), np.arange(8), np.arange(8), indexing="ij")
COORD8 = np.stack([_x8 * 2.0 + 1.0, _y8 * 2.0 + 1.0, _z8 * 2.0 + 1.0], -1).reshape(512, 3).astype(np.float32)

_y16, _x16, _z16 = np.meshgrid(np.arange(16), np.arange(16), np.arange(16), indexing="ij")
COORD16 = np.stack([_x16 + 0.5, _y16 + 0.5, _z16 + 0.5], -1).reshape(4096, 3).astype(np.float32)

# Safe prepositional/relative clause truncation for short-prompt training augmentation
_CLAUSE_CUT = re.compile(
    r"\s+(?:with|featuring|that|which|having|consisting|made of|covered in|decorated with|"
    r"standing on|resting on|mounted on|surrounded by|composed of)\b",
    re.I,
)


def maybe_shorten(caption: str, rng: np.random.Generator, prob: float = 0.2) -> str:
    if prob <= 0 or rng.random() >= prob:
        return caption
    m = _CLAUSE_CUT.search(caption)
    if m and m.start() >= 6:
        s = caption[:m.start()].strip(" ,.;:")
        if len(s.split()) >= 2:
            return s
    return caption


# ---------------------------------------------------------------- Optimizer: Muon + AdamW

def newton_schulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() if G.device.type == "cuda" else G.float()
    trans = X.size(0) > X.size(1)
    if trans:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if trans:
        X = X.T
    return X.to(G.dtype)


class MuonAdamW:
    """Kimi Moonlight RMS-scaled Muon for 2D hidden block matrices + AdamW for embeddings/norms/heads."""

    def __init__(self, model: nn.Module, lr_muon=2e-3, lr_adam=6e-4, wd=0.05, momentum=0.95):
        muon_p, adam_decay, adam_nodecay = [], [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_hidden_mat = (
                p.ndim == 2
                and "blocks." in n
                and not any(k in n for k in ("emb", "head", "norm", "lam", "mixers"))
            )
            if is_hidden_mat:
                muon_p.append(p)
            elif p.ndim >= 2:
                adam_decay.append(p)
            else:
                adam_nodecay.append(p)
        self.muon_p = muon_p
        self.base_lr_muon = lr_muon
        self.base_lr_adam = lr_adam
        self.lr_muon = lr_muon
        self.wd = wd
        self.momentum = momentum
        self.bufs = [torch.zeros_like(p) for p in muon_p]
        self.adam = torch.optim.AdamW(
            [{"params": adam_decay, "weight_decay": wd}, {"params": adam_nodecay, "weight_decay": 0.0}],
            lr=lr_adam,
            betas=(0.9, 0.95),
        )

    def set_lr_scale(self, s: float):
        self.lr_muon = self.base_lr_muon * s
        for g in self.adam.param_groups:
            g["lr"] = self.base_lr_adam * s

    def zero_grad(self):
        for p in self.muon_p:
            p.grad = None
        self.adam.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self):
        for p, buf in zip(self.muon_p, self.bufs):
            g = p.grad
            if g is None:
                continue
            buf.lerp_(g, 1.0 - self.momentum)
            u = g.lerp(buf, self.momentum)
            u = newton_schulz5(u)
            scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
            p.mul_(1.0 - self.lr_muon * self.wd)
            p.add_(u, alpha=-self.lr_muon * scale)
        self.adam.step()

    def state_dict(self):
        return {"bufs": [b.cpu() for b in self.bufs], "adam": self.adam.state_dict()}

    def load_state_dict(self, sd):
        for b, sb in zip(self.bufs, sd["bufs"]):
            b.copy_(sb.to(b.device))
        self.adam.load_state_dict(sd["adam"])


# ---------------------------------------------------------------- Model

class RMSNorm(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.w, 1e-6)


def rope_3d_partial(coords: torch.Tensor, is_spatial: torch.Tensor, hd: int):
    """coords (B, T, 3) in [0, 16], is_spatial (B, T) bool -> cos, sin (B, 1, T, hd//2).
    75% of dims carry 3D axial RoPE (x, y, z), 25% stay unrotated (NoPE) for text/global matching."""
    half = hd // 2
    d_nope = half // 4
    d_sp = half - d_nope
    parts = [d_sp // 3 + (1 if i < d_sp % 3 else 0) for i in range(3)]
    angs = []
    # Coords are in [0, 16]; scale by 0.5 so grid step 1 at 8^3 = 1.0 radian on highest freq
    c_sc = coords.float() * 0.5
    for axis, p in enumerate(parts):
        inv = 1.0 / (100.0 ** (torch.arange(p, device=coords.device).float() / max(p, 1)))
        angs.append(c_sc[..., axis:axis + 1] * inv[None, None, :])
    angs.append(torch.zeros((*coords.shape[:2], d_nope), device=coords.device, dtype=torch.float32))
    ang = torch.cat(angs, -1) * is_spatial[..., None].float()
    return ang.cos()[:, None], ang.sin()[:, None]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    c = cos.to(x.dtype)
    s = sin.to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)


class OctBlock(nn.Module):
    def __init__(self, d: int, heads: int, kv_heads: int, layer_idx: int):
        super().__init__()
        self.h, self.kv_h, self.hd = heads, kv_heads, d // heads
        self.rep = heads // kv_heads
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.wq = nn.Linear(d, heads * self.hd, bias=False)
        self.wk = nn.Linear(d, kv_heads * self.hd, bias=False)
        self.wv = nn.Linear(d, kv_heads * self.hd, bias=False)
        self.wg = nn.Linear(d, d, bias=False)  # Qwen NeurIPS 2025 Gated Attention
        self.o = nn.Linear(d, d, bias=False)
        self.qn, self.kn = RMSNorm(self.hd), RMSNorm(self.hd)
        if layer_idx > 0:
            self.lam = nn.Parameter(torch.zeros(1, kv_heads, 1, 1))
        hid = int(8 * d / 3 / 64) * 64
        self.w1 = nn.Linear(d, hid, bias=False)
        self.w2 = nn.Linear(hid, d, bias=False)
        self.w3 = nn.Linear(d, hid, bias=False)

    def forward(self, x, cos_q, sin_q, cos_k, sin_k, v0, cache=None, key_valid=None):
        B, T, D = x.shape
        h1 = self.n1(x)
        q = self.wq(h1).view(B, T, self.h, self.hd).transpose(1, 2)
        k = self.wk(h1).view(B, T, self.kv_h, self.hd).transpose(1, 2)
        v = self.wv(h1).view(B, T, self.kv_h, self.hd).transpose(1, 2)
        if v0 is None:
            v0 = v
        else:
            lam = torch.sigmoid(self.lam).to(v.dtype) * 0.5
            v = (1.0 - lam) * v + lam * v0
        q = apply_rope(self.qn(q), cos_q, sin_q).to(v.dtype)
        k = apply_rope(self.kn(k), cos_k, sin_k).to(v.dtype)
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
            is_c = T > 1
        else:
            is_c = True
        if self.rep > 1:
            k_att = k.repeat_interleave(self.rep, dim=1)
            v_att = v.repeat_interleave(self.rep, dim=1)
        else:
            k_att, v_att = k, v
        if key_valid is not None:
            if T > 1:
                tril = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
                eye = torch.eye(T, dtype=torch.bool, device=x.device)
                mask = (tril[None, None] & key_valid[:, None, None, :]) | eye[None, None]
            else:
                mask = key_valid[:, None, None, :]
            a = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=mask, is_causal=False)
        else:
            a = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=is_c)
        a = a.transpose(1, 2).reshape(B, T, D)
        a = a * torch.sigmoid(self.wg(h1))
        attn_out = self.o(a)
        x_mid = x + attn_out
        h2 = self.n2(x_mid)
        mlp_out = self.w2(F.silu(self.w1(h2)) * self.w3(h2))
        return attn_out + mlp_out, v0


class AttnResMixer(nn.Module):
    """Kimi Block Attention Residuals (Mar 2026): learned softmax attention over prior block outputs."""

    def __init__(self, d: int):
        super().__init__()
        self.q = nn.Parameter(torch.zeros(d))
        self.kn = RMSNorm(d)

    def forward(self, blocks_list: list[torch.Tensor]) -> torch.Tensor:
        V = torch.stack(blocks_list, dim=0)  # (M, B, T, D)
        K = self.kn(V)
        w = torch.einsum("d,mbtd->mbt", self.q.to(K.dtype), K).float().softmax(dim=0).to(V.dtype)
        return torch.einsum("mbt,mbtd->btd", w, V)


class OctAR(nn.Module):
    def __init__(self, res=8, d=640, depth=12, heads=10, kv_heads=5, block_size=3,
                 text_dim=512, text_len=T_TXT_MAX + 1, pal_oklab=None):
        super().__init__()
        self.cfg = dict(res=res, d=d, depth=depth, heads=heads, kv_heads=kv_heads,
                        block_size=block_size, text_dim=text_dim, text_len=text_len)
        self.res, self.d, self.depth, self.heads, self.block_size, self.text_len = (
            res, d, depth, heads, block_size, text_len
        )
        self.text = nn.Linear(text_dim, d)
        self.text_pos = nn.Parameter(torch.randn(text_len, d) * 0.02)
        self.tok = nn.Embedding(VOCAB, d)
        self.stage_in = nn.Embedding(5, d)   # 0=BOS, 1=SYM, 2=L1, 3=L2, 4=COL
        self.stage_out = nn.Embedding(4, d)  # 0=SYM, 1=L1, 2=L2, 3=COL
        self.c_in = nn.Sequential(nn.Linear(3, d), nn.SiLU(), nn.Linear(d, d))
        self.c_out = nn.Sequential(nn.Linear(3, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([OctBlock(d, heads, kv_heads, i) for i in range(depth)])
        self.mixers = nn.ModuleList([AttnResMixer(d) for _ in range(depth)])
        self.final_mixer = AttnResMixer(d)
        self.norm = RMSNorm(d)
        self.head_sym = nn.Linear(d, 4, bias=False)
        self.head_l1 = nn.Linear(d, 256, bias=False)
        self.head_l2 = nn.Linear(d, 255, bias=False) if res == 16 else None
        self.head_col = nn.Linear(d, 255, bias=False)
        self._init(pal_oklab)

    def _init(self, pal_oklab):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
        for b in self.blocks:
            nn.init.normal_(b.o.weight, std=0.02 / math.sqrt(2 * self.depth))
            nn.init.normal_(b.w2.weight, std=0.02 / math.sqrt(2 * self.depth))
        # Initialize colour embeddings smoothly in OKLab space so perceptual neighbours start close
        if pal_oklab is not None:
            lab = torch.as_tensor(pal_oklab, dtype=torch.float32)  # (255, 3)
            lab = (lab - lab.mean(0, keepdim=True)) / (lab.std(0, keepdim=True) + 1e-5)
            g = torch.Generator().manual_seed(42)
            proj = torch.randn(3, self.d, generator=g) * (0.015 / math.sqrt(3))
            with torch.no_grad():
                self.tok.weight[OFF_COL:OFF_COL + 255].mul_(0.5).add_(lab @ proj)

    def prefix(self, seq: torch.Tensor, pool: torch.Tensor) -> torch.Tensor:
        return self.text(torch.cat([seq, pool[:, None]], dim=1)) + self.text_pos

    def embed_voxel_tokens(self, tok_in, st_in, c_in, st_out, c_out, sp_in, sp_out):
        return (
            self.tok(tok_in)
            + self.stage_in(st_in)
            + self.c_in(c_in / 8.0 - 1.0) * sp_in[..., None].float()
            + self.stage_out(st_out)
            + self.c_out(c_out / 8.0 - 1.0) * sp_out[..., None].float()
        )

    def run_stack(self, x, coords_q, coords_k, sp_q, sp_k, caches=None, key_valid=None):
        hd = self.d // self.heads
        cos_q, sin_q = rope_3d_partial(coords_q, sp_q, hd)
        cos_k, sin_k = rope_3d_partial(coords_k, sp_k, hd)
        v0 = None
        hist = [x]
        partial = torch.zeros_like(x)
        blks = getattr(self, "_compiled_blocks", None) if caches is None else None
        if blks is None:
            blks = self.blocks
        for i, (blk, mx) in enumerate(zip(blks, self.mixers)):
            inp = x if i == 0 else mx(hist + ([partial] if i % self.block_size != 0 else []))
            cache_i = None if caches is None else caches[i]
            delta, v0 = blk(inp, cos_q, sin_q, cos_k, sin_k, v0, cache_i, key_valid=key_valid)
            partial = partial + delta
            if (i + 1) % self.block_size == 0:
                hist.append(partial)
                partial = torch.zeros_like(x)
        if self.depth % self.block_size != 0:
            hist.append(partial)
        return self.norm(self.final_mixer(hist))

    def forward(self, seq, pool, tok_in, st_in, c_in, st_out, c_out, sp_in, sp_out):
        B, dev = tok_in.shape[0], tok_in.device
        tp = self.prefix(seq, pool)
        T_txt = tp.shape[1]
        vx = self.embed_voxel_tokens(tok_in, st_in, c_in, st_out, c_out, sp_in, sp_out)
        x = torch.cat([tp, vx], dim=1)
        z3 = torch.zeros(B, T_txt, 3, device=dev)
        zf = torch.zeros(B, T_txt, dtype=torch.bool, device=dev)
        hn = self.run_stack(
            x,
            torch.cat([z3, c_out], dim=1),
            torch.cat([z3, c_in], dim=1),
            torch.cat([zf, sp_out], dim=1),
            torch.cat([zf, sp_in], dim=1),
        )[:, T_txt:]
        out = {
            "sym": self.head_sym(hn[:, 0]),
            "l1": self.head_l1(hn),
            "col": self.head_col(hn),
        }
        if self.head_l2 is not None:
            out["l2"] = self.head_l2(hn)
        return out

    @staticmethod
    def _pick(lg: torch.Tensor, temp: float, top_p: float, gen):
        lg = lg.float() / max(temp, 1e-4)
        if top_p < 1.0:
            sp, si = lg.softmax(-1).sort(-1, descending=True)
            drop = sp.cumsum(-1) - sp > top_p
            lg = lg.scatter(-1, si, torch.where(drop, torch.full_like(sp, -1e9), lg.gather(-1, si)))
        if temp <= 0:
            return lg.argmax(-1)
        return torch.multinomial(F.softmax(lg, -1), 1, generator=gen).squeeze(1)

    @torch.no_grad()
    def sample_geometry(self, seq, pool, null_seq, null_pool, cfg_geo=4.5, temp_geo=1.0, top_p_geo=0.95,
                        sym_bias=2.0, force_sym=None, gen=None):
        """KV-cached sampling of SYM + L1 (+ L2 for 16^3).
        Returns sym (B,), l1 (B, 64) np.uint8, l2_list (list of np.uint8 arrays or None)."""
        B, dev = seq.shape[0], seq.device
        tp = torch.cat([
            self.prefix(seq, pool),
            self.prefix(null_seq.expand(B, -1, -1), null_pool.expand(B, -1)),
        ], dim=0)
        T_txt = tp.shape[1]
        z3 = torch.zeros(2 * B, T_txt, 3, device=dev)
        zf = torch.zeros(2 * B, T_txt, dtype=torch.bool, device=dev)
        # Step 0: prefill text + BOS (predicts SYM)
        bos_tok = torch.full((2 * B, 1), TOK_BOS, dtype=torch.long, device=dev)
        z1_i = torch.zeros(2 * B, 1, dtype=torch.long, device=dev)
        z1_3 = torch.zeros(2 * B, 1, 3, device=dev)
        z1_f = torch.zeros(2 * B, 1, dtype=torch.bool, device=dev)
        x0 = torch.cat([tp, self.embed_voxel_tokens(bos_tok, z1_i, z1_3, z1_i, z1_3, z1_f, z1_f)], dim=1)
        caches = [dict() for _ in self.blocks]
        hn = self.run_stack(
            x0,
            torch.cat([z3, z1_3], dim=1),
            torch.cat([z3, z1_3], dim=1),
            torch.cat([zf, z1_f], dim=1),
            torch.cat([zf, z1_f], dim=1),
            caches=caches,
        )[:, -1]
        guide = lambda lg: lg[B:] + cfg_geo * (lg[:B] - lg[B:])
        lg_s = guide(self.head_sym(hn).float())
        lg_s[:, -1] += sym_bias
        sym = (torch.full((B,), force_sym, dtype=torch.long, device=dev)
               if force_sym is not None else self._pick(lg_s, temp_geo, 1.0, gen))

        # Stage 1: 64 L1 tokens (fixed length across entire batch!)
        c4_t = torch.from_numpy(COORD4).to(dev)
        l1 = torch.zeros(B, 64, dtype=torch.long, device=dev)
        prev_tok = OFF_SYM + torch.cat([sym, sym])
        prev_st = torch.ones(2 * B, dtype=torch.long, device=dev)  # st_in = 1 (SYM)
        prev_c = torch.zeros(2 * B, 3, device=dev)
        prev_sp = torch.zeros(2 * B, dtype=torch.bool, device=dev)
        st_l1_out = torch.ones(2 * B, 1, dtype=torch.long, device=dev)  # st_out = 1 (L1)
        true1 = torch.ones(2 * B, 1, dtype=torch.bool, device=dev)

        for k in range(64):
            co = c4_t[k].view(1, 1, 3).expand(2 * B, 1, 3)
            x_step = self.embed_voxel_tokens(
                prev_tok[:, None], prev_st[:, None], prev_c[:, None],
                st_l1_out, co, prev_sp[:, None], true1,
            )
            hn = self.run_stack(x_step, co, prev_c[:, None], true1, prev_sp[:, None], caches=caches)[:, -1]
            lg = guide(self.head_l1(hn).float())
            p1 = self._pick(lg, temp_geo, top_p_geo, gen)
            l1[:, k] = p1
            prev_tok = torch.cat([p1, p1])
            prev_st = torch.full((2 * B,), 2, dtype=torch.long, device=dev)  # st_in = 2 (L1)
            prev_c = c4_t[k].view(1, 3).expand(2 * B, 3)
            prev_sp = torch.ones(2 * B, dtype=torch.bool, device=dev)

        l1_np = l1.cpu().numpy().astype(np.uint8)
        if self.res == 8:
            return sym.cpu().numpy(), l1_np, None

        # Stage 2 (16^3 only): variable-length L2 tokens for occupied 8^3 cells!
        occ8 = decode_l1(l1_np)  # (B, 8, 8, 8)
        occ8_pos = [np.nonzero(occ8[b].reshape(-1))[0] for b in range(B)]
        n8_max = max((len(p) for p in occ8_pos), default=0)
        l2_out = [np.zeros(len(p), np.uint8) for p in occ8_pos]
        if n8_max == 0:
            return sym.cpu().numpy(), l1_np, l2_out
        c8_t = torch.from_numpy(COORD8).to(dev)
        st_l2_out = torch.full((2 * B, 1), 2, dtype=torch.long, device=dev)  # st_out = 2 (L2)

        for j in range(n8_max):
            co_np = np.zeros((B, 3), np.float32)
            active = np.zeros(B, bool)
            for b in range(B):
                if j < len(occ8_pos[b]):
                    co_np[b] = COORD8[occ8_pos[b][j]]
                    active[b] = True
            co_b = torch.from_numpy(co_np).to(dev)
            co = torch.cat([co_b, co_b], dim=0)[:, None]
            sp_o = torch.from_numpy(active).to(dev)
            sp_o2 = torch.cat([sp_o, sp_o])[:, None]
            x_step = self.embed_voxel_tokens(
                prev_tok[:, None], prev_st[:, None], prev_c[:, None],
                st_l2_out, co, prev_sp[:, None], sp_o2,
            )
            hn = self.run_stack(x_step, co, prev_c[:, None], sp_o2, prev_sp[:, None], caches=caches)[:, -1]
            lg = guide(self.head_l2(hn).float())
            p2 = self._pick(lg, temp_geo, top_p_geo, gen)  # 0..254 -> pattern 1..255
            p2_cpu = p2.cpu().numpy()
            for b in range(B):
                if active[b]:
                    l2_out[b][j] = int(p2_cpu[b]) + 1
            # Advance prev state ONLY for active items (finished items hold PAD)
            p2_2 = torch.cat([p2, p2])
            act_2 = torch.cat([sp_o, sp_o])
            prev_tok = torch.where(act_2, OFF_L2 + p2_2, torch.full_like(p2_2, TOK_PAD))
            prev_st = torch.where(act_2, torch.full_like(prev_st, 3), torch.zeros_like(prev_st))
            prev_c = torch.where(act_2[:, None], torch.cat([co_b, co_b]), torch.zeros_like(prev_c))
            prev_sp = act_2

        return sym.cpu().numpy(), l1_np, l2_out

    @torch.no_grad()
    def sample_colours(self, seq, pool, null_seq, null_pool, sym_np, l1_np, l2_list=None,
                       cfg_col=2.2, temp_col=0.9, top_p_col=0.95, gen=None):
        """Given winning geometry (sym, l1, [l2]), prefill geometry in ONE parallel pass and
        autoregressively paint per-voxel OKLab colours with cfg_col."""
        B, dev = seq.shape[0], seq.device
        occ8 = decode_l1(l1_np)  # (B, 8, 8, 8)
        if self.res == 8:
            vox_pos = [np.nonzero(occ8[b].reshape(-1))[0] for b in range(B)]
            C_vox = COORD8
        else:
            vox_pos = []
            for b in range(B):
                l2_d = np.zeros((1, 8, 8, 8), np.uint8)
                l2_d[0][occ8[b]] = l2_list[b]
                occ16 = decode_l2_dense(l2_d)[0]
                vox_pos.append(np.nonzero(occ16.reshape(-1))[0])
            C_vox = COORD16

        # Paint per-item when lengths vary (or batched for 8^3 where prefix length is identical 65!)
        cols_out = [np.zeros(len(p), np.uint8) for p in vox_pos]
        if self.res == 8:
            # All items share exact geometry prefix length = 65 (BOS + SYM + 63 L1; 64th L1 predicts C8[0])!
            tp = torch.cat([
                self.prefix(seq, pool),
                self.prefix(null_seq.expand(B, -1, -1), null_pool.expand(B, -1)),
            ], dim=0)
            T_txt = tp.shape[1]
            # Build 65-token geometry prefill: pos 0 (BOS->SYM), pos 1..64 (SYM/L1[0..62] -> L1[0..63])
            tok_p = np.zeros((B, 65), np.int64)
            st_ip = np.zeros((B, 65), np.int64)
            ci_p = np.zeros((B, 65, 3), np.float32)
            st_op = np.zeros((B, 65), np.int64)
            co_p = np.zeros((B, 65, 3), np.float32)
            spi_p = np.zeros((B, 65), bool)
            spo_p = np.zeros((B, 65), bool)
            tok_p[:, 0] = TOK_BOS
            tok_p[:, 1] = OFF_SYM + sym_np
            st_ip[:, 1] = 1
            tok_p[:, 2:65] = l1_np[:, :63]
            st_ip[:, 2:65] = 2
            ci_p[:, 2:65] = COORD4[:63]
            spi_p[:, 2:65] = True
            st_op[:, 1:65] = 1
            co_p[:, 1:65] = COORD4
            spo_p[:, 1:65] = True
            def dup(a):
                t = torch.from_numpy(a).to(dev)
                return torch.cat([t, t], dim=0)
            vx = self.embed_voxel_tokens(dup(tok_p), dup(st_ip), dup(ci_p), dup(st_op), dup(co_p), dup(spi_p), dup(spo_p))
            z3 = torch.zeros(2 * B, T_txt, 3, device=dev)
            zf = torch.zeros(2 * B, T_txt, dtype=torch.bool, device=dev)
            caches = [dict() for _ in self.blocks]
            self.run_stack(
                torch.cat([tp, vx], dim=1),
                torch.cat([z3, dup(co_p)], dim=1),
                torch.cat([z3, dup(ci_p)], dim=1),
                torch.cat([zf, dup(spo_p)], dim=1),
                torch.cat([zf, dup(spi_p)], dim=1),
                caches=caches,
            )
            guide = lambda lg: lg[B:] + cfg_col * (lg[:B] - lg[B:])
            prev_tok = torch.from_numpy(l1_np[:, 63].astype(np.int64)).to(dev)
            prev_tok = torch.cat([prev_tok, prev_tok])
            prev_st = torch.full((2 * B,), 2, dtype=torch.long, device=dev)
            prev_c = torch.from_numpy(COORD4[63]).to(dev).view(1, 3).expand(2 * B, 3).clone()
            prev_sp = torch.ones(2 * B, dtype=torch.bool, device=dev)
            st_col_out = torch.full((2 * B, 1), 3, dtype=torch.long, device=dev)
            n_max = max((len(p) for p in vox_pos), default=0)
            for j in range(n_max):
                co_np = np.zeros((B, 3), np.float32)
                active = np.zeros(B, bool)
                for b in range(B):
                    if j < len(vox_pos[b]):
                        co_np[b] = C_vox[vox_pos[b][j]]
                        active[b] = True
                co_b = torch.from_numpy(co_np).to(dev)
                co = torch.cat([co_b, co_b], dim=0)[:, None]
                sp_o = torch.from_numpy(active).to(dev)
                sp_o2 = torch.cat([sp_o, sp_o])[:, None]
                x_step = self.embed_voxel_tokens(
                    prev_tok[:, None], prev_st[:, None], prev_c[:, None],
                    st_col_out, co, prev_sp[:, None], sp_o2,
                )
                hn = self.run_stack(x_step, co, prev_c[:, None], sp_o2, prev_sp[:, None], caches=caches)[:, -1]
                c = self._pick(guide(self.head_col(hn).float()), temp_col, top_p_col, gen)
                c_cpu = c.cpu().numpy()
                for b in range(B):
                    if active[b]:
                        cols_out[b][j] = int(c_cpu[b]) + 1
                c2 = torch.cat([c, c])
                act2 = torch.cat([sp_o, sp_o])
                prev_tok = torch.where(act2, OFF_COL + c2, torch.full_like(c2, TOK_PAD))
                prev_st = torch.where(act2, torch.full_like(prev_st, 4), torch.zeros_like(prev_st))
                prev_c = torch.where(act2[:, None], torch.cat([co_b, co_b]), torch.zeros_like(prev_c))
                prev_sp = act2
            return cols_out

        # For 16^3: length-sorted batched left-padded prefill + KV-cache decode (exact via key_valid mask, ~25x faster than B=1!)
        valid_ids = [b for b in range(B) if len(vox_pos[b]) > 0]
        if not valid_ids:
            return cols_out
        valid_ids.sort(key=lambda b: len(vox_pos[b]))
        sub_bs = 25
        tp_all = self.prefix(seq, pool)              # (B, T_txt, D)
        tp_null = self.prefix(null_seq, null_pool)   # (1, T_txt, D)
        T_txt = tp_all.shape[1]

        for s0 in range(0, len(valid_ids), sub_bs):
            grp = valid_ids[s0:s0 + sub_bs]
            G = len(grp)
            occ8_g = [np.nonzero(occ8[b].reshape(-1))[0] for b in grp]
            l_pre = [65 + len(o) for o in occ8_g]
            max_l = max(l_pre)
            T_pre = T_txt + max_l

            tok_p = np.zeros((G, max_l), np.int64)
            st_ip = np.zeros((G, max_l), np.int64)
            ci_p = np.zeros((G, max_l, 3), np.float32)
            st_op = np.zeros((G, max_l), np.int64)
            co_p = np.zeros((G, max_l, 3), np.float32)
            spi_p = np.zeros((G, max_l), bool)
            spo_p = np.zeros((G, max_l), bool)
            pads = [max_l - lp for lp in l_pre]

            for gi, b in enumerate(grp):
                p0 = pads[gi]
                n8 = len(occ8_g[gi])
                tok_p[gi, p0 + 0] = TOK_BOS
                tok_p[gi, p0 + 1] = OFF_SYM + sym_np[b]
                st_ip[gi, p0 + 1] = 1
                tok_p[gi, p0 + 2:p0 + 65] = l1_np[b, :63]
                st_ip[gi, p0 + 2:p0 + 65] = 2; ci_p[gi, p0 + 2:p0 + 65] = COORD4[:63]; spi_p[gi, p0 + 2:p0 + 65] = True
                st_op[gi, p0 + 1:p0 + 65] = 1; co_p[gi, p0 + 1:p0 + 65] = COORD4; spo_p[gi, p0 + 1:p0 + 65] = True
                tok_p[gi, p0 + 65] = l1_np[b, 63]
                st_ip[gi, p0 + 65] = 2; ci_p[gi, p0 + 65] = COORD4[63]; spi_p[gi, p0 + 65] = True
                if n8 > 1:
                    tok_p[gi, p0 + 66:p0 + 65 + n8] = OFF_L2 + (l2_list[b][:-1].astype(np.int64) - 1)
                    st_ip[gi, p0 + 66:p0 + 65 + n8] = 3; ci_p[gi, p0 + 66:p0 + 65 + n8] = COORD8[occ8_g[gi][:-1]]; spi_p[gi, p0 + 66:p0 + 65 + n8] = True
                st_op[gi, p0 + 65:p0 + 65 + n8] = 2; co_p[gi, p0 + 65:p0 + 65 + n8] = COORD8[occ8_g[gi]]; spo_p[gi, p0 + 65:p0 + 65 + n8] = True

            # Build left-padded [pad | text_prefix | voxel_prefix] so all valid geometry ends at T_pre - 1!
            vx_g = self.embed_voxel_tokens(
                torch.from_numpy(tok_p).to(dev), torch.from_numpy(st_ip).to(dev),
                torch.from_numpy(ci_p).to(dev), torch.from_numpy(st_op).to(dev),
                torch.from_numpy(co_p).to(dev), torch.from_numpy(spi_p).to(dev),
                torch.from_numpy(spo_p).to(dev),
            )
            x_pre = torch.zeros(2 * G, T_pre, self.d, device=dev, dtype=tp_all.dtype)
            co_full = torch.zeros(2 * G, T_pre, 3, device=dev)
            ci_full = torch.zeros(2 * G, T_pre, 3, device=dev)
            spo_full = torch.zeros(2 * G, T_pre, dtype=torch.bool, device=dev)
            spi_full = torch.zeros(2 * G, T_pre, dtype=torch.bool, device=dev)
            kv_mask = torch.zeros(2 * G, T_pre, dtype=torch.bool, device=dev)

            co_t = torch.from_numpy(co_p).to(dev)
            ci_t = torch.from_numpy(ci_p).to(dev)
            spo_t = torch.from_numpy(spo_p).to(dev)
            spi_t = torch.from_numpy(spi_p).to(dev)

            for gi, b in enumerate(grp):
                p0 = pads[gi]
                lp = l_pre[gi]
                # Conditional row gi and unconditional row G + gi
                x_pre[gi, p0:p0 + T_txt] = tp_all[b]
                x_pre[G + gi, p0:p0 + T_txt] = tp_null[0]
                x_pre[gi, p0 + T_txt:] = vx_g[gi, p0:]
                x_pre[G + gi, p0 + T_txt:] = vx_g[gi, p0:]
                co_full[gi, p0 + T_txt:] = co_t[gi, p0:]
                co_full[G + gi, p0 + T_txt:] = co_t[gi, p0:]
                ci_full[gi, p0 + T_txt:] = ci_t[gi, p0:]
                ci_full[G + gi, p0 + T_txt:] = ci_t[gi, p0:]
                spo_full[gi, p0 + T_txt:] = spo_t[gi, p0:]
                spo_full[G + gi, p0 + T_txt:] = spo_t[gi, p0:]
                spi_full[gi, p0 + T_txt:] = spi_t[gi, p0:]
                spi_full[G + gi, p0 + T_txt:] = spi_t[gi, p0:]
                kv_mask[gi, p0:] = True
                kv_mask[G + gi, p0:] = True

            caches = [dict() for _ in self.blocks]
            self.run_stack(x_pre, co_full, ci_full, spo_full, spi_full, caches=caches, key_valid=kv_mask)

            prev_tok_np = np.array([OFF_L2 + int(l2_list[b][-1]) - 1 for b in grp], np.int64)
            prev_c_np = np.stack([COORD8[occ8_g[gi][-1]] for gi in range(G)], axis=0)
            prev_tok = torch.from_numpy(np.concatenate([prev_tok_np, prev_tok_np])).to(dev)
            prev_st = torch.full((2 * G,), 3, dtype=torch.long, device=dev)
            prev_c = torch.from_numpy(np.concatenate([prev_c_np, prev_c_np], axis=0)).to(dev)
            prev_sp = torch.ones(2 * G, dtype=torch.bool, device=dev)
            st_col_out = torch.full((2 * G, 1), 3, dtype=torch.long, device=dev)
            max_n16 = max(len(vox_pos[b]) for b in grp)
            kv_step = torch.ones(2 * G, 1, dtype=torch.bool, device=dev)

            for m in range(max_n16):
                co_np = np.zeros((G, 3), np.float32)
                act = np.zeros(G, bool)
                for gi, b in enumerate(grp):
                    if m < len(vox_pos[b]):
                        co_np[gi] = COORD16[vox_pos[b][m]]
                        act[gi] = True
                co_g = torch.from_numpy(co_np).to(dev)
                co2 = torch.cat([co_g, co_g], dim=0)[:, None]
                sp_o = torch.from_numpy(act).to(dev)
                sp_o2 = torch.cat([sp_o, sp_o])[:, None]
                kv_mask = torch.cat([kv_mask, kv_step], dim=1)
                x_step = self.embed_voxel_tokens(
                    prev_tok[:, None], prev_st[:, None], prev_c[:, None],
                    st_col_out, co2, prev_sp[:, None], sp_o2,
                )
                hn = self.run_stack(x_step, co2, prev_c[:, None], sp_o2, prev_sp[:, None], caches=caches, key_valid=kv_mask)[:, -1]
                lg = self.head_col(hn).float()
                lg_g = lg[G:] + cfg_col * (lg[:G] - lg[G:])
                c = self._pick(lg_g, temp_col, top_p_col, gen)
                c_cpu = c.cpu().numpy()
                for gi, b in enumerate(grp):
                    if act[gi]:
                        cols_out[b][m] = int(c_cpu[gi]) + 1
                c2 = torch.cat([c, c])
                act2 = torch.cat([sp_o, sp_o])
                prev_tok = torch.where(act2, OFF_COL + c2, torch.full_like(c2, TOK_PAD))
                prev_st = torch.where(act2, torch.full_like(prev_st, 4), torch.zeros_like(prev_st))
                prev_c = torch.where(act2[:, None], torch.cat([co_g, co_g]), torch.zeros_like(prev_c))
                prev_sp = act2
        return cols_out

    @torch.no_grad()
    def sample_best_of_n(self, seq, pool, null_seq, null_pool, pal_u8, cfg_geo=4.5, cfg_col=2.2,
                         temp_geo=1.0, temp_col=0.9, top_p=0.95, sym_bias=2.0, best_of=8,
                         force_sym=None, seed_base=0):
        """Fast geometry-first best-of-N single-axis symmetry sampling, then paint colours ONCE."""
        B, dev = seq.shape[0], seq.device
        best_sym = np.zeros(B, np.int64)
        best_l1 = np.zeros((B, 64), np.uint8)
        best_l2 = [None] * B if self.res == 16 else None
        best_sc = np.full(B, -1.0, np.float32)

        for r in range(best_of):
            g = torch.Generator(device=dev).manual_seed(seed_base + 100003 * r)
            sym_r, l1_r, l2_r = self.sample_geometry(
                seq, pool, null_seq, null_pool, cfg_geo=cfg_geo, temp_geo=temp_geo,
                top_p_geo=top_p, sym_bias=sym_bias, force_sym=force_sym, gen=g,
            )
            occ8_yxz = decode_l1(l1_r)
            if self.res == 8:
                occ_xyz = occ8_yxz.transpose(0, 2, 1, 3)
            else:
                l2_d = np.zeros((B, 8, 8, 8), np.uint8)
                for b in range(B):
                    l2_d[b][occ8_yxz[b]] = l2_r[b]
                occ_xyz = decode_l2_dense(l2_d).transpose(0, 2, 1, 3)
            sc = best_plane(occ_xyz)
            # Penalize degenerate empty shapes
            n_vox = occ_xyz.reshape(B, -1).sum(1)
            sc = np.where(n_vox >= 4, sc, -0.5)
            for b in range(B):
                if sc[b] > best_sc[b]:
                    best_sc[b] = sc[b]
                    best_sym[b] = sym_r[b]
                    best_l1[b] = l1_r[b]
                    if self.res == 16:
                        best_l2[b] = l2_r[b]

        g_col = torch.Generator(device=dev).manual_seed(seed_base + 999983)
        cols = self.sample_colours(
            seq, pool, null_seq, null_pool, best_sym, best_l1, best_l2,
            cfg_col=cfg_col, temp_col=temp_col, top_p_col=top_p, gen=g_col,
        )
        occ, rgb = oct_to_grids(best_l1, best_l2, cols, pal_u8, self.res)
        return occ, rgb, best_sc, best_sym


def oct_to_grids(l1_np, l2_list, cols_list, pal_u8, res):
    """Decode octree outputs -> occ (B, R, R, R) bool & rgb (B, R, R, R, 3) uint8 in (x, y, z) axes."""
    B = len(l1_np)
    lut = np.concatenate([np.zeros((1, 3), np.uint8), pal_u8])
    occ8_yxz = decode_l1(l1_np)
    if res == 8:
        rgb_yxz = np.zeros((B, 8, 8, 8, 3), np.uint8)
        for b in range(B):
            if len(cols_list[b]):
                rgb_yxz[b][occ8_yxz[b]] = lut[cols_list[b]]
        return occ8_yxz.transpose(0, 2, 1, 3), rgb_yxz.transpose(0, 2, 1, 3, 4)
    l2_d = np.zeros((B, 8, 8, 8), np.uint8)
    for b in range(B):
        if len(l2_list[b]):
            l2_d[b][occ8_yxz[b]] = l2_list[b]
    occ16_yxz = decode_l2_dense(l2_d)
    rgb_yxz = np.zeros((B, 16, 16, 16, 3), np.uint8)
    for b in range(B):
        if len(cols_list[b]):
            rgb_yxz[b][occ16_yxz[b]] = lut[cols_list[b]]
    return occ16_yxz.transpose(0, 2, 1, 3), rgb_yxz.transpose(0, 2, 1, 3, 4)


# ---------------------------------------------------------------- Data loading + exact dihedral augmentation

class OctDataset:
    def __init__(self, path: str, res: int, limit: int = 0):
        self.res = res
        meta = json.load(open(f"{path}/meta.json"))
        n = limit or meta["n"]
        self.n = n
        self.caps = meta["captions"][:n]
        self.l1 = np.load(f"{path}/l1.npy", mmap_mode="r")[:n].copy()
        self.off8 = np.load(f"{path}/off8.npy")[:n + 1].copy()
        self.l2 = np.load(f"{path}/l2.npy", mmap_mode="r")[:self.off8[-1]].copy() if res == 16 else None
        self.c8 = np.load(f"{path}/c8.npy", mmap_mode="r")[:self.off8[-1]].copy() if res == 8 else None
        self.off16 = np.load(f"{path}/off16.npy")[:n + 1].copy() if res == 16 else None
        self.c16 = np.load(f"{path}/c16.npy", mmap_mode="r")[:self.off16[-1]].copy() if res == 16 else None
        self.sym = sym_bucket(np.load(f"{path}/sym{res}.npy")[:n].astype(np.float32))
        self.weight = np.load(f"{path}/weight.npy")[:n].astype(np.float64)
        self.mirror_ok = np.load(f"{path}/mirror_ok.npy")[:n].copy()
        self.pal_u8 = np.load(f"{path}/palette_u8.npy")
        self.pal_oklab = np.load(f"{path}/palette_oklab.npy")
        # Exact sequence length per object (for length-bucketed micro-batches!)
        n8 = np.diff(self.off8)
        if res == 8:
            self.seq_len = 65 + n8
        else:
            self.seq_len = 65 + n8 + np.diff(self.off16)

    def get_item(self, idx: int, k_rot: int = 0, flip: bool = False):
        """Return (sym, l1, l2_or_None, occ8_pos, vox_pos, col_vals) after exact dihedral aug."""
        s = int(self.sym[idx])
        l1 = self.l1[idx]
        occ8 = decode_l1(l1[None])[0]  # (8, 8, 8) in (y, x, z)
        a8, e8 = int(self.off8[idx]), int(self.off8[idx + 1])
        if self.res == 8:
            if k_rot == 0 and not flip:
                occ8_pos = np.nonzero(occ8.reshape(-1))[0]
                return s, l1, None, occ8_pos, occ8_pos, self.c8[a8:e8]
            g8 = np.zeros((8, 8, 8), np.uint8)
            g8[occ8] = self.c8[a8:e8]
            if k_rot:
                g8 = np.rot90(g8, k_rot, axes=(1, 2))
            if flip:
                g8 = g8[:, ::-1, :]
            g8 = np.ascontiguousarray(g8)
            occ8_n = g8 > 0
            l1_n = encode_l1(occ8_n[None])[0]
            occ8_pos = np.nonzero(occ8_n.reshape(-1))[0]
            return s, l1_n, None, occ8_pos, occ8_pos, g8[occ8_n]

        a16, e16 = int(self.off16[idx]), int(self.off16[idx + 1])
        l2 = self.l2[a8:e8]
        c16 = self.c16[a16:e16]
        if k_rot == 0 and not flip:
            occ8_pos = np.nonzero(occ8.reshape(-1))[0]
            l2_d = np.zeros((1, 8, 8, 8), np.uint8)
            l2_d[0][occ8] = l2
            occ16 = decode_l2_dense(l2_d)[0]
            vox_pos = np.nonzero(occ16.reshape(-1))[0]
            return s, l1, l2, occ8_pos, vox_pos, c16
        l2_d = np.zeros((1, 8, 8, 8), np.uint8)
        l2_d[0][occ8] = l2
        occ16 = decode_l2_dense(l2_d)[0]
        g16 = np.zeros((16, 16, 16), np.uint8)
        g16[occ16] = c16
        if k_rot:
            g16 = np.rot90(g16, k_rot, axes=(1, 2))
        if flip:
            g16 = g16[:, ::-1, :]
        g16 = np.ascontiguousarray(g16)
        occ16_n = g16 > 0
        l2_dn = encode_l2_dense(occ16_n[None])[0]
        occ8_n = l2_dn > 0
        l1_n = encode_l1(occ8_n[None])[0]
        occ8_pos = np.nonzero(occ8_n.reshape(-1))[0]
        vox_pos = np.nonzero(occ16_n.reshape(-1))[0]
        return s, l1_n, l2_dn[occ8_n], occ8_pos, vox_pos, g16[occ16_n]

    def collate(self, ids: np.ndarray, rng: np.random.Generator, augment: bool, short_prob: float):
        B = len(ids)
        items = []
        max_L = 65
        texts = []
        for idx in ids:
            idx = int(idx)
            k = int(rng.integers(0, 4)) if augment else 0
            fl = bool(augment and (rng.random() < 0.5) and self.mirror_ok[idx])
            it = self.get_item(idx, k, fl)
            items.append(it)
            L = 65 + len(it[3]) + (len(it[4]) if self.res == 16 else 0)
            if L > max_L:
                max_L = L
            texts.append(maybe_shorten(self.caps[idx], rng, short_prob if augment else 0.0))
        # Pad to multiple of 64 for Tensor Core alignment & minimal torch.compile buckets
        M = ((max_L + 63) // 64) * 64
        tok_in = np.full((B, M), TOK_PAD, np.int64)
        st_in = np.zeros((B, M), np.int64)
        c_in = np.zeros((B, M, 3), np.float32)
        st_out = np.zeros((B, M), np.int64)
        c_out = np.zeros((B, M, 3), np.float32)
        sp_in = np.zeros((B, M), bool)
        sp_out = np.zeros((B, M), bool)
        tgt_sym = np.zeros(B, np.int64)
        tgt_l1 = np.full((B, M), -100, np.int64)
        tgt_l2 = np.full((B, M), -100, np.int64) if self.res == 16 else None
        tgt_col = np.full((B, M), -100, np.int64)

        for b, (s, l1, l2, occ8_pos, vox_pos, col_v) in enumerate(items):
            tgt_sym[b] = s
            # Pos 0: BOS -> SYM
            tok_in[b, 0] = TOK_BOS
            # Pos 1: SYM -> L1[0]; Pos 2..64: L1[k-1] -> L1[k]
            tok_in[b, 1] = OFF_SYM + s
            st_in[b, 1] = 1
            tok_in[b, 2:65] = l1[:63]
            st_in[b, 2:65] = 2; c_in[b, 2:65] = COORD4[:63]; sp_in[b, 2:65] = True
            st_out[b, 1:65] = 1; c_out[b, 1:65] = COORD4; sp_out[b, 1:65] = True
            tgt_l1[b, 1:65] = l1

            n8 = len(occ8_pos)
            if self.res == 8:
                if n8 > 0:
                    c0 = col_v.astype(np.int64) - 1
                    tok_in[b, 65] = l1[63]
                    st_in[b, 65] = 2; c_in[b, 65] = COORD4[63]; sp_in[b, 65] = True
                    if n8 > 1:
                        tok_in[b, 66:65 + n8] = OFF_COL + c0[:-1]
                        st_in[b, 66:65 + n8] = 4; c_in[b, 66:65 + n8] = COORD8[occ8_pos[:-1]]; sp_in[b, 66:65 + n8] = True
                    st_out[b, 65:65 + n8] = 3; c_out[b, 65:65 + n8] = COORD8[occ8_pos]; sp_out[b, 65:65 + n8] = True
                    tgt_col[b, 65:65 + n8] = c0
            else:
                if n8 > 0:
                    l2_0 = l2.astype(np.int64) - 1
                    tok_in[b, 65] = l1[63]
                    st_in[b, 65] = 2; c_in[b, 65] = COORD4[63]; sp_in[b, 65] = True
                    if n8 > 1:
                        tok_in[b, 66:65 + n8] = OFF_L2 + l2_0[:-1]
                        st_in[b, 66:65 + n8] = 3; c_in[b, 66:65 + n8] = COORD8[occ8_pos[:-1]]; sp_in[b, 66:65 + n8] = True
                    st_out[b, 65:65 + n8] = 2; c_out[b, 65:65 + n8] = COORD8[occ8_pos]; sp_out[b, 65:65 + n8] = True
                    tgt_l2[b, 65:65 + n8] = l2_0
                    n16 = len(vox_pos)
                    if n16 > 0:
                        c0 = col_v.astype(np.int64) - 1
                        p0 = 65 + n8
                        tok_in[b, p0] = OFF_L2 + l2_0[-1]
                        st_in[b, p0] = 3; c_in[b, p0] = COORD8[occ8_pos[-1]]; sp_in[b, p0] = True
                        if n16 > 1:
                            tok_in[b, p0 + 1:p0 + n16] = OFF_COL + c0[:-1]
                            st_in[b, p0 + 1:p0 + n16] = 4; c_in[b, p0 + 1:p0 + n16] = COORD16[vox_pos[:-1]]; sp_in[b, p0 + 1:p0 + n16] = True
                        st_out[b, p0:p0 + n16] = 3; c_out[b, p0:p0 + n16] = COORD16[vox_pos]; sp_out[b, p0:p0 + n16] = True
                        tgt_col[b, p0:p0 + n16] = c0

        return (texts, tok_in, st_in, c_in, st_out, c_out, sp_in, sp_out, tgt_sym, tgt_l1, tgt_l2, tgt_col)


# ---------------------------------------------------------------- Training

PROMPTS = ["a wooden chair", "a red sports car", "a sword", "a mushroom", "a table", "a tree", "a key", "a sailboat"]


def train(a):
    from vm.render import sheet
    from vm.text import ClipText

    dev = a.device
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    ds = OctDataset(a.tokens, a.res, limit=a.limit)
    perm = rng.permutation(ds.n)
    val_ids, tr_ids = perm[:1024], perm[1024:]
    p_tr = ds.weight[tr_ids] / ds.weight[tr_ids].sum()

    text = ClipText(dev, max_tokens=T_TXT_MAX)
    ns, npl = text.null
    m = OctAR(
        res=a.res, d=a.dim, depth=a.depth, heads=a.heads, kv_heads=a.kv_heads,
        block_size=a.block_size, text_dim=text.dim, text_len=T_TXT_MAX + 1,
        pal_oklab=ds.pal_oklab,
    ).to(dev)
    if a.init:
        ck0 = torch.load(a.init, map_location="cpu", weights_only=False)
        missing, unexpected = m.load_state_dict(ck0["model"], strict=False)
        print(f"[octar] init from {a.init} (step {ck0['step']}), missing={missing}, unexpected={unexpected}", flush=True)
    n_params = sum(p.numel() for p in m.parameters()) / 1e6
    print(f"[octar] {a.res}^3 | {n_params:.1f}M params (d={a.dim}, L={a.depth}, H={a.heads}, KV={a.kv_heads}, bs={a.block_size}) | {ds.n:,} objs", flush=True)

    ema = copy.deepcopy(m).eval().requires_grad_(False)
    if a.compile:
        # Compile per-block (2 tiny graphs: i=0 and i>0) instead of unrolling 16 layers -> ~10s compile vs 15m!
        m._compiled_blocks = [torch.compile(b, dynamic=True) for b in m.blocks]
    fwd = m
    opt = MuonAdamW(m, lr_muon=a.lr_muon, lr_adam=a.lr_adam, wd=a.wd)

    out_dir = f"runs/{a.name}"
    os.makedirs(out_dir, exist_ok=True)
    json.dump({"args": vars(a), "cfg": m.cfg}, open(f"{out_dir}/config.json", "w"), indent=1)
    log = open(f"{out_dir}/log.jsonl", "a")
    ac = torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.amp)

    # Precomputed CDF for O(log N) weighted sampling + background prefetch of length-sorted micro-batches
    cdf_tr = np.cumsum(p_tr); cdf_tr[-1] = 1.0
    eff_bs = a.batch * a.accum
    q_mb = queue.Queue(maxsize=12)

    def producer(seed):
        r = np.random.default_rng(seed)
        while True:
            ids = tr_ids[np.searchsorted(cdf_tr, r.random(eff_bs))]
            order = np.argsort(ds.seq_len[ids])
            ids = ids[order]
            mbs = [ds.collate(ids[k * a.batch:(k + 1) * a.batch], r, True, a.short_prob) for k in range(a.accum)]
            q_mb.put(mbs)

    for w in range(a.workers):
        threading.Thread(target=producer, args=(100 + w,), daemon=True).start()

    def to_dev_and_loss(model, mb, drop_prob, pre_text=None):
        texts, tok_in, st_in, c_in, st_out, c_out, sp_in, sp_out, t_sym, t_l1, t_l2, t_col = mb
        B = len(texts)
        s, p = text.encode(texts) if pre_text is None else pre_text
        if drop_prob:
            d = torch.rand(B, device=dev) < drop_prob
            s = torch.where(d[:, None, None], ns, s)
            p = torch.where(d[:, None], npl, p)
        ti = torch.from_numpy(tok_in).to(dev, non_blocking=True)
        si = torch.from_numpy(st_in).to(dev, non_blocking=True)
        ci = torch.from_numpy(c_in).to(dev, non_blocking=True)
        so = torch.from_numpy(st_out).to(dev, non_blocking=True)
        co = torch.from_numpy(c_out).to(dev, non_blocking=True)
        spi = torch.from_numpy(sp_in).to(dev, non_blocking=True)
        spo = torch.from_numpy(sp_out).to(dev, non_blocking=True)
        ts = torch.from_numpy(t_sym).to(dev, non_blocking=True)
        tl1 = torch.from_numpy(t_l1).to(dev, non_blocking=True)
        tc = torch.from_numpy(t_col).to(dev, non_blocking=True)
        with ac:
            o = model(s, p, ti, si, ci, so, co, spi, spo)
        ls = F.cross_entropy(o["sym"].float(), ts, reduction="sum")
        l1 = F.cross_entropy(o["l1"].float().reshape(-1, 256), tl1.reshape(-1), ignore_index=-100, reduction="sum")
        lc = F.cross_entropy(o["col"].float().reshape(-1, 255), tc.reshape(-1), ignore_index=-100, reduction="sum")
        n_col = max(1.0, float((tc != -100).sum().item()))
        tot = ls + l1 + lc
        parts = {"sym": ls.item() / B, "l1": l1.item() / B, "col_vox": lc.item() / n_col, "col_obj": lc.item() / B}
        if t_l2 is not None:
            tl2 = torch.from_numpy(t_l2).to(dev, non_blocking=True)
            l2 = F.cross_entropy(o["l2"].float().reshape(-1, 255), tl2.reshape(-1), ignore_index=-100, reduction="sum")
            n_l2 = max(1.0, float((tl2 != -100).sum().item()))
            tot = tot + l2
            parts["l2_cell"] = l2.item() / n_l2
            parts["l2_obj"] = l2.item() / B
        # Exact nats per 8^3 cell (total_nats / (B * 512)), directly comparable to dense 8^3 NLL
        nats_obj = tot / B
        parts["nats_obj"] = nats_obj.item()
        return nats_obj / 512.0, parts

    # Warmup / memory check (one full step)
    print(f"[octar] training batch {a.batch} x accum {a.accum} = {eff_bs}, WSD decay last {a.decay_frac*100:.0f}%", flush=True)
    decay_at = int(a.steps * (1.0 - a.decay_frac))
    save_steps = set(int(x) for x in a.save_steps.split(",") if x.strip())
    best, t0 = 1e9, time.time()

    for step in range(a.steps):
        # WSD schedule: linear warmup -> flat stable plateau -> linear cooldown to 0.05x
        if step < a.warmup:
            sc = (step + 1) / a.warmup
        elif step < decay_at:
            sc = 1.0
        else:
            frac = (step - decay_at) / max(1, a.steps - decay_at)
            sc = 1.0 - 0.95 * frac
        opt.set_lr_scale(sc)
        opt.zero_grad()
        mbs = q_mb.get()
        # Encode all 128 captions in ONE CLIP forward pass instead of `accum` small passes
        all_texts = [t for mb in mbs for t in mb[0]]
        s_all, p_all = text.encode(all_texts)
        agg_parts = {}
        loss_val = 0.0
        off_t = 0
        for mb in mbs:
            B_m = len(mb[0])
            loss, parts = to_dev_and_loss(fwd, mb, 0.1, pre_text=(s_all[off_t:off_t + B_m], p_all[off_t:off_t + B_m]))
            off_t += B_m
            (loss / a.accum).backward()
            loss_val += loss.item() / a.accum
            for k, v in parts.items():
                agg_parts[k] = agg_parts.get(k, 0.0) + v / a.accum
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), m.parameters()):
                pe.lerp_(pm, 1.0 - a.ema)

        st = step + 1
        if st % 50 == 0:
            rec = {"step": st, "loss": loss_val, **agg_parts, "gnorm": float(gn), "lr_scale": sc,
                   "s_per_step": (time.time() - t0) / 50}
            if dev == "cuda":
                rec["gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            t0 = time.time()

        if st == decay_at and a.decay_frac > 0:
            torch.save({"model": ema.state_dict(), "raw": m.state_dict(), "cfg": m.cfg, "step": st,
                        "res": a.res, "palette": ds.pal_u8, "pal_oklab": ds.pal_oklab, "args": vars(a)},
                       f"{out_dir}/pre_decay.pt")

        if st % a.eval_every == 0 or st == a.steps or st in save_steps:
            tot_v, agg_v = 0.0, {}
            v_rng = np.random.default_rng(0)
            # Sort val_ids by length for fast exact eval
            v_ord = val_ids[np.argsort(ds.seq_len[val_ids])]
            with torch.no_grad():
                for i in range(0, len(v_ord), a.batch):
                    sub = v_ord[i:i + a.batch]
                    mb = ds.collate(sub, v_rng, False, 0.0)
                    l, parts = to_dev_and_loss(ema, mb, 0.0)
                    k = len(sub)
                    tot_v += l.item() * k
                    for key, v in parts.items():
                        agg_v[key] = agg_v.get(key, 0.0) + v * k
            vl = tot_v / len(val_ids)
            rec = {"step": st, "val": vl, **{f"val_{k}": v / len(val_ids) for k, v in agg_v.items()}}
            ck = {"model": ema.state_dict(), "cfg": m.cfg, "step": st, "val": vl,
                  "res": a.res, "palette": ds.pal_u8, "pal_oklab": ds.pal_oklab, "args": vars(a)}
            torch.save(ck, f"{out_dir}/last.pt")
            if vl < best:
                best = vl
                torch.save(ck, f"{out_dir}/best.pt")
                rec["best"] = True
            if st in save_steps:
                torch.save(ck, f"{out_dir}/ckpt_{st:06d}.pt")
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()

            if a.sample_every and (st % a.sample_every == 0 or st == a.steps or st in save_steps):
                s_p, p_p = text.encode(PROMPTS)
                with ac:
                    occ, rgb, sc_s, sym_b = ema.sample_best_of_n(
                        s_p, p_p, ns, npl, ds.pal_u8, cfg_geo=a.cfg_geo, cfg_col=a.cfg_col,
                        temp_geo=1.0, temp_col=0.9, top_p=0.95, sym_bias=2.0, best_of=4, seed_base=0,
                    )
                labels = [f"{q[:17]} {o.mean()*100:.0f}% s{int(b)} {x:.2f}"
                          for q, o, b, x in zip(PROMPTS, occ, sym_b, sc_s)]
                sheet(occ, labels, size=200, colors=rgb, cols=4).save(f"{out_dir}/samples_{st:06d}.png")
            t0 = time.time()
    print("TRAIN DONE", flush=True)


# ---------------------------------------------------------------- Eval generation (CUDA pod)

def gen(a):
    from vm.evaluate import prompt_set
    from vm.text import ClipText

    dev = a.device
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    m = OctAR(**ck["cfg"]).to(dev).eval()
    m.load_state_dict(ck["model"])
    pal_u8 = ck["palette"]
    text = ClipText(dev, max_tokens=T_TXT_MAX)
    ns, npl = text.null
    prompts = [it["prompt"] for it in prompt_set()]
    G, C, S, K = [], [], [], []
    ac = torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda")
    for s in range(a.seed0, a.seed0 + a.seeds):
        for i in range(0, len(prompts), a.batch):
            ps = prompts[i:i + a.batch]
            st, pl = text.encode(ps)
            with ac:
                occ, rgb, sc, sym = m.sample_best_of_n(
                    st, pl, ns, npl, pal_u8, cfg_geo=a.cfg_geo, cfg_col=a.cfg_col,
                    temp_geo=a.temp_geo, temp_col=a.temp_col, top_p=a.top_p,
                    sym_bias=a.sym_bias, best_of=a.best_of, force_sym=a.force_sym,
                    seed_base=1000 * s + i,
                )
            G.append(occ); C.append(rgb); S.append(sc); K.append(sym)
            print(f"seed {s} {i + len(ps)}/{len(prompts)}", flush=True)
    np.savez_compressed(
        a.out, grids=np.concatenate(G), cols=np.concatenate(C), sym=np.concatenate(S),
        bucket=np.concatenate(K), step=ck["step"], cfg_geo=a.cfg_geo, cfg_col=a.cfg_col,
        temp_geo=a.temp_geo, temp_col=a.temp_col, top_p=a.top_p, sym_bias=a.sym_bias, best_of=a.best_of,
    )
    print("GEN DONE", a.out, f"mean best-plane {np.concatenate(S).mean():.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "gen"])
    ap.add_argument("--name", default="oct8")
    ap.add_argument("--tokens", default="data/octar")
    ap.add_argument("--res", type=int, default=8, choices=[8, 16])
    ap.add_argument("--dim", type=int, default=640)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--heads", type=int, default=10)
    ap.add_argument("--kv-heads", type=int, default=5)
    ap.add_argument("--block-size", type=int, default=3)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr-muon", type=float, default=2e-3)
    ap.add_argument("--lr-adam", type=float, default=6e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--decay-frac", type=float, default=0.2)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--short-prob", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--sample-every", type=int, default=5000)
    ap.add_argument("--save-steps", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--init", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--out", default="gen.npz")
    ap.add_argument("--cfg-geo", type=float, default=4.5)
    ap.add_argument("--cfg-col", type=float, default=2.2)
    ap.add_argument("--temp-geo", type=float, default=1.0)
    ap.add_argument("--temp-col", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--sym-bias", type=float, default=2.0)
    ap.add_argument("--force-sym", type=int, default=None)
    ap.add_argument("--best-of", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)
    else:
        gen(a)


if __name__ == "__main__":
    main()
