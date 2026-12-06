"""Standalone OctAR model (16^3 & 8^3 coarse-to-fine 3D octree autoregressive transformer).

Zero external project imports; drop this next to octar16.safetensors / octar8.safetensors
and palette_u8.npy to run inference anywhere.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OFF_L2, OFF_COL, OFF_SYM, TOK_BOS, TOK_PAD, VOCAB = 256, 511, 766, 770, 771, 772
T_TXT_MAX = 28

_y4, _x4, _z4 = np.meshgrid(np.arange(4), np.arange(4), np.arange(4), indexing="ij")
COORD4 = np.stack([_x4 * 4.0 + 2.0, _y4 * 4.0 + 2.0, _z4 * 4.0 + 2.0], -1).reshape(64, 3).astype(np.float32)

_y8, _x8, _z8 = np.meshgrid(np.arange(8), np.arange(8), np.arange(8), indexing="ij")
COORD8 = np.stack([_x8 * 2.0 + 1.0, _y8 * 2.0 + 1.0, _z8 * 2.0 + 1.0], -1).reshape(512, 3).astype(np.float32)

_y16, _x16, _z16 = np.meshgrid(np.arange(16), np.arange(16), np.arange(16), indexing="ij")
COORD16 = np.stack([_x16 + 0.5, _y16 + 0.5, _z16 + 0.5], -1).reshape(4096, 3).astype(np.float32)

_SYM_OPS = ("flipX", "flipZ", "diag", "anti")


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


def decode_l2_dense(l2_yxz: np.ndarray) -> np.ndarray:
    """(B, 8, 8, 8) uint8 -> (B, 16, 16, 16) bool in (y, x, z)."""
    B = l2_yxz.shape[0]
    o = np.zeros((B, 8, 2, 8, 2, 8, 2), bool)
    for sy in range(2):
        for sx in range(2):
            for sz in range(2):
                o[:, :, sy, :, sx, :, sz] = ((l2_yxz >> (sy * 4 + sx * 2 + sz)) & 1).astype(bool)
    return o.reshape(B, 16, 16, 16)


def _mirror(x: torch.Tensor, op: str) -> torch.Tensor:
    if op == "flipX":
        return x.flip(2)
    if op == "flipZ":
        return x.flip(4)
    if op == "diag":
        return x.transpose(2, 4)
    return x.flip(2).flip(4).transpose(2, 4)


def best_plane(occ: np.ndarray) -> np.ndarray:
    """(B, R, R, R) occupancy -> (B,) best single vertical mirror-plane score."""
    p = torch.as_tensor(occ).float()[:, None]
    tot = p.flatten(1).sum(1) + 1.0
    sc = torch.stack([(p * _mirror(p, op)).flatten(1).sum(1) / tot for op in _SYM_OPS], 1)
    return sc.max(1).values.numpy()


def oct_to_grids(l1_np, l2_list, cols_list, pal_u8, res: int):
    """Decode octree outputs -> occ (B, R, R, R) bool & rgb (B, R, R, R, 3) uint8 (y up)."""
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


@dataclass
class OctCfg:
    res: int = 16
    d: int = 640
    depth: int = 12
    heads: int = 10
    kv_heads: int = 5
    block_size: int = 3
    text_dim: int = 512
    text_len: int = T_TXT_MAX + 1


class RMSNorm(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.w, 1e-6)


def rope_3d_partial(coords: torch.Tensor, is_spatial: torch.Tensor, hd: int):
    half = hd // 2
    d_nope = half // 4
    d_sp = half - d_nope
    parts = [d_sp // 3 + (1 if i < d_sp % 3 else 0) for i in range(3)]
    angs = []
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
        self.wg = nn.Linear(d, d, bias=False)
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
    def __init__(self, d: int):
        super().__init__()
        self.q = nn.Parameter(torch.zeros(d))
        self.kn = RMSNorm(d)

    def forward(self, blocks_list: list[torch.Tensor]) -> torch.Tensor:
        V = torch.stack(blocks_list, dim=0)
        K = self.kn(V)
        w = torch.einsum("d,mbtd->mbt", self.q.to(K.dtype), K).float().softmax(dim=0).to(V.dtype)
        return torch.einsum("mbt,mbtd->btd", w, V)


class OctAR(nn.Module):
    def __init__(self, cfg: OctCfg):
        super().__init__()
        self.cfg = cfg
        self.res, self.d, self.depth, self.heads, self.block_size, self.text_len = (
            cfg.res, cfg.d, cfg.depth, cfg.heads, cfg.block_size, cfg.text_len
        )
        self.text = nn.Linear(cfg.text_dim, cfg.d)
        self.text_pos = nn.Parameter(torch.randn(cfg.text_len, cfg.d) * 0.02)
        self.tok = nn.Embedding(VOCAB, cfg.d)
        self.stage_in = nn.Embedding(5, cfg.d)
        self.stage_out = nn.Embedding(4, cfg.d)
        self.c_in = nn.Sequential(nn.Linear(3, cfg.d), nn.SiLU(), nn.Linear(cfg.d, cfg.d))
        self.c_out = nn.Sequential(nn.Linear(3, cfg.d), nn.SiLU(), nn.Linear(cfg.d, cfg.d))
        self.blocks = nn.ModuleList([OctBlock(cfg.d, cfg.heads, cfg.kv_heads, i) for i in range(cfg.depth)])
        self.mixers = nn.ModuleList([AttnResMixer(cfg.d) for _ in range(cfg.depth)])
        self.final_mixer = AttnResMixer(cfg.d)
        self.norm = RMSNorm(cfg.d)
        self.head_sym = nn.Linear(cfg.d, 4, bias=False)
        self.head_l1 = nn.Linear(cfg.d, 256, bias=False)
        self.head_l2 = nn.Linear(cfg.d, 255, bias=False) if cfg.res == 16 else None
        self.head_col = nn.Linear(cfg.d, 255, bias=False)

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
        for i, (blk, mx) in enumerate(zip(self.blocks, self.mixers)):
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
                        sym_bias=0.0, force_sym=None, gen=None):
        B, dev = seq.shape[0], seq.device
        tp = torch.cat([
            self.prefix(seq, pool),
            self.prefix(null_seq.expand(B, -1, -1), null_pool.expand(B, -1)),
        ], dim=0)
        T_txt = tp.shape[1]
        z3 = torch.zeros(2 * B, T_txt, 3, device=dev)
        zf = torch.zeros(2 * B, T_txt, dtype=torch.bool, device=dev)
        bos_tok = torch.full((2 * B, 1), TOK_BOS, dtype=torch.long, device=dev)
        z1_i = torch.zeros(2 * B, 1, dtype=torch.long, device=dev)
        z1_3 = torch.zeros(2 * B, 1, 3, device=dev)
        z1_f = torch.zeros(2 * B, 1, dtype=torch.bool, device=dev)
        x0 = torch.cat([tp, self.embed_voxel_tokens(bos_tok, z1_i, z1_3, z1_i, z1_3, z1_f, z1_f)], dim=1)
        caches = [dict() for _ in self.blocks]
        hn = self.run_stack(
            x0, torch.cat([z3, z1_3], dim=1), torch.cat([z3, z1_3], dim=1),
            torch.cat([zf, z1_f], dim=1), torch.cat([zf, z1_f], dim=1), caches=caches,
        )[:, -1]
        guide = lambda lg: lg[B:] + cfg_geo * (lg[:B] - lg[B:])
        lg_s = guide(self.head_sym(hn).float())
        lg_s[:, -1] += sym_bias
        sym = (torch.full((B,), force_sym, dtype=torch.long, device=dev)
               if force_sym is not None else self._pick(lg_s, temp_geo, 1.0, gen))

        c4_t = torch.from_numpy(COORD4).to(dev)
        l1 = torch.zeros(B, 64, dtype=torch.long, device=dev)
        prev_tok = OFF_SYM + torch.cat([sym, sym])
        prev_st = torch.ones(2 * B, dtype=torch.long, device=dev)
        prev_c = torch.zeros(2 * B, 3, device=dev)
        prev_sp = torch.zeros(2 * B, dtype=torch.bool, device=dev)
        st_l1_out = torch.ones(2 * B, 1, dtype=torch.long, device=dev)
        true1 = torch.ones(2 * B, 1, dtype=torch.bool, device=dev)

        for k in range(64):
            co = c4_t[k].view(1, 1, 3).expand(2 * B, 1, 3)
            x_step = self.embed_voxel_tokens(
                prev_tok[:, None], prev_st[:, None], prev_c[:, None],
                st_l1_out, co, prev_sp[:, None], true1,
            )
            hn = self.run_stack(x_step, co, prev_c[:, None], true1, prev_sp[:, None], caches=caches)[:, -1]
            p1 = self._pick(guide(self.head_l1(hn).float()), temp_geo, top_p_geo, gen)
            l1[:, k] = p1
            prev_tok = torch.cat([p1, p1])
            prev_st = torch.full((2 * B,), 2, dtype=torch.long, device=dev)
            prev_c = c4_t[k].view(1, 3).expand(2 * B, 3)
            prev_sp = torch.ones(2 * B, dtype=torch.bool, device=dev)

        l1_np = l1.cpu().numpy().astype(np.uint8)
        if self.res == 8:
            return sym.cpu().numpy(), l1_np, None

        occ8 = decode_l1(l1_np)
        occ8_pos = [np.nonzero(occ8[b].reshape(-1))[0] for b in range(B)]
        n8_max = max((len(p) for p in occ8_pos), default=0)
        l2_out = [np.zeros(len(p), np.uint8) for p in occ8_pos]
        if n8_max == 0:
            return sym.cpu().numpy(), l1_np, l2_out
        st_l2_out = torch.full((2 * B, 1), 2, dtype=torch.long, device=dev)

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
            p2 = self._pick(guide(self.head_l2(hn).float()), temp_geo, top_p_geo, gen)
            p2_cpu = p2.cpu().numpy()
            for b in range(B):
                if active[b]:
                    l2_out[b][j] = int(p2_cpu[b]) + 1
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
        B, dev = seq.shape[0], seq.device
        occ8 = decode_l1(l1_np)
        if self.res == 8:
            vox_pos = [np.nonzero(occ8[b].reshape(-1))[0] for b in range(B)]
            C_vox = COORD8
        else:
            vox_pos = []
            for b in range(B):
                l2_d = np.zeros((1, 8, 8, 8), np.uint8)
                l2_d[0][occ8[b]] = l2_list[b]
                vox_pos.append(np.nonzero(decode_l2_dense(l2_d)[0].reshape(-1))[0])
            C_vox = COORD16

        cols_out = [np.zeros(len(p), np.uint8) for p in vox_pos]
        if self.res == 8:
            tp = torch.cat([
                self.prefix(seq, pool),
                self.prefix(null_seq.expand(B, -1, -1), null_pool.expand(B, -1)),
            ], dim=0)
            T_txt = tp.shape[1]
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
            st_ip[:, 2:65] = 2; ci_p[:, 2:65] = COORD4[:63]; spi_p[:, 2:65] = True
            st_op[:, 1:65] = 1; co_p[:, 1:65] = COORD4; spo_p[:, 1:65] = True
            dup = lambda a: torch.cat([torch.from_numpy(a).to(dev)] * 2, dim=0)
            vx = self.embed_voxel_tokens(dup(tok_p), dup(st_ip), dup(ci_p), dup(st_op), dup(co_p), dup(spi_p), dup(spo_p))
            z3 = torch.zeros(2 * B, T_txt, 3, device=dev)
            zf = torch.zeros(2 * B, T_txt, dtype=torch.bool, device=dev)
            caches = [dict() for _ in self.blocks]
            self.run_stack(
                torch.cat([tp, vx], dim=1), torch.cat([z3, dup(co_p)], dim=1), torch.cat([z3, dup(ci_p)], dim=1),
                torch.cat([zf, dup(spo_p)], dim=1), torch.cat([zf, dup(spi_p)], dim=1), caches=caches,
            )
            guide = lambda lg: lg[B:] + cfg_col * (lg[:B] - lg[B:])
            prev_tok = torch.cat([torch.from_numpy(l1_np[:, 63].astype(np.int64)).to(dev)] * 2)
            prev_st = torch.full((2 * B,), 2, dtype=torch.long, device=dev)
            prev_c = torch.from_numpy(COORD4[63]).to(dev).view(1, 3).expand(2 * B, 3).clone()
            prev_sp = torch.ones(2 * B, dtype=torch.bool, device=dev)
            st_col_out = torch.full((2 * B, 1), 3, dtype=torch.long, device=dev)
            for j in range(max((len(p) for p in vox_pos), default=0)):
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

        valid_ids = [b for b in range(B) if len(vox_pos[b]) > 0]
        if not valid_ids:
            return cols_out
        valid_ids.sort(key=lambda b: len(vox_pos[b]))
        sub_bs = 25
        tp_all = self.prefix(seq, pool)
        tp_null = self.prefix(null_seq, null_pool)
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
            co_t, ci_t = torch.from_numpy(co_p).to(dev), torch.from_numpy(ci_p).to(dev)
            spo_t, spi_t = torch.from_numpy(spo_p).to(dev), torch.from_numpy(spi_p).to(dev)

            for gi, b in enumerate(grp):
                p0 = pads[gi]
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
            kv_step = torch.ones(2 * G, 1, dtype=torch.bool, device=dev)

            for m in range(max(len(vox_pos[b]) for b in grp)):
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
                c = self._pick(lg[G:] + cfg_col * (lg[:G] - lg[G:]), temp_col, top_p_col, gen)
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
                         temp_geo=1.0, temp_col=0.9, top_p=0.95, sym_bias=0.0, best_of=1,
                         force_sym=None, seed_base=0):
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
