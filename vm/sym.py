"""Mirror symmetry of voxel grids: score, reward penalty, and sampling-time projection.

Grids are (B, C, X, Y, Z) with Y up. The candidate mirror planes are the four vertical ones that
map the cube onto itself: x-flip, z-flip and the two diagonals. Yaw augmentation is in 90-degree
steps, so an object's symmetry plane lands on one of these four.

Reward: one mirror axis only, no bonus for a second (see penalty).

Real data (3000 objects of pack-all, 2026-11-24): median best-plane agreement 0.90, but a quarter
of objects (rocks, branches, terrain, creatures) sit below 0.57. Pushing everything to symmetry
would distort those, so the reward only asks a sample to be as symmetric as its real object.
"""
from __future__ import annotations

import torch

OPS = ("flipX", "flipZ", "diag", "anti")


def mirror(x, op):
    if op == "flipX":
        return x.flip(2)
    if op == "flipZ":
        return x.flip(4)
    if op == "diag":
        return x.transpose(2, 4)
    return x.flip(2).flip(4).transpose(2, 4)  # anti-diagonal


def scores(p, eps=1.0):
    """p: (B, X, Y, Z) occupancy in [0, 1]. Returns (B, 4): share of the mass that lands on
    itself under each mirror (1 = perfectly symmetric about that plane)."""
    p = p[:, None]
    tot = p.flatten(1).sum(1) + eps
    return torch.stack([(p * mirror(p, op)).flatten(1).sum(1) / tot for op in OPS], 1)


def top2(p):
    s = scores(p).sort(1, descending=True).values
    return s[:, 0], s[:, 1]


def colour_mismatch(p, rgb, op_idx, eps=1.0):
    """Mean |rgb - mirrored rgb| over voxels that are filled on both sides, for each sample's
    chosen mirror. p (B,X,Y,Z) in [0,1], rgb (B,3,X,Y,Z) in [-1,1], op_idx (B,) long."""
    out = []
    for b in range(p.shape[0]):
        op = OPS[int(op_idx[b])]
        pb, cb = p[b:b + 1, None], rgb[b:b + 1]
        w = pb * mirror(pb, op)
        d = (cb - mirror(cb, op)).abs().mean(1, keepdim=True)
        out.append((w * d).sum() / (w.sum() + eps))
    return torch.stack(out)


def penalty(x_gen, x_real, second=0.0, colour=0.5):
    """Symmetry reward as a loss. x_gen: generated clean samples (B,C,X,Y,Z) in [-1,1] with grad;
    x_real: the real objects for the same captions (B,C,X,Y,Z), hard occupancy.
    Loss = relu(s1* - s1) + colour * relu(cm - cm*): one symmetry axis is rewarded (the sample's
    best plane, up to its real object's level, never past it, so a tree stays a tree). A second or
    third symmetric plane earns nothing extra (Igor 2026-11-27); `second` is kept only to reproduce
    the old 0.25 runs."""
    p = ((x_gen[:, 0].clamp(-1, 1) + 1) / 2)
    q = (x_real[:, 0] > 0).float()
    sg, sr = scores(p), scores(q)
    g_sorted, g_arg = sg.sort(1, descending=True)
    r_sorted, r_arg = sr.sort(1, descending=True)
    s1, s2, r1, r2 = g_sorted[:, 0], g_sorted[:, 1], r_sorted[:, 0], r_sorted[:, 1]
    loss = torch.relu(r1 - s1)
    if second:
        loss = loss + second * torch.relu(r2 - s2)
    logs = {"sym_s1": s1.mean().item(), "sym_s1_real": r1.mean().item(),
            "sym_s2": s2.mean().item(), "sym_s2_real": r2.mean().item(),
            "gen_fill": p.mean().item() * 100, "real_fill": q.mean().item() * 100}
    if colour and x_gen.shape[1] == 4:
        cm = colour_mismatch(p, x_gen[:, 1:].clamp(-1, 1), g_arg[:, 0])
        cr = colour_mismatch(q, x_real[:, 1:], r_arg[:, 0])
        loss = loss + colour * torch.relu(cm - cr)
        logs.update(sym_col=cm.mean().item(), sym_col_real=cr.mean().item())
    return loss.mean(), logs


def project(x_hat, strength=1.0, lo=0.6, hi=0.9):
    """Sampling-time symmetrisation (no training). Each sample is pulled toward its own best
    mirror image, gated by how symmetric it already is: below `lo` agreement nothing happens
    (asymmetric objects stay), above `hi` the pull is full. x_hat (B,C,X,Y,Z) in [-1,1]."""
    p = (x_hat[:, 0].clamp(-1, 1) + 1) / 2
    s = scores(p)
    best, arg = s.max(1)
    g = ((best - lo) / (hi - lo)).clamp(0, 1) * strength
    out = x_hat.clone()
    for b in range(x_hat.shape[0]):
        if g[b] > 0:
            m = mirror(x_hat[b:b + 1], OPS[int(arg[b])])
            out[b:b + 1] = x_hat[b:b + 1] + g[b] * (m - x_hat[b:b + 1]) / 2
    return out
