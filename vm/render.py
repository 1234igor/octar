"""Voxel grid -> PNG. Isometric cubes drawn back-to-front (painter's algorithm).

grid: (D,H,W) bool/uint8 occupancy, axes (z, y, x) as stored; y is up.
colors: optional (D,H,W,3) uint8.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

_BASE = np.array([175, 180, 190], np.float32)
_SHADE = {"top": 1.0, "left": 0.78, "right": 0.6}


def _project(x, y, z, yaw, s):
    # rotate around vertical (y) axis by yaw quarter-turns, then isometric
    for _ in range(yaw % 4):
        x, z = z, -x
    u = (x - z) * s * 0.866
    v = -(y * s) + (x + z) * s * 0.5
    return u, v


def render(grid, colors=None, size=256, yaw=0, bg=(250, 250, 248)):
    g = np.asarray(grid).astype(bool)
    n = g.shape[0]
    img = Image.new("RGB", (size, size), bg)
    if not g.any():
        return img
    d = ImageDraw.Draw(img)
    s = size / (n * 1.9)
    c = (n - 1) / 2.0
    zz, yy, xx = np.nonzero(g)
    # depth: farther first. After yaw rotation, viewer looks from +x,+z,+y side.
    X, Z = xx - c, zz - c
    for _ in range(yaw % 4):
        X, Z = Z, -X
    order = np.argsort(X + Z + (yy - c), kind="stable")
    pad = np.pad(g, 1)
    ox, oy = size / 2, size / 2 + n * s * 0.1
    for i in order:
        z, y, x = int(zz[i]), int(yy[i]), int(xx[i])
        base = _BASE if colors is None else colors[z, y, x].astype(np.float32)
        px, pz = x - c, z - c
        # corners of unit cube in world coords
        def P(dx, dy, dz):
            u, v = _project(px + dx - 0.5, y - c + dy - 0.5, pz + dz - 0.5, yaw, s)
            return (ox + u, oy + v)
        # visible faces after rotation: top (+y), and the two faces toward the viewer
        faces = []
        if not pad[z + 1, y + 2, x + 1]:
            faces.append(("top", [P(0, 1, 0), P(1, 1, 0), P(1, 1, 1), P(0, 1, 1)]))
        faces += _side_faces(pad, z, y, x, yaw, P)
        for name, poly in faces:
            col = tuple(int(min(255, v * _SHADE[name])) for v in base)
            d.polygon(poly, fill=col, outline=tuple(int(v * 0.85) for v in col))
    return img


def _side_faces(pad, z, y, x, yaw, P):
    """Faces of the cube facing the viewer after `yaw` quarter turns."""
    # viewer direction in rotated frame: +X (right face) and +Z (left face).
    # rotation applied: (x,z) -> (z,-x) per quarter turn. Invert to find grid dirs.
    def inv(dx, dz, k):
        for _ in range(k % 4):
            dx, dz = -dz, dx
        return dx, dz
    out = []
    for name, (rx, rz) in (("right", (1, 0)), ("left", (0, 1))):
        dx, dz = inv(rx, rz, yaw)
        if pad[z + 1 + dz, y + 1, x + 1 + dx]:
            continue
        # face quad at the side (dx,dz) of the unit cube in grid coords
        if dx == 1:
            q = [P(1, 0, 0), P(1, 1, 0), P(1, 1, 1), P(1, 0, 1)]
        elif dx == -1:
            q = [P(0, 0, 0), P(0, 1, 0), P(0, 1, 1), P(0, 0, 1)]
        elif dz == 1:
            q = [P(0, 0, 1), P(0, 1, 1), P(1, 1, 1), P(1, 0, 1)]
        else:
            q = [P(0, 0, 0), P(0, 1, 0), P(1, 1, 0), P(1, 0, 0)]
        out.append((name, q))
    return out


def sheet(grids, labels=None, size=200, yaws=(0,), colors=None, cols=None):
    """Grid of renders: one tile per (grid, yaw)."""
    tiles = []
    for i, g in enumerate(grids):
        for yw in yaws:
            im = render(g, None if colors is None else colors[i], size=size, yaw=yw)
            if labels is not None:
                ImageDraw.Draw(im).text((4, 4), str(labels[i])[:34], fill=(40, 40, 40))
            tiles.append(im)
    cols = cols or len(yaws) * max(1, min(4, len(grids)))
    rows = (len(tiles) + cols - 1) // cols
    out = Image.new("RGB", (cols * size, rows * size), (255, 255, 255))
    for k, t in enumerate(tiles):
        out.paste(t, ((k % cols) * size, (k // cols) * size))
    return out
