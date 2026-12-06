"""Text to coloured 16^3 or 8^3 voxels with octar16 and octar8.

  python sample.py "a red sports car" "a wooden chair" --model octar16 --seed 0 --out out/
  python sample.py "a sword" "a treasure chest" --model octar8 --seed 0 --out out/

For every prompt it writes:
  <name>.vox  MagicaVoxel file (using the exact 255-colour OKLab palette)
  <name>.obj  visible cube faces with vertex colours (Blender, MeshLab)
  <name>.png  isometric render from two sides
  <name>.npz  occupancy (bool RxRxR) and rgb (uint8 RxRxRx3), axes z, y (up), x

Runs on CUDA if available, otherwise CPU (bf16). Avoids Apple MPS for per-token AR decoding.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct

import numpy as np
import torch
from PIL import Image

from octar_model import OctAR, OctCfg
from render import render

HERE = os.path.dirname(os.path.abspath(__file__))
HF_REPO = "hekec/octar"


def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class Text:
    """Frozen CLIP ViT-B/32 text tower: 28 token states + 1 pooled embedding (29 prefix tokens)."""

    def __init__(self, name: str, tokens: int, dev: str):
        from transformers import CLIPTextModel, CLIPTokenizer
        self.tok = CLIPTokenizer.from_pretrained(name)
        self.m = CLIPTextModel.from_pretrained(name).to(dev).eval()
        self.L, self.dev = tokens, dev

    @torch.no_grad()
    def __call__(self, strings: list[str]):
        t = self.tok(strings, padding="max_length", max_length=self.L, truncation=True,
                     return_tensors="pt").to(self.dev)
        o = self.m(**t)
        return o.last_hidden_state.float(), o.pooler_output.float()


def _norm_model(model: str) -> str:
    m = str(model).lower().strip().replace("-", "")
    if m in ("16", "octar16", "octarv116"):
        return "octar16"
    if m in ("8", "octar8", "octarv18"):
        return "octar8"
    raise ValueError(f"Unknown model {model!r}; expected 'OctAR-16' / 'octar16' or 'OctAR-8' / 'octar8'")


def load(dir_: str = HERE, model: str = "octar16", dev: str | None = None):
    """Load octar16 ('octar16' / '16') or octar8 ('octar8' / '8') from local dir or Hugging Face Hub."""
    dev = dev or pick_device()
    model = _norm_model(model)
    cfg_path = os.path.join(dir_, "config.json")
    if not os.path.exists(cfg_path):
        from huggingface_hub import snapshot_download
        dir_ = snapshot_download(
            HF_REPO,
            allow_patterns=["config.json", "palette_u8.npy", f"{model}.safetensors"],
        )
    conf = json.load(open(os.path.join(dir_, "config.json")))
    spec = conf["models"][model]
    wpath = os.path.join(dir_, spec["weights"])
    if not os.path.exists(wpath):
        from huggingface_hub import snapshot_download
        dir_ = snapshot_download(
            HF_REPO,
            allow_patterns=["config.json", "palette_u8.npy", spec["weights"]],
        )
        wpath = os.path.join(dir_, spec["weights"])

    from safetensors.torch import load_file
    net = OctAR(OctCfg(**spec["cfg"])).to(dev).eval()
    sd = load_file(wpath)
    net.load_state_dict({k: v.float() for k, v in sd.items()})
    palette = np.load(os.path.join(dir_, conf["palette"]))
    text = Text(conf["text_encoder"], conf["text_tokens"], dev)
    return net, text, palette, spec


@torch.no_grad()
def generate(
    model: OctAR,
    text: Text,
    palette: np.ndarray,
    prompts: list[str],
    seed: int = 0,
    cfg_geo: float | None = None,
    cfg_col: float | None = None,
    temp_geo: float = 1.0,
    temp_col: float = 0.9,
    top_p: float = 0.95,
    sym_bias: float | None = None,
    best_of: int | None = None,
):
    """Generate coloured 16^3 or 8^3 voxel grids for a list of prompts."""
    is16 = model.cfg.res == 16
    cfg_geo = (4.5 if is16 else 5.5) if cfg_geo is None else cfg_geo
    cfg_col = (2.2 if is16 else 2.5) if cfg_col is None else cfg_col
    if sym_bias is None:
        sym_bias = 0.0 if is16 else 2.0
    if best_of is None:
        best_of = 1 if is16 else 8

    dev = next(model.parameters()).device
    dev_type = dev.type
    s, p = text(prompts)
    ns, npl = text([""])
    with torch.autocast(device_type=dev_type, dtype=torch.bfloat16):
        occ, rgb, _sc, _sym = model.sample_best_of_n(
            s, p, ns, npl, palette,
            cfg_geo=cfg_geo, cfg_col=cfg_col,
            temp_geo=temp_geo, temp_col=temp_col, top_p=top_p,
            sym_bias=sym_bias, best_of=best_of, seed_base=seed,
        )
    return occ.astype(bool), rgb.astype(np.uint8)


def write_vox(path: str, occ: np.ndarray, rgb: np.ndarray, palette: np.ndarray | None = None):
    """MagicaVoxel .vox (z up)."""
    zs, ys, xs = np.nonzero(occ)
    cols = rgb[zs, ys, xs]
    if len(xs) == 0:
        pal = np.zeros((255, 3), np.uint8)
        idx = np.zeros(0, np.uint8)
    elif palette is not None:
        pal = palette[:255]
        d = ((cols[:, None, :].astype(np.int32) - pal[None, :, :].astype(np.int32)) ** 2).sum(-1)
        idx = d.argmin(-1).astype(np.uint8) + 1
    else:
        pal_img = Image.fromarray(cols.reshape(-1, 1, 3)).quantize(colors=255, method=Image.Quantize.MEDIANCUT)
        idx = np.asarray(pal_img).reshape(-1) + 1
        pal = np.array(pal_img.getpalette()[:255 * 3], np.uint8).reshape(-1, 3)
    n = occ.shape[0]
    xyzi = b"".join(struct.pack("4B", int(x), int(z), int(y), int(i)) for x, y, z, i in zip(xs, ys, zs, idx))
    size = b"SIZE" + struct.pack("<ii", 12, 0) + struct.pack("<iii", n, n, n)
    xyzi = b"XYZI" + struct.pack("<ii", 4 + len(xyzi), 0) + struct.pack("<i", len(xs)) + xyzi
    rgba = np.zeros((256, 4), np.uint8)
    rgba[:len(pal), :3], rgba[:, 3] = pal, 255
    rgba = b"RGBA" + struct.pack("<ii", 1024, 0) + rgba.tobytes()
    body = size + xyzi + rgba
    with open(path, "wb") as f:
        f.write(b"VOX " + struct.pack("<i", 150) + b"MAIN" + struct.pack("<ii", 0, len(body)) + body)


def write_obj(path: str, occ: np.ndarray, rgb: np.ndarray):
    """Visible cube faces with per-vertex colour (v x y z r g b)."""
    n = occ.shape[0]
    pad = np.pad(occ, 1)
    faces = [((1, 0, 0), [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]),
             ((-1, 0, 0), [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)]),
             ((0, 1, 0), [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)]),
             ((0, -1, 0), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
             ((0, 0, 1), [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]),
             ((0, 0, -1), [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)])]
    vs, fs = [], []
    for z, y, x in zip(*np.nonzero(occ)):
        c = rgb[z, y, x] / 255.0
        for (dz, dy, dx), quad in faces:
            if pad[z + 1 + dz, y + 1 + dy, x + 1 + dx]:
                continue
            base = len(vs) + 1
            for qz, qy, qx in quad:
                vs.append(f"v {(x + qx) / n - .5:.5f} {(y + qy) / n - .5:.5f} {(z + qz) / n - .5:.5f} "
                          f"{c[0]:.4f} {c[1]:.4f} {c[2]:.4f}")
            fs.append(f"f {base} {base + 1} {base + 2} {base + 3}")
    with open(path, "w") as f:
        f.write("\n".join(vs + fs) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompts", nargs="+")
    ap.add_argument("--model", default="octar16", help="OctAR-16 / octar16 or OctAR-8 / octar8")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cfg-geo", type=float, default=None)
    ap.add_argument("--cfg-col", type=float, default=None)
    ap.add_argument("--best-of", type=int, default=None)
    ap.add_argument("--sym-bias", type=float, default=None)
    ap.add_argument("--out", default="out")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    model, text, palette, spec = load(model=a.model)
    sp = spec["sampler"]
    occ, rgb = generate(
        model, text, palette, a.prompts, seed=a.seed,
        cfg_geo=a.cfg_geo if a.cfg_geo is not None else sp["cfg_geo"],
        cfg_col=a.cfg_col if a.cfg_col is not None else sp["cfg_col"],
        temp_geo=sp["temp_geo"], temp_col=sp["temp_col"], top_p=sp["top_p"],
        sym_bias=a.sym_bias if a.sym_bias is not None else sp["sym_bias"],
        best_of=a.best_of if a.best_of is not None else sp["best_of"],
    )
    mname = _norm_model(a.model)
    for p, o, c in zip(a.prompts, occ, rgb):
        slug = re.sub(r"[^a-z0-9]+", "_", p.lower()).strip("_")
        name = os.path.join(a.out, f"{slug}_{mname}_s{a.seed}")
        np.savez_compressed(name + ".npz", occupancy=o, rgb=c)
        write_vox(name + ".vox", o, c, palette)
        write_obj(name + ".obj", o, c)
        a_, b_ = render(o, c, size=512, yaw=0), render(o, c, size=512, yaw=2)
        both = Image.new("RGB", (1024, 512))
        both.paste(a_, (0, 0))
        both.paste(b_, (512, 0))
        both.save(name + ".png")
        print(f"[{mname}] {p}: {int(o.sum())} voxels -> {name}.(vox|obj|png|npz)")


if __name__ == "__main__":
    main()
