"""Eval harness: fixed prompt set -> samples -> renders -> scores.

Scores (all computed on renders, so v1 and every v2 variant are judged the same way):
  pass_rate  Qwen3-VL (MLX, local) answers "is this recognisably a <category>?" -> yes/no
  clip_l     CLIP ViT-L/14 cosine(prompt, render), averaged over 2 views
             (a different, larger CLIP than the B/32 used for conditioning)
  occ        mean occupancy; empty = share of samples under 0.05% occupied

  python -m vm.evaluate --v1                       # published v1 weights
  python -m vm.evaluate --ckpt runs/NAME/best.pt   # a v2 run
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time

import numpy as np
import torch
from PIL import Image

from vm.render import render, sheet

# category, prompt template list; thin = thin structures that 32^3 struggles with
CATEGORIES = [
    ("chair", 0), ("table", 0), ("sofa", 0), ("bed", 0), ("lamp", 1), ("bookshelf", 0),
    ("car", 0), ("truck", 0), ("bicycle", 1), ("motorcycle", 0), ("airplane", 0),
    ("helicopter", 1), ("boat", 0), ("sailboat", 1), ("train", 0), ("rocket", 0),
    ("sword", 1), ("axe", 1), ("hammer", 1), ("key", 1), ("guitar", 1), ("umbrella", 1),
    ("cup", 0), ("bottle", 0), ("teapot", 0), ("vase", 0), ("house", 0), ("castle", 0),
    ("tower", 0), ("bridge", 0), ("tree", 0), ("flower", 1), ("mushroom", 0), ("cactus", 0),
    ("dog", 0), ("cat", 0), ("horse", 0), ("bird", 0), ("fish", 0), ("dragon", 0),
    ("person", 0), ("robot", 0), ("skull", 0), ("crown", 0), ("treasure chest", 0),
    ("barrel", 0), ("shield", 0), ("bow and arrow", 1), ("ladder", 1), ("fence", 1),
]
STYLES = ["a {c}", "a small {c}", "a red {c}"]


def prompt_set():
    out = []
    for c, thin in CATEGORIES:
        for s in STYLES:
            out.append({"prompt": s.format(c=c), "category": c, "thin": bool(thin)})
    return out


# ---------------------------------------------------------------- generators
def gen_v1(prompts, seed, batch=16):
    from vm.v1_sample import load_v1, sample_v1
    m = load_v1()
    out = []
    for i in range(0, len(prompts), batch):
        out.append(sample_v1(m, prompts[i:i + batch], seed=seed + i))
    return np.concatenate(out), None


def gen_ckpt(path, prompts, seed, batch=16, steps=None, cfg_scale=None, loops=None, occ_bias=0.0,
             sym=0.0):
    from vm.model import Cfg, VoxelNet
    from vm.objectives import Flow, Mask
    from vm.text import make_text
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Cfg(**ck["cfg"])
    a = ck["args"]
    m = VoxelNet(cfg).to(dev).eval()
    m.load_state_dict(ck["ema"])
    text = make_text(a.get("text", "clip"), dev)
    ns, npl = text.null
    if a["obj"] == "flow":
        obj = Flow(a["pred"], a["bce"], a["dice"], a["pw"])
        kw = dict(steps=steps or 50, cfg=cfg_scale or 5.0, loops=loops, occ_bias=occ_bias, sym=sym)
    else:
        obj = Mask(a["pw"])
        kw = dict(steps=steps or 12, cfg=cfg_scale or 3.0)
    g = torch.Generator(device="cpu")
    grids, cols = [], []
    for i in range(0, len(prompts), batch):
        s, p = text.encode(prompts[i:i + batch])
        g.manual_seed(seed + i)
        shape = (len(s), cfg.in_ch, cfg.res, cfg.res, cfg.res)
        x = obj.sample(m, s, p, ns, npl, shape, gen=g, **kw)
        grids.append((x[:, 0] > 0).cpu().numpy())
        if cfg.in_ch == 4:
            cols.append(((x[:, 1:].clamp(-1, 1) + 1) * 127.5).byte().permute(0, 2, 3, 4, 1).cpu().numpy())
    return np.concatenate(grids), (np.concatenate(cols) if cols else None)


def gen_ar(path, vq_path, prompts, seed, batch=16, cfg_scale=None, temp=1.0, top_k=0):
    """Next-token model (vm.ar): sample 512 codes per prompt, decode with the tokenizer."""
    from vm.ar import AR, codes_to_grid
    from vm.text import make_text
    from vm.vq import VQ
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = AR(**ck["cfg"]).to(dev).eval(); m.load_state_dict(ck["model"])
    vq = VQ().to(dev).eval(); vq.load_state_dict(torch.load(vq_path, map_location="cpu")["model"])
    text = make_text("clip", dev); ns, npl = text.null
    grids, cols = [], []
    for i in range(0, len(prompts), batch):
        s, p = text.encode(prompts[i:i + batch])
        torch.manual_seed(seed + i)
        codes = m.sample(s, p, ns, npl, cfg=cfg_scale or 3.0, temp=temp, top_k=top_k)
        g, c = codes_to_grid(vq, codes)
        grids.append(g); cols.append(c)
    return np.concatenate(grids), np.concatenate(cols)


# ---------------------------------------------------------------- scorers
class ClipL:
    def __init__(self, dev):
        from transformers import CLIPModel, CLIPProcessor
        n = "openai/clip-vit-large-patch14"
        self.m = CLIPModel.from_pretrained(n).to(dev).eval()
        self.p = CLIPProcessor.from_pretrained(n)
        self.dev = dev

    @torch.no_grad()
    def score(self, images, texts):
        inp = self.p(text=texts, images=images, return_tensors="pt", padding=True).to(self.dev)
        o = self.m(**inp)
        a = torch.nn.functional.normalize(o.image_embeds, dim=-1)
        b = torch.nn.functional.normalize(o.text_embeds, dim=-1)
        return (a * b).sum(-1).cpu().numpy()


class Judge:
    def __init__(self, name="mlx-community/Qwen3-VL-8B-Instruct-4bit"):
        from mlx_vlm import load
        from mlx_vlm.prompt_utils import apply_chat_template
        from mlx_vlm.utils import load_config
        self.model, self.proc = load(name)
        self.config = load_config(name)
        self.tmpl = apply_chat_template

    def classify(self, image_path, choices):
        """Unprimed: pick the object from a fixed list (no category named in advance)."""
        from mlx_vlm import generate
        q = ("This image shows a 3D voxel model (made of small cubes) from two angles. "
             "Which one of these objects is it? Options: " + ", ".join(choices) +
             ". Answer with exactly one option from the list.")
        prompt = self.tmpl(self.proc, self.config, q, num_images=1)
        out = generate(self.model, self.proc, prompt, [image_path], max_tokens=8, verbose=False,
                       temperature=0.0)
        txt = (out.text if hasattr(out, "text") else str(out)).strip().lower()
        hit = None
        for c in sorted(choices, key=len, reverse=True):  # longest first: "sailboat" before "boat"
            if c in txt:
                hit = c
                break
        return hit, txt

    def ask(self, image_path, category):
        from mlx_vlm import generate
        q = (f"This image shows a 3D voxel model (made of small grey or coloured cubes) "
             f"from two angles. Is it clearly recognisable as a {category}? "
             f"Answer with one word: yes or no.")
        prompt = self.tmpl(self.proc, self.config, q, num_images=1)
        out = generate(self.model, self.proc, prompt, [image_path], max_tokens=4, verbose=False,
                       temperature=0.0)
        txt = out.text if hasattr(out, "text") else str(out)
        return bool(re.search(r"\byes\b", txt.lower())), txt.strip()


def two_view(grid, colors, size=256):
    a = render(grid, colors, size=size, yaw=0)
    b = render(grid, colors, size=size, yaw=2)
    im = Image.new("RGB", (size * 2, size), (250, 250, 248))
    im.paste(a, (0, 0)); im.paste(b, (size, 0))
    return im


def interior_frac(g):
    """Share of filled voxels whose 6 neighbours are all filled (real Cap3D shells: ~4%)."""
    p = np.pad(g, 1)
    n = (p[2:, 1:-1, 1:-1] & p[:-2, 1:-1, 1:-1] & p[1:-1, 2:, 1:-1] & p[1:-1, :-2, 1:-1]
         & p[1:-1, 1:-1, 2:] & p[1:-1, 1:-1, :-2])
    return float((g & n).sum() / max(g.sum(), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", action="store_true")
    ap.add_argument("--ckpt")
    ap.add_argument("--name")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--rejudge", action="store_true", help="reuse saved grids, rescore only")
    ap.add_argument("--grids", help="npz of pre-generated grids + cols (vm.ar_gen) to judge")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--cfg", type=float)
    ap.add_argument("--loops", type=int)
    ap.add_argument("--occ-bias", type=float, default=0.0)
    ap.add_argument("--sym-guide", type=float, default=0.0, help="sampling-time symmetrisation strength")
    ap.add_argument("--ar", help="next-token checkpoint (vm.ar); needs --vq")
    ap.add_argument("--vq", help="tokenizer checkpoint for --ar")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    a = ap.parse_args()
    name = a.name or ("v1" if a.v1 else os.path.basename(os.path.dirname(a.ckpt or a.ar)))
    out = f"runs/eval/{name}"
    os.makedirs(f"{out}/img", exist_ok=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"

    items = [dict(it, seed=s) for s in range(a.seeds) for it in prompt_set()]
    prompts = [it["prompt"] for it in items]
    t0 = time.time()
    cols_pre = None
    if a.rejudge:
        packed = np.load(f"{out}/grids.npy")
        grids = np.unpackbits(packed, axis=1)[:, :32 ** 3].reshape(-1, 32, 32, 32).astype(bool)
        cols, t_gen = None, 0
    elif a.grids:  # samples generated elsewhere (vm.ar_gen on a CUDA pod), judged here
        z = np.load(a.grids)
        grids, cols_pre, t_gen = z["grids"].astype(bool), z["cols"], 0
        np.save(f"{out}/grids.npy", np.packbits(grids.reshape(len(grids), -1), axis=1))
    else:
        grids = None
    gl, cols = [], []
    for s in range(a.seeds if grids is None else 0):
        ps = [it["prompt"] for it in items if it["seed"] == s]
        if a.v1:
            g, c = gen_v1(ps, seed=1000 * s)
        elif a.ar:
            g, c = gen_ar(a.ar, a.vq, ps, 1000 * s, cfg_scale=a.cfg, temp=a.temp, top_k=a.top_k)
        else:
            g, c = gen_ckpt(a.ckpt, ps, 1000 * s, steps=a.steps, cfg_scale=a.cfg, loops=a.loops,
                            occ_bias=a.occ_bias, sym=a.sym_guide)
        gl.append(g); cols.append(c)
    if grids is None:
        grids = np.concatenate(gl)
        cols = None if cols[0] is None else np.concatenate(cols)
        t_gen = time.time() - t0
        np.save(f"{out}/grids.npy", np.packbits(grids.reshape(len(grids), -1), axis=1))
    else:
        cols = cols_pre

    paths = []
    for i, g in enumerate(grids):
        p = f"{out}/img/{i:04d}.png"
        two_view(g, None if cols is None else cols[i]).save(p)
        paths.append(p)

    clip = ClipL(dev)
    cl = []
    for i in range(0, len(paths), 32):
        ims = [Image.open(p) for p in paths[i:i + 32]]
        cl.extend(clip.score(ims, [f"a 3D voxel model of {it['category']}" for it in items[i:i + 32]]))
    del clip
    for it, g, c in zip(items, grids, cl):
        it["occ"] = float(g.mean())
        it["interior"] = interior_frac(g)
        it["clip_l"] = float(c)

    if not a.no_judge:
        judge = Judge()
        choices = [c for c, _ in CATEGORIES]
        for it, p in zip(items, paths):
            it["pred"], it["judge_raw"] = judge.classify(p, choices)
            it["pass"] = it["pred"] == it["category"]

    def agg(sel):
        r = {"n": len(sel), "clip_l": float(np.mean([i["clip_l"] for i in sel])),
             "occ_pct": float(np.mean([i["occ"] for i in sel]) * 100),
             "empty": float(np.mean([i["occ"] < 0.0005 for i in sel])),
             "interior_pct": float(np.mean([i.get("interior", 0) for i in sel]) * 100)}
        if "pass" in sel[0]:
            r["pass_rate"] = float(np.mean([i["pass"] for i in sel]))
        return r

    rep = {"name": name, "gen_seconds": round(t_gen), "all": agg(items),
           "thin": agg([i for i in items if i["thin"]]),
           "bulky": agg([i for i in items if not i["thin"]])}
    json.dump({"report": rep, "items": items}, open(f"{out}/report.json", "w"), indent=1)
    first = [i for i, it in enumerate(items) if it["seed"] == 0 and it["prompt"].startswith("a ")
             and not it["prompt"].startswith(("a small", "a red"))]
    sheet(grids[first], [items[i]["prompt"] + (" [ok]" if items[i].get("pass") else "") for i in first],
          size=160, colors=None if cols is None else cols[first], cols=10).save(f"{out}/sheet.png")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
