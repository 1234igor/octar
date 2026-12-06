"""Text encoders, computed on the fly (cheap next to the DiT step) with a small cache."""
from __future__ import annotations

import torch


class ClipText:
    dim = 512

    def __init__(self, device, name="openai/clip-vit-base-patch32", max_tokens=40):
        from transformers import CLIPTextModel, CLIPTokenizer
        self.tok = CLIPTokenizer.from_pretrained(name)
        self.m = CLIPTextModel.from_pretrained(name).to(device).eval()
        self.dev, self.L = device, max_tokens
        self.null = self.encode([""])

    @torch.no_grad()
    def encode(self, strings):
        t = self.tok(strings, padding="max_length", max_length=self.L, truncation=True,
                     return_tensors="pt").to(self.dev)
        o = self.m(**t)
        return o.last_hidden_state.float(), o.pooler_output.float()


class QwenText:
    """Qwen3-Embedding-0.6B: token states as sequence, last-token embedding as pool."""
    dim = 1024

    def __init__(self, device, name="Qwen/Qwen3-Embedding-0.6B", max_tokens=48):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.m = AutoModel.from_pretrained(name, torch_dtype=torch.float16).to(device).eval()
        self.dev, self.L = device, max_tokens
        self.null = self.encode([""])

    @torch.no_grad()
    def encode(self, strings):
        t = self.tok(strings, padding="max_length", max_length=self.L, truncation=True,
                     return_tensors="pt").to(self.dev)
        h = self.m(**t).last_hidden_state.float()
        pool = torch.nn.functional.normalize(h[:, -1], dim=-1) * (h.shape[-1] ** 0.5) / 8
        return h / 8, pool


def make_text(kind, device):
    return {"clip": ClipText, "qwen": QwenText}[kind](device)
