"""Download the two metadata files the data pipeline reads.

  python -m vm.fetch_meta
Writes data/cap3d_captions.csv (Cap3D captions, uid,caption) and data/objaverse_pp_min.json
(uid -> [quality score, is_multi_object, is_scene] from Objaverse++).
"""
from __future__ import annotations

import json
import os
import urllib.request

CAPTIONS = "https://huggingface.co/datasets/tiange/Cap3D/resolve/main/Cap3D_automated_Objaverse_full.csv"
PP = "https://huggingface.co/datasets/cindyxl/ObjaversePlusPlus/resolve/main/annotated_800k.json"


def fetch(url, path):
    if os.path.exists(path):
        print("have", path)
        return
    print("downloading", url)
    urllib.request.urlretrieve(url, path + ".part")
    os.replace(path + ".part", path)


def main():
    os.makedirs("data", exist_ok=True)
    fetch(CAPTIONS, "data/cap3d_captions.csv")
    fetch(PP, "data/objaverse_pp.json")
    d = json.load(open("data/objaverse_pp.json"))
    pp = {x["UID"]: [x["score"], x["is_multi_object"] == "true", x["is_scene"] == "true"] for x in d}
    json.dump(pp, open("data/objaverse_pp_min.json", "w"))
    print(f"data/objaverse_pp_min.json: {len(pp)} objects")


if __name__ == "__main__":
    main()
