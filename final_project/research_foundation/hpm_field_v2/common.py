import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
V1 = ROOT.parent / "hpm_field"
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(V1))
from experiment import (MANIFEST, STUDY, bond_lengths, in_source, load_split, objective,
                        save_csv, score_rows, split_rows, summarize)
from field import FieldPose, JOINTS, KINDS

def setup():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)

def real():
    rows = split_rows(json.loads(MANIFEST.read_text()))
    return rows, {k: load_split(rs, MANIFEST.parent) for k, rs in rows.items()}

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)

def checkpoint(kind, seed):
    saved = torch.load(V1/"runs/pilot_v1"/f"{kind}_{seed}.pt", weights_only=True)
    model = FieldPose(kind)
    model.load_state_dict(saved["state"])
    return model.eval(), saved

def image(rgb):
    return Image.fromarray((rgb.detach().cpu().permute(1,2,0).numpy().clip(0,1)*255).astype("uint8"))

def heat(array):
    x = np.asarray(array)
    x = (x-x.min()) / max(float(np.ptp(x)), 1e-8)
    return Image.fromarray(np.uint8(x*255)).convert("RGB")

def points(canvas, coords, color, radius=2):
    draw = ImageDraw.Draw(canvas)
    for x,y in np.asarray(coords).reshape(-1,2):
        if np.isfinite([x,y]).all():
            draw.ellipse((x-radius,y-radius,x+radius,y+radius), outline=color, width=1)

def panel(items, path, cols=4, size=200):
    rows=(len(items)+cols-1)//cols
    board=Image.new("RGB",(cols*size,rows*(size+24)),(22,28,36))
    draw=ImageDraw.Draw(board)
    for i,(title,im) in enumerate(items):
        x,y=(i%cols)*size,(i//cols)*(size+24)
        board.paste(im.resize((size,size), Image.Resampling.NEAREST),(x,y))
        draw.text((x+3,y+size+4),title,fill="white")
    board.save(path)
