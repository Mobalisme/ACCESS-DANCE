"""Export the linked model's intermediate tensors and an offline, interactive 3D viewer."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from hpm_model import EDGES, HPMNet, LABELS


def encoded_photo(bgr):
    image = Image.fromarray(bgr[:,:,::-1])
    buffer = BytesIO()
    image.save(buffer,format="JPEG",quality=83,optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def load_model(path, variant="G"):
    ckpt = torch.load(path,map_location="cpu",weights_only=True)
    if tuple(ckpt["labels"]) != LABELS or ckpt["variant"] != variant:
        raise ValueError("Unexpected checkpoint variant or label order.")
    m = HPMNet(variant)
    m.load_state_dict(ckpt["weights"])
    return m.eval()


def rounded(x, digits=4):
    return x.detach().numpy().round(digits).tolist()


def inspect(checkpoint, source, out):
    torch.set_num_threads(2)
    out.mkdir(parents=True,exist_ok=True)
    net = load_model(checkpoint)
    with np.load(source,allow_pickle=False) as d:
        batch = {k:torch.from_numpy(d[k]).float() for k in ("pose","uv","confidence","pixels","rgb")}
        frames, images, annotated = (d[k] for k in ("frame","video","overlay"))
        scale, fps = float(d["scale_m"]), float(d["fps"])
        old, adjusted = d["height_raw"], d["height_corrected"]
    with torch.no_grad():
        results = net(batch,inspect=True)
    p = results["particles"]
    xyz, score, weights, mask = p["xyz"], p["logits"], results["particle_weight"], p["mask"]
    relations, edges = results["relation_weight"], results["relation_edges"]
    windows, breakdown = [], []
    joint_names = ("Left shoulder","Right shoulder","Left elbow","Right elbow","Left wrist","Right wrist","Left hip","Right hip")
    for i, frame_ids in enumerate(frames):
        prob = results["action"][i].softmax(-1)
        window = {"start":int(frame_ids[0]),"end":int(frame_ids[-1]+1),"reference":"Side Lean",
                  "predicted":LABELS[prob.argmax()],"probability":dict(zip(LABELS,prob.tolist()))}
        windows.append(window)
        track = [rounded(batch["pose"][i]), rounded(results["pose"][i])]
        show = []
        for t, frame in enumerate(frame_ids):
            pts = []
            graph = []
            for j,k in mask[i,t].nonzero().tolist():
                pts.append({"j":j,"slice":k,"cell":int(p["cell"][i,t,j]),
                            "xyz":rounded(xyz[i,t,j,k]),"prior":float(score[i,t,j,k]),
                            "w":float(weights[i,t,j,k])})
            for e,(target,neighbor,lag,kind) in enumerate(edges.tolist()):
                # Strongest edge at each joint pair, with a ghost point for temporal neighbors.
                edge_weight, idx = relations[i,t,e].flatten().max(0)
                if edge_weight > 0:
                    a,b = divmod(int(idx),len(p["slices"]))
                    graph.append({"from":rounded(xyz[i,t,target,a]),"to":rounded(xyz[i,t+lag,neighbor,b]),
                                  "w":float(edge_weight),"kind":kind,"joint":target,"source":neighbor,"dt":lag})
            show.append({"f":int(frame),"time":float(frame/fps),"video":encoded_photo(images[i,t]),
                         "image":encoded_photo(annotated[i,t]),"feature":rounded(results["feature_map"][i,t]),
                         "valid":results["valid_cell"][i,t].tolist(),"joint_cells":p["cell"][i,t].tolist(),
                         "xyz_raw":track[0][t],"xyz_out":track[1][t],"raw_m":old[i,t].round(6).tolist(),
                         "height_m":adjusted[i,t].round(6).tolist(),"particles":pts,"links":graph})
        breakdown.append({"info":window,"data":show,"track":track})
    payload = {"fps":fps,"scale_m":scale,"windows":breakdown,"cells":rounded(results["cell_xy"],7),
               "axial":results["cell_qr"].tolist(),"slices":rounded(p["slices"]),
               "bones":EDGES,"joints":joint_names,"shapes":{k:list(results[k].shape) for k in
               ("raster","feature_map","pose","action","relation_weight")},"source":"Pexels 8527465"}
    template = Path(__file__).with_name("hpm_viewer.html").read_text(encoding="utf-8")
    (out/"HPM_Interactive_3D.html").write_text(template.replace("__HPM_DATA__",json.dumps(payload,separators=(",",":"))),encoding="utf-8")
    unique,count = np.unique(p["budget"].numpy(),return_counts=True)
    report = {"windows":windows,"source":"Pexels 8527465","reference":"single visual review",
              "trained_with":"synthetic only","shapes":payload["shapes"],
              "candidate_budgets":{int(k):int(v) for k,v in zip(unique,count)},
              "median_shoulder_height_translation_m":float(np.median(adjusted[:,:,:2,1]-old[:,:,:2,1])),
              "median_model_displacement_cm":float((results["pose"]-batch["pose"]).norm(dim=-1).median()*scale*100)}
    (out/"wheelchair_predictions.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    np.savez_compressed(out/"wheelchair_intermediates.npz", frame=frames, capture_fps=fps, meters_per_unit=scale,
                        raster=results["raster"], feature=results["feature_map"], valid=results["valid_cell"],
                        cell_xy=results["cell_xy"], cell_qr=results["cell_qr"], joint_cell=p["cell"],
                        slices=p["slices"], particle_xyz=xyz, particle_feature=p["feature"], particle_score=score,
                        particle_weight=weights, particle_mask=mask, relation_weight=relations, relation_edge=edges,
                        refined=results["pose"], original=batch["pose"], action_logits=results["action"])
    print("Shapes:",payload["shapes"])
    print("Adaptive candidate counts:",report["candidate_budgets"])
    for w in windows:
        print(f"f{w['start']}–{w['end']-1}: {w['predicted']} ({max(w['probability'].values()):.3f}), visual reference {w['reference']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    inspect(args.checkpoint,args.source,args.out)
