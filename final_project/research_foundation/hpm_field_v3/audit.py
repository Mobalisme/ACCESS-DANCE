"""Machine-readable literal inventory, parameter distributions and traced tensor shapes."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import torch
from paths import V1, V2, save_csv, write_json, setup
from common import checkpoint
from field import KINDS
from assembly import BodyParticles, MODES
from auxiliary import AuxiliaryPose
from scale_study import FrozenStem
from field import FieldPose


def shape(x):
    if isinstance(x, torch.Tensor):
        return list(x.shape)
    if isinstance(x, dict):
        return {k:shape(v) for k,v in x.items()}
    return [shape(t) for t in x]


def run(out):
    setup()
    out.mkdir(parents=True,exist_ok=False)
    literals,weights,shapes,totals=[],[],[],[]
    for root in (V1,V2):
        for path in sorted(root.glob("*.py")):
            source=path.read_text(encoding="utf8")
            lines=source.splitlines()
            tree=ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node,ast.Constant) and type(node.value) in (int,float):
                    literals.append(dict(file=f"{root.name}/{path.name}",line=node.lineno,
                                         literal=node.value,expression=lines[node.lineno-1].strip()))
    save_csv(out/"numeric_literals.csv",literals)
    models={k:checkpoint(k,416)[0] for k in KINDS}
    for k in MODES:
        m=BodyParticles(k)
        m.load_state_dict(torch.load(V2/"runs/body"/f"{k}_416.pt",weights_only=True)["state"])
        models["body_"+k]=m
    for k in ("aux_gate","aux_only"):
        m=AuxiliaryPose(k=="aux_gate")
        m.load_state_dict(torch.load(V2/"runs/auxiliary"/f"{k}_416.pt",weights_only=True))
        models[k]=m
    for k in ("frozen_random","frozen_imagenet"):
        m=FieldPose("square");m.encoder=FrozenStem(False)
        m.load_state_dict(torch.load(V2/"runs/scaling"/f"{k}_154_416.pt",weights_only=True)["state"])
        models[k]=m
    rgb=torch.rand(2,3,128,128,generator=torch.Generator().manual_seed(416))
    for name,m in models.items():
        m.eval()
        hooks=[]
        for k,module in m.named_modules():
            if k and not list(module.children()):
                def trace(module,inputs,output,k=k):
                    shapes.append(dict(model=name,stage=k,op=type(module).__name__,
                                      inputs=json.dumps(shape(inputs)),outputs=json.dumps(shape(output))))
                hooks.append(module.register_forward_hook(trace))
        result=m(rgb)
        for h in hooks:h.remove()
        shapes.append(dict(model=name,stage="forward",op=type(m).__name__,inputs=json.dumps(shape(rgb)),
                           outputs=json.dumps(shape(result))))
        for k,p in m.named_parameters():
            v=p.detach().float()
            weights.append(dict(model=name,parameter=k,shape=list(v.shape),count=v.numel(),trainable=p.requires_grad,
                                mean=float(v.mean()),std=float(v.std(unbiased=False)),minimum=float(v.min()),maximum=float(v.max())))
        totals.append(dict(model=name,registered=sum(p.numel() for p in m.parameters()),
                           trainable=sum(p.numel() for p in m.parameters() if p.requires_grad)))
    save_csv(out/"weights_biases.csv",weights);save_csv(out/"tensor_shapes.csv",shapes);save_csv(out/"parameters.csv",totals)
    write_json(out/"runtime.json",dict(torch=torch.__version__,cuda=torch.cuda.is_available(),threads=torch.get_num_threads(),
               source_sha256={f"{r.name}/{p.name}":hashlib.sha256(p.read_bytes()).hexdigest() for r in (V1,V2) for p in r.glob("*.py")}))
    print(len(literals),"literal occurrences;",len(weights),"parameter tensors;",len(models),"models")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path)
    run(p.parse_args().out)
