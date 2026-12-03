"""Index local research code and artifacts without opening protected joints or tests."""
import argparse
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re


PROJECT=Path(__file__).resolve().parents[2]
RESEARCH=PROJECT/"research_foundation"
EXP_SKIP={"__pycache__",".git",".runtime",".venv","node_modules"}


def operator_call(node):
    if not isinstance(node,ast.Call):
        return None
    if isinstance(node.func,ast.Attribute):
        return node.func.attr
    if isinstance(node.func,ast.Name):
        return node.func.id
    return None


PATTERN=re.compile(r"conv|norm|softmax|relu|pool|attention|loss|adam|sgd|cross_entropy|"
                   r"interpol|backward|knn|topk|sigmoid|gather|smooth|gr[uu]|ll?stm|distance",
                   re.IGNORECASE)


def inspect(path):
    raw=path.read_bytes()
    tree=ast.parse(raw,filename=str(path))
    names=sorted(Counter(
        op for node in ast.walk(tree) if (op:=operator_call(node)) and PATTERN.search(op)
    ).items())
    functions=[name.name for name in tree.body if isinstance(name,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))]
    return {"sha256":hashlib.sha256(raw).hexdigest(),"operators":dict(names),"definitions":functions}


def run(out):
    roots=[path for path in RESEARCH.iterdir() if path.is_dir() and path.name!="evaluation"]
    roots.extend(path for path in (PROJECT/"access_dance_final",PROJECT/"scripts",PROJECT/"data/output") if path.exists())
    scopes={}
    for root in roots:
        data=[]
        for directory,dirs,files in os.walk(root):
            dirs[:]=sorted(d for d in dirs if d not in EXP_SKIP)
            for name in sorted(files):
                file=Path(directory)/name
                item={"path":file.relative_to(PROJECT).as_posix(),"bytes":file.stat().st_size}
                if file.suffix.lower()==".py":
                    try:
                        item.update(inspect(file))
                    except (SyntaxError,UnicodeError,OSError) as exc:
                        item["inspection_error"]=str(exc)
                if file.suffix.lower() in {".py",".md",".json",".jsonl",".csv",".npz",".pt",".pth",".onnx",".mp4",".webm"}:
                    data.append(item)
        scopes[root.relative_to(PROJECT).as_posix()]={"files":data,
                                                     "counts":dict(Counter(Path(r["path"]).suffix for r in data))}
    with out.open("x",encoding="utf8") as file:
        json.dump(scopes,file,indent=2,ensure_ascii=False)
    print("Indexed",sum(len(s["files"]) for s in scopes.values()),"files",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
