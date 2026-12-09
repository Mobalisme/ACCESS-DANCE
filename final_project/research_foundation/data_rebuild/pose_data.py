"""Acquire and normalize a bounded sample of COCO or a locally obtained UIW archive."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import time
import urllib.request
import zipfile

ROOT=Path(__file__).resolve().parent
WORK=ROOT/"work"
# 2026-12-09: images.cocodataset.org is an S3 bucket with dots in its name, so the virtual-host
# HTTPS endpoint presents an *.s3.amazonaws.com certificate and fails hostname verification.
# Path-style S3 HTTPS reaches the same bucket with a matching certificate; TLS verification stays on.
COCO_DEFAULT="https://s3.amazonaws.com/images.cocodataset.org"
COCO=COCO_DEFAULT
COCO_ARCHIVE=f"{COCO}/annotations/annotations_trainval2017.zip"
NAMES=("nose","left_eye","right_eye","left_ear","right_ear","left_shoulder","right_shoulder",
       "left_elbow","right_elbow","left_wrist","right_wrist","left_hip","right_hip","left_knee",
       "right_knee","left_ankle","right_ankle")
UPPER=NAMES[5:13]
FIELDS=("dataset_id","recording","person","frame","timestamp_s","joint_id","joint","x_px","y_px","z",
        "visibility","confidence","coordinate_system","annotation_method","dataset_origin",
        "reference_source","split","official_split","split_group","image","bbox","scale_px",
        "scale_definition","image_license_id","image_license_url","image_attribution_url","annotation_license")


def write_json(path,value):
    with path.open("x",encoding="utf-8") as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write("\n")


def download(url,path,limit):
    """Resume at artifact granularity and leave a partial file on interruption."""
    if path.is_file():
        if path.stat().st_size<=0 or path.stat().st_size>limit:
            raise ValueError(f"Invalid asset size: {path}")
        return path
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+".partial")
    if temp.exists():
        temp=temp.with_name(temp.name+"."+str(time.time_ns()))
    request=urllib.request.Request(url,headers={"User-Agent":"ACCESS-DANCE research dataset importer/1.0"})
    with urllib.request.urlopen(request,timeout=40) as response:
        size=response.headers.get("Content-Length")
        if size and int(size)>limit:
            raise ValueError(f"Asset exceeds byte budget: {url}")
        n=0
        with temp.open("xb") as stream:
            while chunk:=response.read(1024*1024):
                n+=len(chunk)
                if n>limit:
                    raise ValueError(f"Stream exceeds byte budget: {url}")
                stream.write(chunk)
    if not n or (size and n!=int(size)):
        raise ValueError(f"Download was empty or incomplete: {url}")
    if path.suffix==".zip" and not zipfile.is_zipfile(temp):
        raise ValueError(f"Expected ZIP bytes: {url}")
    if path.suffix.lower() in {".jpg",".jpeg"}:
        with temp.open("rb") as stream:
            if stream.read(2)!=b"\xff\xd8":
                raise ValueError(f"Expected JPEG bytes: {url}")
    temp.rename(path)
    return path


def joint_names(document):
    cats=[c for c in document.get("categories",[]) if c.get("name")=="person" and "keypoints" in c]
    # 2026-12-09: the public UIW sample (sampled_labels.json) stores the 17 names in a top-level
    # "keypoints" list and leaves the single person category without one. Use it only in that case.
    people=[c for c in document.get("categories",[]) if c.get("name")=="person"]
    if not cats and len(people)==1 and isinstance(document.get("keypoints"),list):
        cats=[dict(people[0],keypoints=document["keypoints"])]
    if len(cats)!=1:
        raise ValueError("Expected one person category with an explicit keypoint schema")
    cat=cats[0]
    names=tuple(str(name).lower().strip().replace(" ","_") for name in cat["keypoints"])
    if len(names)!=len(set(names)) or not set(UPPER).issubset(names):
        raise ValueError(f"Cannot unambiguously map upper-body joints: {names}")
    return cat["id"],names


def parse_annotations(doc):
    category,names=joint_names(doc)
    images={int(image["id"]):image for image in doc["images"]}
    if len(images)!=len(doc["images"]):
        raise ValueError("Duplicate image ID")
    people=defaultdict(list)
    ids=set()
    for ann in doc["annotations"]:
        if ann["category_id"]!=category or ann.get("iscrowd",0) or not ann.get("keypoints"):
            continue
        key=list(ann["keypoints"])
        if len(key)!=3*len(names) or int(ann["image_id"]) not in images:
            raise ValueError("Invalid keypoint schema or image reference")
        if ann["id"] in ids:
            raise ValueError("Duplicate annotation ID")
        ids.add(ann["id"])
        x,y,w,h=map(float,ann["bbox"])
        if not all(map(math.isfinite,(x,y,w,h))) or min(w,h)<=1:
            continue
        points=[key[i:i+3] for i in range(0,len(key),3)]
        if any(p[2] not in (0,1,2) or not all(math.isfinite(float(v)) for v in p) for p in points):
            raise ValueError(f"Unknown visibility or coordinate in annotation {ann['id']}")
        if not any(p[2] for p in points):
            continue
        people[int(ann["image_id"])].append((ann["id"],(x,y,w,h),points))
    return names,images,people


def emit(doc,dataset,official,split,out,materialize,limit,license_note):
    names,images,people=parse_annotations(doc)
    info={int(item["id"]):item for item in doc.get("licenses",[]) if "id" in item}
    selected=sorted(people,key=lambda i:hashlib.sha256(f"ACCESS-DANCE/coco-v1/{i}".encode()).digest())
    selected=selected[:limit] if limit else selected
    if not selected:
        raise ValueError(f"No annotated people in {dataset}/{official}")
    out.mkdir(parents=True,exist_ok=True)
    report=Counter(images=0,image_bytes=0,people=0,annotated_upper=0,occluded_upper=0)
    with (out/"joints.csv").open("x",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=FIELDS)
        writer.writeheader()
        for item_id in selected:
            item=images[item_id]
            path=materialize(item)
            recording=f"{dataset}/{item_id}"
            license_id=item.get("license","")
            license_url=info.get(license_id,{}).get("url","")
            report["images"]+=1
            report["image_bytes"]+=path.stat().st_size
            for ann_id,bbox,points in people[item_id]:
                if not any(points[names.index(name)][2]>0 for name in UPPER):
                    continue
                report["people"]+=1
                for i,(joint,(x,y,v)) in enumerate(zip(names,points)):
                    report["annotated_upper"]+=int(joint in UPPER and v>0)
                    report["occluded_upper"]+=int(joint in UPPER and v==1)
                    writer.writerow(dict(
                        dataset_id=dataset,recording=recording,person=f"{recording}/{ann_id}",frame=0,
                        joint_id=i,joint=joint,x_px=x if v else "",y_px=y if v else "",
                        visibility={0:"unknown",1:"occluded",2:"visible"}[v],
                        coordinate_system="source image pixels",annotation_method="human",
                        dataset_origin="public",reference_source="human",split=split,
                        official_split=official,
                        split_group=recording if dataset=="coco2017" else "uiw_sample_locked",
                        image=str(path.resolve()),bbox=json.dumps(bbox),scale_px=max(bbox[2:]),
                        scale_definition="reference bbox max side",image_license_id=license_id,
                        image_license_url=license_url,image_attribution_url=item.get("flickr_url",""),
                        annotation_license=license_note,
                    ))
    write_json(out/"manifest.json",dict(dataset=dataset,official_split=official,split=split,
                                      coordinate_system="source image pixels",**report))
    return set(selected)


def coco_sample(out,train_n,val_n,full_images):
    print(f"COCO base URL: {COCO}",flush=True)
    if full_images:
        print(f"Available storage: {shutil.disk_usage(out).free/10**9:.1f} GB. Full archives and extracted RGB coexist.",
              flush=True)
    archive=download(COCO_ARCHIVE,WORK/"cache/coco2017/annotations_trainval2017.zip",350_000_000)
    digest=hashlib.sha256()
    with archive.open("rb") as stream:
        while chunk:=stream.read(1024*1024):
            digest.update(chunk)
    write_json(out/"coco_download.json",dict(annotation_archive_url=COCO_ARCHIVE,
                                           annotation_bytes=archive.stat().st_size,
                                           annotation_sha256=digest.hexdigest(),
                                           image_mode="full_split_archives" if full_images else "per_image_https"))
    selected=[]
    with zipfile.ZipFile(archive) as z:
        for source,role,count in (("train2017","train",train_n),("val2017","test",val_n)):
            with z.open(f"annotations/person_keypoints_{source}.json") as stream:
                annotations=json.load(stream)
            images=WORK/"cache/coco2017"/source
            if full_images:
                limit=21_000_000_000 if role=="train" else 1_500_000_000
                full=download(f"{COCO}/zips/{source}.zip",images.parent/f"{source}.zip",limit)
                packed=zipfile.ZipFile(full)
            else:
                packed=None
            def materialize(image):
                name=image["file_name"]
                if not re.fullmatch(r"[0-9]{12}\.jpg",name):
                    raise ValueError(f"Unexpected COCO image name: {name}")
                path=images/name
                if packed is None:
                    return download(f"{COCO}/{source}/{name}",path,12_000_000)
                path.parent.mkdir(parents=True,exist_ok=True)
                if not path.exists():
                    info=packed.getinfo(f"{source}/{name}")
                    if info.file_size>12_000_000:
                        raise ValueError(f"Unexpected JPEG size: {name}")
                    temp=path.with_name(name+".extracting")
                    with packed.open(info) as src,temp.open("xb") as dst:
                        shutil.copyfileobj(src,dst)
                    temp.rename(path)
                return path
            try:
                selected.append(emit(annotations,"coco2017",source,role,out/source,materialize,
                                     0 if full_images else count,"COCO annotations CC BY 4.0"))
            finally:
                if packed is not None:
                    packed.close()
    if selected[0]&selected[1]:
        raise ValueError("COCO train and held-out image IDs overlap")


def import_uiw(out,json_path,images,limit):
    doc=json.loads(json_path.read_text(encoding="utf-8-sig"))
    images=images.resolve()
    def materialize(item):
        path=(images/item["file_name"]).resolve()
        if not path.is_relative_to(images) or not path.is_file():
            raise ValueError(f"UIW image missing or outside the dataset directory: {path}")
        return path
    emit(doc,"uiw","sample","test",out/"uiw",materialize,limit,
         "UIW source data terms recorded separately; no redistribution assumed")


def import_uiw_zip(out,path,entry,limit):
    with zipfile.ZipFile(path) as archive:
        documents=[]
        entries=archive.namelist()
        if len(set(entries))!=len(entries):
            raise ValueError("UIW archive contains duplicate paths")
        for name in entries:
            if not name.lower().endswith(".json") or (entry and name!=entry):
                continue
            if archive.getinfo(name).file_size>80_000_000:
                continue
            try:
                doc=json.loads(archive.read(name))
                if not isinstance(doc,dict) or not {"categories","images","annotations"}<=doc.keys():
                    continue
                joint_names(doc)
            except (UnicodeError,ValueError,KeyError):
                continue
            documents.append((name,doc))
        if len(documents)!=1:
            raise ValueError(f"Select one supported UIW JSON with --uiw-entry. Candidates: {[n for n,_ in documents]}")
        name,doc=documents[0]
        by_basename=defaultdict(list)
        for key in entries:
            by_basename[PurePosixPath(key).name].append(key)
        def materialize(image):
            basename=PurePosixPath(image["file_name"].replace("\\","/")).name
            if not re.fullmatch(r"[A-Za-z0-9_.-]+\.(jpg|jpeg|png)",basename,re.IGNORECASE):
                raise ValueError(f"Unsupported archive image type: {basename}")
            hits=by_basename.get(basename,[])
            if len(hits)!=1:
                raise ValueError(f"Missing or ambiguous UIW image: {basename}")
            info=archive.getinfo(hits[0])
            if not 0<info.file_size<=24_000_000:
                raise ValueError(f"Unsupported archive RGB size: {basename}")
            target=out/"uiw/images"/f"{int(image['id'])}{Path(basename).suffix.lower()}"
            target.parent.mkdir(parents=True,exist_ok=True)
            with archive.open(info) as src,target.open("xb") as dst:
                shutil.copyfileobj(src,dst)
            return target
        emit(doc,"uiw","sample","test",out/"uiw",materialize,limit,
             "UIW source data terms recorded separately; no redistribution assumed")
        write_json(out/"uiw/archive_source.json",dict(archive=str(path.resolve()),member=name))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--coco",action="store_true")
    parser.add_argument("--train-images",type=int,default=192)
    parser.add_argument("--val-images",type=int,default=64)
    parser.add_argument("--full-images",action="store_true")
    parser.add_argument("--uiw-json",type=Path)
    parser.add_argument("--uiw-images",type=Path)
    parser.add_argument("--uiw-zip",type=Path)
    parser.add_argument("--uiw-entry")
    parser.add_argument("--coco-base",default=COCO_DEFAULT,
                        help="HTTPS base URL that serves the official COCO bucket layout")
    args=parser.parse_args()
    if not args.coco_base.startswith("https://"):
        parser.error("--coco-base must use HTTPS")
    COCO=args.coco_base.rstrip("/")
    COCO_ARCHIVE=f"{COCO}/annotations/annotations_trainval2017.zip"
    if (not (args.coco or args.uiw_json or args.uiw_zip) or bool(args.uiw_json)!=bool(args.uiw_images)
            or (args.uiw_json and args.uiw_zip)):
        parser.error("Supply --coco and/or one UIW source: a ZIP or the JSON and image paths.")
    if min(args.train_images,args.val_images)<1:
        parser.error("Sample counts must be positive")
    args.out.resolve().relative_to(WORK.resolve())
    args.out.mkdir(parents=True,exist_ok=False)
    if args.uiw_json:
        # 2026-12-09: evaluate on every UIW image instead of capping it with the COCO val count.
        import_uiw(args.out,args.uiw_json,args.uiw_images,0)
    if args.uiw_zip:
        import_uiw_zip(args.out,args.uiw_zip,args.uiw_entry,0)
    if args.coco:
        coco_sample(args.out,args.train_images,args.val_images,args.full_images)
    print(args.out)
