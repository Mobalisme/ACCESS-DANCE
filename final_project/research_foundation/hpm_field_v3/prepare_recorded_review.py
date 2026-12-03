"""Export a prediction-blind, time-stratified wrist/elbow review for the wheelchair clip."""
import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent
PAGE="""<!doctype html><html lang="ko"><meta charset="utf-8"><title>Chelsie 관절 검수</title>
<style>body{max-width:800px;margin:2rem auto;font:18px system-ui}canvas{display:block;max-width:100%;cursor:crosshair}
button{font:inherit;margin:8px 4px;padding:6px}p{line-height:1.55}</style>
<h1>Chelsie 관절 검수</h1><p>무용수 본인 기준의 왼쪽과 오른쪽을 사용하세요. 팔꿈치는 굽혀지는 중심을, 손목은 손과 전완의 연결부를 클릭하세요. 가려졌거나 좌우가 모호하면 아래 버튼으로 표시하세요.</p>
<p id="prompt"></p><canvas id="view"></canvas><button id="hidden">가려짐</button><button id="unsure">판단 어려움</button>
<button id="back">이전 점</button><button id="export">CSV 저장</button>
<script>
const data=DATA, names=['왼쪽 팔꿈치','오른쪽 팔꿈치','왼쪽 손목','오른쪽 손목'];
const keys=['left_elbow','right_elbow','left_wrist','right_wrist'];
const responses=[], canvas=document.getElementById('view'),ctx=canvas.getContext('2d');
let index=0,ready=false;
function show(){
 ready=false;const i=Math.floor(index/4);document.getElementById('back').disabled=index===0;
 if(i===data.length){document.getElementById('prompt').textContent='32점 검수 완료 · CSV 저장을 누르세요.';return;}
 const row=data[i];document.getElementById('prompt').textContent=(i+1)+'/8장 · 녹화 '+row.seconds.toFixed(1)+'초 · '+names[index%4];
 const token=index, img=new Image();img.onload=()=>{if(token!==index)return;canvas.width=img.width;canvas.height=img.height;ctx.drawImage(img,0,0);ready=true};img.src=row.image;
}
function record(state,x='',y=''){
 if(!ready)return;const r=data[Math.floor(index/4)];
 responses[index]=['ujC-kNgPg08',r.frame,r.seconds,keys[index%4],state,x,y,'human_corrected'];
 index++;show();
}
canvas.onclick=e=>{const b=canvas.getBoundingClientRect(),row=data[Math.floor(index/4)];if(!ready)return;
 record('visible',Math.round((e.clientX-b.left)*canvas.width/b.width)+row.left,
 Math.round((e.clientY-b.top)*canvas.height/b.height)+row.top)};
document.getElementById('hidden').onclick=()=>record('occluded');document.getElementById('unsure').onclick=()=>record('uncertain');
document.getElementById('back').onclick=()=>{if(index){responses.pop();index--;show()}};
document.getElementById('export').onclick=()=>{const lines=[['source_id','frame','recording_seconds','joint','state','x','y','source'],...responses];
 const url=URL.createObjectURL(new Blob([lines.map(x=>x.join(',')).join('\u005cn')],{type:'text/csv'}));
 const link=document.createElement('a');link.href=url;link.download='chelsie_review.csv';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
show()</script></html>"""


def run(folder):
    item=next(r for r in json.loads((folder/"manifest.json").read_text()) if r["role"]=="validation")
    with np.load(folder/(item["clip"]+".npz")) as z:
        ids=((np.arange(8)+.5)*len(z["frame"])/8).astype(int)
        todo=dict(zip(z["frame"][ids],z["pts_seconds"][ids]))
    left,top,right,bottom=item["player"]
    cap=cv2.VideoCapture(str(ROOT/"recorded_clips"/(item["clip"]+".webm")))
    images=[]
    for i in range(max(todo)+1):
        if not cap.grab():raise IOError(i)
        if i not in todo:continue
        ok,img=cap.retrieve()
        if not ok:raise IOError(i)
        jpg=cv2.imencode(".jpg",img[top:bottom,left:right])[1]
        images.append(dict(frame=i,seconds=todo[i],left=left,top=top,
            image="data:image/jpeg;base64,"+base64.b64encode(jpg).decode("ascii")))
    cap.release()
    with (folder/"review_chelsie.html").open("x",encoding="utf8") as f:
        f.write(PAGE.replace("DATA",json.dumps(images),1))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("folder",type=Path);run(p.parse_args().folder)
