"""Local tab recorder. Only the three selected dance excerpts can be saved."""
import json
import os
import shutil
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "recorded_clips"
CLIPS = [
    ("chelsie_0256", "Chelsie Hill · 2:56–5:56", "ujC-kNgPg08", 176, 180),
    ("ballet_0911", "Ballet 24 · 9:11–10:41", "YDJTtw6HpEY", 551, 90),
    ("ballet_1607", "Ballet 24 · 16:07–17:37", "YDJTtw6HpEY", 967, 90),
]
PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8">
<title>ACCESS DANCE 탭 녹화</title>
<style>body{font:18px system-ui;max-width:680px;margin:8vh auto;padding:20px}
button,select,a{font:inherit;margin:8px 4px;padding:6px}output{display:block;margin:18px 0}</style>
<h1>안무 구간 녹화</h1><select id="clip"></select>
<a id="source" target="_blank" rel="noopener">영상 시작점 열기</a>
<p>영상은 시작점에 일시정지해 두세요. 아래 버튼에서 유튜브 탭만 선택하세요.
녹화가 시작되면 해당 영상에서 재생을 누르세요.</p>
<button id="record">탭 선택 및 녹화</button><button id="stop" disabled>중지하고 저장</button>
<output id="status" role="status"></output>
<script>
const clips=CLIP_DATA;
const byId=id=>document.getElementById(id);
const menu=byId('clip'),start=byId('record'),stop=byId('stop'),msg=byId('status');
clips.forEach((v,i)=>menu.add(new Option(v[1],i)));
function link(){const c=clips[menu.selectedIndex];byId('source').href='https://www.youtube.com/watch?v='+c[2]+'&t='+c[3]+'s';}
menu.onchange=link;link();
start.onclick=async()=>{
 const c=clips[menu.selectedIndex];let stream,timer,tick;
 start.disabled=menu.disabled=true;
 try{
  stream=await navigator.mediaDevices.getDisplayMedia({video:{displaySurface:'browser',frameRate:30},audio:true,
    selfBrowserSurface:'exclude',systemAudio:'exclude',surfaceSwitching:'exclude'});
  const track=stream.getVideoTracks()[0];
  if(track.getSettings().displaySurface!=='browser')throw Error('유튜브 브라우저 탭 하나를 선택해 주세요.');
  const mime=['video/webm;codecs=vp9,opus','video/webm;codecs=vp8,opus','video/webm'].find(t=>MediaRecorder.isTypeSupported(t));
  const recorder=new MediaRecorder(stream,{mimeType:mime,videoBitsPerSecond:6000000}),chunks=[];
  recorder.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)};
  const finish=()=>{if(recorder.state==='recording')recorder.stop()};
  stop.onclick=finish;track.onended=finish;
  recorder.onstop=async()=>{
   clearTimeout(timer);clearInterval(tick);stream.getTracks().forEach(t=>t.stop());stop.disabled=true;
   const blob=new Blob(chunks,{type:'video/webm'});msg.value='저장 중…';
   try{const res=await fetch('/save/'+c[0],{method:'POST',body:blob});
    if(!res.ok)throw Error(await res.text());msg.value='저장 완료 · '+await res.text();
   }catch(e){const a=document.createElement('a');a.href=URL.createObjectURL(blob);
    a.download=c[0]+'.webm';a.textContent='녹화본 직접 저장';msg.replaceChildren(a);}
   start.disabled=menu.disabled=false;
  };
  recorder.start(1000);stop.disabled=false;const end=Date.now()+1000*c[4];
  msg.value='녹화 중 · 유튜브 영상을 재생하세요';
  tick=setInterval(()=>msg.value='녹화 중 · '+Math.max(0,Math.ceil((end-Date.now())/1000))+'초 남음',500);
  timer=setTimeout(finish,c[4]*1000);
 }catch(e){if(stream)stream.getTracks().forEach(t=>t.stop());msg.value=e.message;start.disabled=menu.disabled=false;}
};
</script></html>""".replace("CLIP_DATA", json.dumps(CLIPS, ensure_ascii=False))


class Recorder(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/":
            return self.send_error(404)
        self.respond(PAGE, "text/html")

    def respond(self, text, mime="text/plain"):
        body = text.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        origin = self.headers.get("Origin")
        if origin != "http://127.0.0.1:18974" or self.headers.get("Host") != "127.0.0.1:18974":
            return self.send_error(403)
        targets = {"/save/" + c[0]: OUT / (c[0] + ".webm") for c in CLIPS}
        dest = targets.get(self.path)
        if dest is None:
            return self.send_error(404)
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 < size <= 350_000_000:
            return self.send_error(413)
        OUT.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=OUT, suffix=".partial", delete=False) as f:
            tmp = Path(f.name)
            try:
                remaining = size
                while remaining:
                    chunk = self.rfile.read(min(remaining, 1 << 20))
                    if not chunk:
                        raise EOFError("incomplete upload")
                    f.write(chunk)
                    remaining -= len(chunk)
                f.close()
                if tmp.open("rb").read(4) != bytes.fromhex("1a45dfa3"):
                    return self.send_error(415)
                try:
                    os.link(tmp, dest)
                except FileExistsError:
                    return self.send_error(409, "File exists")
            finally:
                f.close()
                tmp.unlink(missing_ok=True)
        self.respond(dest.name)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 18974), Recorder).serve_forever()
