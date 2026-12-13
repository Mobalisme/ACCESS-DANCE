"""ACCESS DANCE Studio local server.  python web\\serve.py  ->  http://localhost:8000
Camera and screen sharing only work on https or localhost, so open the page through this, not as a file.
Bound to 127.0.0.1: other computers on the network cannot open it.

POST /api/save  {"name": "...", "doc": {...}}  (added 2026-12-12)
  writes data/live_sessions/web_live/<name>/<name>.json on THIS PC (no download dialog).  If the record holds
  review snapshots (doc.review_frames: data-URL JPEGs), each is written as review/NNNN_<t>s_<reason>.jpg, the JSON keeps
  the file names instead of the image data, and review.html shows them in one page.  Nothing is sent anywhere else.
"""
import base64, functools, http.server, json, os, pathlib, re, socketserver, webbrowser
PORT = int(os.environ.get("STUDIO_PORT", "8000"))
root = pathlib.Path(__file__).resolve().parent
SAVE_ROOT = root.parent / "data" / "live_sessions" / "web_live"
MAX_BYTES = 200 * 1024 * 1024


def safe(s, n=80):
    return re.sub(r"[^0-9A-Za-z_.-]", "_", str(s))[:n] or "record"


class Handler(http.server.SimpleHTTPRequestHandler):
    def do_POST(self):
        if self.path.split("?")[0] != "/api/save":
            self.send_error(404); return
        n = int(self.headers.get("Content-Length", 0))
        if n <= 0 or n > MAX_BYTES:
            self.send_error(413); return
        try:
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            name = safe(body.get("name", "record")); doc = body["doc"]
            folder = SAVE_ROOT / name
            k = 2
            while folder.exists():
                folder = SAVE_ROOT / f"{name}_{k}"; k += 1
            folder.mkdir(parents=True)
            frames = doc.get("review_frames") or []
            images = []
            if frames:
                (folder / "review").mkdir()
                for i, f in enumerate(frames):
                    data = str(f.get("jpg", ""))
                    if not data.startswith("data:image/jpeg;base64,"):
                        continue
                    fn = f"review/{i + 1:04d}_{float(f.get('t', 0)):07.1f}s_{safe(f.get('reason', ''), 24)}.jpg"
                    (folder / fn).write_bytes(base64.b64decode(data.split(",", 1)[1]))
                    f["jpg"] = fn; images.append((fn, f))
                rows = "\n".join(f'<figure><img src="{fn}" loading="lazy"><figcaption>{f.get("t")} s · {f.get("reason")}'
                                 f'{"" if f.get("person") else " · 사람 없음"}</figcaption></figure>' for fn, f in images)
                (folder / "review.html").write_text(
                    "<!doctype html><meta charset=utf-8><title>검수용 장면 " + name + "</title>"
                    "<style>body{font-family:sans-serif;margin:16px}figure{display:inline-block;margin:4px;font-size:12px}"
                    "img{width:320px;display:block}</style><h3>" + name + " — 검수용 장면 " + str(len(images)) +
                    "장 (파랑 = 왼쪽, 노랑 = 오른쪽 관절)</h3><p>연구 검수용, 이 PC에만 보관. 원본 영상은 창작자의 것이므로 공유하지 마세요.</p>" + rows,
                    encoding="utf-8")
            (folder / f"{name}.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
            out = json.dumps({"folder": str(folder), "images": len(images)}, ensure_ascii=False).encode("utf-8")
            self.send_response(200); self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
            print("saved", folder, len(images), "images")
        except Exception as e:
            self.send_error(400, f"bad save request: {e}")


socketserver.TCPServer.allow_reuse_address = os.name != "nt"  # on Windows this flag would let two servers share the port
handler = functools.partial(Handler, directory=str(root))
if __name__ == "__main__":
    try:
        httpd = socketserver.TCPServer(("127.0.0.1", PORT), handler)
    except OSError as e:
        raise SystemExit(f"포트 {PORT}을(를) 쓸 수 없습니다 ({e}). 이전 Studio 서버 창이 아직 켜져 있으면 그 창에서 Ctrl+C로 끄고 다시 실행하세요.")
    with httpd:
        print(f"ACCESS DANCE Studio: http://localhost:{PORT}  (Ctrl+C to stop)   saves -> {SAVE_ROOT}")
        webbrowser.open(f"http://localhost:{PORT}/")
        httpd.serve_forever()
