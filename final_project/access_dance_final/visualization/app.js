"use strict";

const byId = (id) => document.getElementById(id);
const form = byId("annotation-form");
const field = (name) => form.elements.namedItem(name);
const player = byId("video");
const plane = byId("plane");
const skeleton = byId("skeleton");
const seek = byId("seek");
const jump = byId("frame-jump");
const edges = [[7,2],[2,0],[0,5],[5,8],[11,12],[11,13],[13,15],[15,17],[15,19],[15,21],
  [12,14],[14,16],[16,18],[16,20],[16,22],[11,23],[12,24],[23,24],[23,25],
  [25,27],[27,29],[29,31],[24,26],[26,28],[28,30],[30,32]];
const dots = [...new Set(edges.flat())];
const left = new Set([2,7,11,13,15,17,19,21,23,25,27,29,31]);
const right = new Set([5,8,12,14,16,18,20,22,24,26,28,30,32]);
const stateIds = ["10", "11"];
const categories = {Arm:"팔", Elbow:"팔꿈치", Forearm:"전완", Wrist:"손목", Shoulder:"어깨", Torso:"몸통", Head:"머리", Hand:"손", State:"상태"};
const descriptions = {
  body_side:["수행자 기준 좌우",{left:"왼쪽",right:"오른쪽",both:"양쪽"}],
  direction:["방향",{up:"위",down:"아래",left:"왼쪽",right:"오른쪽",forward:"앞",backward:"뒤",side:"옆",diagonal:"대각",circular:"원형"}],
  amplitude:["범위",{small:"작음",medium:"중간",large:"큼"}],
  speed:["동작 속도",{slow:"느림",normal:"보통",fast:"빠름"}],
  confidence:["판독 확신",{low:"낮음",medium:"중간",high:"높음"}],
  occlusion:["가림",{none:"없음",partial:"부분",severe:"심함"}],
  annotation_status:["판독 상태",{draft:"초안",review:"검토 필요",confirmed:"확인 완료",legacy_reviewed:"기존 검토 완료"}],
  tracking_quality:["관절 품질",{unchecked:"미확인",usable:"사용 가능",low_visibility:"낮은 신뢰도",missing:"관절 누락",person_mismatch:"대상 인물 바뀜"}],
  motion_repetition:["반복",{single:"한 번",repeated:"반복"}],
};

let project;
let video;
let poses;
let current = 0;
let editing = "";
let yaw = -.52;
let pitch = .13;
let drag;
let loading = 0;

const labelFor = (id) => project.labels.find((label) => label.action_id === id);
const videoRows = () => project.annotations.filter((row) => row.video_id === video.video_id);
const clampFrame = (f) => Math.max(0, Math.min(video.total_frames - 1, f));
const asTime = (seconds) => {
  const ms = Math.max(0, Math.round(seconds * 1000));
  return String(Math.floor(ms / 60000)).padStart(2, "0") + ":" +
    String(Math.floor(ms / 1000) % 60).padStart(2, "0") + "." + String(ms % 1000).padStart(3, "0");
};
function element(tag, text, parent) {
  const node = document.createElement(tag);
  node.textContent = text;
  parent.append(node);
  return node;
}
function message(text, error = false) {
  const msg = byId("message");
  msg.hidden = !text;
  msg.textContent = text;
  msg.classList.toggle("error", error);
}
async function request(path, data) {
  const response = await fetch(path, data ? {method:"POST", headers:{"Content-Type":"application/json"},
    body:JSON.stringify(data)} : undefined);
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || "요청을 처리하지 못했습니다.");
  return value;
}

function canvasContext(canvas) {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const scale = window.devicePixelRatio;
  const pixels = [Math.round(width * scale), Math.round(height * scale)];
  if (canvas.width !== pixels[0] || canvas.height !== pixels[1]) {
    canvas.width = pixels[0];
    canvas.height = pixels[1];
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return {ctx, width, height};
}
function poseLocation(channel, joint) {
  const offset = ((current * 2 + channel) * 33 + joint) * 4;
  return poses.subarray(offset, offset + 4);
}
function hasPose(channel) {
  return poses && Number.isFinite(poseLocation(channel, 11)[0]);
}
function paintJoints(ctx, points) {
  ctx.lineCap = "round";
  const arm = byId("joint-side").value === "right" ? [12,14,16] : [11,13,15];
  for (const [a, b] of edges) {
    if (!points[a] || !points[b]) continue;
    const selected = arm.includes(a) && arm.includes(b);
    ctx.lineWidth = selected ? 3.5 : 2.5;
    ctx.strokeStyle = selected ? "#ffd176" : "#f3fff9";
    ctx.beginPath();
    ctx.moveTo(...points[a]);
    ctx.lineTo(...points[b]);
    ctx.stroke();
  }
  for (const joint of dots) {
    if (!points[joint]) continue;
    ctx.beginPath();
    ctx.arc(...points[joint], arm.includes(joint) ? 5 : 3.7, 0, 2 * Math.PI);
    ctx.fillStyle = left.has(joint) ? "#5bf0bb" : right.has(joint) ? "#78baff" : "#fbf8ce";
    ctx.fill();
    ctx.strokeStyle = "#17332e";
    ctx.lineWidth = 1;
    ctx.stroke();
  }
}
function drawPlane() {
  const {ctx, width, height} = canvasContext(plane);
  if (!hasPose(0) || !byId("show-plane").checked) return;
  const ratio = Math.min(width / video.width, height / video.height);
  const w = video.width * ratio;
  const h = video.height * ratio;
  const points = {};
  for (const joint of dots) {
    const [x, y, , visibility] = poseLocation(0, joint);
    if (visibility >= .5 && Number.isFinite(x) && Number.isFinite(y)) {
      points[joint] = [(width - w) / 2 + x * w, (height - h) / 2 + y * h];
    }
  }
  paintJoints(ctx, points);
}
function drawSkeleton() {
  const {ctx, width, height} = canvasContext(skeleton);
  const c = Math.cos(yaw), s = Math.sin(yaw), p = Math.cos(pitch), q = Math.sin(pitch);
  const zoom = Math.min(width, height) * .69;
  function projectPoint(x, y, z) {
    const horizontal = x * c + z * s;
    const depth = z * c - x * s;
    const vertical = y * p - depth * q;
    const perspective = 2.8 / Math.max(1.1, 2.8 + y * q + depth * p);
    return [width / 2 + horizontal * zoom * perspective, height * .55 - vertical * zoom * perspective];
  }
  ctx.strokeStyle = "#294947";
  ctx.lineWidth = 1;
  ctx.lineCap = "butt";
  for (let i = -5; i <= 5; i++) {
    for (const [a, b] of [[[-.64,-.43,i * .128],[.64,-.43,i * .128]],[[i * .128,-.43,-.64],[i * .128,-.43,.64]]]) {
      ctx.beginPath();
      ctx.moveTo(...projectPoint(...a));
      ctx.lineTo(...projectPoint(...b));
      ctx.stroke();
    }
  }
  if (!hasPose(1)) {
    ctx.fillStyle = "#c1d9d2";
    ctx.textAlign = "center";
    ctx.font = '14px "Malgun Gothic", sans-serif';
    ctx.fillText("이 프레임에 저장된 3D 관절이 없습니다", width / 2, height / 2);
    return;
  }
  const points = {};
  for (const joint of dots) {
    const [x,y,z,visibility] = poseLocation(1, joint);
    if (visibility >= .5 && [x,y,z].every(Number.isFinite)) points[joint] = projectPoint(x,y,z);
  }
  paintJoints(ctx, points);
}
function drawFrame() {
  if (!video) return;
  if (document.activeElement !== jump) jump.value = current;
  seek.value = current;
  byId("frame-readout").textContent = "프레임 " + current.toLocaleString() + " / " +
    (video.total_frames - 1).toLocaleString() + "  ·  " + asTime(current / video.fps);
  byId("plane-status").textContent = !poses ? "관절 읽는 중" :
    hasPose(0) ? "2D 재추출 관절" : "이 프레임의 2D 관절 없음";
  let poseNote = "이 프레임의 3D 관절 없음";
  if (hasPose(1)) {
    const low = [11,12,13,14,15,16].filter((j) => !(poseLocation(1, j)[3] >= .5)).length;
    poseNote = (hasPose(0) ? "V3 재추출" : "기존 3D 원본") + " · 낮은 신뢰도 어깨–손목 " + low + "/6";
  }
  byId("pose-status").textContent = poseNote;
  drawPlane();
  drawSkeleton();
  window.dispatchEvent(new CustomEvent("access-dance:frame", {detail:{video, current, rows:videoRows(), rawPose:hasPose(1), pairedPose:hasPose(0)}}));
}
function setFrame(index) {
  if (!video || !Number.isFinite(index)) return;
  player.pause();
  current = clampFrame(Math.round(index));
  if (player.readyState) player.currentTime = Math.min(player.duration - .001, (current + .22) / video.fps);
  drawFrame();
}
function followVideo(time, decoded) {
  if (!video || player.seeking || (player.paused && !decoded)) return;
  const frame = clampFrame(Math.round(time * video.fps));
  if (frame !== current) {
    current = frame;
    drawFrame();
  }
}
function frameLoop(_now, meta) {
  if (!player.paused && !player.ended) followVideo(meta.mediaTime, true);
  player.requestVideoFrameCallback(frameLoop);
}
if ("requestVideoFrameCallback" in player) player.requestVideoFrameCallback(frameLoop);
else player.addEventListener("timeupdate", () => followVideo(player.currentTime, false));

function fillOptions(name) {
  const select = field(name);
  const [, choices] = descriptions[name];
  for (const value of project.options[name]) {
    const option = element("option", choices[value] || "미지정", select);
    option.value = value;
  }
}
function initForm() {
  const main = field("primary_action_id");
  element("option", "행동 선택", main).value = "";
  const groups = new Map();
  for (const label of project.labels) {
    if (!groups.has(label.category)) {
      const group = element("optgroup", "", main);
      group.label = categories[label.category] || label.category;
      const secondaryGroup = element("fieldset", "", byId("secondary-actions"));
      element("legend", group.label, secondaryGroup);
      groups.set(label.category, [group, secondaryGroup]);
    }
    const [group, secondaryGroup] = groups.get(label.category);
    const name = label.action_id + " · " + label.korean_name + " (" + label.action_name + ")";
    element("option", name, group).value = label.action_id;
    if (stateIds.includes(label.action_id)) continue;
    const wrap = element("label", "", secondaryGroup);
    const checkbox = element("input", "", wrap);
    checkbox.type = "checkbox";
    checkbox.value = label.action_id;
    checkbox.dataset.secondary = "true";
    wrap.append(label.korean_name);
  }
  fillOptions("annotation_status");
  for (const name of Object.keys(descriptions)) {
    if (name === "annotation_status") continue;
    const wrap = element("label", descriptions[name][0], byId("attributes"));
    element("select", "", wrap).name = name;
    fillOptions(name);
  }
  window.dispatchEvent(new CustomEvent("access-dance:options", {detail:project.options}));
}
const secondaryInputs = () => [...document.querySelectorAll("[data-secondary]")];
function showRule() {
  const id = field("primary_action_id").value;
  const label = labelFor(id);
  byId("action-rule").textContent = label ? label.annotation_rules + " " + label.joint_review_rule : "행동을 고르면 구간 판독 기준을 표시합니다.";
  for (const input of secondaryInputs()) {
    input.disabled = input.value === id || stateIds.includes(id);
    if (input.disabled) input.checked = false;
  }
  const selected = secondaryInputs().filter((input) => input.checked);
  byId("secondary-summary").textContent = selected.length ? "보조 행동 · " +
    selected.map((input) => labelFor(input.value).korean_name).join(", ") : "보조 행동 선택";
}
function loadForm(row) {
  form.reset();
  editing = row?.annotation_id || "";
  const start = row?.start_frame ?? current;
  const end = row?.end_frame ?? Math.min(video.total_frames, current + 1);
  field("start_frame").value = start;
  field("end_frame").value = end;
  field("primary_action_id").value = row?.primary_action_id || "";
  field("notes").value = row?.notes || "";
  for (const key of Object.keys(descriptions)) {
    field(key).value = row?.[key] || (key === "annotation_status" ? "draft" : key === "tracking_quality" ? "unchecked" : "");
  }
  window.dispatchEvent(new CustomEvent("access-dance:annotation", {detail:row}));
  const previousSecondaries = (row?.secondary_action_ids || "").split("|");
  for (const input of secondaryInputs()) input.checked = previousSecondaries.includes(input.value);
  const legacy = field("annotation_status").querySelector('[value="legacy_reviewed"]');
  legacy.disabled = row?.annotation_status !== "legacy_reviewed";
  byId("editing").textContent = editing ? "편집 중 · " + editing : "새 구간";
  byId("delete").disabled = !editing;
  showRule();
  drawTimeline();
  showSegments();
}
function drawTimeline() {
  const track = byId("track");
  track.replaceChildren();
  function add(from, to, cls) {
    if (!Number.isFinite(from) || !Number.isFinite(to) || to <= from) return;
    const marker = element("i", "", track);
    marker.className = cls;
    marker.style.left = (from / video.total_frames * 100) + "%";
    marker.style.width = ((to - from) / video.total_frames * 100) + "%";
  }
  for (const row of videoRows()) {
    const cls = row.annotation_status === "review" ? "review" : row.annotation_status === "draft" ? "draft" : "reviewed";
    add(Number(row.start_frame), Number(row.end_frame), cls);
  }
  const a = field("start_frame").valueAsNumber;
  const b = field("end_frame").valueAsNumber;
  add(a, b, "selected");
  byId("selection-summary").textContent = b > a ? "편집 범위 " + a + "–" + (b - 1) + " · " + (b - a) + "프레임" : "시작과 종료 프레임을 지정하세요.";
}
function showSegments() {
  const body = byId("segment-list");
  body.replaceChildren();
  const rows = videoRows();
  byId("segment-total").textContent = rows.length + "개 구간 · 선택하면 첫 프레임으로 이동";
  for (const row of rows) {
    const tr = element("tr", "", body);
    tr.classList.toggle("active", row.annotation_id === editing);
    const button = element("button", row.start_frame + "–" + row.end_frame, element("td", "", tr));
    button.type = "button";
    button.addEventListener("click", () => {setFrame(Number(row.start_frame)); loadForm(row);});
    element("td", labelFor(row.primary_action_id).korean_name, tr);
    element("td", descriptions.annotation_status[1][row.annotation_status], tr);
  }
}
function showCoverage() {
  const real = project.coverage.filter((row) => row.independent_recordings > 0).length;
  const target = project.coverage.filter((row) => row.recordings_needed === 0).length;
  byId("coverage-summary").textContent = "확인된 행동 " + real + "/30 · 목표 " + project.target_videos +
    "개 독립 녹화 충족 " + target + "/30";
  const body = byId("coverage-rows");
  body.replaceChildren();
  for (const row of project.coverage) {
    const tr = element("tr", "", body);
    for (const value of [row.action_id + " · " + labelFor(row.action_id).korean_name, row.confirmed_segments,
      row.review_segments, row.independent_recordings, row.recordings_needed]) element("td", value, tr);
  }
}
async function selectVideo(id, frame) {
  const sequence = ++loading;
  video = project.videos.find((row) => row.video_id === id);
  poses = null;
  byId("video-select").value = id;
  seek.max = jump.max = field("start_frame").max = video.total_frames - 1;
  field("end_frame").max = video.total_frames;
  const first = videoRows().find((row) => row.annotation_status === "legacy_reviewed");
  current = clampFrame(Number.isInteger(frame) ? frame : Number(first?.start_frame || 0));
  const query = "?video=" + encodeURIComponent(id);
  player.src = "/video" + query;
  byId("video-meta").textContent = video.title + " · " + video.resolution + " · " + video.fps + " fps · " + video.total_frames.toLocaleString() + " 프레임";
  byId("video-duration").textContent = asTime(video.total_frames / video.fps);
  loadForm();
  drawFrame();
  try {
    const response = await fetch("/api/pose" + query);
    if (!response.ok) throw new Error("관절 데이터를 읽지 못했습니다.");
    const bytes = await response.arrayBuffer();
    if (sequence !== loading) return;
    if (bytes.byteLength !== video.total_frames * 2 * 33 * 4 * 4) throw new Error("관절 데이터 길이가 영상과 다릅니다.");
    poses = new Float32Array(bytes);
    drawFrame();
  } catch (error) {
    if (sequence === loading) message(error.message, true);
  }
}

player.addEventListener("loadedmetadata", () => setFrame(current));
player.addEventListener("error", () => message("영상 파일을 열 수 없습니다. README의 영상 경로 또는 --video-root를 확인하세요.", true));
player.addEventListener("play", () => {byId("play").textContent = "일시정지";});
for (const event of ["pause", "ended"]) player.addEventListener(event, () => {byId("play").textContent = "재생";});
byId("play").onclick = () => player.paused ? player.play().catch((err) => message(err.message, true)) : player.pause();
byId("prev").onclick = () => setFrame(current - 1);
byId("next").onclick = () => setFrame(current + 1);
byId("speed-control").onchange = (event) => {player.playbackRate = Number(event.target.value);};
byId("show-plane").onchange = drawPlane;
seek.oninput = () => setFrame(seek.valueAsNumber);
jump.onchange = () => setFrame(jump.valueAsNumber);
byId("reset-view").onclick = () => {yaw = -.52; pitch = .13; drawSkeleton();};
byId("new-segment").onclick = () => {message(""); loadForm();};
field("primary_action_id").onchange = showRule;
byId("secondary-actions").onchange = showRule;
for (const name of ["start_frame","end_frame"]) field(name).oninput = drawTimeline;
byId("mark-start").onclick = () => {
  field("start_frame").value = current;
  if (!(field("end_frame").valueAsNumber > current)) field("end_frame").value = current + 1;
  drawTimeline();
};
byId("mark-end").onclick = () => {field("end_frame").value = current + 1; drawTimeline();};
byId("video-select").onchange = (event) => {message(""); selectVideo(event.target.value);};
byId("expand-coverage").onclick = (event) => {
  const list = byId("coverage-list");
  list.hidden = !list.hidden;
  event.currentTarget.setAttribute("aria-expanded", String(!list.hidden));
  event.currentTarget.textContent = list.hidden ? "30개 모두 보기" : "접기";
};
byId("reload").onclick = async () => {
  try {
    project = await request("/api/project");
    loadForm();
    showCoverage();
    message("저장된 구간을 다시 불러왔습니다.");
  } catch (error) {message(error.message, true);}
};
async function save(remove) {
  const annotation = Object.fromEntries(new FormData(form));
  annotation.annotation_id = editing;
  annotation.video_id = video.video_id;
  annotation.start_frame = field("start_frame").valueAsNumber;
  annotation.end_frame = field("end_frame").valueAsNumber;
  annotation.secondary_action_ids = secondaryInputs().filter((input) => input.checked).map((input) => input.value).join("|");
  const buttons = [...form.querySelectorAll(".form-buttons button")];
  buttons.forEach((button) => {button.disabled = true;});
  try {
    Object.assign(project, await request(remove ? "/api/delete" : "/api/save", {revision:project.revision, annotation}));
    loadForm();
    showCoverage();
    message(remove ? "구간을 삭제했습니다." : "구간을 저장했습니다.");
  } catch (error) {message(error.message, true);}
  finally {
    buttons[0].disabled = false;
    byId("delete").disabled = !editing;
  }
}
form.onsubmit = (event) => {event.preventDefault(); save(false);};
byId("delete").onclick = () => {
  if (editing && window.confirm("이 작업 폴더에서 선택한 구간을 삭제할까요?")) save(true);
};
skeleton.addEventListener("pointerdown", (event) => {
  skeleton.setPointerCapture(event.pointerId);
  drag = [event.clientX, event.clientY];
});
skeleton.addEventListener("pointermove", (event) => {
  if (!drag) return;
  yaw += (event.clientX - drag[0]) * .009;
  pitch = Math.max(-1.5, Math.min(1.5, pitch + (event.clientY - drag[1]) * .008));
  drag = [event.clientX, event.clientY];
  drawSkeleton();
});
for (const event of ["pointerup", "pointercancel", "lostpointercapture"]) {
  skeleton.addEventListener(event, () => {drag = null;});
}
skeleton.addEventListener("keydown", (event) => {
  const delta = {ArrowLeft:[-.13,0], ArrowRight:[.13,0], ArrowUp:[0,-.1], ArrowDown:[0,.1]}[event.key];
  if (!delta) return;
  event.preventDefault();
  yaw += delta[0];
  pitch = Math.max(-1.5, Math.min(1.5, pitch + delta[1]));
  drawSkeleton();
});
new ResizeObserver(drawFrame).observe(byId("video-stage"));
new ResizeObserver(drawFrame).observe(skeleton);

window.addEventListener("DOMContentLoaded", async () => {
  try {
    project = await request("/api/project");
    initForm();
    const select = byId("video-select");
    for (const row of project.videos) element("option", row.title, select).value = row.video_id;
    if (!project.videos.length) throw new Error("videos.csv에 영상을 등록하세요.");
    const params = new URLSearchParams(location.search);
    const requested = params.get("video");
    const id = project.videos.some((row) => row.video_id === requested) ? requested : project.videos[0].video_id;
    showCoverage();
    await selectVideo(id, params.has("frame") ? Number(params.get("frame")) : undefined);
  } catch (error) {message(error.message, true);}
});
