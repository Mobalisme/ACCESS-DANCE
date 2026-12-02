"use strict";

(() => {
  const ui = Object.fromEntries(["joint-source","joint-side","joint-export","joint-summary",
    "joint-side-title","joint-detail","joint-trend","joint-xyz","manual-joint-fields"].map((id) => [id, byId(id)]));
  const manual = {
    hand_height:["손 높이",{low:"낮음",chest:"가슴",shoulder:"어깨",high:"높음"}],
    elbow_configuration:["팔꿈치 형태",{bent:"굽힘",semi_bent:"반굽힘",extended:"펴짐"}],
    elbow_position:["팔꿈치 위치",{close:"몸통 가까이",open:"바깥으로 열림"}],
    elbow_dynamics:["팔꿈치 변화",{flexing:"굽히는 중",extending:"펴는 중",holding:"유지 중"}],
    palm_direction:["손바닥 방향",{up:"위",down:"아래",inward:"안쪽",outward:"바깥쪽",unknown:"판독 불가"}],
    finger_state:["손가락 형태",{open:"펴짐",closed:"쥠",point:"가리킴",other:"기타",unknown:"판독 불가"}],
    wrist_form:["손목 형태",{neutral:"중립",flexed:"굽힘",extended:"펴짐",unknown:"판독 불가"}],
    joint_review:["세부 속성 상태",{review:"검토 필요",confirmed:"확인 완료"}],
  };
  const sideNames = {left:"왼팔", right:"오른팔"};
  const colors = {left:"#037964",right:"#3866a5"};
  let entry, data, activeVideo, pendingError;
  const value = (x, n=2) => Number.isFinite(x) ? x.toFixed(n) : "—";
  const vector = (x, n=2) => Array.isArray(x) && x.some(Number.isFinite) ? "["+x.map((v)=>value(v,n)).join(", ")+"]" : "—";

  window.addEventListener("access-dance:options", ({detail:options}) => {
    for (const [side, name] of Object.entries(sideNames)) {
      element("h3", name, ui["manual-joint-fields"]);
      const grid = element("div","",ui["manual-joint-fields"]);
      grid.className = "form-grid";
      for (const [key,[label, names]] of Object.entries(manual)) {
        const control = element("select","",element("label",label,grid));
        control.name = side + "_" + key;
        for (const item of options[control.name] || [""]) element("option",names[item] || "미지정",control).value=item;
      }
    }
  });
  window.addEventListener("access-dance:annotation", ({detail:row}) => {
    for (const select of ui["manual-joint-fields"].querySelectorAll("select")) select.value = row?.[select.name] || "";
  });

  async function load(video) {
    const id = video.video_id;
    activeVideo = id;
    data = null;
    pendingError = null;
    render();
    const suffix = "?video=" + encodeURIComponent(id);
    ui["joint-export"].href = "/export/joint_features.csv" + suffix;
    try {
      const result = await request("/api/joints" + suffix);
      if (activeVideo === id) data = result;
    } catch (error) {
      if (activeVideo === id) pendingError = "관절 수치를 열지 못했습니다. " + error.message;
    }
    render();
  }
  window.addEventListener("access-dance:frame", ({detail}) => {
    entry = detail;
    if (detail.video.video_id !== activeVideo) load(detail.video);
    else render();
  });
  ui["joint-side"].onchange = drawFrame;
  ui["joint-xyz"].parentElement.ontoggle = render;
  new ResizeObserver(render).observe(ui["joint-trend"]);

  function drawChart() {
    const {ctx,width,height} = canvasContext(ui["joint-trend"]);
    if (!entry || !data || !width || !height) return;
    const f = entry.current, first = Math.max(0,f-24), last = Math.min(entry.video.total_frames-1,f+24);
    const x = (i) => 42+(i-first)/Math.max(last-first,1)*(width-53);
    const y = (deg) => 8+(180-deg)/180*(height-26);
    ctx.font = '11px system-ui';
    ctx.lineWidth = 1;
    for (const tick of [0,45,90,135,180]) {
      ctx.strokeStyle = "#dce7e3";
      ctx.beginPath();
      ctx.moveTo(41,y(tick));
      ctx.lineTo(width-9,y(tick));
      ctx.stroke();
      ctx.fillStyle = "#4a6560";
      ctx.fillText(String(tick),8,y(tick)+4);
    }
    ctx.strokeStyle = "#a26727";
    ctx.beginPath();
    ctx.moveTo(x(f),8);
    ctx.lineTo(x(f),height-16);
    ctx.stroke();
    for (const side of Object.keys(sideNames)) {
      let connected = false;
      ctx.beginPath();
      ctx.strokeStyle = colors[side];
      ctx.lineWidth = side === ui["joint-side"].value ? 2.6 : 1.25;
      for (let i=first; i<=last; i++) {
        const angle = data[side].elbow_angle_deg[i];
        if (!Number.isFinite(angle)) {connected=false; continue;}
        if (connected && Number.isFinite(data[side].elbow_velocity_deg_s[i])) ctx.lineTo(x(i),y(angle));
        else ctx.moveTo(x(i),y(angle));
        connected=true;
      }
      ctx.stroke();
    }
    ctx.fillStyle = "#4a6560";
    ctx.fillText(String(first),42,height-3);
    ctx.textAlign = "right";
    ctx.fillText(String(last),width-9,height-3);
    ctx.textAlign = "left";
  }
  function render() {
    if (!entry) return;
    const { current:f, rows, pairedPose, rawPose } = entry;
    const from = pairedPose ? "V3 재추출 추정치" : rawPose ? "기존 A 원본 3D 추정치" : "저장 관절 없음";
    const active = rows.filter((row) => Number(row.start_frame)<=f && f<Number(row.end_frame));
    const recorded = active.map((r)=>labelFor(r.primary_action_id).action_name).join(" / ");
    ui["joint-source"].textContent = pendingError || (data ? from + " · " +
      (recorded ? "기록된 행동 " + recorded : "기록된 행동 없음") : "관절 수치 읽는 중");
    ui["joint-summary"].replaceChildren();
    ui["joint-detail"].replaceChildren();
    if (!data) {drawChart(); return;}
    for (const side of Object.keys(sideNames)) {
      const values=data[side];
      const item = element("article","",ui["joint-summary"]);
      const angle = values.elbow_angle_deg[f];
      element("strong",sideNames[side]+"  "+(Number.isFinite(angle) ? value(angle,1)+"°" : "결측"),item);
      const text = "펴짐 비율 "+value(values.extension_ratio[f],3)+" · 각속도 "+value(values.elbow_velocity_deg_s[f],1)+" °/s";
      element("p",text,item).className="muted";
    }
    const side = ui["joint-side"].value;
    const series=data[side], detail=ui["joint-detail"];
    ui["joint-side-title"].textContent=sideNames[side]+" · 어깨→팔꿈치→손목";
    const items=[
      ["2D 투영 각도",value(series.angle_2d_deg[f],1)+" °"],
      ["어깨–손목 거리",value(series.shoulder_wrist_m[f],3)+" m"],
      ["상완 / 전완 · 카메라 XYZ (m)", vector(series.upper_vector_m[f],3)+" / "+vector(series.forearm_vector_m[f],3)],
      ["상완 / 전완 · 몸통 단위 방향", vector(series.upper_unit_body[f])+" / "+vector(series.forearm_unit_body[f])],
      ["팔꿈치 / 손목 · 몸통 좌표 (어깨 너비)", vector(series.elbow_body_sw[f])+" / "+vector(series.wrist_body_sw[f])],
      ["팔꿈치–몸통축 (어깨 너비)",value(series.elbow_axis_distance_sw[f],3)],
      ["어깨 / 팔꿈치 / 손목 가시성", vector(series.visibility[f],2)],
    ];
    for (const [name,text] of items) {
      element("dt",name,detail);
      element("dd",text,detail);
    }
    if (ui["joint-xyz"].parentElement.open) renderCoordinates(series,f);
    drawChart();
  }
  function renderCoordinates(series,f) {
    const container=ui["joint-xyz"];
    container.replaceChildren();
    const table=element("table","",container);
    const header=element("tr","",element("thead","",table));
    for (const col of ["관절","2D XY (px)","표시된 3D (m)","기존 A 원본 (m)","기존 C 보정·평활 (m)"]) element("th",col,header);
    const body=element("tbody","",table);
    ["어깨","팔꿈치","손목"].forEach((name,j)=>{
      const row=element("tr","",body);
      element("td",name,row);
      for (const key of ["image_xy_px","xyz_m","course_raw_xyz_m","course_smoothed_xyz_m"]) {
        element("td",vector(series[key]?.[f]?.[j],key==="image_xy_px"?1:3),row);
      }
    });
  }
})();
