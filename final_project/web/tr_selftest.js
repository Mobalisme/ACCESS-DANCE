// Self-test of HPM-Translate V0.1 (the block inside index.html).  Run:  node tr_selftest.js
// It reads the translation code straight out of index.html (one source of truth), feeds it a synthetic standing dance
// (0-4 s side steps, 4-6 s bounce, 6-8 s one full turn, 8-10 s kicks L@8.5 R@9.5, 10-12 s squat; arms wave throughout)
// and checks that each rule answers the way the design says.  These are consistency checks of the rules,
// NOT a measurement of how good the seated choreography is (that needs seated / wheelchair dancers).
const fs=require("fs"), path=require("path");
const html=fs.readFileSync(path.join(__dirname,"index.html"),"utf8");
const a=html.indexOf("// ================= HPM-Translate V0.1"), b=html.indexOf("const TRC = ");
if(a<0||b<0||b<a){ console.error("translation block not found in index.html"); process.exit(2); }
const T=new Function(html.slice(a,b)+"\nreturn {trTranslate, TR_RULES, TR_VERSION, TRJ};")();
const J=T.TRJ;
function synth(opts={}){
  const sw=0.36, fps=30, n=12*fps+1, frames=[];
  const rotY=(v,a)=>{const c=Math.cos(a),s=Math.sin(a);return [v[0]*c+v[2]*s, v[1], -v[0]*s+v[2]*c];};
  for(let i=0;i<n;i++){ const t=i/fps; const p=new Array(17);
    const hipW=0.13, legL=0.86, torso=0.52;
    let sway=0, depth=0, yaw=0, liftL=0, liftR=0, lean=0;
    if(t<4) sway=0.4*sw*Math.sin(2*Math.PI*0.5*t);
    if(t>=4&&t<6) depth=0.04*(1-Math.cos(2*Math.PI*2*(t-4)));
    if(t>=6&&t<8) yaw=2*Math.PI*(t-6)/2; if(t>=8) yaw=2*Math.PI;
    const g=(t0)=>Math.exp(-(((t-t0)/0.12)**2));
    if(t>=8&&t<10){ liftL=0.45*g(8.5); liftR=0.45*g(9.5); }
    if(t>=10) depth=0.3*Math.sin(Math.PI*(t-10)/2)**2;
    const pelY=0; // pelvis is the origin; feet move relative to it
    const footY=-(legL*(1-depth));
    // feet: fixed on the floor while the pelvis sways -> feet shift opposite in pelvis coordinates
    const fl=[hipW - sway, footY + liftL, 0.02 + liftL*0.8], fr=[-hipW - sway, footY + liftR, 0.02 + liftR*0.8];
    const kl=[hipW - sway*0.5, footY*0.5 + liftL*0.6, 0.12*depth*3 + liftL*0.9], kr=[-hipW - sway*0.5, footY*0.5 + liftR*0.6, 0.12*depth*3 + liftR*0.9];
    const lh=[hipW,0,0], rh=[-hipW,0,0];
    const neck=[0.02*Math.sin(t), torso, 0];
    const ls=[neck[0]+sw/2, neck[1], 0], rs=[neck[0]-sw/2, neck[1], 0];
    const aL=(40+50*Math.sin(2*Math.PI*0.7*t))*Math.PI/180, aR=(60+40*Math.sin(2*Math.PI*0.7*t+1))*Math.PI/180;
    const le=[ls[0]+0.28*Math.sin(aL), ls[1]-0.28*Math.cos(aL), 0.03], lw=[le[0]+0.26*Math.sin(aL+0.5), le[1]-0.26*Math.cos(aL+0.5), 0.10];
    const re=[rs[0]-0.28*Math.sin(aR), rs[1]-0.28*Math.cos(aR), 0.03], rw=[re[0]-0.26*Math.sin(aR+0.4), re[1]-0.26*Math.cos(aR+0.4), 0.10];
    const head=[neck[0], neck[1]+0.2, 0.02];
    const raw={[J.nose]:[head[0],head[1],head[2]+0.09],[J.leye]:[head[0]+0.03,head[1]+0.03,head[2]+0.08],[J.reye]:[head[0]-0.03,head[1]+0.03,head[2]+0.08],[J.lear]:[head[0]+0.07,head[1],head[2]],[J.rear]:[head[0]-0.07,head[1],head[2]],
      [J.lsh]:ls,[J.rsh]:rs,[J.lel]:le,[J.rel]:re,[J.lwr]:lw,[J.rwr]:rw,[J.lhip]:lh,[J.rhip]:rh,[J.lkn]:kl,[J.rkn]:kr,[J.lan]:fl,[J.ran]:fr};
    for(let j=0;j<17;j++) p[j]=rotY(raw[j], yaw).map(v=>+v.toFixed(4));
    if(opts.noLegs){ for(const j of [11,12,13,14,15,16]) p[j]=null; }
    frames.push({t:+t.toFixed(4), p, c:new Array(17).fill(0.99)});
  }
  return {format:"access-dance-web-clip/0.1", posture:"standing", joints:Object.keys(J), frames, sw, duration:12, fps, offset:0};
}

const D=180/Math.PI, sub=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]], mid=(a,b)=>[(a[0]+b[0])/2,(a[1]+b[1])/2,(a[2]+b[2])/2];
const at=(o,t)=>o.frames.reduce((x,f)=>Math.abs(f.t-t)<Math.abs(x.t-t)?f:x);
const trunk=(o,t)=>{ const p=at(o,t).p, nk=mid(p[J.lsh],p[J.rsh]), s=sub(p[J.lsh],p[J.rsh]), e=sub(p[J.lear],p[J.rear]);
  return {roll:Math.atan2(nk[0],nk[1])*D, pitch:Math.atan2(nk[2],nk[1])*D, twist:Math.atan2(-s[2],s[0])*D, head:Math.atan2(-e[2],e[0])*D, neckY:nk[1], chair:at(o,t).chair}; };
const segAt=(o,t)=>o.translation.segments.find(s=>t>=s.t0&&t<=s.t1)||{};
let fail=0; const ok=(name,cond,info)=>{ console.log((cond?"  ok   ":"  FAIL ")+name+(info?"  ["+info+"]":"")); if(!cond) fail++; };
console.log(T.TR_VERSION);
let o=T.trTranslate(synth(),{}), tr=o.translation;
const src0=synth(); ok("output is a seated clip with the same number of frames and the same times", o.posture==="seated" && o.frames.length===src0.frames.length && o.frames.every((f,i)=>f.t===src0.frames[i].t));
ok("side step to the left -> trunk leans left", trunk(o,0.5).roll>8, "roll "+trunk(o,0.5).roll.toFixed(1)+" deg");
ok("side step to the right -> trunk leans right", trunk(o,1.5).roll<-8, "roll "+trunk(o,1.5).roll.toFixed(1)+" deg");
ok("squat -> trunk leans forward", trunk(o,11).pitch>10, "pitch "+trunk(o,11).pitch.toFixed(1)+" deg");
ok("full turn -> trunk twists one way, then the other, within the limit", trunk(o,6.5).twist>15 && trunk(o,7.5).twist<-15 && Math.abs(trunk(o,6.5).twist)<=tr.limits_deg.twist+0.6, trunk(o,6.5).twist.toFixed(1)+" / "+trunk(o,7.5).twist.toFixed(1));
ok("kicks found on the right beats and sides", tr.accents.length===2 && Math.abs(tr.accents[0].t-8.5)<0.12 && tr.accents[0].side==="L" && Math.abs(tr.accents[1].t-9.5)<0.12 && tr.accents[1].side==="R", JSON.stringify(tr.accents.map(x=>[x.t,x.kind,x.side])));
ok("kick moments are marked 'replace'", segAt(o,8.5).decision==="replace" && segAt(o,9.5).decision==="replace");
ok("arm shape untouched (elbow angle change < 0.5 deg)", tr.stats.elbow_angle_change_deg_mean<0.5, tr.stats.elbow_angle_change_deg_mean+" deg");
ok("trunk stays inside the personal range", o.frames.every(f=>{ const p=f.p, nk=mid(p[J.lsh],p[J.rsh]); return Math.abs(Math.atan2(nk[0],nk[1])*D)<=tr.limits_deg.roll+0.6 && Math.atan2(nk[2],nk[1])*D<=tr.limits_deg.pitch_forward+0.6; }));
let o2=T.trTranslate(synth(),{trunkRange:0.2});
ok("small trunk range: lean is smaller, the head carries the turn", Math.abs(trunk(o2,0.5).roll)<6 && Math.abs(trunk(o2,6.5).twist)<9 && trunk(o2,6.5).head>20, "roll "+trunk(o2,0.5).roll.toFixed(1)+", twist "+trunk(o2,6.5).twist.toFixed(1)+", head "+trunk(o2,6.5).head.toFixed(1));
let o3=T.trTranslate(synth(),{wheelchair:true});
ok("wheelchair option: the chair makes the full turn (limited to 140 deg/s, so it arrives a little late)", Math.abs(at(o3,9.2).chair-360)<5 && segAt(o3,7).kind==="chair" && at(o3,8.0).chair<300, "chair "+at(o3,8.0).chair+" deg at 8.0 s, "+at(o3,9.2).chair+" deg at 9.2 s");
let o4=T.trTranslate(synth(),{armLimit:true});
ok("arm-height limit: some moments marked 'modify'", o4.translation.stats.share.modify>0, "share "+o4.translation.stats.share.modify);
let o5=T.trTranslate(synth({noLegs:true}),{});
ok("legs not visible: nothing is invented, upper body kept", o5.translation.stats.share.keep===1 && o5.translation.source.has_lower_body===false);
const hop=synth(); for(const f of hop.frames){ let y=0.55; for(const tj of [2,3]){ const d=(f.t-tj)/0.12; y-=0.05*Math.exp(-d*d); } f.r=[0.5,+y.toFixed(4),0.2]; }
let o6=T.trTranslate(hop,{}), jumps=o6.translation.accents.filter(x=>x.kind==="jump");
ok("two hops in the picture -> two jump accents", jumps.length===2 && Math.abs(jumps[0].t-2)<0.1 && Math.abs(jumps[1].t-3)<0.1, JSON.stringify(jumps.map(x=>x.t)));
const pan=synth(); for(const f of pan.frames) f.r=[0.5,+(0.55+0.05*Math.sin(2*Math.PI*0.2*f.t)).toFixed(4),0.2];
ok("slow camera drift is not a jump", T.trTranslate(pan,{}).translation.accents.filter(x=>x.kind==="jump").length===0);
console.log("shares:", JSON.stringify(tr.stats.share), "| segments:", tr.segments.map(s=>s.t0+"-"+s.t1+" "+s.decision+"/"+s.kind).join(" | "));
console.log(fail? fail+" check(s) FAILED" : "all checks passed"); process.exit(fail?1:0);
