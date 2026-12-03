// Synthetic two-candidate experiment. Coordinates are native 64x64 pixels.
// Each scene renders a two-link arm and an appearance-matched distractor.
function random(seed) {
  let state=seed>>>0;
  return () => ((state=(Math.imul(1664525,state)+1013904223)>>>0)/4294967296);
}
function distance(a,b){return Math.hypot(a[0]-b[0],a[1]-b[1]);}
function scene(r,shift){
  const elbow=[25+10*r(),27+10*r()], angle=6.28*r();
  const point=(a,length)=>[Math.round(elbow[0]+length*Math.cos(a)),Math.round(elbow[1]+length*Math.sin(a))];
  const wrist=point(angle,14), fake=point(angle+1.2+2.5*r(),14);
  const pixels=new Uint8Array(64*64);
  const paint=(p,value,width)=>{
    for(let y=-width;y<=width;y++)for(let x=-width;x<=width;x++)
      if(x*x+y*y<=width*width)pixels[(Math.round(p[1])+y)*64+Math.round(p[0])+x]=value;
  };
  const limb=(start,end,v)=>{for(let t=0;t<=24;t++)paint(start.map((s,i)=>s+(end[i]-s)*t/24),v,1);};
  for(let i=0;i<pixels.length;i++)pixels[i]=Math.floor(35*r());
  limb([29,16],elbow,170);
  if(r()>(shift?.48:.22))limb(elbow,wrist,185);
  if(r()<(shift?.58:.24))limb(elbow,fake,185);
  paint(wrist,205,2);paint(fake,205,2);
  const anchor=r()<(shift?.52:.73)?wrist:fake;
  const track=r()<(shift?.55:.78)?wrist:fake;
  const jitter=(p,amount)=>p.map(v=>v+(r()-.5)*amount);
  const teacher=jitter(anchor,8), previous=jitter(track,7);
  const pts=[jitter(wrist,3),jitter(fake,3)];
  if(r()<.5)pts.reverse();
  const feats=pts.map(p=>{
    let support=0;
    for(let j=3;j<=9;j++){
      const x=Math.round(elbow[0]+(p[0]-elbow[0])*j/12);
      const y=Math.round(elbow[1]+(p[1]-elbow[1])*j/12);
      support+=pixels[y*64+x]/(7*255);
    }
    return [-distance(p,teacher)/16,-distance(p,previous)/16,support];
  });
  return {pts,feats,errors:pts.map(p=>distance(p,wrist)),wrist};
}
function fit(samples,rate,epochs){
  const weights=[0,0,0];
  for(let epoch=0;epoch<epochs;epoch++)for(const s of samples){
    const winner=Number(s.errors[1]<s.errors[0]);
    const gap=s.feats[winner].map((x,i)=>x-s.feats[1-winner][i]);
    const margin=weights.reduce((a,w,i)=>a+w*gap[i],0);
    const gradient=1/(1+Math.exp(Math.min(40,margin)));
    for(let i=0;i<3;i++)weights[i]+=rate*(gradient*gap[i]-.015*weights[i]);
  }
  return weights;
}
function evaluate(samples,weights,mode){
  let total=0,hit=0;
  for(const s of samples){
    const scores=s.feats.map(row=>row.reduce((a,x,i)=>a+x*weights[i],0));
    const choice=Number(scores[1]>scores[0]);
    hit+=Number(s.errors[choice]===Math.min(...s.errors));
    if(mode==="mean")total+=distance(s.pts[0].map((v,i)=>(v+s.pts[1][i])/2),s.wrist);
    else if(mode==="oracle")total+=Math.min(...s.errors);
    else total+=s.errors[choice];
  }
  return {mean_px:total/samples.length,nearest_rate:mode==="rank"?hit/samples.length:null};
}
function experiment(seed){
  const dataset=(offset,n,shift=false)=>{const r=random(seed+offset);return Array.from({length:n},()=>scene(r,shift));};
  const train=dataset(0,400),dev=dataset(32000,160),held=dataset(64000,240),shift=dataset(96000,240,true);
  const trials=[.003,.02,.08].map(lr=>{const weights=fit(train,lr,5);return {lr,weights,dev:evaluate(dev,weights,"rank")};});
  const best=trials.reduce((a,b)=>a.dev.mean_px<=b.dev.mean_px?a:b);
  const report=data=>Object.fromEntries([
    ["teacher",[1,0,0],"rank"],["mean",[0,0,0],"mean"],["oracle",[0,0,0],"oracle"],
    ["rgb_limb_only",[0,0,1],"rank"],["learned",best.weights,"rank"]].map(([name,w,m])=>[name,evaluate(data,w,m)]));
  return {seed,train:400,development:160,synthetic_holdout:240,stress:240,trials,selected:best,holdout:report(held),stress_test:report(shift)};
}

export {experiment};
