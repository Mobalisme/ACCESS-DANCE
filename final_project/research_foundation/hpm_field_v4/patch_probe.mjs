// Real-image consistency probe on unmarked player crops. The target is a known
// injected translation of a texture patch, not an annotated joint position.
function rng(seed){
  let state=seed>>>0;return ()=>((state=(Math.imul(state,1664525)+1013904223)>>>0)/4294967296);
}
function features(a,b,x,y,u,v){
  const out=[];const stride=50;
  for(const radius of [1,3,5]){
    const p=[],q=[];let pMean=0,qMean=0;
    for(let j=-radius;j<=radius;j++)for(let i=-radius;i<=radius;i++){
      const aa=a[(y+j)*stride+x+i],bb=b[(v+j)*stride+u+i];p.push(aa);q.push(bb);pMean+=aa;qMean+=bb;
    }
    pMean/=p.length;qMean/=q.length;
    let l1=0,centered=0;
    for(let i=0;i<p.length;i++){l1+=Math.abs(p[i]-q[i]);centered+=Math.abs((p[i]-pMean)-(q[i]-qMean))}
    out.push(-l1/(32*p.length),-centered/(32*p.length));
  }
  return out;
}
function queries(crop,seed,count){
  const rand=rng(seed),int=n=>Math.floor(rand()*n),src=crop.pixels;
  const rows=[];
  for(let j=0;j<count;j++){
    const x=15+int(20),y=15+int(20),dx=int(7)-3,dy=int(7)-3;
    const gain=.55+rand()*.95,offset=int(75)-32,mask=int(2),radius=1+int(4);
    const target=new Uint8Array(2500),tint=int(256);
    for(let v=0;v<50;v++)for(let u=0;u<50;u++){
      const xx=u-dx,yy=v-dy;
      let sample=(xx>=0&&xx<50&&yy>=0&&yy<50)?gain*src[yy*50+xx]+offset:0;
      if(mask&&Math.abs(xx-x)<=radius&&Math.abs(yy-y)<=radius)sample=tint;
      target[v*50+u]=Math.max(0,Math.min(255,Math.round(sample+int(19)-9)));
    }
    const cand=[[0,0]];
    while(cand.length<8){let a=int(13)-6,b=int(13)-6;if(!cand.some(p=>p[0]===a&&p[1]===b))cand.push([a,b])}
    // Shuffle the correct site's index, including flat-patch ties.
    for(let i=7;i>0;i--){let k=int(i+1);[cand[i],cand[k]]=[cand[k],cand[i]]}
    rows.push({e:cand.map(([a,b])=>Math.hypot(a,b)),
      f:cand.map(([a,b])=>features(src,target,x,y,x+dx+a,y+dy+b))});
  }
  return rows;
}
function train(data){
  let w=Array(6).fill(0);
  for(let epoch=0;epoch<8;epoch++)for(const row of data){
    const scores=row.f.map(f=>f.reduce((s,x,i)=>s+x*w[i],0)),mx=Math.max(...scores);
    const exp=scores.map(s=>Math.exp(s-mx)),sum=exp.reduce((s,x)=>s+x);
    const right=row.e.indexOf(0);
    w=w.map((v,i)=>v+.035*(row.f[right][i]-row.f.reduce((z,f,k)=>z+exp[k]/sum*f[i],0)-.002*v));
  }
  return w;
}
function evaluate(rows,w){
  let err=0,ok=0;
  for(const row of rows){
    const scores=row.f.map(f=>f.reduce((s,x,i)=>s+x*w[i],0));const chosen=scores.indexOf(Math.max(...scores));
    err+=row.e[chosen];ok+=Number(row.e[chosen]===0);
  }
  return {count:rows.length,mean_displacement_error_px:err/rows.length,exact_candidate_rate:ok/rows.length};
}
function realProbe(crops,seed){
  const scenes=crops.map((c,i)=>({...c,rows:queries(c,seed+27011*i,120)}));
  const trainScenes=scenes.filter(c=>c.split==='train'),devScenes=scenes.filter(c=>c.split==='dev');
  const rows=group=>group.flatMap(c=>c.rows);
  const report={};
  for(const [group,subset] of Object.entries({ballet:trainScenes.filter(c=>c.clip.startsWith('ballet')),chelsie:trainScenes.filter(c=>c.clip.startsWith('chelsie')),both:trainScenes})){
    const budget=240;
    const training=Array.from({length:budget},(_,i)=>subset[i%subset.length].rows[Math.floor(i/subset.length)]);
    const weights=train(training);
    report[group]={training_queries:budget,weights,dev:evaluate(rows(devScenes),weights),
      by_clip:Object.fromEntries(devScenes.map(c=>[c.clip+'_'+c.tile,evaluate(c.rows,weights)]))};
  }
  return {seed,baseline_3x3_raw:evaluate(rows(devScenes),[1,0,0,0,0,0]),models:report};
}

import fs from 'node:fs';
const file=new URL('./runs/real_patch/crops.json',import.meta.url);
const crops=JSON.parse(fs.readFileSync(file,'utf8')).map(c=>({...c,pixels:Buffer.from(c.luma,'base64')}));
console.log(JSON.stringify([416,417,418].map(seed=>realProbe(crops,seed)),null,2));
