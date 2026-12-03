// Independent numerical check of the relative rotation method.
function check(seed,scenario) {
  let state=seed>>>0;
  const random=()=>((state=(Math.imul(state,1664525)+1013904223)>>>0)/4294967296);
  const norm=p=>Math.hypot(...p),sub=(a,b)=>a.map((x,i)=>x-b[i]),add=(a,b)=>a.map((x,i)=>x+b[i]);
  const rot=(p,a)=>[Math.cos(a)*p[0]-Math.sin(a)*p[1],Math.sin(a)*p[0]+Math.cos(a)*p[1]];
  function fit(rows,robust){
    let weights=rows.map(r=>r[2]);
    let result;
    for(let i=0;i<(robust?4:1);i++){
      const sum=weights.reduce((a,b)=>a+b);
      const average=col=>[0,1].map(dim=>rows.reduce((a,r,k)=>a+weights[k]*r[col][dim]/sum,0));
      const a=average(0),b=average(1);
      let dot=0,cross=0;
      rows.forEach(([src,dst],j)=>{
        const [x,y]=sub(src,a),[u,v]=sub(dst,b);
        dot+=weights[j]*(x*u+y*v);cross+=weights[j]*(x*v-y*u);
      });
      const angle=Math.atan2(cross,dot),shift=sub(b,rot(a,angle));
      const gaps=rows.map(([x,y])=>norm(sub(add(rot(x,angle),shift),y)));
      weights=gaps.map((gap,j)=>rows[j][2]*Math.min(1,2/Math.max(1e-6,gap)));
      result={angle,shift,residual:gaps.slice().sort((a,b)=>a-b)[Math.floor(gaps.length/2)]};
    }
    return result;
  }
  const errors={robust:[],ordinary:[],centroid:[]};
  let robustFalse=0,ordinaryFalse=0;
  const total=300;
  for(let frame=0;frame<total;frame++){
    const prior=[50+25*random(),48+26*random()],truth=add(prior,[(random()-.5)*18,(random()-.5)*18]);
    const base=(random()-.5)*.65,relative=scenario==='static'?.012:(.2+.65*random())*(random()<.5?-1:1);
    const dirs=2*Math.PI*random(), limb=[0,1].map(group=>{
      const points=[];
      for(let i=0;i<23;i++){
        const src=add(prior,rot([8+20*random(),(random()-.5)*10],dirs+group*1.75));
        let dst=add(truth,rot(sub(src,prior),base+group*relative));
        dst=add(dst,[(random()-.5)*1.1,(random()-.5)*1.1]);
        const outlier=scenario==='outliers'&&random()<.25;
        if(outlier)dst=add(dst,[(random()-.5)*28,(random()-.5)*28]);
        points.push([src,dst,1]);
      }
      return points;
    });
    const center=[0,1].map(i=>limb.flat().reduce((acc,row)=>acc+row[1][i],0)/46);
    errors.centroid.push(norm(sub(center,truth)));
    for(const robust of [true,false]){
      const a=fit(limb[0],robust),b=fit(limb[1],robust);
      const turn=Math.atan2(Math.sin(a.angle-b.angle),Math.cos(a.angle-b.angle));
      if(Math.abs(turn)<.12||Math.max(a.residual,b.residual)>3)continue;
      const p=Math.cos(a.angle)-Math.cos(b.angle),q=Math.sin(a.angle)-Math.sin(b.angle);
      const [x,y]=sub(b.shift,a.shift);
      const before=[(p*x+q*y)/(p*p+q*q),(-q*x+p*y)/(p*p+q*q)];
      const candidate=add(rot(before,a.angle),a.shift);
      if(candidate.some(c=>c<0||c>=128))continue;
      errors[robust?'robust':'ordinary'].push(norm(sub(candidate,truth)));
      if(scenario==='static'){if(robust)robustFalse++;else ordinaryFalse++}
    }
  }
  const summary=xs=>({coverage:xs.length/total,mean_px:xs.length?xs.reduce((a,b)=>a+b)/xs.length:null});
  return {seed,scenario,total,robustFalse,ordinaryFalse,
    ...Object.fromEntries(Object.entries(errors).map(([kind,values])=>[kind,summary(values)]))};
}

const results=[416,417,418].flatMap(seed=>['clean','outliers','static'].map(scenario=>check(seed,scenario)));
console.log(JSON.stringify(results,null,2));
