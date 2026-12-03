// Counterexample for candidate selection with identical generated candidates.
function test(seed){
  let state=seed>>>0;
  const draw=()=>((state=(Math.imul(1664525,state)+1013904223)>>>0)/4294967296);
  const distance=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
  function sample(wrongCluster){
    const truth=[36+40*draw(),36+40*draw()],theta=2*Math.PI*draw();
    const fake=[truth[0]+26*Math.cos(theta),truth[1]+26*Math.sin(theta)];
    let cloud=[];
    for(const [center,count] of [[truth,wrongCluster?3:8],[fake,wrongCluster?8:3]]){
      for(let i=0;i<count;i++)
        cloud.push({xy:center.map(v=>v+5*(draw()-.5)),score:-.4-.8*draw()+(i===0&&center===fake?.95:0)});
    }
    for(let i=0;i<5;i++)cloud.push({xy:[10+108*draw(),10+108*draw()],score:-1.2-draw()});
    const masses=cloud.map(c=>cloud.reduce((sum,d)=>sum+Math.exp(d.score-.55)*
      Math.exp(-Math.pow(distance(c.xy,d.xy),2)/72),0));
    return {truth,cloud,masses};
  }
  const dev=Array.from({length:300},()=>sample(draw()<.25));
  const regular=Array.from({length:400},()=>sample(draw()<.25));
  const shifted=Array.from({length:400},()=>sample(draw()<.82));
  function evaluate(rows,weight){
    let error=0,oracle=0,gap=0,good=0,chosen=0;
    for(const {truth,cloud,masses} of rows){
      const scores=cloud.map((c,i)=>c.score+weight*masses[i]);
      const pick=scores.indexOf(Math.max(...scores));
      const original=cloud.map(c=>c.score);
      const tScaled=original.map(s=>s/.1);
      if(original.indexOf(Math.max(...original))!==tScaled.indexOf(Math.max(...tScaled)))
        throw Error("Temperature changed argmax");
      const best=Math.min(...cloud.map(c=>distance(c.xy,truth)));
      const selected=distance(cloud[pick].xy,truth);
      if(selected+1e-9<best)throw Error("Selector exceeded its fixed-candidate oracle");
      error+=selected;oracle+=best;gap+=selected-best;
      if(best<=4){good++;chosen+=Number(selected<=4)}
    }
    return {mean_px:error/rows.length,oracle_px:oracle/rows.length,selection_regret_px:gap/rows.length,
            selected_if_candidate_within4:chosen/good};
  }
  const trials=[0,.15,.3,.6,1.2].map(weight=>({weight,...evaluate(dev,weight)}));
  const best=trials.reduce((a,b)=>a.mean_px<=b.mean_px?a:b);
  return {seed,trials,chosen_weight:best.weight,
    regular:{baseline:evaluate(regular,0),selected:evaluate(regular,best.weight)},
    shifted:{baseline:evaluate(shifted,0),selected:evaluate(shifted,best.weight)}};
}

console.log(JSON.stringify([416,417,418].map(test),null,2));
