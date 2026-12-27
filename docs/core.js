'use strict';
// Strict CSV reader supports quoted commas and escaped quotes.
function parseCSV(text) {
  const lines = text.replace(/^\uFEFF/, '').trim().split(/\r?\n/);
  if (lines.length > 3001) throw Error('Limit the file to 3,000 events.');
  function fields(line) {
    const out = [];
    let m;
    const part = /(?:"((?:[^"]|"")*)"|([^",]*))(,|$)/y;
    do {
      m = part.exec(line);
      if (!m) throw Error('Check CSV quotes. Each event must fit on one line.');
      out.push((m[1] ?? m[2]).replaceAll('""','"').trim());
    } while (m[3]);
    return out;
  }
  const head=fields(lines.shift());
  if(head.length<2 || head.length>24 || head.some(h=>!h || h.length>64) || new Set(head).size!==head.length)
    throw Error('Provide 2–24 uniquely named columns with short headings.');
  const rows=lines.filter(s=>s.trim()).map((line,i)=>{
    const row=fields(line);
    if(row.length!==head.length || row.some(v=>v.length>120))throw Error('Check column count and length on row '+(i+2));
    return row;
  });
  if(rows.length<50)throw Error('Provide at least 50 labelled rows.');
  return {head,rows};
}
const unique=a=>[...new Set(a)];
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
const numeric=v=>v!=='' && Number.isFinite(+v) && Math.abs(+v)<=1e12;
function median(a){
  const b=[...a].sort((x,y)=>x-y);
  return (b[Math.floor(b.length/2)]+b[Math.floor((b.length-1)/2)])/2;
}
function random(seed){
  return ()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)/4294967296);
}
function split(rows,target,cls,rng){
  const groups=new Map(),parts=[[],[],[]];
  for(const row of rows){
    const key=cls?row[target]:0;
    if(!groups.has(key))groups.set(key,[]);
    groups.get(key).push(row);
  }
  if(cls && (groups.size<2||groups.size>10))throw Error('Classification needs 2–10 classes.');
  for(const a of groups.values()){
    if(a.length<5)throw Error('Each class needs at least five rows.');
    for(let i=a.length-1;i>0;i--){
      const j=Math.floor(rng()*(i+1)); [a[i],a[j]]=[a[j],a[i]];
    }
    const n=Math.round(a.length/5);
    parts[0].push(...a.slice(2*n));parts[1].push(...a.slice(n,2*n));parts[2].push(...a.slice(0,n));
  }
  return parts;
}
// Only training rows contribute to imputation, scaling and category vocabularies.
function schema(rows,head,target,chosen){
  const fields=[],skipped=[];
  head.forEach((name,j)=>{
    if(j===target||!chosen.includes(j))return;
    const vals=rows.map(r=>r[j]).filter(Boolean),levels=unique(vals);
    if(/(^|[_ -])(id|uuid|email|phone|name|timestamp)$/i.test(name) ||
       levels.length<2 || rows.every(r=>r[j]===r[target])){
      skipped.push(name);return;
    }
    if(vals.every(numeric)){
      const nums=vals.map(Number),centre=mean(nums);
      fields.push({name,j,fill:median(nums),centre,scale:Math.sqrt(mean(nums.map(v=>(v-centre)**2)))||1,
        min:Math.min(...nums),max:Math.max(...nums)});
    }else if(levels.length<=16){
      const fill=levels.reduce((a,b)=>vals.filter(v=>v===b).length>vals.filter(v=>v===a).length?b:a);
      fields.push({name,j,levels,fill});
    }else skipped.push(name);
  });
  if(!fields.length)throw Error('No usable inputs. Check IDs, constant values and long text.');
  if(fields.reduce((n,f)=>n+(f.levels?.length||1),0)>80)throw Error('Choose fewer columns to stay below 81 encoded features.');
  return {fields,skipped};
}
function encode(fields,row){
  return fields.flatMap(f=>{
    const value=row[f.j]===''||row[f.j]==null?f.fill:row[f.j];
    if(f.levels)return f.levels.map(level=>Number(level===String(value)));
    if(!numeric(value))throw Error('Expected a numeric value for '+f.name);
    return [(Number(value)-f.centre)/f.scale];
  });
}
function mode(values){
  const counts=new Map();
  for(const v of values)counts.set(v,(counts.get(v)||0)+1);
  return [...counts].sort((a,b)=>b[1]-a[1])[0][0];
}
function loss(rows,cls){
  if(cls){
    const counts=new Map();
    for(const {y} of rows)counts.set(y,(counts.get(y)||0)+1);
    return rows.length-[...counts.values()].reduce((s,n)=>s+n*n,0)/rows.length;
  }
  const centre=mean(rows.map(r=>r.y));
  return rows.reduce((s,r)=>s+(r.y-centre)**2,0);
}
// Greedy CART with quantile candidate splits, depth cap and minimum leaf size.
function tree(rows,depth,cls,rng){
  const ys=rows.map(r=>r.y);
  const leaf={value:cls?mode(ys):mean(ys)};
  if(!depth || rows.length<10 || new Set(ys).size===1)return leaf;
  let best=loss(rows,cls),cut;
  const dims=rows[0].x.map((_,i)=>i);
  if(rng){
    for(let i=dims.length-1;i>0;i--){
      const j=Math.floor(rng()*(i+1));[dims[i],dims[j]]=[dims[j],dims[i]];
    }
    dims.length=Math.ceil(Math.sqrt(dims.length));
  }
  for(const j of dims){
    const values=unique(rows.map(r=>r.x[j])).sort((a,b)=>a-b);
    const size=Math.min(10,values.length-1);
    for(let i=1;i<=size;i++){
      const k=Math.floor(i*values.length/(size+1)),t=(values[k-1]+values[k])/2;
      const left=[],right=[];
      for(const r of rows)(r.x[j]<=t?left:right).push(r);
      if(Math.min(left.length,right.length)<4)continue;
      const score=loss(left,cls)+loss(right,cls);
      if(score<best){best=score;cut={j,t,left,right}}
    }
  }
  if(!cut)return leaf;
  return {j:cut.j,t:cut.t,left:tree(cut.left,depth-1,cls,rng),right:tree(cut.right,depth-1,cls,rng)};
}
function infer(m,x,cls){
  if(m.rows){
    const nearest=m.rows.map(r=>[r.x.reduce((s,v,i)=>s+(v-x[i])**2,0),r.y])
      .sort((a,b)=>a[0]-b[0]).slice(0,7).map(pair=>pair[1]);
    return cls?mode(nearest):mean(nearest);
  }
  if(m.forest){
    const votes=m.forest.map(t=>infer(t,x,cls));
    return cls?mode(votes):mean(votes);
  }
  while(m.left)m=x[m.j]<=m.t?m.left:m.right;
  return m.value;
}
function metric(pairs,cls){
  if(!cls)return mean(pairs.map(([a,b])=>Math.abs(a-b)));
  return mean(unique(pairs.map(p=>p[0])).map(y=>{
    const subset=pairs.filter(p=>p[0]===y);
    return subset.filter(p=>p[1]===y).length/subset.length;
  }));
}
function train({head,rows,target,cls,chosen}){
  const clean=rows.filter(r=>r[target]!=='');
  if(clean.length<50 || unique(clean.map(r=>r[target])).length<2)throw Error('Choose a target with 50 labelled rows and multiple values.');
  if(!cls && !clean.every(r=>numeric(r[target])))throw Error('Regression requires a numeric target.');
  const rng=random(82),[fit,validation,test]=split(clean,target,cls,rng);
  const {fields,skipped}=schema(fit,head,target,chosen);
  const samples=fit.map(r=>({x:encode(fields,r),y:cls?r[target]:+r[target]}));
  const ys=samples.map(r=>r.y);
  const candidates=[
    ['Constant baseline',{value:cls?mode(ys):median(ys)}],
    ['Decision tree',tree(samples,5,cls)],
    ['Nearest neighbours',{rows:samples}],
    ['Random forest',{forest:Array.from({length:21},()=>tree(samples.map(()=>samples[Math.floor(rng()*samples.length)]),8,cls,rng))}]
  ];
  function evaluate(model,part){
    return part.map(r=>[cls?r[target]:+r[target],infer(model,encode(fields,r),cls)]);
  }
  const board=candidates.map(([name,m],i)=>({name,i,score:metric(evaluate(m,validation),cls)}))
    .sort((a,b)=>cls?b.score-a.score:a.score-b.score);
  const model=candidates[board[0].i][1];
  const pairs=evaluate(model,test);
  const score=metric(pairs,cls);
  // Disrupt one column at a time without changing the selected model.
  const importance=fields.map(f=>{
    const permuted=test.map(r=>r[f.j]);
    for(let i=test.length-1;i>0;i--){
      const j=Math.floor(rng()*(i+1));[permuted[i],permuted[j]]=[permuted[j],permuted[i]];
    }
    const changed=test.map((r,i)=>{const copy=r.slice();copy[f.j]=permuted[i];return copy});
    return {name:f.name,delta:(score-metric(evaluate(model,changed),cls))*(cls?1:-1)};
  }).sort((a,b)=>b.delta-a.delta);
  return {model,fields,skipped,target:head[target],cls,board,score,pairs,importance,
    sizes:[fit.length,validation.length,test.length],dropped:rows.length-clean.length};
}
if(typeof module!=='undefined')module.exports={parseCSV,train,infer,encode,metric,split,random};
