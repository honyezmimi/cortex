'use strict';
const $=id=>document.getElementById(id);
const el=(tag,text,cls='')=>{
  const n=document.createElement(tag);
  n.textContent=text;n.className=cls;
  return n;
};
const pretty=s=>s.replaceAll('_',' ');
const format=(x,cls)=>cls?(x*100).toFixed(1)+'%':Number(x.toFixed(3)).toString();
let data,result,worker,request=0,monitorRequest=0;
function table(id,rows){
  const t=$(id);t.replaceChildren();
  rows.forEach((r,i)=>{
    const tr=el('tr','');
    for(const v of r)tr.append(el(i?'td':'th',v));
    t.append(tr);
  });
}
function clearRun(){
  worker?.terminate();worker=null;result=null;monitorRequest++;
  $('results').hidden=true;$('empty').hidden=false;$('state').textContent='';
  $('monitor').value='';$('drift').textContent='';$('train').disabled=!data;
}
function targetChanged(){
  clearRun();
  const idx=Number($('target').value);
  const v=data.rows.map(r=>r[idx]).filter(Boolean);
  $('task').value=v.every(numeric)&&unique(v).length>10?'reg':'cls';
  $('features').replaceChildren();
  data.head.forEach((name,j)=>{
    if(j===idx)return;
    const label=el('label',''),box=el('input','');
    box.type='checkbox';box.value=j;box.checked=!/(^|[_ -])(id|uuid|phone|email|name|timestamp)$/i.test(name);
    box.onchange=clearRun;
    label.append(box,' '+name);$('features').append(label);
  });
}
function useData(text,name){
  if(text.length>3000000)throw Error('Maximum CSV size is 3 MB.');
  data=parseCSV(text);request++;
  $('dataset').textContent=name;
  const missing=data.rows.reduce((n,row)=>n+row.filter(x=>x==='').length,0);
  $('profile').textContent=data.rows.length+' rows · '+data.head.length+' columns · '+missing+' empty cells';
  $('target').replaceChildren();
  data.head.forEach((h,i)=>$('target').add(new Option(h,i)));
  $('target').selectedIndex=data.head.length-1;
  for(const id of ['shipments','sales'])$(id).classList.toggle('active',$(id).textContent===name);
  table('preview',[data.head,...data.rows.slice(0,5)]);
  targetChanged();$('importer').close();$('paste').value='';$('file').value='';
}
async function example(id){
  const ticket=++request;
  try{
    const r=await fetch(id+'.csv');
    if(!r.ok)throw Error('Sample unavailable.');
    const text=await r.text();
    if(ticket!==request)return;
    useData(text,$(id).textContent);
    run();
  }catch(e){$('state').textContent=e.message}
}
function run(){
  clearRun();
  $('train').disabled=true;$('state').className='';
  $('state').textContent='Training models on this device…';
  const job=new Worker('worker.js');worker=job;
  const fail=msg=>{clearRun();$('state').className='error';$('state').textContent=msg};
  job.onerror=()=>fail('Training failed. Check that the site is served over HTTP.');
  job.onmessage=e=>{
    if(job!==worker)return;
    if(e.data.error)return fail(e.data.error);
    job.terminate();worker=null;result=e.data.result;
    $('train').disabled=false;$('state').textContent='Complete · '+result.dropped+' unlabelled rows excluded.';
    render();
  };
  job.postMessage({...data,target:+$('target').value,cls:$('task').value==='cls',
    chosen:Array.from($('features').querySelectorAll(':checked'),box=>+box.value)});
}
function bar(id,label,value,width,best){
  const pair=el('div','','pair'),track=el('div','','track'),fill=el('div','',best?'fill best':'fill');
  pair.append(el('span',label),el('b',value));
  fill.style.width=Math.min(100,Math.max(0,width*100))+'%';
  track.append(fill);$(id).append(pair,track);
}
function render(){
  $('empty').hidden=true;$('results').hidden=false;
  const {cls,board,fields,importance,skipped,sizes,score,pairs,target}=result;
  $('winner').textContent=board[0].name;
  $('outcome').textContent=(cls?'Classification':'Regression')+' · '+pretty(target);
  $('score').textContent=format(score,cls);
  $('metric').textContent=cls?'Test balanced accuracy':'Test mean absolute error';
  $('direction').textContent=cls?'Validation balanced accuracy · Higher wins':'Validation mean absolute error · Lower wins';
  $('sizes').textContent=sizes[0]+' training · '+sizes[1]+' validation · '+sizes[2]+' test';
  $('board').replaceChildren();
  board.forEach((b,i)=>bar('board',b.name,format(b.score,cls),cls?b.score:b.score/(board.at(-1).score||1),!i));
  $('importance').replaceChildren();
  $('method').textContent='Change in test performance after shuffling one column. Larger positive values mean greater reliance. This does not establish cause.';
  const max=Math.max(...importance.map(f=>Math.abs(f.delta)))||1;
  for(const f of importance)bar('importance',pretty(f.name),cls?(f.delta*100).toFixed(1)+' pp':format(f.delta,false),Math.abs(f.delta)/max,f.delta>0);
  $('excluded').textContent='Inputs used · '+fields.length+(skipped.length?' · Automatically skipped '+skipped.join(', '):'');
  const wrong=cls?pairs.filter(([a,b])=>a!==b):[...pairs].sort((a,b)=>Math.abs(b[0]-b[1])-Math.abs(a[0]-a[1]));
  $('errorTitle').textContent=cls?'Inspect '+wrong.length+' test mistakes':'Inspect largest test errors';
  table('mistakes',[['Actual','Prediction',...(cls?[]:['Absolute error'])],...wrong.map(([a,b])=>cls?[a,b]:[a,format(b,false),format(Math.abs(a-b),false)])]);
  $('inputs').replaceChildren();
  for(const f of fields){
    const label=el('label',pretty(f.name)),input=el(f.levels?'select':'input','');
    if(f.levels)for(const v of f.levels)input.add(new Option(v,v));
    else{input.type='number';input.step='any'}
    input.value=f.fill;input.id='v'+f.j;input.oninput=predict;
    label.append(input);$('inputs').append(label);
  }
  predict();
}
function predict(){
  const row=[];
  let outside=false;
  const answer=$('answer');
  for(const f of result.fields){
    const v=$('v'+f.j).value;
    if(!f.levels&&!numeric(v)){answer.textContent='Enter a valid number';return}
    if(!f.levels&&(+v<f.min||+v>f.max))outside=true;
    row[f.j]=v;
  }
  const value=infer(result.model,encode(result.fields,row),result.cls);
  answer.replaceChildren(el('small',outside?'Outside training range':'Model prediction'),result.cls?String(value):format(value,false));
}
function save(model){
  const record={...result};
  if(!model)delete record.model;
  else if(record.model.rows&&!confirm('Nearest neighbours exports encoded training examples and labels. Only save this file privately. Continue?'))return;
  const link=el('a','');
  link.href=URL.createObjectURL(new Blob([JSON.stringify(record,null,2)],{type:'application/json'}));
  link.download=model?'cortex-model.json':'cortex-evaluation.json';link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
}
async function read(file){
  if(!file||file.size>3000000)throw Error('Choose a CSV up to 3 MB.');
  return file.text();
}
$('monitor').onchange=async()=>{
  const ticket=++monitorRequest;
  try{
    const text=await read($('monitor').files[0]);
    if(ticket!==monitorRequest)return;
    const fresh=parseCSV(text);
    if(JSON.stringify(fresh.head)!==JSON.stringify(data.head))throw Error('Match the original headings and column order.');
    const target=data.head.indexOf(result.target);
    const pairs=fresh.rows.filter(r=>r[target]!=='').map(r=>{
      if(!result.cls&&!numeric(r[target]))throw Error('Invalid numeric outcome.');
      return [result.cls?r[target]:+r[target],infer(result.model,encode(result.fields,r),result.cls)];
    });
    if(pairs.length<50)throw Error('Provide at least 50 labelled examples.');
    if(result.cls&&result.pairs.some(([y])=>!pairs.some(([v])=>v===y)))throw Error('Include every original class for a fair comparison.');
    const score=metric(pairs,result.cls);
    $('drift').textContent=pairs.length+' labelled rows · Test '+format(result.score,result.cls)+' → New '+format(score,result.cls)+
      '. '+((result.cls?score<result.score:score>result.score)?'Performance fell. Review the data before retraining.':'No decline measured on this batch.');
  }catch(e){if(ticket===monitorRequest)$('drift').textContent=e.message}
};
$('target').onchange=targetChanged;$('task').onchange=clearRun;
$('train').onclick=run;$('inputs').onsubmit=e=>e.preventDefault();
$('shipments').onclick=()=>example('shipments');$('sales').onclick=()=>example('sales');
$('export').onclick=()=>save(true);$('report').onclick=()=>save(false);
$('open').onclick=()=>{$('warning').textContent='';$('importer').showModal()};
$('file').onchange=async()=>{try{useData(await read($('file').files[0]),'Imported CSV')}catch(e){$('warning').textContent=e.message}};
$('load').onclick=()=>{try{useData($('paste').value,'Imported CSV')}catch(e){$('warning').textContent=e.message}};
example('shipments');
