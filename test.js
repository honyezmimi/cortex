const {test}=require('node:test');
const assert=require('node:assert/strict');
const {parseCSV,train,metric,split,random,encode,infer}=require('./docs/core');
const get=name=>parseCSV(require('fs').readFileSync('docs/'+name+'.csv','utf8'));
const options={target:5,chosen:[0,1,2,3,4],cls:true};
const data=get('shipments');
test('separate partitions with no reused rows',()=>{
 const groups=split(data.rows,5,true,random(82));
 assert.deepEqual(groups.map(g=>g.length),[360,120,120]);
 assert.equal(new Set(groups.flat()).size,600);
});
test('unseen test features cannot change training or model selection',()=>{
 const original=train({...data,...options});
 const altered=structuredClone(data);
 for(const row of split(altered.rows,5,true,random(82))[2])row[1]='9999999';
 const revised=train({...altered,...options});
 for(const key of ['fields','model','board'])assert.deepEqual(revised[key],original[key]);
});
test('ID and exact copy of outcome are removed',()=>{
 const ds=structuredClone(data);ds.head[2]='copy';
 ds.rows.forEach(r=>r[2]=r[5]);
 assert.deepEqual(train({...ds,...options}).skipped,['shipment_id','copy']);
});
test('classification and regression metrics',()=>{
 assert.equal(metric([[1,1],[1,1],[0,1]],true),.5);
 assert.equal(metric([[5,4],[1,4]],false),2);
});
test('imputation and missing category handling',()=>{
 const f=[{j:0,centre:3,scale:2,fill:3},{j:1,levels:['A','B'],fill:'B'}];
 assert.deepEqual(encode(f,['','']),[0,0,1]);
 assert.deepEqual(encode(f,['5','Z']),[1,0,0]);
});
test('baseline and tree inference',()=>{
 assert.equal(infer({value:'A'},[],true),'A');
 assert.equal(infer({j:0,t:2,left:{value:1},right:{value:3}},[2],false),1);
});
test('samples select different winners',()=>{
 assert.equal(train({...data,...options}).board[0].name,'Random forest');
 assert.equal(train({...get('sales'),...options,cls:false}).board[0].name,'Nearest neighbours');
});
test('reject invalid target, header and small classes',()=>{
 assert.throws(()=>train({...data,...options,cls:false}));
 assert.throws(()=>parseCSV('a,a\n1,2'));
 assert.throws(()=>split([['a'],['b']],0,true,random(1)));
});
