importScripts('core.js');
onmessage=e=>{
  try{postMessage({result:train(e.data)})}
  catch(err){postMessage({error:err.message})}
};
