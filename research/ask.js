// Rule grammar: [intent] [game/session] [model] [accuracy scope].
// A follow-up can inherit the previous game, or the intent for a bare model.
function understand(input,previous={},inferred){
 const explicit=drawDate(input);
 const follow=/\b(what about|how about|same date|that (day|draw|date)|same (draw|date)|each model|how did|how well|compare them)\b/i.test(input);
 const dateKey=explicit||(!/\b(latest|next|current)\b/i.test(input)&&(follow||/^(?:and )?(?:mlp|transformer|lstm|dynamic|night|day)\??$/i.test(input))?previous.dateKey:null);
 const q=input.toLowerCase().replace(/[-_]/g,' ').replace(/\b(that|same) day\b/g,'that date');
 const power=/\b(power\s*ball|pb)\b/.test(q),idaho=/\b(idaho|pick\s*(3|three))\b/.test(q);
 const day=/\b(day|daytime|midday|afternoon)\b/.test(q),night=/\b(night|evening|nighttime)\b/.test(q);
 let games=[];
 if(power)games.push(0);
 if(day||idaho&&!night)games.push(1);
 if(night||idaho&&!day)games.push(2);
 if(idaho&&/\btonight\b/.test(q)&&!day)games=games.filter(i=>i!==1);
 if(!games.length&&/\btonight\b/.test(q))games=[0,2];
 if(/\ball (games|draws|three)\b/.test(q))games=[0,1,2];
 const models=[/\blstm\b/,/\btransformers?\b/,/\b(fixed|50\s*\/?\s*50)\b/,/\b(dynamic|adaptive)\b/,/\bmlp\b/].flatMap((re,i)=>re.test(q)?[i]:[]);
 if(!models.length&&/\b(ensemble|blend)s?\b/.test(q))models.push(2,3);
 const intent=/\b(accuracy|accurate|backtest|performance|scores?|compare|hit rate)\b/.test(q)?'accuracy':
 /\b(train(ed|ing)?|checkpoint)\b/.test(q)?'training':
 /\b(won|winning|actual|results?|winners?)\b/.test(q)?'result':
 /\b(numbers?|picks?|predict\w*|forecasts?|tickets?|suggestions?)\b/.test(q)?'forecast':null;
 if(!dateKey&&!intent&&!models.length&&!games.length&&(!inferred||inferred==='other'))return null;
 if(!dateKey&&inferred==='other'&&!intent&&!models.length&&!/^(?:what about |and |how about )?(?:powerball|idaho|day|night|pick 3)\??$/.test(q))return null;
 const scope=/\blive\b/.test(q)?'live':/\b(historical|backtest)\b/.test(q)?'test':previous.scope||'test';
 return {dateKey,liveOnly:/\blive\b/.test(q),games:games.length?games:previous.games||[0,1,2],models,intent:intent||(inferred!=='other'&&inferred)||previous.intent||'forecast',scope};
}
let lastQuery={};
function answer(input,inferred){
 const query=understand(input,lastQuery,inferred);
 if(!query)return 'Ask for predictions, winning numbers, accuracy or training times. Try “Show Powerball predictions” or “Idaho Night MLP”.';
 if(query.dateKey==='invalid')return 'Please provide a valid date, such as 2026-12-28 or December 28, 2026.';
 lastQuery=query;
 return query.games.map(i=>{
   const g=data[i],pb=i===0;
   if(query.dateKey)return drawAnswer(g,pb,query.dateKey,query);
   if(query.intent==='result')return g.game+' · '+g.day+'\nWinning numbers  '+g.result;
   if(query.intent==='forecast'&&!g.target)return g.game+' · No pending prediction. Latest result on file is dated '+g.day+'.';
   const scope=query.scope,count=g.counts[scope];
   const title=query.intent==='accuracy'?(scope==='test'?'Backtest':'Live')+' · '+count+' scored draws':query.intent==='training'?'Last saved · Mountain time':'Forecast for '+g.target;
   if(query.intent==='accuracy'&&!count)return g.game+' · No scored '+scope+' draws yet.';
   const lines=g.models.flatMap((m,j)=>{
    if(query.models.length&&!query.models.includes(j))return [];
    let text;
    if(query.intent==='training')text=m.times.map(([t],idx)=>(pb?(idx?'Red ':'White '):'')+t).join(' / ')||'Uses LSTM and Transformer weights';
    else if(query.intent==='accuracy')text=pb?'White '+m[scope][0]+' · Red '+m[scope][1]:'Digits '+m[scope][0]+' · Exact hits '+m[scope][1];
    else text=!m.pick.length?'No pending pick':pb?m.pick.slice(0,5).join(' ')+'   +   Red '+m.pick[5]:m.pick.join('');
    return [m.name+'   '+text];
   });
   return [g.game+' · '+title,...lines].join('\n');
 }).join('\n\n');
}
let busy=false,lastRequest=null;
async function ask(){
 const q=el('question').value.trim();
 if(!q||busy)return;
 busy=true;
 el('send').disabled=true;
 el('response').textContent='Reading your question locally…';
 el('question').value='';
 let inferred;
 try{
   const res=await fetch('http://127.0.0.1:18743/intent',{method:'POST',headers:{'Content-Type':'application/json','X-Draw-Tracker':'1'},body:JSON.stringify({question:q}),signal:AbortSignal.timeout(30000)});
   if(!res.ok)throw Error();
   inferred=(await res.json()).intent;
   el('engine').textContent='Llama 3.2 · Local draw archive';
 }catch{
   el('engine').textContent='Offline keyword mode · Open the local assistant for Llama';
 }
 lastRequest={question:q,intent:inferred};
 el('response').textContent=q+'\n\n'+answer(q,inferred);
 busy=false;
 el('send').disabled=false;
}
el('askForm').onsubmit=e=>{e.preventDefault();ask()};
for(const [id,q] of [['askPB','Powerball predictions'],['askDay','Idaho Day predictions'],['askNight','Idaho Night predictions']]){
 el(id).onclick=()=>{el('question').value=q;ask()};
}
