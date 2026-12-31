// Interpret numeric dates in US order or ISO order, using local calendar days.
function drawDate(text){
 const today=new Date().toLocaleDateString('sv-SE',{timeZone:'America/Boise'});
 const months='jan feb mar apr may jun jul aug sep oct nov dec'.split(' ');
 const q=text.toLowerCase().replace(/(\d)(st|nd|rd|th)\b/g,'$1').replace(/([a-z])\./g,'$1').replace(/,\s*/g,' ');
 const month='(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember|t)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)';
 const us=q.match(/\b(\d{1,2})[\/-](\d{1,2})[\/-](\d{4}|\d{2})\b/);
 const iso=q.match(/\b(\d{4})[-\/](\d{1,2})[-\/](\d{1,2})\b/);
 const first=q.match(new RegExp('\\b'+month+' (\\d{1,2})(?: (\\d{4}))?\\b'));
 const last=q.match(new RegExp('\\b(\\d{1,2}) (?:of )?'+month+'(?: (\\d{4}))?\\b'));
 let y,m,d;
 if(iso)[,y,m,d]=iso;
 else if(us)[,m,d,y]=us;
 else if(first||last){
  const word=first?first[1]:last[2];
  d=first?first[2]:last[1];m=months.indexOf(word.slice(0,3))+1;
  y=(first||last)[3]||today.slice(0,4);
  if(!(first||last)[3]&&(+m*100 + +d)>Number(today.slice(5).replace('-','')))y=String(+y-1);
 }else if(/\b(yesterday|last night)\b/.test(q)){
  return new Date(Date.parse(today)-86400000).toISOString().slice(0,10);
 }else if(/\b(today|tonight)\b/.test(q))return today;
 else if(/\b\d{4}[-/]\d|\b\d{1,2}\/\d{1,2}\b/.test(q)&&!q.includes('50/50'))return 'invalid';
 else return null;
 const key=[y.length===2?'20'+y:y,String(m).padStart(2,'0'),String(d).padStart(2,'0')].join('-');
 return Number.isFinite(Date.parse(key))&&new Date(key).toISOString().slice(0,10)===key?key:'invalid';
}
function drawAnswer(g,pb,day,query){
 const title=g.game+' · '+day;
 const {actual,forecasts}=g.archive;
 const win=actual[day],entry=forecasts[day];
 const show=v=>pb?v.slice(0,5).join(' ')+' + Red '+v[5]:v;
 const lines=[title];
 if(win)lines.push('Winning numbers  '+show(win));
 if(!entry){
   if(win)return lines.concat('No saved forecast or backtest for this date.').join('\n');
   const dates=Object.keys(actual).sort();
   const idx=dates.findIndex(d=>d>day);
   const nearby=idx===-1?[dates.at(-1)]:dates.slice(Math.max(0,idx-1),idx+1);
   return title+'\nNo published result or forecast on file. Nearby recorded dates: '+nearby.join(', ')+'.';
 }
 const [source,picks]=entry;
 if(!win)lines.push('Result pending. No scores yet.');
 if(source!=='live'&&query.liveOnly)return lines.concat('No live forecast on file for this draw.').join('\n');
 lines.push({live:'Saved live forecast',test:'Historical backtest · reconstructed picks',replay:'Retrospective backtest · reconstructed picks'}[source]);
 const compared=[];
 picks.forEach((p,j)=>{
   if(!p||query.models.length&&!query.models.includes(j))return;
   let line=g.models[j].name+'   '+show(p);
   if(win){
     if(pb){
       const matches=p.slice(0,5).filter(n=>win.slice(0,5).includes(n));
       line+='   ·   '+matches.length+'/5 white'+(matches.length?' ('+matches.join(', ')+')':'')+' · Red '+(p[5]===win[5]?'hit':'miss');
     }else{
       const hits=[...p].flatMap((digit,i)=>digit===win[i]?[i+1]:[]);
       line+='   ·   '+hits.length+'/3 positions'+(hits.length===3?' · Exact match':hits.length?' ('+hits.join(', ')+')':'');
     }
   }
   compared.push(line);
 });
 return lines.concat(compared.length?compared:['No forecast for that model.']).join('\n');
}
