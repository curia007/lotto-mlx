const fs=require('fs'),vm=require('vm'),assert=require('assert');
const els={},c=vm.createContext({location:{hash:''},setTimeout(){},setInterval(){},document:{getElementById:id=>els[id]??={setAttribute(){}}}});
vm.runInContext(fs.readFileSync('Dashboard.html','utf8').split('<script>')[1].split('</script>')[0],c);
const data=vm.runInContext('data',c);
assert.equal(data.length,3);
assert.equal(data.flatMap(g=>g.models.flatMap(m=>m.times)).length,12);
for(const g of data){
 assert.equal(g.models.length,5);
 assert.equal(g.counts.test,60);
 assert(g.models.every(m=>m.pick.length===(g.target?(g.game==='Powerball'?6:3):0)));
}
for(const id of ['live','test']){
 els[id].onclick();
 assert.equal((els.games.innerHTML.match(/<section>/g)||[]).length,3);
 assert(!/NaN|undefined/.test(els.games.innerHTML));
}
console.log(data.map(g=>[g.game,g.target,g.counts]));
assert.equal(els.games.innerHTML.match(/<polyline /g).length,30);
data.forEach((g,i)=>{
 for(const mode of ['live','test']){
  const series=g.history[mode];
  assert.equal(series.length,g.counts[mode]);
  if(series.length)series.at(-1).values.forEach(([a,b],j)=>{
    assert.equal((100*a).toFixed(1)+'%',g.models[j][mode][0]);
    assert.equal(i===0?(100*b).toFixed(1)+'%':String(b),g.models[j][mode][1]);
  });
 }
 const slider=els['date'+i];
 slider.value='0';slider.oninput();
 assert(els['asof'+i].textContent.includes(g.history.test[0].draw));
 assert(!/NaN|undefined/.test(els['values'+i].innerHTML));
 g.history.live=g.history.test.slice(0,1);
 g.counts.live=1;
});
els.live.onclick();
assert.equal(els.games.innerHTML.match(/<polyline /g).length,30);
assert(!/NaN|undefined/.test(els.games.innerHTML));
console.log('Verified six charts, 30 series, first draw and final metrics');
const ask=(q,intent)=>vm.runInContext('answer('+JSON.stringify(q)+','+JSON.stringify(intent)+')',c);
assert(ask('What should I play for Powerball?','forecast').includes('Powerball'));
assert(ask('What came out last time?','result').includes(data[0].result));
assert(ask('How well did Idaho Night do?','accuracy').includes('Backtest'));
assert(!ask('Idaho Pick 3 tonight predictions','forecast').includes('Idaho Pick 3 Day'));
assert(ask('When was Powerball MLP trained?','training').includes('Red'));
assert(ask('What is the weather?','other').includes('Ask for predictions'));
console.log('Agent lookup tests passed');
const pb=ask('Compare Powerball on December 28th, 2026','accuracy');
assert(pb.includes('12 39 40 43 53 + Red 18'));
assert.equal(pb.match(/\/5 white/g).length,5);
assert(ask('How did the MLP do?', 'accuracy').includes('2026-12-28'));
assert(ask('Powerball 02/03/2010','result').includes('No saved forecast'));
assert(ask('Idaho Night 2026-12-26','result').includes('Winning numbers  087'));
assert(ask('Idaho Day November 9, 2026','forecast').includes('Winning numbers  470'));
assert(ask('Powerball 12/27/2026','forecast').includes('No published result'));
assert(ask('Powerball 2026-02-30','result').includes('valid date'));
assert(ask('Powerball live predictions for 12/28/2026','forecast').includes('No live forecast'));
for(const [i,g] of data.entries()){
 const {actual,forecasts}=g.archive;
 let n=0;
 const sums=Array.from({length:5},()=>[0,0]);
 for(const [date,[type,picks]] of Object.entries(forecasts)){
   if(type==='live')continue;
   const win=actual[date];
   assert(win);
   assert.equal(picks.length,5);
   if(i===0){
     assert.equal(new Set(picks.flatMap(p=>p.slice(0,5))).size,25);
     assert.equal(new Set(picks.map(p=>p[5])).size,5);
   }else assert.equal(new Set(picks).size,5);
   if(type!=='test')continue;
   n++;
   picks.forEach((p,j)=>{
     const hits=i===0?p.slice(0,5).filter(v=>win.slice(0,5).includes(v)).length:[...p].filter((v,k)=>v===win[k]).length;
     sums[j][0]+=hits;
     sums[j][1]+=Number(i===0?p[5]===win[5]:hits===3);
   });
 }
 assert.equal(n,60);
 sums.forEach(([a,b],j)=>{
  assert.equal((100*a/(n*(i===0?5:3))).toFixed(1)+'%',g.models[j].test[0]);
  assert.equal(i===0?(100*b/n).toFixed(1)+'%':String(b),g.models[j].test[1]);
 });
 console.log(g.game,Object.keys(actual).length,Object.keys(forecasts).sort()[0]);
}
