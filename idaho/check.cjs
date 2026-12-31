const vm=require('vm'),fs=require('fs'),assert=require('assert');
const code=fs.readFileSync(__dirname+'/Idaho.html','utf8').split('<script>')[1].split('</script>')[0];
let els={},c=vm.createContext({URLSearchParams,location:{hash:''},setTimeout(){},document:{getElementById:id=>els[id]??={setAttribute(){}}}});
vm.runInContext(code,c);
for(let s of ['Day','Night']){
 els[s].onclick();els.test.onclick();
 assert.equal(els.metrics.innerHTML.match(/<polyline/g).length,10);
 assert.equal(els.weights.innerHTML.match(/<polyline/g).length,6);
 console.log(s,els.scores.innerHTML.replace(/<[^>]+>/g,' '));
 els.live.onclick();
 vm.runInContext("data[session].live=data[session].test.slice(0,2);draw()",c);
 assert(!els.metrics.innerHTML.includes('NaN'));
 assert(els.summary.textContent.includes('2 scored'));
}
els.Compare.onclick();els.ctest.onclick();
assert.equal(els.trends.innerHTML.match(/<polyline/g).length,20);
assert.equal(els.mix.innerHTML.match(/<polyline/g).length,12);
assert(els.side.innerHTML.includes('1 / 60'));
assert(els.side.innerHTML.includes('17.2%'));
vm.runInContext('data.Day.live=[];data.Night.live[1].actual=null',c);
els.clive.onclick();
assert(els.compareNote.textContent.includes('Night 1 scored, 1 pending'));
assert(els.side.innerHTML.includes('Waiting for a scored Day'));
assert(!/NaN|undefined/.test(els.trends.innerHTML+els.mix.innerHTML));
els.Night.onclick();assert(els.compareView.hidden);
console.log('Day vs Night checks passed');
