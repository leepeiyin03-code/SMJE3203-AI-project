import {test} from 'node:test';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';

// Exercise playback state without opening or controlling a browser.
globalThis.HTMLElement=class {};
globalThis.customElements={get(){return true;},define(){}};
const {initializeReplay,findReadingIndex,latestCompletedWindow}=await import('./dist/replay.js');

test('source-clock helpers preserve gaps and never select future windows',()=>{
  const readings=[{time_seconds:1,sample_index:10},{time_seconds:1.1,sample_index:11},{time_seconds:3,sample_index:30}];
  assert.equal(findReadingIndex(readings,.9),-1);
  assert.equal(findReadingIndex(readings,2.5),1);
  const windows=[{id:'first',end_sample:29},{id:'later',end_sample:50}];
  assert.equal(latestCompletedWindow(windows,28),null);
  assert.equal(latestCompletedWindow(windows,30).id,'first');
});

test('replay uses real telemetry, waits for a complete window, resets and holds gap poses',async()=>{
  const root=fileURLToPath(new URL('../',import.meta.url));
  const fixture=JSON.parse(execFileSync('python',['-c',
    'import json; from Program.serve_api import ReplayStore; s=ReplayStore(); ids=[1,2]; print(json.dumps({"experiments":[s.inventory[i] for i in ids],"readings":{str(i):s.readings[i] for i in ids},"windows":{str(i):[w for w in s.windows if w["experiment_id"]==i] for i in ids}}))'
  ],{cwd:root,encoding:'utf8',maxBuffer:4*1024*1024}));
  const previous={fetch:globalThis.fetch,document:globalThis.document,Option:globalThis.Option,ResizeObserver:globalThis.ResizeObserver,requestAnimationFrame:globalThis.requestAnimationFrame,cancelAnimationFrame:globalThis.cancelAnimationFrame};
  class Element {
    constructor(){this.events={};this.value='';this.children=[];this.clientWidth=330;this.dataset={};this.hidden=false;}
    addEventListener(name,callback){this.events[name]=callback;}
    append(...children){this.children.push(...children);}
    replaceChildren(...children){this.children=children;if(children.length && 'value' in children[0])this.value=children[0].value;}
    setAttribute(){}
  }
  const roles=new Map();
  const charts=['spindle_current','spindle_velocity','spindle_power'].map(key=>{const e=new Element();e.dataset.chart=key;return e;});
  const container=new Element();
  Object.defineProperty(container,'innerHTML',{set(html){
    for(const match of html.matchAll(/data-role="([^"]+)"/g))roles.set(match[1],new Element());
    roles.get('speed').value='1';
    Object.assign(roles.get('machine'),{setCondition(value){this.condition=value;},setTelemetry(reading){this.reading=reading;}});
  }});
  container.querySelector=selector=>roles.get(selector.match(/data-role="([^"]+)"/)[1]);
  container.querySelectorAll=()=>charts;
  globalThis.document={hidden:false,createElement(){return new Element();}};
  globalThis.Option=class {constructor(text,value){this.textContent=text;this.value=value;}};
  globalThis.ResizeObserver=class {observe(){} disconnect(){}};
  globalThis.requestAnimationFrame=()=>1;globalThis.cancelAnimationFrame=()=>{};
  const requests=[];
  globalThis.fetch=async(path,options={})=>{
    requests.push({path,options});
    const url=new URL(path,'http://127.0.0.1:8000');let payload;
    if(url.pathname==='/api/experiments')payload={experiments:fixture.experiments};
    else if(url.pathname==='/api/windows')payload={windows:fixture.windows[url.searchParams.get('experiment_id')]};
    else if(url.pathname.endsWith('/readings')){
      const id=url.pathname.split('/')[3],rows=fixture.readings[id],offset=Number(url.searchParams.get('offset'));
      payload={label:fixture.experiments.find(e=>e.experiment_id===Number(id)).label,split:'train',readings:rows.slice(offset,offset+1000),next_offset:offset+1000<rows.length?offset+1000:null};
    } else if(url.pathname==='/api/predict'){
      const id=JSON.parse(options.body).window_id;
      const window=Object.values(fixture.windows).flat().find(w=>w.id===id);
      payload={probability_worn:window.probability,predicted_condition:window.probability>=.5?'worn':'unworn',predicted_label:Number(window.probability>=.5)};
    } else throw new Error(`Unexpected route ${url.pathname}`);
    return {ok:true,json:async()=>payload};
  };
  let replay;
  try {
    replay=await initializeReplay(container);
    assert.equal(roles.get('machine').reading.sample_index,fixture.readings['1'][0].sample_index);
    assert.equal(requests.filter(r=>r.path==='/api/predict').length,0);
    const first=fixture.windows['1'][0];
    roles.get('timeline').value=String(first.end_sample*.1);
    roles.get('timeline').events.input();
    await new Promise(resolve=>setImmediate(resolve));
    assert.match(roles.get('prediction-note').textContent,new RegExp(first.id));
    assert.match(roles.get('prediction').textContent,/Worn|Unworn/);
    assert.equal(roles.get('model-features').children.length,first.features.length);
    assert.match(roles.get('window-progress-label').textContent,/20 \/ 20 readings/);
    roles.get('reset').events.click();
    assert.equal(roles.get('prediction').textContent,'Waiting for a full window');
    assert.equal(roles.get('model-features').children.length,0);
    roles.get('experiment').value='2';await roles.get('experiment').events.change();
    const rows=fixture.readings['2'];
    const index=rows.findIndex((reading,i)=>i<rows.length-1 && rows[i+1].sample_index-reading.sample_index>2);
    assert.ok(index>=0,'the real experiment must contain a removed-data gap');
    roles.get('timeline').value=String(rows[index].time_seconds+.15);
    roles.get('timeline').events.input();
    assert.match(roles.get('status').textContent,/Excluded-data gap/);
    assert.equal(roles.get('machine').reading.sample_index,rows[index].sample_index);
    assert.equal(roles.get('machine').reading.position.x,rows[index].position.x);
  } finally {
    replay?.destroy();
    for(const [key,value] of Object.entries(previous))if(value===undefined)delete globalThis[key];else globalThis[key]=value;
  }
});
