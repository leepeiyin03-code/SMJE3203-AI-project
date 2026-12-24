import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';

test('ANN dashboard loads real results and switches evaluation, loss curves and prediction filters',async()=>{
  const html=await readFile(new URL('./dist/index.html',import.meta.url),'utf8');
  const data=JSON.parse(await readFile(new URL('../Results/dashboard-data.json',import.meta.url),'utf8'));
  class Element {
    constructor(){this.children=[];this.events={};this.value='';this.attributes={};this.hidden=false;this.classList={toggle(){}};this.clientWidth=700;this.dataset={};}
    append(...children){this.children.push(...children);}
    replaceChildren(...children){this.children=children;if(children.length && 'value' in children[0])this.value=children[0].value;}
    setAttribute(name,value){this.attributes[name]=value;}
    addEventListener(name,handler){this.events[name]=handler;}
  }
  const ids=[...html.matchAll(/\bid="([^"]+)"/g)].map(match=>match[1]);
  assert.equal(ids.length,new Set(ids).size,'IDs must be unique');
  const elements=new Map(ids.map(id=>[id,new Element()]));
  const pages=['results','training','simulation','predictions','method'];
  const buttons=pages.map(page=>{const button=new Element();button.dataset.page=page;return button;});
  elements.get('result-split').value='test';
  elements.get('predictions-split').value='all';
  const previous={document:globalThis.document,window:globalThis.window,location:globalThis.location,fetch:globalThis.fetch,Option:globalThis.Option,ResizeObserver:globalThis.ResizeObserver,requestAnimationFrame:globalThis.requestAnimationFrame};
  const events={};
  globalThis.document={
    getElementById(id){assert.ok(elements.has(id),`Missing ${id}`);return elements.get(id);},
    createElement(){return new Element();},
    querySelectorAll(selector){if(selector==='.page')return pages.map(page=>{const element=elements.get('page-'+page);element.id='page-'+page;return element;});if(selector==='[data-page]')return buttons;throw new Error(selector);}
  };
  globalThis.window={addEventListener(name,handler){events[name]=handler;}};
  globalThis.location={hash:'#results'};
  globalThis.fetch=async()=>({ok:true,status:200,json:async()=>data});
  globalThis.Option=class{constructor(text,value){this.textContent=text;this.value=value;}};
  globalThis.ResizeObserver=class{observe(){}};
  globalThis.requestAnimationFrame=handler=>handler();
  try{
    await import('./dist/ann-app.js');
    assert.equal(elements.get('app').hidden,false);
    assert.match(elements.get('model-summary').textContent,/36 inputs.*16 ReLU/);
    assert.match(elements.get('error-summary').textContent,/47 of 50 unworn/);
    assert.equal(elements.get('experiment-results').children.length,3);
    assert.equal(elements.get('baseline-comparison').children.length,6);
    elements.get('result-split').value='validation';elements.get('result-split').events.change();
    assert.match(elements.get('error-summary').textContent,/10 of 59 unworn/);
    globalThis.location.hash='#training';events.hashchange();
    assert.match(elements.get('loss-chart').innerHTML,/Training|training/);
    elements.get('curve-seed').value='42';elements.get('curve-seed').events.change();
    assert.match(elements.get('loss-chart').innerHTML,/seed 42/);
    elements.get('predictions-split').value='train';elements.get('predictions-split').events.change();
    assert.match(elements.get('predictions-summary').textContent,/257 windows/);
    assert.equal(elements.get('selected-features').children.length,36);
    assert.ok(!html.includes('cnc-machine'));
    assert.ok(!html.includes('replay.js'));
  }finally{
    for(const [key,value] of Object.entries(previous))if(value===undefined)delete globalThis[key];else globalThis[key]=value;
  }
});
