import {test} from 'node:test';
import assert from 'node:assert/strict';
import {loadDashboard,predictWindow} from './dist/api-client.js';

const response = (status, payload) => ({status,ok:status>=200 && status<300,json:async()=>payload});

test('loads live API export without using a potentially older snapshot',async()=>{
  const calls=[];
  const result=await loadDashboard(async path=>{calls.push(path);return response(200,{version:'current-model'});});
  assert.deepEqual(calls,['./api/dashboard']);
  assert.deepEqual(result,{data:{version:'current-model'},apiAvailable:true});
});

test('static-only hosting falls back on 404, but an API failure is surfaced',async()=>{
  const calls=[];
  const result=await loadDashboard(async path=>{
    calls.push(path);return path==='./api/dashboard'?response(404,{}):response(200,{version:'snapshot'});
  });
  assert.equal(result.apiAvailable,false);
  assert.deepEqual(calls,['./api/dashboard','./data.json']);
  let count=0;
  await assert.rejects(loadDashboard(async()=>{count++;return response(500,{error:{message:'Model unavailable'}});}),/Model unavailable/);
  assert.equal(count,1,'an unhealthy API must not silently use stale static results');
});

test('prediction request sends a saved-window ID and propagates cancellation',async()=>{
  const controller=new AbortController();
  const result=await predictWindow('01_000071',{signal:controller.signal,fetcher:async(path,options)=>{
    assert.equal(path,'./api/predict');assert.equal(options.method,'POST');
    assert.equal(options.headers['Content-Type'],'application/json');
    assert.deepEqual(JSON.parse(options.body),{window_id:'01_000071'});
    assert.equal(options.signal,controller.signal);
    return response(200,{probability_worn:.7,predicted_label:1});
  }});
  assert.equal(result.probability_worn,.7);
});

test('invalid model responses and input IDs are rejected',async()=>{
  await assert.rejects(predictWindow('',{fetcher:async()=>{throw new Error('should not request');}}),/Select a saved window/);
  for(const probability of [NaN,-.1,1.1,'0.5']) {
    await assert.rejects(predictWindow('window',{fetcher:async()=>response(200,{probability_worn:probability,predicted_label:1})}),/invalid prediction/);
  }
  await assert.rejects(predictWindow('missing',{fetcher:async()=>response(404,{error:{message:'Window not found'}})}),/Window not found/);
});
