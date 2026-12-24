import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { predictWorn } from './dist/inference.js';

test('inference applies scaling, ReLU and sigmoid in the declared weight orientation', () => {
  const model = {
    features: ['one','two'], mean: [2,4], scale: [2,2],
    members: [{ coefs: [[[1,-1],[2,1]],[[1],[2]]], intercepts: [[0,0],[0]] }]
  };
  // [4,2] scales to [1,-1], hidden preactivations [-1,-2], both ReLU to zero.
  assert.equal(predictWorn(model,[4,2]),.5);
  // [4,6] scales to [1,1], hidden [3,0], sigmoid(3).
  assert.ok(Math.abs(predictWorn(model,[4,6])-1/(1+Math.exp(-3)))<1e-14);
  assert.throws(()=>predictWorn(model,[NaN,2]));
  assert.throws(()=>predictWorn(model,[2]));
});

test('browser predictions match all Python window probabilities and confusion matrices',async()=>{
  const data=JSON.parse(await readFile(new URL('./dist/data.json',import.meta.url),'utf8'));
  const groups={train:new Set(),validation:new Set(),test:new Set()};
  const matrices={train:[[0,0],[0,0]],validation:[[0,0],[0,0]],test:[[0,0],[0,0]]};
  let maxDifference=0;
  for(const window of data.windows){
    const probability=predictWorn(data.model,window.features);
    assert.ok(Number.isFinite(probability));
    assert.ok(probability>=0 && probability<=1);
    maxDifference=Math.max(maxDifference,Math.abs(probability-window.probability));
    const prediction=Number(probability>=data.model.threshold);
    matrices[window.split][window.label][prediction]++;
    groups[window.split].add(window.experiment_id);
  }
  assert.ok(maxDifference<1e-7,`largest probability difference: ${maxDifference}`);
  assert.equal(data.windows.length,data.data_summary.windows);
  for(const split of ['train','validation','test']) assert.deepEqual(matrices[split],data.selected.metrics[split].confusion_matrix);
  for(const experiment of groups.train){assert.ok(!groups.validation.has(experiment));assert.ok(!groups.test.has(experiment));}
  for(const experiment of groups.validation) assert.ok(!groups.test.has(experiment));
  console.log(`Verified ${data.windows.length} windows; maximum browser/Python difference ${maxDifference}`);
});
