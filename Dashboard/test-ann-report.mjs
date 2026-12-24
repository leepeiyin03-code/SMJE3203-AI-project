import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {errorSummary,experimentRows,predictionRows} from './dist/ann-report.js';

const data=JSON.parse(await readFile(new URL('../Results/dashboard-data.json',import.meta.url),'utf8'));

test('error reporting keeps false worn alarms separate from missed worn windows',()=>{
  const counts=errorSummary(data.selected.metrics.test);
  assert.equal(counts.total,123);
  assert.equal(counts.fp,47);
  assert.equal(counts.fn,1);
  assert.equal(counts.unworn,50);
  assert.equal(counts.worn,73);
});

test('experiment table reports each held-out run rather than treating windows as runs',()=>{
  const rows=experimentRows(data,'test');
  assert.deepEqual(rows.map(row=>row.experiment_id),[10,17,18]);
  const unworn=rows.find(row=>row.experiment_id===17);
  assert.equal(unworn.accuracy,.06);
  assert.equal(rows.reduce((sum,row)=>sum+row.windows,0),123);
  assert.throws(()=>experimentRows(data,'unknown'));
});

test('prediction filters retain saved probabilities and apply the fixed model threshold',()=>{
  const rows=predictionRows(data,{split:'train'});
  assert.equal(rows.length,257);
  for(const row of rows)assert.equal(row.predicted_label,Number(row.probability>=.5));
  const experiment=predictionRows(data,{split:'test',search:'experiment 17 '});
  assert.equal(experiment.length,50);
  assert.ok(experiment.every(row=>row.experiment_id===17));
  assert.equal(predictionRows(data,{search:'no such window'}).length,0);
});
