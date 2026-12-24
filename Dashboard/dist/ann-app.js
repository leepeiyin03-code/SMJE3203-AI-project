import {loadDashboard} from './api-client.js';
import {predictWorn} from './inference.js';
import {errorSummary,experimentRows,predictionRows} from './ann-report.js';

const get=id=>document.getElementById(id);
const percent=value=>`${(value*100).toFixed(1)}%`;
const decimal=value=>Number(value).toFixed(3);
const condition=value=>Number(value)===1?'Worn':'Unworn';
const splitName=value=>({train:'Training',validation:'Validation',test:'Test'})[value]||value;
let data;
let tablePage=0;
let simulation;
let simulationLoad;
let apiAvailable=false;
const pageSize=20;

function textCell(value){const cell=document.createElement('td');cell.textContent=value;return cell;}
function tableRow(values){const row=document.createElement('tr');row.append(...values.map(textCell));return row;}

function showPage(){
  const aliases={overview:'results',models:'training',data:'predictions',replay:'simulation'};
  const hash=location.hash.slice(1)||'simulation';
  const page=aliases[hash]||(['results','training','simulation','predictions','method'].includes(hash)?hash:'results');
  for(const section of document.querySelectorAll('.page')) section.hidden=section.id!==`page-${page}`;
  for(const button of document.querySelectorAll('[data-page]')){
    const active=button.dataset.page===page;
    button.classList.toggle('active',active);
    button.setAttribute('aria-selected',String(active));
  }
  if(page==='training'&&data)requestAnimationFrame(renderCurve);
  if(page!=='simulation')simulation?.pause();
  else if(data)void openSimulation();
}

async function openSimulation(){
  if(simulationLoad)return simulationLoad;
  const container=get('page-simulation');
  if(!apiAvailable){
    container.innerHTML='<section class="panel"><h2>ANN prediction simulation</h2><p>Run <code>python Program/serve_api.py --port 8000</code> from the repository, then open <a href="http://127.0.0.1:8000/#simulation">the local simulation</a>. Static snapshot mode supports the results report only.</p></section>';
    return;
  }
  simulationLoad=(async()=>{
    try{
      const {initializeReplay}=await import('./replay.js');
      simulation=await initializeReplay(container,{model:data.model,selected:data.selected});
      if(container.hidden)simulation?.pause();
    }catch(error){container.textContent=`Simulation unavailable: ${error.message}`;simulationLoad=undefined;}
  })();
  return simulationLoad;
}

function renderResults(){
  const split=get('result-split').value;
  const metrics=data.selected.metrics[split];
  const counts=errorSummary(metrics);
  const grid=get('result-metrics');grid.replaceChildren();
  for(const [name,value,note] of [
    ['Accuracy',percent(metrics.accuracy),`${counts.tn+counts.tp} of ${counts.total} windows correct`],
    ['Balanced accuracy',percent(metrics.balanced_accuracy),'Average recall across both classes'],
    ['Macro F1',decimal(metrics.macro_f1),'Average class F1; both classes count equally'],
    ['Worn recall',percent(metrics.recall),`${counts.tp} of ${counts.worn} worn windows detected`]
  ]){
    const item=document.createElement('article');item.className='metric-card';
    const label=document.createElement('span');label.className='metric-label';label.textContent=name;
    const number=document.createElement('strong');number.className='metric-value';number.textContent=value;
    const caption=document.createElement('span');caption.className='metric-note';caption.textContent=note;
    item.append(label,number,caption);grid.append(item);
  }
  get('result-confusion').innerHTML=`<div class="table-wrap"><table class="confusion-table"><caption>${splitName(split)} confusion matrix — number of windows</caption><thead><tr><th scope="col">Recorded condition</th><th scope="col">Predicted unworn</th><th scope="col">Predicted worn</th></tr></thead><tbody><tr><th scope="row">Unworn</th><td>${counts.tn}</td><td>${counts.fp}</td></tr><tr><th scope="row">Worn</th><td>${counts.fn}</td><td>${counts.tp}</td></tr></tbody></table></div>`;
  get('error-summary').textContent=`False worn alarms: ${counts.fp} of ${counts.unworn} unworn windows. Missed worn windows: ${counts.fn} of ${counts.worn}. Threshold: ${data.model.threshold.toFixed(2)}. These are window-level results from ${data.data_summary.experiment_counts[split]} separate experiments.`;
  get('experiment-results').replaceChildren(...experimentRows(data,split).map(row=>tableRow([
    row.experiment_id,condition(row.label),row.windows,percent(row.accuracy),percent(row.mean_worn_probability)
  ])));
}

function renderCurve(){
  const seed=Number(get('curve-seed').value);
  const curve=data.curves.find(curve=>curve.seed===seed)||data.curves[0];
  if(!curve?.history.length)return;
  const width=Math.max(270,get('loss-chart').clientWidth||700),height=280;
  const left=52,right=18,top=19,bottom=42;
  const last=Math.max(...curve.history.map(point=>point.epoch));
  const maximum=Math.max(...curve.history.flatMap(point=>[point.train_loss,point.validation_loss]))*1.08;
  const x=epoch=>left+(epoch-1)/Math.max(1,last-1)*(width-left-right);
  const y=value=>height-bottom-value/maximum*(height-top-bottom);
  let grid='';
  for(let tick=0;tick<5;tick++){
    const value=maximum*tick/4;
    grid+=`<line x1="${left}" x2="${width-right}" y1="${y(value)}" y2="${y(value)}" stroke="#e5e8ec"/><text x="${left-9}" y="${y(value)+4}" fill="#586472" text-anchor="end" font-size="12">${value.toFixed(2)}</text>`;
  }
  let ticks='';
  for(const epoch of [...new Set([1,Math.round(last/2),last])])ticks+=`<text x="${x(epoch)}" y="${height-19}" fill="#586472" text-anchor="middle" font-size="12">${epoch}</text>`;
  const line=key=>curve.history.map(point=>`${x(point.epoch).toFixed(2)},${y(point[key]).toFixed(2)}`).join(' ');
  get('loss-chart').innerHTML=`<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Binary cross-entropy loss by epoch for seed ${curve.seed}"><title>Actual training and validation loss; seed ${curve.seed}</title>${grid}${ticks}<polyline points="${line('train_loss')}" fill="none" stroke="#265fa9" stroke-width="2"/><polyline points="${line('validation_loss')}" fill="none" stroke="#a65b20" stroke-width="2" stroke-dasharray="6 3"/><line x1="${x(curve.best_epoch)}" x2="${x(curve.best_epoch)}" y1="${top}" y2="${height-bottom}" stroke="#727e8c" stroke-dasharray="3 4"/></svg>`;
  get('curve-note').textContent=`Epochs on the horizontal axis; binary cross-entropy on the vertical axis. Solid blue: training. Dashed brown: validation. Vertical marker: epoch ${curve.best_epoch}, whose weights were restored. Displayed predictive loss excludes the L2 penalty.`;
}

function filteredPredictions(){return predictionRows(data,{split:get('predictions-split').value,search:get('predictions-search').value});}

function renderPredictions(){
  const rows=filteredPredictions();
  const lastPage=Math.max(0,Math.ceil(rows.length/pageSize)-1);
  tablePage=Math.min(tablePage,lastPage);
  const start=tablePage*pageSize;
  const visible=rows.slice(start,start+pageSize);
  const body=get('predictions-body');body.replaceChildren(...visible.map(row=>tableRow([
    row.id,row.experiment_id,splitName(row.split),condition(row.label),condition(row.predicted_label),percent(row.probability)
  ])));
  if(!rows.length){const row=document.createElement('tr');const cell=textCell('No matching windows.');cell.colSpan=6;row.append(cell);body.append(row);}
  get('predictions-summary').textContent=rows.length?`${start+1}–${Math.min(start+pageSize,rows.length)} of ${rows.length} windows`:'0 windows';
  get('predictions-prev').disabled=tablePage===0;
  get('predictions-next').disabled=tablePage===lastPage;
}

function exportPredictions(){
  const rows=[['window_id','experiment_id','split','recorded_worn','predicted_worn','probability_worn']];
  for(const row of filteredPredictions())rows.push([row.id,row.experiment_id,row.split,row.label,row.predicted_label,row.probability]);
  const csv=rows.map(row=>row.map(value=>`"${String(value).replaceAll('"','""')}"`).join(',')).join('\r\n');
  const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8;'}));
  const link=document.createElement('a');link.href=url;link.download='ann-window-predictions.csv';link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}

function initialize(){
  const selected=data.selected,metadata=data.metadata;
  get('model-summary').textContent=`Selected ANN: ${selected.feature_count} inputs → ${selected.hidden_units} ReLU hidden neurons → 1 sigmoid output. Final prediction averages ${selected.ensemble_members} models, using seeds ${selected.seeds.join(', ')}.`;
  get('source-label').textContent=apiAvailable?'Results served by local Python API':'Saved results snapshot';
  get('run-label').textContent=`Training completed ${new Date(metadata.generated_at_utc).toLocaleString()} · NumPy ${metadata.numpy_version}`;
  get('architecture').textContent=`Each member: ${selected.feature_count} standardized inputs → ${selected.hidden_units} ReLU neurons → 1 sigmoid. Ensemble: mean probability across three members; worn if probability ≥ ${selected.threshold.toFixed(2)}.`;
  get('baseline-comparison').replaceChildren(...['train','validation','test'].flatMap(split=>[
    ['ANN ensemble',selected.metrics[split]],['Logistic regression',data.baseline.metrics[split]]
  ].map(([model,metrics])=>tableRow([splitName(split),model,percent(metrics.accuracy),percent(metrics.balanced_accuracy),decimal(metrics.macro_f1)]))));
  const settings=[['Optimizer','Adam'],['Learning rate',metadata.learning_rate],['Batch size',metadata.batch_size],['L2 alpha',metadata.L2_alpha],['Maximum epochs',metadata.max_epochs],['Early-stopping patience',metadata.patience],['Minimum improvement',metadata.min_delta],['Stopping criterion','Explicit validation loss; restore minimum-loss weights'],['Scaling','Population standardization fitted on training data only'],['Model selection','Highest mean validation macro F1 across the three seeds']];
  get('training-settings').replaceChildren(...settings.map(tableRow));
  get('curve-seed').replaceChildren(...data.curves.map(curve=>new Option(String(curve.seed),String(curve.seed))));
  get('curve-summary').replaceChildren(...data.curves.map(curve=>tableRow([curve.seed,curve.best_epoch,curve.history.length,decimal(Math.min(...curve.history.map(point=>point.validation_loss)))])));
  get('candidate-comparison').replaceChildren(...data.comparison.map(config=>{
    const row=tableRow([config.name,config.feature_count,config.hidden_units,decimal(config.validation_macro_f1_mean),decimal(config.validation_macro_f1_std),percent(config.validation_balanced_accuracy_mean)]);
    if(config.feature_count===selected.feature_count&&config.hidden_units===selected.hidden_units){row.className='selected';const badge=document.createElement('span');badge.className='selected-tag';badge.textContent='Selected';row.children[0].append(badge);}
    return row;
  }));
  get('selected-features').replaceChildren(...data.model.features.map(name=>{const item=document.createElement('li');item.textContent=name;return item;}));
  get('method-splits').replaceChildren(...['train','validation','test'].map(split=>tableRow([splitName(split),data.data_summary.split_counts[split],data.data_summary.experiment_counts[split]])));
  get('method-limitations').replaceChildren(...metadata.limitations.map(text=>{const item=document.createElement('li');item.textContent=text;return item;}));
  get('run-details').textContent=`${metadata.implementation}. Python ${metadata.python_version}; NumPy ${metadata.numpy_version}. Run duration: ${metadata.elapsed_seconds.toFixed(2)} seconds. Test data used for model selection: ${metadata.test_used_for_selection?'yes':'no'}.`;
  renderResults();renderPredictions();
  get('loading').hidden=true;get('app').hidden=false;showPage();
}

for(const button of document.querySelectorAll('[data-page]'))button.addEventListener('click',()=>{location.hash=button.dataset.page;});
window.addEventListener('hashchange',showPage);
get('result-split').addEventListener('change',renderResults);
get('curve-seed').addEventListener('change',renderCurve);
get('predictions-split').addEventListener('change',()=>{tablePage=0;renderPredictions();});
get('predictions-search').addEventListener('input',()=>{tablePage=0;renderPredictions();});
get('predictions-prev').addEventListener('click',()=>{tablePage--;renderPredictions();});
get('predictions-next').addEventListener('click',()=>{tablePage++;renderPredictions();});
get('export-predictions').addEventListener('click',exportPredictions);
new ResizeObserver(()=>{if(data&&!get('page-training').hidden)renderCurve();}).observe(get('loss-chart'));

try{
  const loaded=await loadDashboard();data=loaded.data;apiAvailable=loaded.apiAvailable;
  if(!data.selected||!data.curves?.length||!data.per_experiment?.length)throw new Error('The saved training results are incomplete.');
  for(const row of data.windows)if(Math.abs(predictWorn(data.model,row.features)-row.probability)>1e-7)throw new Error('Saved predictions and exported ANN disagree.');
  initialize();
}catch(error){get('loading').hidden=true;get('error').hidden=false;get('error').textContent=`Unable to load ANN results: ${error.message}`;}

