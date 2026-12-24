import './machine.js';
import { predictWorn } from './inference.js';
import { loadDashboard, predictWindow } from './api-client.js';

const get = id => document.getElementById(id);
const percent = value => Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : '—';
const score = value => Number.isFinite(value) ? value.toFixed(3) : '—';
const number = value => Number(value).toLocaleString('en-US');
const condition = value => Number(value) === 1 ? 'Worn' : 'Unworn';
const featureNumber = value => Math.abs(value) > 0 && (Math.abs(value) < .001 || Math.abs(value) >= 10000) ? value.toExponential(3) : value.toLocaleString('en-US', { maximumSignificantDigits: 5 });
let data;
let selectedWindow;
let filter = 'all';
let tablePage = 0;
let running = false;
let apiAvailable = false;
let predictionRequest = 0;
let predictionAbort;
let replayController;
let replayLoad;
const pageSize = 15;

function stat(label, value, sub, blue = false) {
  return `<article class="stat-card"><div class="stat-label">${label}</div><div class="stat-value${blue ? ' blue' : ''}">${value}</div><div class="stat-sub">${sub}</div></article>`;
}

function showPage() {
  const current = location.hash.slice(1) || 'overview';
  const page = ['overview','replay','models','data','method'].includes(current) ? current : 'overview';
  for (const element of document.querySelectorAll('.page')) element.hidden = element.id !== `page-${page}`;
  for (const link of document.querySelectorAll('[data-page]')) {
    link.classList.toggle('active', link.dataset.page === page);
    if (link.dataset.page === page) link.setAttribute('aria-current','page');
    else link.removeAttribute('aria-current');
  }
  if (page === 'models' && data) requestAnimationFrame(renderCurve);
  if (page !== 'replay') replayController?.pause();
  else if (data) void openReplay();
}

async function openReplay() {
  if (replayLoad) return replayLoad;
  const container = get('page-replay');
  if (!apiAvailable) {
    container.innerHTML = '<section class="panel"><h1>Historical twin replay</h1><p class="method-text">Replay needs the local experiment API. Start <code>python Program/serve_api.py</code> from the repository folder, then open <a class="text-link" href="http://127.0.0.1:8000/#replay">http://127.0.0.1:8000/#replay</a>.</p></section>';
    return;
  }
  replayLoad = (async () => {
    try {
      const { initializeReplay } = await import('./replay.js');
      replayController = await initializeReplay(container);
      if (get('page-replay').hidden) replayController?.pause();
    } catch (error) {
      container.replaceChildren();
      const panel = document.createElement('div'); panel.className = 'error-panel';
      panel.textContent = `Replay could not load: ${error.message}`; container.append(panel);
      replayLoad = undefined;
    }
  })();
  return replayLoad;
}

function confusion(element, matrix) {
  const [negative, positive] = matrix;
  element.innerHTML = `<div class="confusion"><span></span><span class="axis-label">Predicted unworn</span><span class="axis-label">Predicted worn</span><span class="axis-label">Actual<br>unworn</span><div class="matrix-cell good"><strong>${negative[0]}</strong><span>Correct unworn</span></div><div class="matrix-cell bad"><strong>${negative[1]}</strong><span>False alarm</span></div><span class="axis-label">Actual<br>worn</span><div class="matrix-cell bad"><strong>${positive[0]}</strong><span>Missed worn</span></div><div class="matrix-cell good"><strong>${positive[1]}</strong><span>Correct worn</span></div></div><div class="confusion-caption">Number of windows · threshold 0.50</div>`;
}

function populateExperiments() {
  const split = get('inspect-split').value;
  const ids = [...new Set(data.windows.filter(window => window.split === split).map(window => window.experiment_id))].sort((a,b) => a-b);
  get('inspect-experiment').replaceChildren(...ids.map(id => new Option(`Experiment ${id}`, String(id))));
  populateWindows();
}

function populateWindows() {
  const split = get('inspect-split').value;
  const experiment = Number(get('inspect-experiment').value);
  const windows = data.windows.filter(window => window.split === split && window.experiment_id === experiment);
  get('inspect-window').replaceChildren(...windows.map(window => new Option(`${window.id} · samples ${window.start_sample}–${window.end_sample}`,window.id)));
  renderPrediction();
}

async function renderPrediction() {
  const window = data.windows.find(window => window.id === get('inspect-window').value);
  if (!window) return;
  selectedWindow = window;
  const request = ++predictionRequest;
  predictionAbort?.abort();
  predictionAbort = new AbortController();
  let probability = predictWorn(data.model, window.features);
  if (apiAvailable) {
    get('prediction-label').textContent = 'Requesting model prediction…';
    get('prediction-probability').textContent = '—';
    get('prediction-match').textContent = '';
    try {
      const result = await predictWindow(window.id, {signal: predictionAbort.signal});
      if (request !== predictionRequest) return;
      if (Math.abs(result.probability_worn - probability) > 1e-7) throw new Error('API and exported model predictions disagree.');
      probability = result.probability_worn;
    } catch (error) {
      if (request !== predictionRequest || error.name === 'AbortError') return;
      get('prediction-label').textContent = 'Prediction unavailable';
      get('prediction-probability').textContent = '—';
      get('probability-fill').style.width = '0%';
      get('prediction-match').textContent = 'API error';
      get('prediction-match').classList.add('mismatch');
      get('window-metadata').textContent = error.message;
      get('machine').setCondition('unknown');
      get('machine-condition').textContent = 'Prediction unavailable';
      return;
    }
  }
  const predicted = probability >= data.model.threshold ? 1 : 0;
  const isCorrect = predicted === window.label;
  get('prediction-label').textContent = `${condition(predicted)} tool predicted`;
  get('prediction-probability').textContent = percent(probability);
  get('probability-fill').style.width = `${probability * 100}%`;
  get('recorded-condition').textContent = condition(window.label);
  get('prediction-match').textContent = isCorrect ? 'Matches record' : 'Mismatch';
  get('prediction-match').classList.toggle('mismatch', !isCorrect);
  get('window-metadata').replaceChildren(...[window.stage,`Samples ${window.start_sample}–${window.end_sample}`,`Experiment ${window.experiment_id}`].map(text => {
    const span = document.createElement('span'); span.textContent = text; return span;
  }));
  get('machine-condition').textContent = `${condition(predicted)} prediction`;
  get('machine-condition').className = `condition-badge ${predicted ? 'worn' : 'unworn'}`;
  get('machine').setCondition(predicted ? 'worn' : 'unworn');
  get('machine').setStage(window.stage);
  const requested = [
    ['S1_CurrentFeedback__mean','Spindle current · mean'],
    ['S1_CurrentFeedback__std','Spindle current · fluctuation'],
    ['S1_OutputPower__mean','Spindle power · mean'],
    ['X1_CurrentFeedback__rms','X-axis current · RMS'],
    ['Y1_OutputPower__ptp','Y-axis power · peak-to-peak']
  ];
  const snapshot = get('feature-snapshot'); snapshot.replaceChildren();
  for (const [name,label] of requested) {
    const index = data.model.features.indexOf(name);
    if (index < 0) continue;
    const row = document.createElement('div'); row.className = 'signal-item';
    const left = document.createElement('div'); left.className = 'signal-name'; left.textContent = label;
    const code = document.createElement('span'); code.className = 'signal-code'; code.textContent = name; left.append(code);
    const right = document.createElement('strong'); right.className = 'signal-value'; right.textContent = featureNumber(window.features[index]);
    row.append(left,right); snapshot.append(row);
  }
}

function renderMetrics() {
  const split = get('metrics-split').value;
  const metrics = data.selected.metrics[split];
  confusion(get('model-confusion'),metrics.confusion_matrix);
  get('metric-details').innerHTML = [
    ['Accuracy',percent(metrics.accuracy)],['Balanced accuracy',percent(metrics.balanced_accuracy)],
    ['Macro F1',score(metrics.macro_f1)],['Worn precision',percent(metrics.precision)],
    ['Worn recall',percent(metrics.recall)],['Worn F1',score(metrics.f1)]
  ].map(([name,value]) => `<div class="metric-line"><span>${name}</span><strong>${value}</strong></div>`).join('');
}

function renderCurve() {
  const selected = Number(get('curve-seed').value);
  const curve = data.curves.find(curve => curve.seed === selected) || data.curves[0];
  if (!curve || !curve.history.length) return;
  const width = Math.max(260, get('loss-chart').clientWidth || 450);
  const height = 240;
  const left=46,right=12,top=12,bottom=32;
  const maxEpoch = Math.max(...curve.history.map(point => point.epoch));
  const maximum = Math.max(...curve.history.flatMap(point => [point.train_loss,point.validation_loss]))*1.05;
  const x = epoch => left+(epoch-1)/Math.max(1,maxEpoch-1)*(width-left-right);
  const y = loss => height-bottom-loss/maximum*(height-top-bottom);
  let grid='';
  for(let i=0;i<5;i++) {
    const value=maximum*i/4,position=y(value);
    grid+=`<line x1="${left}" y1="${position}" x2="${width-right}" y2="${position}" stroke="#e9eef6"/><text x="${left-8}" y="${position+4}" text-anchor="end" fill="#7b8da7" font-size="12">${value.toFixed(2)}</text>`;
  }
  let ticks='';
  for(const epoch of [...new Set([1,Math.round(maxEpoch/2),maxEpoch])]) ticks+=`<text x="${x(epoch)}" y="${height-10}" text-anchor="middle" fill="#7b8da7" font-size="12">${epoch}</text>`;
  const line = key => curve.history.map(point => `${x(point.epoch).toFixed(2)},${y(point[key]).toFixed(2)}`).join(' ');
  get('loss-chart').innerHTML=`<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Training and validation loss for seed ${curve.seed} over ${maxEpoch} epochs"><title>Loss history, seed ${curve.seed}</title>${grid}${ticks}<polyline points="${line('train_loss')}" fill="none" stroke="#386bff" stroke-width="2.2"/><polyline points="${line('validation_loss')}" fill="none" stroke="#e5954d" stroke-width="2.2"/><line x1="${x(curve.best_epoch)}" x2="${x(curve.best_epoch)}" y1="${top}" y2="${height-bottom}" stroke="#9caecc" stroke-dasharray="4 5"/></svg>`;
  get('curve-note').textContent=`Seed ${curve.seed} · best validation-loss epoch: ${curve.best_epoch}. Dashed line marks the restored checkpoint. Horizontal axis: epochs; vertical axis: binary cross-entropy.`;
}

function filteredWindows() {
  const search = get('window-search').value.toLowerCase().trim();
  return data.windows.filter(window => (filter === 'all' || window.split === filter) && (!search || `${window.id} experiment ${window.experiment_id} ${window.stage}`.toLowerCase().includes(search)));
}

function renderTable() {
  const windows = filteredWindows();
  const maximumPage = Math.max(0,Math.ceil(windows.length/pageSize)-1);
  tablePage = Math.min(tablePage,maximumPage);
  const start=tablePage*pageSize;
  const body=get('windows-body'); body.replaceChildren();
  for (const window of windows.slice(start,start+pageSize)) {
    const probability=predictWorn(data.model,window.features);
    const predicted=probability>=data.model.threshold ? 1:0;
    const row=document.createElement('tr');
    const values=[window.id,window.experiment_id,window.split,window.stage,condition(window.label),condition(predicted),percent(probability)];
    for(let index=0;index<values.length;index++) {
      const cell=document.createElement('td');
      const text=document.createElement(index>=2 && index!==3 && index!==6 ? 'span':'span');
      text.textContent=values[index];
      if(index===2) text.className='split-pill';
      if(index===4 || index===5) text.className=`label-pill ${values[index]==='Worn'?'worn':''}`;
      cell.append(text); row.append(cell);
    }
    body.append(row);
  }
  if (!windows.length) { const row=document.createElement('tr');const cell=document.createElement('td');cell.colSpan=7;cell.textContent='No windows match this search.';row.append(cell);body.append(row); }
  get('page-summary').textContent=windows.length ? `${start+1}–${Math.min(start+pageSize,windows.length)} of ${number(windows.length)} windows`:'0 windows';
  get('previous-page').disabled=tablePage===0;
  get('next-page').disabled=tablePage>=maximumPage;
}

function exportPredictions() {
  const windows=filteredWindows();
  const rows=[['window_id','experiment_id','split','stage','actual_worn','predicted_worn','probability_worn']];
  for(const window of windows) {
    const probability=predictWorn(data.model,window.features);
    rows.push([window.id,window.experiment_id,window.split,window.stage,window.label,Number(probability>=data.model.threshold),probability.toFixed(10)]);
  }
  const csv=rows.map(row=>row.map(value=>`"${String(value).replaceAll('"','""')}"`).join(',')).join('\r\n');
  const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8;'}));
  const link=document.createElement('a');link.href=url;link.download=`cnc-predictions-${filter}.csv`;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}

function initialize() {
  const { selected, data_summary: summary }=data;
  get('overview-model').textContent=`ANN · ${selected.feature_count} inputs`;
  get('overview-stats').innerHTML=[
    stat('Prepared windows',number(summary.windows),'From 14 completed experiments'),
    stat('Selected input features',number(selected.feature_count),selected.feature_count === 36 ? 'Current and power / window statistics' : 'Signals and tracking-error statistics'),
    stat('Test balanced accuracy',percent(selected.metrics.test.balanced_accuracy),'Held-out experiments 10, 17 and 18',true),
    stat('Worn-tool recall',percent(selected.metrics.test.recall),'Proportion of worn test windows detected')
  ].join('');
  get('data-stats').innerHTML=[stat('Cleaned readings',number(summary.cleaned_readings),'After cutting and quality filters'),stat('Training windows',number(summary.split_counts.train),'8 machining experiments'),stat('Validation windows',number(summary.split_counts.validation),'3 machining experiments'),stat('Test windows',number(summary.split_counts.test),'3 machining experiments')].join('');
  get('architecture').innerHTML=`<div class="layer"><strong>${selected.feature_count}</strong><span>Input features</span><small>Training-only standardization</small></div><div class="layer-link" aria-hidden="true"></div><div class="layer"><strong>${selected.hidden_units}</strong><span>Hidden neurons</span><small>ReLU activation · L2 penalty</small></div><div class="layer-link" aria-hidden="true"></div><div class="layer"><strong>1</strong><span>Worn probability</span><small>Sigmoid · 3-member average</small></div>`;
  const comparison=get('comparison-body');
  for(const config of data.comparison) {
    const row=document.createElement('tr');
    const chosen=config.feature_count===selected.feature_count && config.hidden_units===selected.hidden_units;
    if(chosen) row.className='selected';
    for(const [index,value] of [config.name,config.feature_count,config.hidden_units,score(config.validation_macro_f1_mean),score(config.validation_macro_f1_std),percent(config.validation_balanced_accuracy_mean)].entries()) {
      const cell=document.createElement('td');cell.textContent=value;
      if(index===0 && chosen){const badge=document.createElement('span');badge.className='selected-label';badge.textContent='Selected';cell.append(badge);}
      row.append(cell);
    }
    comparison.append(row);
  }
  get('curve-seed').replaceChildren(...data.curves.map(curve=>new Option(String(curve.seed),String(curve.seed))));
  get('baseline-results').innerHTML=['train','validation','test'].map(split=>`<div class="baseline-item"><span>${split==='train'?'Training':split==='test'?'Test':'Validation'} macro F1</span><strong>${score(data.baseline.metrics[split].macro_f1)}</strong><small>Balanced accuracy ${percent(data.baseline.metrics[split].balanced_accuracy)}</small></div>`).join('');
  const metadata=data.metadata || {};
  get('run-information').textContent=`Model: ${selected.name}. Seeds: ${selected.seeds.join(', ')}. ${metadata.created_at ? 'Generated: '+metadata.created_at+'.' : ''}`;
  confusion(get('overview-confusion'),selected.metrics.test.confusion_matrix);
  get('data-source-status').textContent = apiAvailable ? 'Recorded experiment API' : 'Static experiment snapshot';
  if (!apiAvailable) {
    get('api-notice').hidden = false;
    get('api-notice').textContent = 'Snapshot mode. Historical twin replay is available when you run the local API server.';
  }
  populateExperiments();renderMetrics();renderTable();showPage();
  get('loading').hidden=true;get('app').hidden=false;
}

get('inspect-split').addEventListener('change',populateExperiments);
get('inspect-experiment').addEventListener('change',populateWindows);
get('inspect-window').addEventListener('change',renderPrediction);
get('metrics-split').addEventListener('change',renderMetrics);
get('curve-seed').addEventListener('change',renderCurve);
get('window-search').addEventListener('input',()=>{tablePage=0;renderTable();});
get('previous-page').addEventListener('click',()=>{tablePage--;renderTable();});
get('next-page').addEventListener('click',()=>{tablePage++;renderTable();});
get('export-predictions').addEventListener('click',exportPredictions);
for(const button of document.querySelectorAll('[data-filter]')) button.addEventListener('click',()=>{
  filter=button.dataset.filter;tablePage=0;
  for(const item of document.querySelectorAll('[data-filter]')) item.setAttribute('aria-pressed',String(item===button));
  renderTable();
});
for(const button of document.querySelectorAll('[data-view]')) button.addEventListener('click',()=>{
  get('machine').setView(button.dataset.view);
  for(const item of document.querySelectorAll('[data-view]')) item.setAttribute('aria-pressed',String(item===button));
});
get('motion-toggle').addEventListener('click',()=>{
  running=!running;get('machine').setRunning(running);
  get('motion-toggle').setAttribute('aria-pressed',String(running));
  get('motion-toggle').textContent=running?'Pause illustration':'Animate illustration';
});
window.addEventListener('hashchange',()=>{showPage();window.scrollTo({top:0,behavior:'instant'});});
new ResizeObserver(()=>{if(data && !get('page-models').hidden) renderCurve();}).observe(get('loss-chart'));

try {
  const loaded = await loadDashboard();
  data = loaded.data;
  apiAvailable = loaded.apiAvailable;
  if(!data.model?.members?.length || !data.windows?.length) throw new Error('The model export is incomplete.');
  let largestDifference=0;
  for(const window of data.windows) largestDifference=Math.max(largestDifference,Math.abs(predictWorn(data.model,window.features)-window.probability));
  if(!Number.isFinite(largestDifference) || largestDifference>1e-7) throw new Error('Browser predictions do not match the saved model.');
  initialize();
} catch(error) {
  get('loading').hidden=true;get('error').hidden=false;
  get('error').textContent=`Unable to open this experiment: ${error.message}`;
  console.error(error);
}
