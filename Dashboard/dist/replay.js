import './machine.js';

/** Index of the most recent real sample; never selects a future reading. */
export function findReadingIndex(readings, time) {
  let low = 0, high = readings.length - 1, result = -1;
  while (low <= high) {
    const middle = (low + high) >> 1;
    if (readings[middle].time_seconds <= time + 1e-8) { result = middle; low = middle + 1; }
    else high = middle - 1;
  }
  return result;
}

/** Windows are eligible only after their last source reading has been reached. */
export function latestCompletedWindow(windows, sampleIndex) {
  let result = null;
  for (const window of windows) {
    if (window.end_sample <= sampleIndex && (!result || window.end_sample > result.end_sample)) result = window;
  }
  return result;
}

const displayNumber = value => Number.isFinite(value) ? (Math.abs(value) > 0 && Math.abs(value) < .001 ? value.toExponential(3) : value.toLocaleString('en-US', {maximumSignificantDigits:5})) : '—';
const labelText = label => Number(label) === 1 ? 'Worn' : 'Unworn';

async function fetchJSON(url, options = {}) {
  const response = await fetch(url, options);
  let payload;
  try { payload = await response.json(); }
  catch { throw new Error('The local API did not return JSON. Start python Program/serve_api.py and open its dashboard address.'); }
  if (!response.ok) throw new Error(payload.error?.message || payload.error || `API request failed (${response.status}).`);
  return payload;
}

export async function initializeReplay(container, {model,selected} = {}) {
  container.innerHTML = `<div class="replay-view">
    <div class="replay-heading"><div><p class="eyebrow">ANN PREDICTION / DIGITAL TWIN CONCEPT</p><h1>ANN prediction simulation</h1><p class="subtitle">Replay real inputs and see how the trained model classifies each completed window.</p></div><span class="replay-mode">RECORDED INPUTS · REAL ANN OUTPUT</span></div>
    <div class="replay-failure" data-role="failure" role="alert" hidden><span data-role="failure-text"></span><button type="button" class="button secondary" data-role="retry">Retry API</button></div>
    <section class="panel"><div class="replay-controls"><label>Experiment<select data-role="experiment" disabled aria-label="Replay experiment"></select></label><button type="button" class="button primary" data-role="play" disabled>Play</button><button type="button" class="button secondary" data-role="reset" disabled>Reset</button><label class="replay-speed">Playback speed<select data-role="speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="5">5×</option><option value="10">10×</option></select></label></div>
      <div class="replay-timeline"><label>Estimated source clock<input type="range" data-role="timeline" min="0" max="1" step="0.1" value="0" disabled></label><div class="replay-time-labels"><span data-role="start-time">—</span><strong data-role="current-time">—</strong><span data-role="end-time">—</span></div></div>
      <div class="replay-status-line"><span class="replay-status" data-role="status" aria-live="polite">Connecting to the local API…</span><span class="replay-status-note">100 ms source interval assumed · excluded gaps retained</span></div><div class="replay-experiment-info" data-role="experiment-info"></div>
    </section>
    <section class="panel simulation-flow"><h2>How the ANN makes a prediction</h2><p data-role="model-steps">20 consecutive readings → window statistics → trained ANN → worn/unworn probability</p><strong data-role="window-progress-label" aria-live="polite">Waiting for a window</strong><div class="simulation-progress" data-role="window-progress" aria-label="Readings collected in the current prepared window"></div><details><summary>Inspect the completed window's model inputs</summary><div class="simulation-feature-grid" data-role="model-features"></div></details><p class="simulation-note">Feature statistics were prepared by the cleaning pipeline. They are revealed only after their complete window has ended. The API applies the saved training scaler and trained weights; recorded labels are used for comparison only.</p></section>
    <div class="replay-main"><section class="replay-machine"><div class="replay-machine-head"><p>TOOL-CONDITION VISUALIZATION</p><h2>3D view follows the ANN output</h2></div><cnc-machine data-role="machine"></cnc-machine><div class="replay-machine-foot"><span>Illustrative axis mapping, recorded positions</span><span>Tool colour follows prediction · not physical wear</span></div></section>
    <section class="panel replay-reading"><div class="replay-reading-header"><p class="eyebrow">MOST RECENT RETAINED READING</p><h2 data-role="sample">Waiting for readings</h2><span class="replay-stage" data-role="stage">—</span></div><div class="replay-positions"><div class="replay-position"><span>X position</span><strong data-role="position-x">—</strong></div><div class="replay-position"><span>Y position</span><strong data-role="position-y">—</strong></div><div class="replay-position"><span>Z position</span><strong data-role="position-z">—</strong></div></div><div class="replay-value-row"><span>Spindle current</span><strong data-role="current">—</strong></div><div class="replay-value-row"><span>Spindle velocity</span><strong data-role="velocity">—</strong></div><div class="replay-value-row"><span>Spindle power</span><strong data-role="power">—</strong></div><div class="replay-value-row"><span>Recorded experiment condition</span><strong data-role="recorded">—</strong></div><div class="replay-prediction"><span class="replay-prediction-label" data-role="prediction-label">Latest completed-window prediction</span><strong class="replay-prediction-value" data-role="prediction">Waiting for a full window</strong><span class="replay-prediction-note" data-role="prediction-note">Predictions appear only after a window's last source sample is reached.</span></div></section></div>
    <div class="replay-chart-grid"><section class="panel replay-chart-panel"><h3>Spindle current</h3><span class="replay-chart-unit">Source units · separate scale</span><div class="replay-chart" data-chart="spindle_current"></div></section><section class="panel replay-chart-panel"><h3>Spindle velocity</h3><span class="replay-chart-unit">Source units · separate scale</span><div class="replay-chart" data-chart="spindle_velocity"></div></section><section class="panel replay-chart-panel"><h3>Spindle power</h3><span class="replay-chart-unit">Source units · separate scale</span><div class="replay-chart" data-chart="spindle_power"></div></section></div>
    <p class="replay-footnote">Charts show up to 60 retained readings. Blank intervals preserve excluded source-data gaps; the last real machine pose is held during a gap. Positions are normalized within each experiment for illustration, not a validated physical simulation. ANN probabilities are uncalibrated; this model's false-alarm rate is high.</p>
  </div>`;

  const get = role => container.querySelector(`[data-role="${role}"]`);
  const machine = get('machine');
  const featureNames=model?.features;
  if(model&&selected)get('model-steps').textContent=`20 readings → ${model.features.length} window features → saved training scaler → ${selected.hidden_units} ReLU neurons → sigmoid output → mean of ${model.members.length} ANN members`;
  for(let index=0;index<20;index++){const slot=document.createElement('i');slot.setAttribute('aria-hidden','true');get('window-progress').append(slot);}
  let experiments = [], readings = [], windows = [], bounds = {};
  let clock = 0, playing = false, frame = null, lastFrame = null;
  let activeController = null, generation = 0, destroyed = false;
  let lastIndex = -2, lastGap = null, predictionId = null;
  const predictionCache = new Map();

  function controlsEnabled(enabled) {
    for (const name of ['play','reset','timeline']) get(name).disabled = !enabled;
  }

  function status(text, style = '') {
    get('status').textContent = text;
    get('status').className = `replay-status ${style}`;
  }

  function pause() {
    playing = false; lastFrame = null;
    if (frame !== null) cancelAnimationFrame(frame);
    frame = null; get('play').textContent = 'Play';
    if (readings.length) status('Paused at a recorded source reading');
  }

  function showFailure(error) {
    get('failure').hidden = false;
    get('failure-text').textContent = error.message || String(error);
  }

  function renderCharts(index) {
    const subset = readings.slice(Math.max(0,index-59),index+1);
    for (const host of container.querySelectorAll('[data-chart]')) {
      const key = host.dataset.chart;
      const points = subset.filter(reading => Number.isFinite(reading[key]));
      if (!points.length) { host.textContent='No retained measurements at this position.'; continue; }
      const width = Math.max(240,host.clientWidth || 330), height=190;
      const left=47,right=10,top=12,bottom=31;
      const first=points[0].time_seconds, last=Math.max(clock,first+.1);
      const values=points.map(reading=>reading[key]);
      let low=Math.min(...values), high=Math.max(...values);
      const padding=Math.max((high-low)*.1,Math.abs(high)*.02,1e-9);
      low-=padding;high+=padding;
      const x=time=>left+(time-first)/(last-first)*(width-left-right);
      const y=value=>height-bottom-(value-low)/(high-low)*(height-top-bottom);
      let grid='',path='',prior=null,gaps='';
      for (let tick=0;tick<3;tick++) {
        const value=low+(high-low)*tick/2;
        const text=Math.abs(value)>0 && (Math.abs(value)<.01 || Math.abs(value)>9999) ? value.toExponential(1) : value.toFixed(1);
        grid+=`<line x1="${left}" x2="${width-right}" y1="${y(value)}" y2="${y(value)}" stroke="#e8eef6"/><text x="${left-7}" y="${y(value)+4}" text-anchor="end" fill="#7488a5" font-size="12">${text}</text>`;
      }
      for (const point of points) {
        const separated = prior && point.sample_index-prior.sample_index>1;
        if(separated) gaps+=`<rect x="${x(prior.time_seconds+.1)}" y="${top}" width="${Math.max(0,x(point.time_seconds)-x(prior.time_seconds+.1))}" height="${height-top-bottom}" fill="#eff2f7"/>`;
        path+=`${!prior || separated?'M':'L'}${x(point.time_seconds).toFixed(2)},${y(point[key]).toFixed(2)} `;
        prior=point;
      }
      if (clock>points.at(-1).time_seconds+.11) gaps+=`<rect x="${x(points.at(-1).time_seconds+.1)}" y="${top}" width="${Math.max(0,x(clock)-x(points.at(-1).time_seconds+.1))}" height="${height-top-bottom}" fill="#eff2f7"/>`;
      const latest=points.at(-1);
      host.innerHTML=`<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${key.replaceAll('_',' ')} over the estimated source clock; excluded-data gaps are blank"><title>Recorded readings; no interpolation across removed samples</title>${gaps}${grid}<path d="${path}" fill="none" stroke="#386bff" stroke-width="2"/><circle cx="${x(latest.time_seconds)}" cy="${y(latest[key])}" r="3" fill="#386bff"/><text x="${left}" y="${height-8}" fill="#7488a5" font-size="12">${first.toFixed(1)} s</text><text x="${width-right}" y="${height-8}" text-anchor="end" fill="#7488a5" font-size="12">${last.toFixed(1)} s</text></svg>`;
    }
  }

  function updatePrediction(reading) {
    const candidate = latestCompletedWindow(windows,reading.sample_index);
    if (!candidate) {
      predictionId = null;
      get('prediction').textContent='Waiting for a full window';
      get('prediction-note').textContent="No complete 20-reading window has ended at this position.";
      machine.setCondition('unknown');
      get('model-features').replaceChildren();
      return;
    }
    if (predictionId===candidate.id) return;
    predictionId=candidate.id;
    const featureHost=get('model-features');featureHost.replaceChildren();
    for(let index=0;index<candidate.features.length;index++){
      const item=document.createElement('div');item.className='simulation-feature';
      const name=document.createElement('span');name.textContent=featureNames?.[index]||`Input feature ${index+1}`;
      const value=document.createElement('strong');value.textContent=displayNumber(candidate.features[index]);
      item.append(name,value);featureHost.append(item);
    }
    get('prediction').textContent='Calculating…';
    get('prediction-note').textContent=`Window ${candidate.id} · samples ${candidate.start_sample}–${candidate.end_sample}`;
    const token=generation;
    if (!predictionCache.has(candidate.id)) predictionCache.set(candidate.id,fetchJSON('/api/predict',{
      method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({window_id:candidate.id}),signal:activeController.signal
    }));
    predictionCache.get(candidate.id).then(result=>{
      if(destroyed || token!==generation || predictionId!==candidate.id) return;
      const current=readings[findReadingIndex(readings,clock)];
      if(!current || candidate.end_sample>current.sample_index) return;
      get('prediction').textContent=`${result.predicted_condition==='worn'?'Worn':'Unworn'} · ${(result.probability_worn*100).toFixed(1)}%`;
      get('prediction-note').textContent=`Probability of worn · window ${candidate.id} · samples ${candidate.start_sample}–${candidate.end_sample}. Most recent completed window; threshold 0.50.`;
      machine.setCondition(result.predicted_condition);
    }).catch(error=>{
      if(error.name==='AbortError' || token!==generation || destroyed || predictionId!==candidate.id) return;
      get('prediction').textContent='Prediction unavailable';
      get('prediction-note').textContent=error.message;
      machine.setCondition('unknown');
    });
  }

  function render(force=false) {
    if (!readings.length || destroyed) return;
    const index=findReadingIndex(readings,clock);
    if(index<0) return;
    const reading=readings[index],next=readings[index+1];
    const gap=Boolean(next && next.sample_index-reading.sample_index>1 && clock>reading.time_seconds+.10001 && clock<next.time_seconds-.00001);
    const active=windows.find(window=>window.start_sample<=reading.sample_index&&reading.sample_index<=window.end_sample);
    const collected=active?reading.sample_index-active.start_sample+1:0;
    get('window-progress-label').textContent=active?`Window ${active.id}: ${collected} / 20 readings${collected===20?' · complete':''}`:'Between prepared windows · waiting for the next valid sequence';
    for(const [index,slot]of [...get('window-progress').children].entries())slot.className=index<collected?'filled':'';
    get('timeline').value=String(clock);
    get('current-time').textContent=`${clock.toFixed(1)} s`;
    if(gap) status(`Excluded-data gap · holding source sample ${reading.sample_index}`,'gap');
    else if(playing) status('Playing recorded experiment');
    else if(index===readings.length-1) status('Experiment replay complete');
    else status('Paused at a recorded source reading');
    if(force || index!==lastIndex || gap!==lastGap) {
      get('sample').textContent=`Source sample ${reading.sample_index}`;
      get('stage').textContent=reading.stage;
      for(const axis of ['x','y','z']) get(`position-${axis}`).textContent=displayNumber(reading.position[axis]);
      get('current').textContent=displayNumber(reading.spindle_current);
      get('velocity').textContent=displayNumber(reading.spindle_velocity);
      get('power').textContent=displayNumber(reading.spindle_power);
      machine.setTelemetry(reading,bounds);
      updatePrediction(reading);
      renderCharts(index);
      lastIndex=index;lastGap=gap;
    } else if(gap) renderCharts(index);
  }

  function tick(timestamp) {
    if(!playing || destroyed) return;
    if(document.hidden || container.hidden) { pause();return; }
    if(lastFrame!==null) clock=Math.min(readings.at(-1).time_seconds,clock+(timestamp-lastFrame)/1000*Number(get('speed').value));
    lastFrame=timestamp;render();
    if(clock>=readings.at(-1).time_seconds) { pause();render(true);return; }
    frame=requestAnimationFrame(tick);
  }

  async function loadExperiment() {
    pause();activeController?.abort();activeController=new AbortController();
    const signal=activeController.signal,token=++generation;
    controlsEnabled(false);predictionCache.clear();predictionId=null;
    readings=[];windows=[];lastIndex=-2;lastGap=null;
    machine.setCondition('unknown');get('prediction').textContent='Waiting for a full window';
    get('failure').hidden=true;status('Loading retained readings from the API…');
    const id=Number(get('experiment').value);
    try {
      const windowResponse=await fetchJSON(`/api/windows?experiment_id=${id}`,{signal});
      const loaded=[];let offset=0,metadata;
      do {
        const result=await fetchJSON(`/api/experiments/${id}/readings?offset=${offset}&limit=1000`,{signal});
        metadata=result;loaded.push(...result.readings);offset=result.next_offset;
      } while(offset!==null && offset!==undefined);
      if(token!==generation || destroyed) return;
      if(!loaded.length) throw new Error('This experiment has no retained readings for replay.');
      loaded.sort((a,b)=>a.sample_index-b.sample_index);
      readings=loaded;windows=windowResponse.windows.sort((a,b)=>a.end_sample-b.end_sample);
      for(const axis of ['x','y','z']) {
        const values=readings.map(reading=>reading.position[axis]).filter(Number.isFinite);
        bounds[axis]=[Math.min(...values),Math.max(...values)];
      }
      clock=readings[0].time_seconds;
      get('timeline').min=String(clock);get('timeline').max=String(readings.at(-1).time_seconds);
      get('start-time').textContent=`${clock.toFixed(1)} s`;
      get('end-time').textContent=`${readings.at(-1).time_seconds.toFixed(1)} s`;
      get('recorded').textContent=labelText(metadata.label);
      get('experiment-info').textContent=`Experiment ${id} · ${metadata.split} · ${readings.length.toLocaleString('en-US')} retained readings · ${windows.length} complete windows. Original source sample indices determine playback timing.`;
      controlsEnabled(true);render(true);
    } catch(error) {
      if(error.name==='AbortError' || token!==generation || destroyed) return;
      status('Replay unavailable','error');showFailure(error);
    }
  }

  async function connect() {
    try {
      get('failure').hidden=true;status('Connecting to the local API…');
      const result=await fetchJSON('/api/experiments');
      if(destroyed) return;
      experiments=result.experiments;
      if(!experiments.length) throw new Error('The API returned no prepared experiments.');
      get('experiment').replaceChildren(...experiments.map(experiment=>new Option(`Experiment ${experiment.experiment_id} · ${labelText(experiment.label)} · ${experiment.split}`,String(experiment.experiment_id))));
      if(experiments.some(experiment=>experiment.experiment_id===17))get('experiment').value='17';
      get('experiment').disabled=false;
      await loadExperiment();
    } catch(error) { if(!destroyed) {status('Local API unavailable','error');showFailure(error);} }
  }

  get('experiment').addEventListener('change',loadExperiment);
  get('retry').addEventListener('click',connect);
  get('play').addEventListener('click',()=>{
    if(playing) { pause();render(true);return; }
    if(!readings.length) return;
    if(clock>=readings.at(-1).time_seconds) {clock=readings[0].time_seconds;predictionId=null;render(true);}
    playing=true;lastFrame=null;get('play').textContent='Pause';frame=requestAnimationFrame(tick);
  });
  get('reset').addEventListener('click',()=>{pause();clock=readings[0].time_seconds;predictionId=null;render(true);});
  get('timeline').addEventListener('input',()=>{pause();clock=Number(get('timeline').value);render(true);});
  const resizeObserver=new ResizeObserver(()=>{if(readings.length && !container.hidden) renderCharts(findReadingIndex(readings,clock));});
  for(const chart of container.querySelectorAll('[data-chart]')) resizeObserver.observe(chart);
  await connect();
  return {pause,destroy(){destroyed=true;pause();activeController?.abort();resizeObserver.disconnect();container.replaceChildren();}};
}
