/** Reporting helpers for the saved experiment; they never fit or select a model. */
export function errorSummary(metrics) {
  const [[tn,fp],[fn,tp]]=metrics.confusion_matrix;
  return {tn,fp,fn,tp,unworn:tn+fp,worn:fn+tp,total:tn+fp+fn+tp};
}

export function experimentRows(data,split) {
  if(!['train','validation','test'].includes(split)) throw new Error('Unknown dataset split.');
  return data.per_experiment.filter(row=>row.split===split).sort((a,b)=>a.experiment_id-b.experiment_id);
}

export function predictionRows(data,{split='all',search=''}={}) {
  if(!['all','train','validation','test'].includes(split)) throw new Error('Unknown dataset split.');
  const query=search.trim().toLowerCase();
  return data.windows.filter(row=>(split==='all'||row.split===split) &&
    (!query||`${row.id} experiment ${row.experiment_id} ${row.stage}`.toLowerCase().includes(query)))
    .map(row=>({...row,predicted_label:Number(row.probability>=data.model.threshold)}));
}
