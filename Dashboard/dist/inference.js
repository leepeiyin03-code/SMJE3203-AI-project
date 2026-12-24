/** Apply the exported training scaler and average the selected ANN members. */
export function predictWorn(model, features) {
  if (!Array.isArray(features) || features.length !== model.features.length || !features.every(Number.isFinite)) {
    throw new Error(`Expected ${model.features.length} finite, ordered feature values.`);
  }
  const scaled = features.map((value, index) => (value - model.mean[index]) / model.scale[index]);
  let total = 0;
  for (const member of model.members) {
    let layer = scaled;
    for (let index = 0; index < member.coefs.length; index++) {
      const weights = member.coefs[index];
      const bias = member.intercepts[index];
      const last = index === member.coefs.length - 1;
      const next = bias.map((offset, output) => {
        let value = offset;
        for (let input = 0; input < layer.length; input++) value += layer[input] * weights[input][output];
        return last ? (value >= 0 ? 1 / (1 + Math.exp(-value)) : Math.exp(value) / (1 + Math.exp(value))) : Math.max(0, value);
      });
      layer = next;
    }
    total += layer[0];
  }
  return total / model.members.length;
}
