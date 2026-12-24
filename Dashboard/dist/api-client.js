/** The dashboard and the local API share one origin; no API key is required. */
async function jsonResponse(response) {
  let payload;
  try { payload = await response.json(); }
  catch { throw new Error('The API returned an unreadable response.'); }
  if (!response.ok) throw new Error(payload.error?.message || payload.error || `API request failed (${response.status}).`);
  return payload;
}

export async function loadDashboard(fetcher = fetch) {
  const response = await fetcher('./api/dashboard');
  if (response.status === 404) {
    const snapshot = await fetcher('./data.json');
    return {data: await jsonResponse(snapshot), apiAvailable: false};
  }
  return {data: await jsonResponse(response), apiAvailable: true};
}

export async function predictWindow(windowId, {signal, fetcher = fetch} = {}) {
  if (typeof windowId !== 'string' || !windowId) throw new Error('Select a saved window first.');
  const response = await fetcher('./api/predict', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({window_id: windowId}), signal
  });
  const payload = await jsonResponse(response);
  if (!Number.isFinite(payload.probability_worn) || payload.probability_worn < 0 || payload.probability_worn > 1 || ![0,1].includes(payload.predicted_label)) {
    throw new Error('The API returned an invalid prediction.');
  }
  return payload;
}
