const $ = id => document.getElementById(id);
const fmt = (value, digits = 2) => Number(value).toFixed(digits);
let timeline = [];
let active = 0;
const canvas = $('chart');

function table(target, headings, rows) {
  const wrap = document.createElement('div');
  wrap.className = 'table-wrap';
  const grid = document.createElement('table');
  const header = grid.createTHead().insertRow();
  for (const heading of headings) {
    const th = document.createElement('th');
    th.scope = 'col';
    th.textContent = heading;
    header.append(th);
  }
  const body = grid.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    for (const value of row) tr.insertCell().textContent = value;
  }
  wrap.append(grid);
  $(target).replaceChildren(wrap);
}

function selection() {
  if ($('period').value === 'first') return timeline.slice(0, 96);
  const storm = timeline.reduce((low, row, i) => row.actual < timeline[low].actual ? i : low, 0);
  const start = Math.max(0, Math.min(timeline.length - 96, storm - 48));
  return timeline.slice(start, start + 96);
}

function draw() {
  if (!timeline.length) return;
  const rows = selection();
  const model = $('model').value;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (!w || !h) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = w * ratio;
  canvas.height = h * ratio;
  const ctx = canvas.getContext('2d');
  ctx.scale(ratio, ratio);
  const values = rows.flatMap(row => [row.actual, row[model]]);
  const lo = Math.min(...values) - 4, hi = Math.max(...values) + 4;
  const times = rows.map(row => Date.parse(row.target_time.replace(' ', 'T') + 'Z'));
  const x = i => 44 + (times[i] - times[0]) / (times.at(-1) - times[0]) * (w - 56);
  const y = n => 12 + (hi - n) / (hi - lo) * (h - 42);
  ctx.font = '11px Consolas';
  ctx.fillStyle = '#a7b8c8';
  for (let tick = 0; tick <= 4; tick++) {
    const n = hi - tick * (hi - lo) / 4;
    ctx.fillText(fmt(n, 0), 2, y(n) + 4);
    ctx.strokeStyle = '#263747';
    ctx.beginPath(); ctx.moveTo(44, y(n)); ctx.lineTo(w - 12, y(n)); ctx.stroke();
  }
  for (const [key, color] of [['actual', '#7cf3d3'], [model, '#ffb378']]) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    rows.forEach((row, i) => i ? ctx.lineTo(x(i), y(row[key])) : ctx.moveTo(x(i), y(row[key])));
    ctx.stroke();
  }
  const index = Math.min(active, rows.length - 1);
  ctx.strokeStyle = '#a7b8c8';
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(x(index), 10); ctx.lineTo(x(index), h - 30); ctx.stroke();
  ctx.fillText(rows[0].target_time.slice(5, 10), 44, h - 8);
  ctx.fillText(rows.at(-1).target_time.slice(5, 10), w - 47, h - 8);
  const point = rows[index];
  $('point').textContent = point.target_time + ' UTC · Measured ' + fmt(point.actual) + ' nT · ' + model + ' ' + fmt(point[model]) + ' nT';
}

$('model').addEventListener('change', draw);
$('period').addEventListener('change', () => { active = 0; draw(); });
canvas.addEventListener('pointermove', event => {
  if (!timeline.length) return;
  const rows = selection();
  const start = Date.parse(rows[0].target_time.replace(' ', 'T') + 'Z');
  const end = Date.parse(rows.at(-1).target_time.replace(' ', 'T') + 'Z');
  const time = start + (end - start) * (event.offsetX - 44) / (canvas.clientWidth - 56);
  active = rows.reduce((best, row, i) => Math.abs(Date.parse(row.target_time.replace(' ', 'T') + 'Z') - time) <
    Math.abs(Date.parse(rows[best].target_time.replace(' ', 'T') + 'Z') - time) ? i : best, 0);
  draw();
});
canvas.tabIndex = 0;
canvas.addEventListener('keydown', event => {
  if (!timeline.length || !['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
  event.preventDefault();
  active = Math.max(0, Math.min(selection().length - 1, active + (event.key === 'ArrowRight' ? 1 : -1)));
  draw();
});
new ResizeObserver(draw).observe(canvas);

async function loadBenchmark() {
  try {
    const response = await fetch('/api/benchmark');
    if (!response.ok) throw Error('Experiment data unavailable.');
    const data = await response.json();
    timeline = data.timeline;
    $('count').textContent = timeline.length.toLocaleString();
    $('mae').textContent = fmt(data.models.find(row => row.model === 'Proposed').mae_nt) + ' nT';
    table('comparison', ['Model', 'MAE ↓', 'RMSE ↓', 'R² ↑', 'MAPE %', 'Direction %', 'Storm MAE ↓', 'Params (M)', 'Latency ms'],
      data.models.map(row => [row.model, fmt(row.mae_nt), fmt(row.rmse_nt), fmt(row.r2, 3), fmt(row.mape_pct),
        fmt(row.direction_accuracy_pct), fmt(row.disturbed_mae_nt), fmt(row.params_m, 6), fmt(row.latency_ms)]));
    table('ablations', ['Variant', 'MAE (nT)', 'Δ MAE (nT)', 'Storm MAE (nT)', 'Latency ms'],
      data.ablations.map(row => [row.variant, fmt(row.mae_nt), fmt(row.delta_mae_nt), fmt(row.disturbed_mae_nt), fmt(row.latency_ms)]));
    table('errors', ['Target (UTC)', 'Measured (nT)', 'Forecast (nT)', 'Persistence (nT)', 'Absolute error'],
      data.failures.map(row => [row.target_time, fmt(row.actual), fmt(row.Proposed), fmt(row.Persistence), fmt(row.absolute_error)]));
    draw();
  } catch (error) {
    $('data-error').textContent = error.message;
  }
}

$('forecast-form').addEventListener('submit', async event => {
  event.preventDefault();
  const button = event.currentTarget.querySelector('button');
  const file = $('csv').files[0];
  button.disabled = true;
  $('result').hidden = true;
  $('message').textContent = 'Running forecast…';
  try {
    const response = await fetch('/api/predict', {method:'POST', headers:{'Content-Type':'text/plain'}, body:file ? await file.text() : ''});
    const data = await response.json();
    if (!response.ok) throw Error(typeof data.detail === 'string' ? data.detail : 'Use a CSV with the four required columns.');
    $('reading').textContent = fmt(data.prediction) + ' nT';
    $('interval').textContent = '90% nominal validation interval · ' + fmt(data.confidence.lower_nt) + ' to ' + fmt(data.confidence.upper_nt) + ' nT · ' + fmt(data.latency_ms) + ' ms model inference';
    $('reference').textContent = 'Grouped Shapley values relative to a training-mean forecast of ' + fmt(data.explanation.baseline_nt) + ' nT.';
    const contributions = Object.entries(data.explanation.contributions_nt);
    const max = Math.max(1, ...contributions.map(([, value]) => Math.abs(value)));
    $('attribution').replaceChildren();
    for (const [name, value] of contributions) {
      const row = document.createElement('div');
      row.className = 'bars';
      const label = document.createElement('span'), track = document.createElement('div'), bar = document.createElement('span'), reading = document.createElement('span');
      label.textContent = name;
      reading.textContent = (value >= 0 ? '+' : '') + fmt(value) + ' nT';
      track.className = 'track';
      bar.style.width = (100 * Math.abs(value) / max) + '%';
      if (value < 0) bar.style.background = 'var(--amber)';
      track.append(bar); row.append(label, track, reading); $('attribution').append(row);
    }
    $('result').hidden = false;
    $('message').textContent = '';
  } catch (error) {
    $('message').textContent = error.message;
  } finally {
    button.disabled = false;
  }
});
loadBenchmark();
