// MLus Playground: a simulated clock, GPUs and workers around the real
// scheduling core (Rust -> wasm32). Every admission decision, reservation and
// profile update below comes from `mlus_call`, not from JavaScript.
const $ = (id) => document.getElementById(id);
const GPU_COLORS = ['#0891b2', '#7c3aed', '#db2777', '#16a34a'];
const STATE_JA = {
  queued: '待機', running: '実行中', waiting_resume: 'ckpt待機', succeeded: '完了',
  failed: '失敗', rejected: '拒否',
};

// ---------- WebAssembly bridge ----------
let wasm;
async function loadEngine() {
  const res = await fetch('mlus_web.wasm');
  if (!res.ok) throw new Error(`mlus_web.wasm: HTTP ${res.status}`);
  const { instance } = await WebAssembly.instantiate(await res.arrayBuffer(), {});
  wasm = instance.exports;
}
function call(request) {
  const input = new TextEncoder().encode(JSON.stringify(request));
  const ptr = wasm.mlus_alloc(input.length);
  new Uint8Array(wasm.memory.buffer, ptr, input.length).set(input);
  const out = wasm.mlus_call(ptr, input.length);
  wasm.mlus_free(ptr, input.length);
  const bytes = new Uint8Array(wasm.memory.buffer, out, wasm.mlus_result_len());
  const answer = JSON.parse(new TextDecoder().decode(bytes));
  if (answer.error) throw new Error(answer.error);
  return answer.ok;
}

// ---------- Scenarios ----------
const job = (o) => ({ vram: 7000, actual: undefined, duration: 5, priority: 0, profile: '', cooperative: false, every: 2, ...o });
const SCENARIOS = {
  basic: {
    name: '1. 基本: 予約・待機・優先度',
    desc: '8 GiB と 12 GiB の2台。7000/11000 MiB のジョブは best-fit で別々のGPUへ。容量不足の後続は待機し、優先度の高いジョブから空いたGPUに入ります。',
    gpus: [8192, 12288], margin: 512,
    plan: [
      [0, job({ vram: 7000, duration: 5 })],
      [0, job({ vram: 11000, duration: 7 })],
      [1, job({ vram: 4000, duration: 3 })],
      [1, job({ vram: 7000, duration: 3, priority: 5 })],
      [2, job({ vram: 9000, duration: 2 })],
    ],
  },
  profile: {
    name: '2. プロファイル学習: 申告不足 → OOM → 次回は安全に',
    desc: '申告7000 MiBだが実際は8200 MiB使うモデル。最初の2つは予約上は同時に入るが、実使用合計が16 GiBを超えて片方がOOM(シミュレーション)。報告からGPU別プロファイルを学習し、後から投入した同じキーのジョブは8328 MiBで予約されて直列に実行されます。',
    gpus: [16384], margin: 512,
    plan: [
      [0, job({ vram: 7000, actual: 8200, duration: 4, profile: 'resnet:bs64:fp16' })],
      [0, job({ vram: 7000, actual: 8200, duration: 4, profile: 'resnet:bs64:fp16' })],
      [5, job({ vram: 7000, actual: 8200, duration: 3, profile: 'resnet:bs64:fp16' })],
      [5, job({ vram: 7000, actual: 8200, duration: 3, profile: 'resnet:bs64:fp16' })],
    ],
  },
  checkpoint: {
    name: '3. 協調チェックポイント: 高優先度ジョブへの受け渡し',
    desc: '8 GiB 1台を長い学習ジョブ(--cooperative, 2 tickごとに保存して exit 75)が使用中。tick 1 に優先度10の急ぎジョブが到着し、次のチェックポイントで予約を受け取ります。学習は同じGPUで続きから再開します。',
    gpus: [8192], margin: 512,
    plan: [
      [0, job({ vram: 7000, duration: 8, cooperative: true, every: 2, profile: 'cpu-linear:fixed-shape' })],
      [1, job({ vram: 7000, duration: 3, priority: 10 })],
    ],
  },
  rush: {
    name: '4. 混雑: 9ジョブを3台に詰める',
    desc: '8/16/24 GiB の3台に大小9ジョブ。best-fit で小さいGPUから埋まり、大きなジョブは入れる場所ができるまで待ちます。margin を変えて結果を比べてみてください。',
    gpus: [8192, 16384, 24576], margin: 512,
    plan: [
      [0, job({ vram: 20000, duration: 6 })],
      [0, job({ vram: 6000, duration: 3 })],
      [0, job({ vram: 12000, duration: 5 })],
      [0, job({ vram: 3000, duration: 2 })],
      [1, job({ vram: 15000, duration: 4, priority: 3 })],
      [1, job({ vram: 2000, duration: 6 })],
      [2, job({ vram: 23000, duration: 3 })],
      [2, job({ vram: 7500, duration: 4 })],
      [3, job({ vram: 30000, duration: 2 })],
    ],
  },
  free: {
    name: '5. 自由に遊ぶ (空のGPU)',
    desc: '環境設定でGPU構成とmarginを選び、右上のフォームから自由にジョブを投入してください。',
    gpus: null, margin: null, plan: [],
  },
};

// ---------- Simulation state ----------
let S;
function fresh(gpuSizes, margin) {
  S = {
    tick: 0, nextId: 1, nextTicket: 1, margin,
    gpus: gpuSizes.map((total, i) => ({ uuid: `SIM-GPU-${i}`, total_mib: total, used_mib: 0, utilization: 0 })),
    jobs: [], sim: {}, profiles: {}, plan: [], log: [], available: [],
    stats: { oom: 0, checkpoints: 0, launches: 0, peakReservedPct: 0 },
  };
}

function submit(spec) {
  const id = S.nextId++;
  const request = {
    command: ['python3', 'train.py'], vram_mib: Number(spec.vram), priority: Number(spec.priority) || 0,
    profile: spec.profile ? String(spec.profile) : null, cooperative: !!spec.cooperative,
  };
  S.jobs.push({
    id, request, state: 'queued', gpu: null, pid: null, exit_code: null, message: 'queued',
    reservation_mib: 0, memory_report: null, report_error: null, attempts: 0,
    queue_ticket: S.nextTicket++, checkpoint: null,
  });
  S.sim[id] = {
    spec: { ...spec }, duration: Number(spec.duration), actual: Number(spec.actual ?? spec.vram),
    every: Number(spec.every) || 2, progress: 0, submitted: S.tick, firstStart: null, finished: null,
    history: [], startedAt: null,
  };
  log(`<b>#${id}</b> 投入: ${request.vram_mib} MiB, 優先度 ${request.priority}${request.profile ? `, profile ${escapeHtml(request.profile)}` : ''}${request.cooperative ? ', cooperative' : ''}`);
  return id;
}

function log(html, cls = '') { S.log.push({ tick: S.tick, html, cls }); }

function memoryReport(sim, outcome, gpu) {
  const reserved = Math.min(sim.actual, gpu.total_mib);
  return { schema_version: 1, measurement: 'simulation', outcome, peak_allocated_mib: Math.floor(reserved * 0.92), peak_reserved_mib: reserved };
}
function observe(j, outcome) {
  if (!j.request.profile) return;
  const gpu = S.gpus.find((g) => g.uuid === j.gpu);
  const report = memoryReport(S.sim[j.id], outcome, gpu);
  S.profiles = call({ op: 'observe', profiles: S.profiles, key: j.request.profile, gpu: j.gpu, report, attempted_reservation_mib: j.reservation_mib }).profiles;
  j.memory_report = report;
}

function schedule() {
  const before = new Set(S.jobs.filter((j) => j.state === 'running').map((j) => j.id));
  const out = call({ op: 'schedule', world: { gpus: S.gpus, jobs: S.jobs, profiles: S.profiles, margin_mib: S.margin } });
  S.jobs = out.jobs;
  S.available = out.available_mib;
  for (const j of S.jobs) {
    if (j.state === 'running' && !before.has(j.id)) {
      const sim = S.sim[j.id];
      sim.startedAt = S.tick;
      if (sim.firstStart === null) sim.firstStart = S.tick;
      S.stats.launches++;
      const gi = S.gpus.findIndex((g) => g.uuid === j.gpu);
      const resumed = j.checkpoint ? ` (step ${j.checkpoint.step} から再開)` : '';
      const extra = j.reservation_mib !== j.request.vram_mib ? ` ← プロファイルにより申告${j.request.vram_mib}から増加` : '';
      log(`<b>#${j.id}</b> 起動 → GPU${gi}, 予約 ${j.reservation_mib} MiB${extra}, attempt ${j.attempts}${resumed}`, 'good');
    }
    if (j.state === 'rejected' && !S.sim[j.id].finished) {
      S.sim[j.id].finished = S.tick;
      log(`<b>#${j.id}</b> 拒否: どのGPUの容量−marginにも収まらない`, 'bad');
    }
  }
  const total = S.gpus.reduce((n, g) => n + g.total_mib, 0);
  const reserved = S.jobs.filter((j) => j.state === 'running').reduce((n, j) => n + j.reservation_mib, 0);
  S.stats.peakReservedPct = Math.max(S.stats.peakReservedPct, (100 * reserved) / total);
}

function runPlan() {
  for (const [at, spec] of S.plan) if (at === S.tick) submit(spec);
}

function record() {
  for (const j of S.jobs) {
    const sim = S.sim[j.id];
    let code = 'd';
    if (j.state === 'queued') code = 'q';
    else if (j.state === 'running') code = `r${S.gpus.findIndex((g) => g.uuid === j.gpu)}`;
    else if (j.state === 'waiting_resume') code = 'c';
    else if ((j.state === 'failed' || j.state === 'rejected') && sim.finished === S.tick) code = 'o';
    sim.history[S.tick] = code;
  }
}

function advance() {
  S.tick++;
  // 1) Simulated OOM: the reservation is advisory. If the *actual* usage of
  //    workers on a GPU exceeds its capacity, the newest worker crashes.
  for (const gpu of S.gpus) {
    const running = S.jobs.filter((j) => j.state === 'running' && j.gpu === gpu.uuid)
      .sort((a, b) => S.sim[b.id].startedAt - S.sim[a.id].startedAt || b.id - a.id);
    let usage = gpu.used_mib + running.reduce((n, j) => n + S.sim[j.id].actual, 0);
    for (const j of running) {
      if (usage <= gpu.total_mib) break;
      usage -= S.sim[j.id].actual;
      observe(j, 'oom');
      j.state = 'failed'; j.exit_code = 1; j.reservation_mib = 0;
      j.message = 'simulated CUDA OOM: actual usage on this GPU exceeded its capacity';
      S.sim[j.id].finished = S.tick;
      S.stats.oom++;
      log(`<b>#${j.id}</b> OOM (シミュレーション): GPU上の実使用合計が容量超過${j.request.profile ? ' → プロファイルに記録' : ''}`, 'bad');
    }
  }
  // 2) Workers make progress, finish, or yield a checkpoint (exit 75).
  for (let i = 0; i < S.jobs.length; i++) {
    const j = S.jobs[i];
    if (j.state !== 'running') continue;
    const sim = S.sim[j.id];
    sim.progress++;
    if (sim.progress >= sim.duration) {
      observe(j, 'success');
      j.state = 'succeeded'; j.exit_code = 0; j.reservation_mib = 0;
      j.message = 'worker exited 0; process group reaped; reservation released';
      sim.finished = S.tick;
      log(`<b>#${j.id}</b> 完了 (待機 ${sim.firstStart - sim.submitted} tick)`, 'good');
    } else if (j.request.cooperative && sim.progress % sim.every === 0) {
      observe(j, 'checkpointed');
      const report = {
        schema_version: 1, measurement: 'simulation', attempt: j.attempts, step: sim.progress,
        checkpoint_path: `/sim/job-${j.id}/model.ckpt`, resume_vram_mib: j.request.vram_mib,
      };
      const accepted = call({ op: 'checkpoint', job: j, report, ticket: S.nextTicket++ }).job;
      accepted.exit_code = 75;
      S.jobs[i] = accepted;
      S.stats.checkpoints++;
      log(`<b>#${j.id}</b> チェックポイント step ${sim.progress} を保存して exit 75 → 予約返却`);
    }
  }
  runPlan();
  schedule();
  record();
}

// ---------- Rendering ----------
function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') e.className = v; else if (k === 'style') e.style.cssText = v; else if (k.startsWith('on')) e[k] = v; else e.setAttribute(k, v);
  }
  for (const c of children.flat()) e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return e;
}
const jobColor = (id) => `hsl(${(id * 67) % 360} 65% 42%)`;

function render() {
  $('tick').textContent = S.tick;
  const gpus = $('gpus');
  gpus.replaceChildren();
  S.gpus.forEach((g, gi) => {
    const pct = (mib) => `${(100 * mib) / g.total_mib}%`;
    const running = S.jobs.filter((j) => j.state === 'running' && j.gpu === g.uuid);
    const reserved = running.reduce((n, j) => n + j.reservation_mib, 0);
    const actual = g.used_mib + running.reduce((n, j) => n + S.sim[j.id].actual, 0);
    const bar = el('div', { class: 'bar' });
    if (g.used_mib) bar.append(el('div', { class: 'ext', style: `width:${pct(g.used_mib)}` }, 'ext'));
    for (const j of running) bar.append(el('div', { style: `width:${pct(j.reservation_mib)};background:${jobColor(j.id)}`, title: `#${j.id} ${j.reservation_mib} MiB` }, `#${j.id} ${j.reservation_mib}`));
    bar.append(el('div', { class: 'free' }));
    bar.append(el('div', { class: 'margin', style: `width:${pct(Math.min(S.margin, g.total_mib))}` }, 'margin'));
    const over = actual > g.total_mib;
    gpus.append(el('div', { class: 'gpu' },
      el('div', { class: 'label' },
        el('span', {}, el('b', { style: `color:${GPU_COLORS[gi % 4]}` }, `GPU${gi}`), ` ${g.uuid} · ${g.total_mib} MiB`),
        el('span', {}, `予約 ${reserved} / 予約可能 ${S.available[gi] ?? '-'} MiB`)),
      bar,
      el('div', { class: `actual${over ? ' over' : ''}`, title: `実使用(シミュレーション) ${actual} MiB` }, el('div', { style: `width:${Math.min(100, (100 * actual) / g.total_mib)}%` }))));
  });

  const tbody = $('jobs');
  tbody.replaceChildren();
  for (const j of S.jobs) {
    const sim = S.sim[j.id];
    const gi = S.gpus.findIndex((g) => g.uuid === j.gpu);
    const finished = ['succeeded', 'failed', 'rejected'].includes(j.state);
    tbody.append(el('tr', {},
      el('td', {}, el('b', { style: `color:${jobColor(j.id)}` }, `#${j.id}`)),
      el('td', {}, el('span', { class: `state ${j.state}` }, STATE_JA[j.state] ?? j.state)),
      el('td', {}, gi >= 0 ? `GPU${gi}` : '—'),
      el('td', {}, `${j.request.vram_mib} / ${j.reservation_mib || '—'}${j.request.profile ? ` · ${j.request.profile}` : ''}${sim.actual !== j.request.vram_mib ? ` (実 ${sim.actual})` : ''}`),
      el('td', {}, j.request.priority),
      el('td', {}, `${sim.progress}/${sim.duration}${j.attempts > 1 ? ` · attempt ${j.attempts}` : ''}`),
      el('td', { class: 'msg' }, j.message),
      el('td', {}, finished ? el('button', { class: 'small', onclick: () => { submit(sim.spec); schedule(); record(); render(); } }, '再投入') : '')));
  }

  // Timeline
  const cols = Math.max(S.tick + 1, 12);
  const tl = el('div', { class: 'tl', style: `grid-template-columns: auto repeat(${cols}, minmax(14px, 1fr))` });
  tl.append(el('span', { class: 'name' }, 'tick'));
  for (let t = 0; t < cols; t++) tl.append(el('span', { style: 'text-align:center;color:var(--muted)' }, t % 2 === 0 ? t : ''));
  for (const j of S.jobs) {
    tl.append(el('span', { class: 'name' }, `#${j.id}`));
    for (let t = 0; t < cols; t++) {
      const c = S.sim[j.id].history[t] ?? 'd';
      const style = c.startsWith('r') ? `background:${GPU_COLORS[Number(c.slice(1)) % 4]}` : '';
      tl.append(el('span', { class: `cell ${c.startsWith('r') ? '' : c}`, style, title: `#${j.id} tick ${t}` }));
    }
  }
  $('timeline').replaceChildren(tl);

  const profiles = $('profiles');
  profiles.replaceChildren();
  for (const [key, perGpu] of Object.entries(S.profiles)) {
    for (const [uuid, p] of Object.entries(perGpu)) {
      profiles.append(el('tr', {},
        el('td', {}, `${key} / ${uuid}`),
        el('td', {}, `${p.peak_reserved_mib} MiB`),
        el('td', {}, `${p.successful_samples} / ${p.oom_samples} / ${p.checkpoint_samples}`),
        el('td', {}, `${Math.max(p.peak_reserved_mib, p.oom_floor_mib) + headroom} MiB`)));
    }
  }
  if (!profiles.children.length) profiles.append(el('tr', {}, el('td', { colspan: 4, style: 'color:var(--muted)' }, 'まだ観測なし。プロファイルキー付きのジョブが終了すると記録されます。')));

  const done = S.jobs.filter((j) => j.state === 'succeeded');
  const waits = S.jobs.map((j) => S.sim[j.id]).filter((s) => s.firstStart !== null).map((s) => s.firstStart - s.submitted);
  const allDone = S.jobs.length && S.jobs.every((j) => ['succeeded', 'failed', 'rejected'].includes(j.state)) && S.plan.every(([at]) => at <= S.tick);
  const stats = [
    ['完了', `${done.length} / ${S.jobs.length}`],
    ['OOM (シミュレーション)', S.stats.oom],
    ['チェックポイント受け渡し', S.stats.checkpoints],
    ['ワーカー起動回数', S.stats.launches],
    ['平均待機', waits.length ? `${(waits.reduce((a, b) => a + b, 0) / waits.length).toFixed(1)} tick` : '—'],
    ['予約率ピーク', `${S.stats.peakReservedPct.toFixed(0)} %`],
    ['全体の所要時間', allDone ? `${Math.max(...S.jobs.map((j) => S.sim[j.id].finished ?? 0))} tick` : '実行中…'],
  ];
  $('stats').replaceChildren(...stats.flatMap(([k, v]) => [el('dt', {}, k), el('dd', {}, v)]));
  if (allDone && playing) togglePlay(false);

  const logEl = $('log');
  logEl.replaceChildren(...S.log.slice(-80).reverse().map((e) => {
    const li = el('li', { class: e.cls });
    li.innerHTML = `[t${e.tick}] ${e.html}`; // log entries are built only from numbers and escaped profile keys
    return li;
  }));
}

// ---------- Controls ----------
let headroom = 128;
let playing = false;
let timer = null;
function togglePlay(on = !playing) {
  playing = on;
  $('play').textContent = playing ? '⏸ 一時停止' : '▶ 再生';
  clearInterval(timer);
  if (playing) timer = setInterval(() => { advance(); render(); }, 1600 / Number($('speed').value));
}
$('speed').oninput = () => playing && togglePlay(true);
$('play').onclick = () => togglePlay();
$('step').onclick = () => { togglePlay(false); advance(); render(); };

function loadScenario(key) {
  togglePlay(false);
  const sc = SCENARIOS[key];
  const gpus = sc.gpus ?? $('gpu-preset').value.split(',').map(Number);
  const margin = sc.margin ?? Number($('margin').value);
  if (sc.gpus) {
    const match = [...$('gpu-preset').options].find((o) => o.value === sc.gpus.join(','));
    if (match) $('gpu-preset').value = match.value;
    $('margin').value = margin;
  }
  fresh(gpus, margin);
  S.plan = sc.plan;
  $('scenario-desc').textContent = sc.desc;
  runPlan();
  schedule();
  record();
  render();
}

const escapeHtml = (s) => s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const form = $('submit');
function cliPreview() {
  const f = new FormData(form);
  const parts = ['mlus submit', `--vram-mib ${f.get('vram')}`];
  if (Number(f.get('priority'))) parts.push(`--priority ${f.get('priority')}`);
  if (f.get('profile')) parts.push(`--profile ${f.get('profile')}`);
  if (f.get('cooperative')) parts.push('--cooperative');
  parts.push('-- python3 train.py');
  $('cli').textContent = `$ ${parts.join(' ')}`;
}
form.oninput = cliPreview;
form.onsubmit = (ev) => {
  ev.preventDefault();
  const f = new FormData(form);
  const profile = String(f.get('profile') || '').trim().slice(0, 128);
  submit({
    vram: f.get('vram'), actual: f.get('actual'), duration: f.get('duration'), priority: f.get('priority'),
    profile, cooperative: f.get('cooperative') === 'on', every: f.get('every'),
  });
  schedule(); record(); render();
};

$('reset').onclick = () => {
  togglePlay(false);
  $('scenario').value = 'free';
  loadScenario('free');
};
$('gpu-preset').onchange = $('margin').onchange = () => $('reset').onclick();
$('load').onclick = () => loadScenario($('scenario').value);
$('scenario').onchange = () => loadScenario($('scenario').value);

for (const [key, sc] of Object.entries(SCENARIOS)) $('scenario').append(el('option', { value: key }, sc.name));

try {
  await loadEngine();
  const info = call({ op: 'info' });
  headroom = info.profile_headroom_mib;
  $('headroom').textContent = headroom;
  $('engine').textContent = `Engine: mlus ${info.version} (WebAssembly) ✓`;
  cliPreview();
  loadScenario('basic');
} catch (e) {
  $('engine').textContent = `Engine failed to load: ${e.message}`;
  $('scenario-desc').textContent = `WebAssemblyの読み込みに失敗しました: ${e.message}`;
}
