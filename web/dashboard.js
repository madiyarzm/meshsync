// meshsync dashboard: watches and controls the desktop app (app/handsfree.py) over a local WebSocket.
// The app forwards its hub's lines (EVENT MESH / PEER / RAFT / SLOT / USER_DELETED, protocol in
// firmware/face_app.h) and adds its own (APP ...). Buttons send short commands back.

const SOCKET_PORT = 8765;
const GESTURES = ['Neutral', 'Brows raised', 'Smile', 'Wink', 'Mouth open'];
// Version tokens: one color per version, so "same color" reads as "same data" across the room.
const TOKEN_COLORS = ['#1f8a70', '#3b4cca', '#7a4fb5', '#c2477a', '#2d7fb8', '#5f8a1f', '#b8622d', '#4a5a66'];
const STATUS_TEXT = {
  tracking: 'Following your nose',
  fine: 'Fine mode: slow, for small targets',
  dragging: 'Dragging: smile again to drop',
  scrolling: 'Scrolling: tilt your head',
  paused: 'Paused',
  'no face': 'No face: look at the camera',
  'not calibrated': 'Not calibrated: press Recalibrate',
  'hands on mouse': 'Using the real mouse',
};

const $ = (id) => document.getElementById(id);
const state = {
  socket: null, connected: false, sim: false, hub: '', user: '',
  self: null,              // { digest, heard }
  peers: {},               // letter -> { online, digest, model, heard, rssi, at }
  raft: null,              // this hub's Raft view
  app: null,               // latest APP STATUS
  ready: null, accuracy: null, counts: null,
  isolated: {},            // simulation: letter -> true
  log: [],
  lastModel: {}, lastSame: {}, lastOnline: {}, lastLeader: '', lastTraining: 0, training: null, wasAway: {},
};

function tokenColor(value) {
  let h = 0;
  for (const c of String(value)) h = (h * 31 + c.charCodeAt(0)) >>> 0;
  return TOKEN_COLORS[h % TOKEN_COLORS.length];
}

function clock() {
  return new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

function addLog(kind, text, key) {
  // key: an entry that updates in place (e.g. one line per training run instead of one per round)
  if (key) {
    const existing = state.log.find((e) => e.key === key);
    if (existing) {
      existing.text = text;
      existing.time = clock();
      renderLog();
      return;
    }
  }
  state.log.unshift({ kind, text, key, time: clock() });
  state.log.length = Math.min(state.log.length, 80);
  renderLog();
}

// ======================================================================================
// Connection
// ======================================================================================

function connect() {
  const socket = new WebSocket(`ws://${location.hostname || 'localhost'}:${SOCKET_PORT}`);
  state.socket = socket;
  socket.onopen = () => { state.connected = true; render(); };
  socket.onclose = () => {
    state.connected = false;
    render();
    setTimeout(connect, 2000);  // the app may start later, or restart
  };
  socket.onmessage = (message) => {
    for (const line of String(message.data).split('\n')) if (line) handle(line);
  };
}

function send(command) {
  if (state.socket && state.connected) state.socket.send(command);
}

// ======================================================================================
// Lines from the app (hub events and its own)
// ======================================================================================

function handle(line) {
  const f = line.replace(/^0 /, '').split(' ');
  if (f[0] === 'APP') return handleApp(f);
  if (f[0] === 'SIM' && f[1] === 'ISOLATED') {
    state.isolated[f[2]] = f[3] === '1';
    addLog('sim', f[3] === '1' ? `Hub ${f[2]} is cut off from the others` : `Hub ${f[2]} is back in range`);
    return render();
  }
  if (f[0] !== 'EVENT') return;
  if (f[1] === 'MESH') {
    state.self = { digest: f[2], heard: parseInt(f[9] || '0', 16) };
    compareVersions();
  } else if (f[1] === 'PEER') {
    state.peers[f[2]] = { online: f[4] === '1', rssi: +f[6], digest: f[13], heard: parseInt(f[15] || '0', 16),
      model: +(f[17] || 0), at: performance.now() };
  } else if (f[1] === 'RAFT') {
    const r = { role: f[2], term: +f[3], leader: f[4], round: +f[7], open: f[8] === '1', modelRound: +f[9],
      samples: +f[10], ready: f[11] === '1', members: parseInt(f[15], 16), online: parseInt(f[16], 16),
      training: f[17] === '1' };
    raftChanges(r);
    state.raft = r;
  } else if (f[1] === 'SLOT') {
    const from = String.fromCharCode(65 + parseInt(f[2].slice(0, 2), 16));
    addLog('crdt', `Hub ${state.hub} merged new calibration recorded at hub ${from}`);
  } else if (f[1] === 'USER_DELETED') {
    addLog('crdt', `A deletion of user ${personName(+f[2])} reached hub ${state.hub}; their data is gone here`);
  }
  render();
}

function personName(user) {
  return user >= 1000 && user < 9000 ? String.fromCharCode(64 + Math.floor(user / 1000)) + (user % 1000) : String(user);
}

function handleApp(f) {
  if (f[1] === 'HUB') {
    state.hub = f[2];
    state.sim = f[3] === '1';
    state.user = f[4] || '';
  } else if (f[1] === 'STATUS') {
    state.app = { status: f[2].replace(/_/g, ' '), gesture: +f[3], percent: +f[4], pointer: f[7], latency: +f[8],
      hold: f[9], holdPercent: +f[10], paused: f[11] === '1', model: f[12] };
  } else if (f[1] === 'PREVIEW') {
    $('camera').src = 'data:image/png;base64,' + f[2];
    return;
  } else if (f[1] === 'CAL') {
    const what = f[2] === 'dot' ? `dot ${f[3]} of ${f[4]}` : f[2] === 'face' ? `face ${f[3]} of ${f[4]}` : f[2];
    state.app = { ...(state.app || {}), status: `Calibrating: ${what}`, hold: '-', holdPercent: +f[5] };
  } else if (f[1] === 'READY') {
    state.ready = { seconds: +f[2], dots: +f[3], own: +f[4], others: +f[5] };
  } else if (f[1] === 'ACCURACY') {
    state.accuracy = { shared: +f[2], sharedPct: +f[3], own: +f[4], ownPct: +f[5] };
  } else if (f[1] === 'COUNTS') {
    state.counts = { pointerOwn: +f[2], pointerOthers: +f[3], gestureOwn: +f[4], gestureOthers: +f[5] };
  } else if (f[1] === 'LOG') {
    addLog('app', f.slice(2).join(' '));
  }
  render();
}

// Turn changes into plain sentences for the timeline.
function raftChanges(r) {
  if (r.leader !== state.lastLeader) {
    addLog('raft', r.leader === '-'
      ? `Hub ${state.hub} hears no leader: it can't reach a majority, so no new pointer versions here`
      : `Hub ${r.leader} was elected leader (term ${r.term}) by a majority vote`);
    state.lastLeader = r.leader;
  }
  const previous = state.raft ? state.raft.modelRound : 0;
  if (r.modelRound !== previous && r.modelRound > 0) {
    // One line per training run (rounds come about once a second), updated as rounds commit.
    const text = r.samples > 0
      ? `Pointer network v${r.modelRound} committed: a majority voted for it (${r.samples} samples; raw samples never left their hubs)`
      : 'No pointer samples left on any hub: the network is empty until someone calibrates';
    if (state.training && performance.now() - state.lastTraining < 8000) {
      state.training.text = text;
      state.training.time = clock();
      state.log.splice(state.log.indexOf(state.training), 1);  // move it to the top
      state.log.unshift(state.training);
      renderLog();
    } else {
      addLog('raft', text);
      state.training = state.log[0];
    }
    state.lastTraining = performance.now();
  }
  if (state.raft && state.raft.ready && !r.ready && r.modelRound > 0) {
    addLog('raft', 'The pointer network predates a deletion: hubs stop using it and retrain from scratch');
  }
}

function hubs() {
  const letters = new Set();
  if (state.hub) letters.add(state.hub);
  for (const [letter, peer] of Object.entries(state.peers)) {
    if (performance.now() - peer.at < 15000) letters.add(letter);
  }
  if (state.raft) for (let i = 0; i < 8; i++) if ((state.raft.members >> i) & 1) letters.add(String.fromCharCode(65 + i));
  return [...letters].sort();
}

function hubView(letter) {
  if (letter === state.hub) {
    const model = state.raft && state.raft.samples > 0 ? state.raft.modelRound : 0;  // 0 samples = no model
    return { reachable: true, digest: state.self ? state.self.digest : '', model };
  }
  const peer = state.peers[letter];
  const fresh = peer && performance.now() - peer.at < 4000;
  return { reachable: !!(fresh && peer.online), digest: peer ? peer.digest : '', model: peer ? peer.model : 0, known: !!peer };
}

function compareVersions() {
  for (const letter of hubs()) {
    if (letter === state.hub) continue;
    const v = hubView(letter);
    const same = v.reachable && state.self && v.digest === state.self.digest;
    if (state.lastOnline[letter] !== undefined && state.lastOnline[letter] !== v.reachable) {
      addLog('crdt', v.reachable ? `Hub ${letter} is in range again` : `Hub ${letter} is out of range`);
    }
    if (v.reachable && state.lastSame[letter] === false && same) {
      addLog('crdt', `Hub ${letter} now holds exactly the same gesture data as hub ${state.hub} (merged)`);
    }
    // Catching up is news after a hub was away (during training every hub trails by a round anyway).
    const ourModel = hubView(state.hub).model;
    if (!v.reachable) state.wasAway[letter] = true;
    if (v.reachable && state.wasAway[letter] && ourModel && v.model === ourModel && same) {
      addLog('raft', `Hub ${letter} caught up: same gesture data and pointer network v${ourModel} again`);
      state.wasAway[letter] = false;
    }
    state.lastOnline[letter] = v.reachable;
    state.lastSame[letter] = same;
    state.lastModel[letter] = v.model;
  }
}

// ======================================================================================
// Rendering
// ======================================================================================

function render() {
  $('link').classList.toggle('on', state.connected);
  $('link-text').textContent = state.connected
    ? `Watching hub ${state.hub || '?'}${state.sim ? ', simulated hubs' : ''}`
    : 'Not connected: start app/handsfree.py';
  $('offline').hidden = state.connected;
  renderBoard();
  renderMap();
  renderYou();
  renderCalibration();
}

function renderBoard() {
  const list = hubs();
  const grid = $('grid');
  grid.style.gridTemplateColumns = `220px repeat(${Math.max(1, list.length)}, minmax(110px, 1fr))`;
  const parts = ['<div class="corner"></div>'];
  const leader = state.raft ? state.raft.leader : '-';
  for (const letter of list) {
    const usb = letter === state.hub ? 'on USB' : '';
    const role = letter === leader ? `<span class="leader">leader${usb ? ', ' + usb : ''}</span>` : `<span>${usb}</span>`;
    parts.push(`<div class="hubhead"><b>Hub ${letter}</b>${role}</div>`);
  }
  const members = state.raft ? [...Array(8).keys()].filter((i) => (state.raft.members >> i) & 1).length : list.length;
  const majority = Math.floor(members / 2) + 1;

  parts.push(`<div class="rowhead crdt"><b>Gesture data</b><small>CRDT: sums merged on every hub in any order. Keeps working when the mesh is split.</small></div>`);
  const ours = state.self ? state.self.digest : '';
  for (const letter of list) {
    const v = hubView(letter);
    const cut = state.isolated[letter];
    let token, note = '', noteClass = '';
    if (!v.digest || v.digest === '00000000') {
      token = '<div class="token none">empty</div>';
    } else if (!v.reachable && letter !== state.hub) {
      token = `<div class="token none${cut ? ' cutoff' : ''}">no signal</div>`;
      note = cut ? 'cut off' : 'out of range';
      noteClass = 'cut';
    } else {
      token = `<div class="token${cut ? ' cutoff' : ''}" style="background:${tokenColor(v.digest)}">${v.digest.slice(0, 4)}</div>`;
      if (letter !== state.hub) {
        note = v.digest === ours ? 'same as hub ' + state.hub : 'merging';
        noteClass = v.digest === ours ? '' : 'behind';
      }
    }
    parts.push(`<div class="cell">${token}<span class="note ${noteClass}">${note}</span></div>`);
  }

  parts.push(`<div class="rowhead raft"><b>Pointer network</b><small>Raft: a new version needs a majority vote (${majority} of ${members} hubs).</small></div>`);
  const ourModel = hubView(state.hub).model;
  for (const letter of list) {
    const v = hubView(letter);
    const cut = state.isolated[letter];
    let token, note = '', noteClass = '';
    if (!v.reachable && letter !== state.hub) {
      token = `<div class="token none${cut ? ' cutoff' : ''}">${v.model ? 'v' + v.model : 'no signal'}</div>`;
      note = v.model ? 'last known' : '';
    } else if (!v.model) {
      token = '<div class="token none">no model</div>';
    } else {
      token = `<div class="token${cut ? ' cutoff' : ''}" style="background:${tokenColor('v' + v.model)}">v${v.model}</div>`;
      if (letter === state.hub && state.raft && !state.raft.ready) { note = 'retraining'; noteClass = 'behind'; }
      else if (letter !== state.hub && v.model < ourModel) { note = 'behind'; noteClass = 'behind'; }
      else if (letter !== state.hub && v.model > ourModel) { note = 'newer'; noteClass = 'behind'; }
    }
    let button = '';
    if (state.sim) {
      button = `<button class="cutbtn${cut ? ' active' : ''}" data-cmd="isolate ${letter} ${cut ? 0 : 1}">${cut ? 'Reconnect' : 'Cut off'}</button>`;
    }
    parts.push(`<div class="cell">${token}<span class="note ${noteClass}">${note}</span>${button}</div>`);
  }
  grid.innerHTML = parts.join('');

  // One sentence: do they agree?
  const reachable = list.filter((l) => hubView(l).reachable);
  const sameData = reachable.filter((l) => hubView(l).digest === ours && ours && ours !== '00000000');
  const sameModel = reachable.filter((l) => hubView(l).model === ourModel && ourModel);
  const verdict = $('verdict');
  if (!state.connected) {
    verdict.textContent = 'Waiting for the desktop app.';
  } else if (!ours || ours === '00000000') {
    verdict.textContent = 'No calibration on any hub yet. Calibrate in the app and watch it spread.';
  } else if (reachable.length < list.length) {
    const away = list.filter((l) => !reachable.includes(l)).join(', ');
    verdict.textContent = `Split: hub ${away} can't be reached. Gesture data keeps flowing among the rest; ` +
      `the pointer network gets new versions only where ${majority} of ${members} hubs can vote.`;
  } else if (sameData.length === list.length && (sameModel.length === list.length || !ourModel)) {
    verdict.textContent = ourModel
      ? `All ${list.length} hubs hold the same gesture data and the same pointer network, v${ourModel}.`
      : `All ${list.length} hubs hold the same gesture data. No pointer network yet: it trains once someone calibrates.`;
  } else if (sameData.length === list.length && performance.now() - state.lastTraining < 4000) {
    verdict.textContent = `All ${list.length} hubs hold the same gesture data. The pointer network is training ` +
      `(now v${ourModel}); each hub picks up a new version within about a second.`;
  } else {
    verdict.textContent = `Hubs are syncing: ${sameData.length} of ${list.length} have the same gesture data, ` +
      `${sameModel.length} of ${list.length} use pointer network v${ourModel || '-'}.`;
  }
  verdict.classList.toggle('split', reachable.length < list.length);
}

function renderMap() {
  const list = hubs();
  const svg = $('map');
  const cx = 150, cy = 130, radius = list.length > 1 ? 90 : 0;
  const at = {};
  list.forEach((letter, i) => {
    const angle = -Math.PI / 2 + (2 * Math.PI * i) / list.length;
    at[letter] = { x: cx + radius * Math.cos(angle), y: cy + radius * Math.sin(angle) };
  });
  const heard = (a, b) => {
    const mask = a === state.hub ? (state.self ? state.self.heard : 0) : (state.peers[a] ? state.peers[a].heard : 0);
    return (mask >> (b.charCodeAt(0) - 65)) & 1;
  };
  let out = '';
  for (let i = 0; i < list.length; i++) {
    for (let j = i + 1; j < list.length; j++) {
      const a = list[i], b = list[j];
      if (heard(a, b) || heard(b, a)) {
        out += `<line x1="${at[a].x}" y1="${at[a].y}" x2="${at[b].x}" y2="${at[b].y}" stroke="#b9c3c0" stroke-width="3" stroke-linecap="round"/>`;
      }
    }
  }
  const leader = state.raft ? state.raft.leader : '-';
  for (const letter of list) {
    const { x, y } = at[letter];
    const reachable = hubView(letter).reachable;
    const fill = letter === state.hub ? '#1e2a2f' : reachable ? '#ffffff' : '#f5f6f2';
    const text = letter === state.hub ? '#ffffff' : reachable ? '#1e2a2f' : '#9aa7ab';
    if (letter === leader) out += `<circle cx="${x}" cy="${y}" r="35" fill="none" stroke="#3b4cca" stroke-width="3"/>`;
    out += `<circle cx="${x}" cy="${y}" r="27" fill="${fill}" stroke="${reachable ? '#1e2a2f' : '#9aa7ab'}" stroke-width="2" ${reachable ? '' : 'stroke-dasharray="4 4"'}/>`;
    out += `<text x="${x}" y="${y + 7}" text-anchor="middle" font-size="20" font-weight="700" fill="${text}">${letter}</text>`;
  }
  svg.innerHTML = out;
  $('map-note').textContent = leader !== '-'
    ? `Blue ring: the leader, hub ${leader}. Boards talk directly over radio (ESP-NOW); a line means two boards hear each other.`
    : 'Boards talk directly over radio (ESP-NOW). A line means the two hear each other.';
}

function renderYou() {
  const a = state.app;
  $('you-title').textContent = state.user ? `You, user ${state.user}` : 'You';
  $('status').textContent = a ? (a.paused ? 'Paused' : STATUS_TEXT[a.status] || a.status) : 'Start app/handsfree.py';
  $('face').textContent = a && a.gesture >= 0 ? `Face: ${GESTURES[a.gesture]} ${a.percent}%` : '';
  $('hold').style.width = `${a && a.hold !== '-' ? a.holdPercent : 0}%`;
  $('pause').textContent = a && a.paused ? 'Resume' : 'Pause';
  for (const button of document.querySelectorAll('#pointer button')) {
    button.setAttribute('aria-pressed', String(a && button.dataset.cmd === `pointer ${a.model}`));
  }
  for (const button of document.querySelectorAll('.controls .btn, #pointer button')) button.disabled = !state.connected;
}

function renderCalibration() {
  const r = state.ready;
  const ready = $('ready');
  if (r) {
    ready.classList.remove('empty');
    ready.textContent = r.others > 0
      ? `User ${state.user}'s pointer worked after ${Math.round(r.seconds)} seconds and ${r.dots} dots, helped by ${r.others} samples other people recorded on the mesh.`
      : `User ${state.user}'s pointer worked after ${Math.round(r.seconds)} seconds and ${r.dots} dots.`;
  }
  const acc = state.accuracy;
  $('bars').hidden = !acc;
  if (acc) {
    const worst = Math.max(acc.shared, acc.own, 1);
    $('bar-shared').style.width = `${(100 * acc.shared) / worst}%`;
    $('val-shared').textContent = `${acc.shared} px (${acc.sharedPct}%)`;
    $('bar-own').style.width = acc.own >= 0 ? `${(100 * acc.own) / worst}%` : '0%';
    $('val-own').textContent = acc.own >= 0 ? `${acc.own} px (${acc.ownPct}%)` : 'n/a';
  }
  const c = state.counts;
  $('counts').textContent = c
    ? `The hub's models use ${c.pointerOwn} of your pointer samples and ${c.pointerOthers} shared ones, ` +
      `${c.gestureOwn} of your gesture samples and ${c.gestureOthers} shared ones.`
    : '';
}

function renderLog() {
  $('log').innerHTML = state.log.map((e) =>
    `<li><time>${e.time}</time><span class="kind ${e.kind}">${{ crdt: 'CRDT', raft: 'Raft', app: 'App', sim: 'Test' }[e.kind]}</span><span>${escapeHtml(e.text)}</span></li>`).join('');
  $('log-empty').hidden = state.log.length > 0;
}

function escapeHtml(text) {
  return text.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
}

// ======================================================================================
// Controls
// ======================================================================================

document.addEventListener('click', (event) => {
  const target = event.target.closest('[data-cmd]');
  if (target && !target.disabled) send(target.dataset.cmd);
});
let deleteTimer = null;
$('delete').addEventListener('click', () => {
  const button = $('delete');
  if (!button.classList.contains('armed')) {
    button.classList.add('armed');
    button.textContent = 'Click again to delete';
    deleteTimer = setTimeout(() => { button.classList.remove('armed'); button.textContent = 'Delete my data'; }, 4000);
    return;
  }
  clearTimeout(deleteTimer);
  button.classList.remove('armed');
  button.textContent = 'Delete my data';
  send('delete');
});

setInterval(() => { compareVersions(); render(); }, 1000);  // peers that went quiet
render();
connect();
