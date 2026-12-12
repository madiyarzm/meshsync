// meshsync dashboard: watches and controls the desktop app (app/handsfree.py) over a local WebSocket.
// The app forwards its hub's lines (EVENT MESH / PEER / RAFT / SLOT / USER_DELETED, see
// firmware/face_app.h) and adds its own (APP ...). Buttons and sliders send short commands back.

const SOCKET_PORT = 8765;
const GESTURES = ['Neutral', 'Brows raised', 'Smile', 'Wink', 'Mouth open', 'Left wink', 'Right wink'];
// One color per version, so the same color on two rows means the same data.
const TOKEN_COLORS = ['#1f8a70', '#3b4cca', '#7a4fb5', '#c2477a', '#2d7fb8', '#5f8a1f', '#b8622d', '#4a5a66'];
const STATUS_TEXT = {
  tracking: 'Following your head',
  fine: 'Fine mode: slow, for small targets',
  dragging: 'Dragging: smile again to drop',
  scrolling: 'Scrolling: tilt your head',
  'no face': 'No face: look at the camera',
  'not calibrated': 'The pointer needs a dot calibration',
  'hands on mouse': 'Using the real mouse',
};

const $ = (id) => document.getElementById(id);
const state = {
  socket: null, connected: false, sim: false, hub: '', user: '',
  self: null, peers: {}, raft: null, app: null,
  ready: null, accuracy: null, counts: null, settings: null,
  isolated: {}, log: [], training: null, lastTraining: 0,
  lastLeader: null, lastSame: {}, lastOnline: {}, wasAway: {},
};

const now = () => performance.now();
const clock = () => new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
const letterOf = (i) => String.fromCharCode(65 + i);

function tokenColor(value) {
  let h = 0;
  for (const c of String(value)) h = (h * 31 + c.charCodeAt(0)) >>> 0;
  return TOKEN_COLORS[h % TOKEN_COLORS.length];
}

function personName(user) {
  return user >= 1000 && user < 9000 ? letterOf(Math.floor(user / 1000) - 1) + (user % 1000) : String(user);
}

function addLog(kind, text) {
  state.log.unshift({ kind, text, time: clock() });
  state.log.length = Math.min(state.log.length, 100);
  renderLog();
  return state.log[0];
}

// ======================================================================================
// Connection
// ======================================================================================

function connect() {
  const socket = new WebSocket(`ws://${location.hostname || 'localhost'}:${SOCKET_PORT}`);
  state.socket = socket;
  socket.onopen = () => { state.connected = true; render(); };
  socket.onclose = () => { state.connected = false; render(); setTimeout(connect, 2000); };
  socket.onmessage = (message) => { for (const line of String(message.data).split('\n')) if (line) handle(line); };
}

function send(command) {
  if (state.socket && state.connected) state.socket.send(command);
}

// ======================================================================================
// Lines from the app
// ======================================================================================

function handle(line) {
  const f = line.replace(/^0 /, '').split(' ');
  if (f[0] === 'APP') return handleApp(f);
  if (f[0] === 'SIM' && f[1] === 'ISOLATED') {
    state.isolated[f[2]] = f[3] === '1';
    addLog('test', f[3] === '1' ? `Hub ${f[2]} cut off from the others` : `Hub ${f[2]} back in range`);
    return render();
  }
  if (f[0] !== 'EVENT') return;
  if (f[1] === 'MESH') {
    state.self = { digest: f[2], heard: parseInt(f[9] || '0', 16) };
    noticeChanges();
  } else if (f[1] === 'PEER') {
    state.peers[f[2]] = { online: f[4] === '1', rssi: +f[6], digest: f[13], heard: parseInt(f[15] || '0', 16),
      model: +(f[17] || 0), at: now() };
  } else if (f[1] === 'RAFT') {
    raftChanged({ role: f[2], term: +f[3], leader: f[4], round: +f[7], open: f[8] === '1', modelRound: +f[9],
      samples: +f[10], ready: f[11] === '1', members: parseInt(f[15], 16) });
  } else if (f[1] === 'SLOT') {
    addLog('crdt', `Hub ${state.hub} merged calibration recorded on hub ${letterOf(parseInt(f[2].slice(0, 2), 16))}`);
  } else if (f[1] === 'USER_DELETED') {
    addLog('crdt', `Hub ${state.hub} received the deletion of user ${personName(+f[2])}`);
  }
  render();
}

function handleApp(f) {
  if (f[1] === 'HUB') {
    state.hub = f[2]; state.sim = f[3] === '1'; state.user = f[4] || '';
  } else if (f[1] === 'STATUS') {
    state.app = { status: f[2].replace(/_/g, ' '), gesture: +f[3], percent: +f[4], hold: f[9],
      holdPercent: +f[10], paused: f[11] === '1', pointer: f[12] };
  } else if (f[1] === 'PREVIEW') {
    $('camera').src = 'data:image/png;base64,' + f[2];
    return;
  } else if (f[1] === 'CAL') {
    const what = f[2] === 'dot' ? `dot ${f[3]} of ${f[4]}` : f[2] === 'face' ? `face ${f[3]} of ${f[4]}` : 'check';
    state.app = { ...(state.app || {}), status: `Calibrating: ${what}`, hold: 'cal', holdPercent: +f[5] };
  } else if (f[1] === 'READY') {
    state.ready = { seconds: +f[2], dots: +f[3], own: +f[4], others: +f[5] };
  } else if (f[1] === 'ACCURACY') {
    state.accuracy = { shared: +f[2], sharedPct: +f[3], own: +f[4], ownPct: +f[5] };
  } else if (f[1] === 'COUNTS') {
    state.counts = { pointerOwn: +f[2], pointerOthers: +f[3], gestureOwn: +f[4], gestureOthers: +f[5] };
  } else if (f[1] === 'SETTINGS') {
    state.settings = { speed: +f[2], smoothing: +f[3], hold: +f[4], shared: +f[5] };
    showSettings();
  } else if (f[1] === 'BLOCKED') {
    state.blocked = f[2] === '-' ? null : f[2].replace(/_/g, ' ');
  } else if (f[1] === 'LOG') {
    addLog('app', f.slice(2).join(' '));
  }
  render();
}

function raftChanged(r) {
  if (r.leader !== state.lastLeader) {
    addLog('raft', r.leader === '-'
      ? `Hub ${state.hub} can't reach a majority: no leader, so no new pointer versions here`
      : `Hub ${r.leader} elected leader by majority vote (term ${r.term})`);
    state.lastLeader = r.leader;
  }
  const previous = state.raft ? state.raft.modelRound : 0;
  if (r.modelRound !== previous && r.modelRound > 0) {
    // Training commits about one version a second: one line per training run, kept up to date.
    const text = r.samples > 0
      ? `Pointer model version ${r.modelRound} stored by a majority (trained on ${r.samples} samples; they never left their hubs)`
      : 'No pointer samples left on any hub: no pointer model until someone calibrates';
    if (state.training && now() - state.lastTraining < 8000 && state.log.includes(state.training)) {
      state.training.text = text;
      state.training.time = clock();
      state.log.splice(state.log.indexOf(state.training), 1);
      state.log.unshift(state.training);
      renderLog();
    } else {
      state.training = addLog('raft', text);
    }
    state.lastTraining = now();
  }
  if (state.raft && state.raft.ready && !r.ready && r.modelRound > 0) {
    addLog('raft', 'The pointer model was trained before a deletion: hubs stop using it and retrain without that person');
  }
  state.raft = r;
}

// ======================================================================================
// The hubs, as the USB hub sees them
// ======================================================================================

function hubLetters() {
  const letters = new Set();
  if (state.hub) letters.add(state.hub);
  for (const [letter, peer] of Object.entries(state.peers)) if (now() - peer.at < 15000) letters.add(letter);
  if (state.raft) for (let i = 0; i < 8; i++) if ((state.raft.members >> i) & 1) letters.add(letterOf(i));
  return [...letters].sort();
}

function hubView(letter) {
  if (letter === state.hub) {
    const model = state.raft && state.raft.samples > 0 ? state.raft.modelRound : 0;  // 0 samples = no model
    return { self: true, reachable: true, digest: state.self ? state.self.digest : '', model };
  }
  const peer = state.peers[letter];
  const fresh = peer && now() - peer.at < 4000;
  return { reachable: !!(fresh && peer.online), digest: peer ? peer.digest : '', model: peer ? peer.model : 0,
    rssi: peer ? peer.rssi : 0, known: !!peer };
}

function noticeChanges() {
  const ours = hubView(state.hub);
  for (const letter of hubLetters()) {
    if (letter === state.hub) continue;
    const v = hubView(letter);
    if (!v.known) continue;  // not heard yet since the page opened: nothing has changed
    const same = v.reachable && v.digest === ours.digest;
    if (state.lastOnline[letter] !== undefined && state.lastOnline[letter] !== v.reachable) {
      addLog('crdt', v.reachable ? `Hub ${letter} in range again` : `Hub ${letter} out of range`);
    }
    if (!v.reachable) state.wasAway[letter] = true;
    if (v.reachable && state.wasAway[letter] && same && ours.model && v.model === ours.model) {
      addLog('raft', `Hub ${letter} caught up: same gesture data and pointer model version ${ours.model}`);
      state.wasAway[letter] = false;
    }
    if (v.reachable && state.lastSame[letter] === false && same) {
      addLog('crdt', `Hub ${letter} has the same gesture data as hub ${state.hub} again (merged)`);
    }
    state.lastOnline[letter] = v.reachable;
    state.lastSame[letter] = same;
  }
}

// ======================================================================================
// Rendering
// ======================================================================================

function render() {
  $('chip').classList.toggle('on', state.connected);
  $('chip-text').textContent = state.connected
    ? `Connected to hub ${state.hub || '?'} over USB${state.sim ? ' (simulated hubs)' : ''}`
    : 'Not connected. Start the desktop app: app/.venv/bin/python app/handsfree.py --sim --new-user';
  $('user-text').textContent = state.user ? `User ${state.user}` : '';
  renderHubs();
  renderMap();
  renderLeft();
}

function token(value, label, cut) {
  return `<span class="token" style="background:${tokenColor(value)}${cut ? ';opacity:.45' : ''}">${label}</span>`;
}

function renderHubs() {
  const letters = hubLetters();
  $('test-head').hidden = !state.sim;
  if (!state.connected || !letters.length) {
    $('hubs').innerHTML = '<tr><td colspan="6" class="hint">Waiting for the desktop app.</td></tr>';
    $('verdict').textContent = 'Start the desktop app to see the hubs.';
    return;
  }
  const ours = hubView(state.hub);
  const leader = state.raft ? state.raft.leader : '-';
  const members = state.raft ? [...Array(8).keys()].filter((i) => (state.raft.members >> i) & 1).length : letters.length;
  const majority = Math.floor(members / 2) + 1;
  const rows = letters.map((letter) => {
    const v = hubView(letter);
    const cut = state.isolated[letter];
    const role = letter === leader ? '<span class="leader">Leader</span>' : (v.reachable ? 'Follower' : '-');
    const radio = v.self ? '<span class="dot" style="background:var(--ink)"></span>On USB'
      : v.reachable ? `<span class="dot" style="background:var(--merge)"></span>In range${v.rssi ? ` (${v.rssi} dBm)` : ''}`
        : `<span class="dot" style="background:var(--cut)"></span>${cut ? 'Cut off' : 'No signal'}`;
    let data;
    if (!v.digest || v.digest === '00000000') data = '<span class="token none">empty</span>';
    else if (!v.reachable) data = `${token(v.digest, v.digest.slice(0, 4), true)}<span class="tag bad">last known</span>`;
    else data = token(v.digest, v.digest.slice(0, 4)) + (v.self ? '' : v.digest === ours.digest
      ? '<span class="tag">same as hub ' + state.hub + '</span>' : '<span class="tag warn">merging</span>');
    let model;
    if (!v.model) model = '<span class="token none">none</span>';
    else if (!v.reachable) model = `${token('v' + v.model, 'v' + v.model, true)}<span class="tag bad">last known</span>`;
    else {
      let tag = '';
      if (v.self && state.raft && !state.raft.ready) tag = '<span class="tag warn">retraining</span>';
      else if (!v.self && v.model < ours.model) tag = '<span class="tag warn">one behind</span>';
      model = token('v' + v.model, 'v' + v.model) + tag;
    }
    const test = state.sim
      ? `<td class="test"><button class="btn small${cut ? ' active' : ''}" data-cmd="isolate ${letter} ${cut ? 0 : 1}">${cut ? 'Reconnect' : 'Cut off'}</button></td>`
      : '<td class="test" hidden></td>';
    return `<tr><td class="hub">${letter}</td><td class="role">${role}</td><td class="radio">${radio}</td>` +
      `<td class="version">${data}</td><td class="version">${model}</td>${test}</tr>`;
  });
  $('hubs').innerHTML = rows.join('');

  const reachable = letters.filter((l) => hubView(l).reachable);
  const sameData = reachable.filter((l) => hubView(l).digest === ours.digest);
  const sameModel = reachable.filter((l) => hubView(l).model === ours.model);
  const verdict = $('verdict');
  let text;
  if (!ours.digest || ours.digest === '00000000') {
    text = 'No calibration on the hubs yet. Calibrate faces and watch it spread to every row.';
  } else if (reachable.length < letters.length) {
    const away = letters.filter((l) => !reachable.includes(l)).join(', ');
    text = `Split: hub ${away} can't be reached. Gesture data still merges among the others. ` +
      `New pointer versions need ${majority} of ${members} hubs, so only the side with ${majority} can make them.`;
  } else if (sameData.length === letters.length && (sameModel.length === letters.length || !ours.model)) {
    text = ours.model
      ? `All ${letters.length} hubs hold the same gesture data and pointer model version ${ours.model}.`
      : `All ${letters.length} hubs hold the same gesture data. No pointer model yet (it needs a dot calibration).`;
  } else if (sameData.length === letters.length && now() - state.lastTraining < 4000) {
    text = `All ${letters.length} hubs hold the same gesture data. The pointer model is training; ` +
      'each new version reaches the other hubs within about a second.';
  } else {
    text = `Syncing: ${sameData.length} of ${letters.length} hubs have the same gesture data, ` +
      `${sameModel.length} of ${letters.length} the same pointer model.`;
  }
  verdict.textContent = text;
  verdict.classList.toggle('split', reachable.length < letters.length);
}

function renderMap() {
  const letters = hubLetters();
  const cx = 130, cy = 104, radius = letters.length > 1 ? 66 : 0;
  const at = {};
  letters.forEach((letter, i) => {
    const angle = -Math.PI / 2 + (2 * Math.PI * i) / letters.length;
    at[letter] = { x: cx + radius * Math.cos(angle), y: cy + radius * Math.sin(angle) };
  });
  const hears = (a, b) => {
    const mask = a === state.hub ? (state.self ? state.self.heard : 0) : (state.peers[a] ? state.peers[a].heard : 0);
    return (mask >> (b.charCodeAt(0) - 65)) & 1;
  };
  let out = '';
  for (let i = 0; i < letters.length; i++) {
    for (let j = i + 1; j < letters.length; j++) {
      const a = letters[i], b = letters[j];
      if ((hears(a, b) || hears(b, a)) && hubView(a).reachable && hubView(b).reachable) {
        out += `<line x1="${at[a].x}" y1="${at[a].y}" x2="${at[b].x}" y2="${at[b].y}" stroke="#b9c3c0" stroke-width="3" stroke-linecap="round"/>`;
      }
    }
  }
  const leader = state.raft ? state.raft.leader : '-';
  for (const letter of letters) {
    const { x, y } = at[letter];
    const v = hubView(letter);
    if (letter === leader) out += `<circle cx="${x}" cy="${y}" r="30" fill="none" stroke="#3b4cca" stroke-width="3"/>`;
    out += `<circle cx="${x}" cy="${y}" r="23" fill="${v.self ? '#1e2a2f' : '#fff'}" stroke="${v.reachable ? '#1e2a2f' : '#98a5a9'}" stroke-width="2"${v.reachable ? '' : ' stroke-dasharray="4 4"'}/>`;
    out += `<text x="${x}" y="${y + 6}" text-anchor="middle" font-size="17" font-weight="700" fill="${v.self ? '#fff' : v.reachable ? '#1e2a2f' : '#98a5a9'}">${letter}</text>`;
  }
  if (letters.length) {
    out += '<circle cx="18" cy="202" r="6" fill="none" stroke="#3b4cca" stroke-width="2"/>' +
      '<text x="30" y="206" font-size="12" fill="#5f6f75">leader</text>' +
      '<line x1="92" y1="202" x2="112" y2="202" stroke="#b9c3c0" stroke-width="3"/>' +
      '<text x="118" y="206" font-size="12" fill="#5f6f75">the two hear each other</text>';
  }
  $('map').innerHTML = out;
}

function renderLeft() {
  const a = state.app;
  $('status').textContent = !state.connected ? 'Start the desktop app'
    : state.blocked ? `Clicks are blocked by macOS. Allow ${state.blocked} in System Settings > Privacy & Security > Accessibility, then quit and reopen it.`
      : !a ? 'Starting' : a.paused ? 'Paused (raise your eyebrows to resume)' : STATUS_TEXT[a.status] || a.status;
  $('status').style.color = state.blocked ? 'var(--cut)' : '';
  $('face').textContent = a && a.gesture >= 0 ? `Face: ${GESTURES[a.gesture]} (${a.percent}% sure)` : '';
  $('hold').style.width = `${a && a.hold && a.hold !== '-' ? a.holdPercent : 0}%`;
  $('pause').textContent = a && a.paused ? 'Resume' : 'Pause';
  for (const input of document.querySelectorAll('#pointer input')) {
    input.checked = !!a && (input.value === a.pointer || (a.pointer === 'auto' && input.value === 'mlp'));
  }
  for (const control of document.querySelectorAll('aside button, aside input')) control.disabled = !state.connected;

  const r = state.ready, acc = state.accuracy, c = state.counts;
  $('facts').hidden = !(r || acc || c);
  $('fact-ready').textContent = r
    ? `Pointer calibration: ${r.dots} dots in ${Math.round(r.seconds)} s` +
      (r.others ? `, plus ${r.others} samples shared by other people.` : '.')
    : '';
  $('fact-accuracy').textContent = acc
    ? `Accuracy check: typical error ${acc.shared} px (${acc.sharedPct}% of the screen)` +
      (acc.own >= 0 && acc.own !== acc.shared ? `; ${acc.own} px with only your own samples.` : '.')
    : '';
  $('fact-counts').textContent = c
    ? `On this hub: ${c.gestureOwn} of your face samples and ${c.gestureOthers} from others; ` +
      `${c.pointerOwn} of your pointer samples and ${c.pointerOthers} from others.`
    : '';
}

function showSettings() {
  const s = state.settings;
  const set = (id, value, text) => {
    if (document.activeElement !== $(id)) $(id).value = value;
    $(id + '-out').textContent = text;
  };
  set('speed', s.speed, `${s.speed}`);
  set('smoothing', s.smoothing, `${s.smoothing} Hz`);
  set('hold-ms', s.hold, `${(s.hold / 1000).toFixed(2)} s`);
  set('shared', s.shared, (s.shared / 1000).toFixed(1));
}

function renderLog() {
  $('log').innerHTML = state.log.length
    ? state.log.map((e) => `<li><time>${e.time}</time><span class="kind ${e.kind}">${{ crdt: 'CRDT', raft: 'Raft', app: 'App', test: 'Test' }[e.kind]}</span><span>${escapeHtml(e.text)}</span></li>`).join('')
    : '<li class="empty">Events from the hubs and the app appear here, newest first.</li>';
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
for (const input of document.querySelectorAll('#pointer input')) {
  input.addEventListener('change', () => send(`pointer ${input.value}`));
}
for (const slider of document.querySelectorAll('[data-set]')) {
  slider.addEventListener('change', () => send(`set ${slider.dataset.set} ${slider.value}`));
}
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

setInterval(() => { noticeChanges(); render(); }, 1000);  // peers that went quiet
render();
connect();
