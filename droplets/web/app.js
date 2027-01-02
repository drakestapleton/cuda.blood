// SPDX-License-Identifier: MIT
// Copyright (c) 2027 Drake Stapleton <drake@aienos.com>
'use strict';
const $ = id => document.getElementById(id);
const LOOKS = [['cuda', '#7fd600'], ['amd', '#ff3b45'], ['intel', '#3d9bff'], ['apple', '#d9dee6'],
  ['arm', '#22d3b8'], ['x86', '#ffb61f'], ['spir', '#a57bff'], ['webgpu', '#ff62b2']];
const WORDS = { idle: 'Ready', looking: 'Waiting for a turn', thinking: 'Looking and thinking', acting: 'Working',
  asking: 'Needs your yes', held: 'You have control', done: 'Finished', failed: 'Got stuck' };
const IDEAS = ['Turn the lamp on', 'Add a note that says water the plants', 'Press +1', 'Open the notepad and write hello world', 'Delete all the notes'];
const busy = d => ['looking', 'thinking', 'acting'].includes(d.state);
const cap = s => s.charAt(0).toUpperCase() + s.slice(1);

if (location.hash.length > 1) {
  sessionStorage.setItem('key', location.hash.slice(1));
  history.replaceState(null, '', location.pathname);
}
const KEY = sessionStorage.getItem('key') || '';
let S = null, sel = 0, shown = -1, lastLog = null, lastApps = null;
const seats = [], urls = {};

function toast(t) {
  const e = $('toast'); e.textContent = t; e.classList.add('on');
  clearTimeout(toast.t); toast.t = setTimeout(() => e.classList.remove('on'), 4000);
}
async function api(path, body) {
  const r = await fetch(path, { method: body === undefined ? 'GET' : 'POST', body, headers: { 'X-Key': KEY } });
  if (r.status === 401) { $('app').hidden = true; $('model').hidden = $('keysbtn').hidden = $('stopall').hidden = true; $('locked').hidden = false; throw new Error('locked'); }
  if (!r.ok) { let m = 'Something went wrong.'; try { m = (await r.json()).error.message; } catch (e) {} throw new Error(m); }
  return r;
}
async function cmd(name, body = '', d = sel, extra = '') {
  try { const j = await (await api(`/api/${name}?d=${d}${extra}`, body)).json(); refresh(); return j; }
  catch (e) { toast(e.message); }
}
// Hand input goes one step at a time so typing stays in order.
let chain = Promise.resolve(), typed = '', typedFor = 0;
function hand(line, d = sel) {
  chain = chain.then(() => api(`/api/hand?d=${d}`, line)).catch(e => toast(e.message));
  return chain;
}
function flush() { if (typed) { hand('keys ' + typed, typedFor); typed = ''; } }

function toy(el, id) {
  const a = LOOKS[id % 8][0];
  el.style.setProperty('--d', `-${id * 0.7}s`);
  el.innerHTML = `<img src="art/d-${a}.webp" alt=""><img class="blink" src="art/d-${a}-blink.webp" alt="">`;
}
function plain(line) {
  const m = line.match(/^(\S+)\s*(.*)$/); if (!m) return line;
  const [, v, rest] = m, label = (rest.split('|')[1] || '').trim();
  switch (v) {
    case 'click': return label ? `Clicked ${label}` : 'Clicked on the screen';
    case 'double': return label ? `Double-clicked ${label}` : 'Double-clicked on the screen';
    case 'type': return `Typed "${rest}"`;
    case 'key': return `Pressed ${rest}`;
    case 'scroll': return `Scrolled ${rest}`;
    case 'open': return `Opened ${rest}`;
    case 'wait': return 'Waited a moment';
    case 'done': return rest ? `Finished: ${rest}` : 'Finished';
    default: return line.replace(/^\((.*)\)$/, (x, y) => cap(y));
  }
}
function intent(line) {
  const m = line.match(/^(click|double|type|key|scroll|open|wait)\s*(.*)$/); if (!m) return line;
  const [, v, rest] = m, label = (rest.split('|')[1] || '').trim();
  return { click: `Click ${label || 'the marked spot'}`, double: `Double-click ${label || 'the marked spot'}`, type: `Type "${rest}"`,
    key: `Press ${rest}`, scroll: `Scroll ${rest}`, open: `Open ${rest}`, wait: 'Wait a moment' }[v];
}

function build() {
  $('app').hidden = false;
  $('mport').textContent = `127.0.0.1:${S.model_port}`;
  $('apiurl').textContent = `${location.origin}/v1`;
  for (const d of S.droplets) {
    const b = document.createElement('button');
    b.className = 'seat'; b.type = 'button';
    b.style.setProperty('--c', LOOKS[d.id % 8][1]);
    b.innerHTML = '<img class="thumb" alt=""><span class="meta"><span class="toy"></span><span><b></b><small></small></span></span>';
    toy(b.querySelector('.toy'), d.id);
    b.querySelector('b').textContent = d.name;
    b.onclick = () => { flush(); sel = d.id; draw(); frame(sel, 1); };
    $('crew').append(b); seats.push(b);
  }
  if (S.droplets.some(d => d.apps.split(', ').includes('practice'))) {
    for (const t of IDEAS) {
      const b = document.createElement('button'); b.type = 'button'; b.textContent = t;
      b.onclick = () => { $('goal').value = t; $('goal').focus(); };
      $('ideas').append(b);
    }
  }
}

function draw() {
  for (const d of S.droplets) {
    const b = seats[d.id];
    b.dataset.s = d.state; b.setAttribute('aria-current', d.id === sel);
    b.querySelector('small').textContent = WORDS[d.state];
  }
  const d = S.droplets[sel];
  if (shown !== sel) {
    shown = sel; lastLog = lastApps = null;
    document.documentElement.style.setProperty('--c', LOOKS[sel % 8][1]);
    toy($('big'), sel); toy($('pointer').firstElementChild, sel);
    $('name').textContent = d.name; $('who').textContent = d.name;
    $('goal').placeholder = S.droplets.length > 1 ? `What should I do? Or name another droplet.` : 'What should I do?';
    if (urls[sel]) $('view').src = urls[sel]; else $('view').removeAttribute('src');
  }
  $('stage').dataset.s = $('app').querySelector('aside').dataset.s = d.state;
  $('state').textContent = WORDS[d.state] + (d.remote ? ', on another machine' : '');
  const say = { idle: d.message || 'Tell me what to do, or click the screen and use it yourself.',
    looking: d.goal, thinking: d.goal, acting: d.goal, asking: d.goal,
    held: 'You have control. Press Carry on to hand the task back.' }[d.state];
  $('msg').textContent = say === undefined ? d.message : say;
  $('ask').hidden = d.state !== 'asking';
  $('askwho').textContent = `${cap(d.name)} asks before this step`;
  $('askwhat').textContent = intent(d.message);
  $('hold').disabled = !(busy(d) || d.state === 'asking');
  $('resume').disabled = !(d.goal && ['held', 'failed', 'idle'].includes(d.state));
  $('stop').disabled = !(busy(d) || ['asking', 'held'].includes(d.state));
  $('stopall').disabled = !S.droplets.some(x => busy(x) || ['asking', 'held'].includes(x.state));
  $('care').checked = !!d.care;
  const p = $('pointer');
  const aim = d.state === 'asking' && d.message.match(/^(?:click|double)\D*(\d+)\D+(\d+)/);
  const [x, y] = aim ? [Math.min(1000, +aim[1]), Math.min(1000, +aim[2])] : [d.x, d.y];
  p.classList.toggle('on', !!(x || y));
  p.classList.toggle('ask', !!aim);
  p.style.left = x / 10 + '%'; p.style.top = y / 10 + '%';
  if (d.apps !== lastApps) {
    lastApps = d.apps; $('apps').replaceChildren();
    for (const a of d.apps.split(', ').filter(Boolean)) {
      const b = document.createElement('button'); b.type = 'button'; b.textContent = cap(a);
      b.onclick = () => { flush(); hand('open ' + a).then(refresh); };
      $('apps').append(b);
    }
    if (!d.apps) $('apps').textContent = 'No apps listed.';
  }
  if (d.log !== lastLog) {
    lastLog = d.log;
    const lines = d.log.split('\n').filter(l => l && !l.startsWith('(answer with')).reverse().slice(0, 60);
    $('log').replaceChildren(...(lines.length ? lines : ['Nothing yet.']).map(l => {
      const li = document.createElement('li'); li.textContent = plain(l); if (!lines.length) li.className = 'none'; return li; }));
  }
  const m = $('model');
  m.className = 'pill' + (S.model_up === 1 ? ' up' : S.model_up === 0 ? ' down' : '');
  m.textContent = S.model_up === 0 ? 'Model not answering' : S.last_ms ? `Model thinks in ${(S.last_ms / 1000).toFixed(1)} s` : 'Your own model';
  m.title = S.model;
  const waiting = S.droplets.filter(x => x.state === 'asking').length;
  document.title = waiting ? `(${waiting}) Needs your yes - Droplets` : 'Droplets';
}

async function refresh() {
  try { S = await (await api('/api/state')).json(); if (!seats.length) build(); draw(); return true; }
  catch (e) {
    if (e.message === 'locked') return false;
    $('model').className = 'pill down'; $('model').textContent = 'Droplets has stopped'; return true;
  }
}
const seen = {};
async function frame(id, s) {
  try {
    const blob = await (await api(`/api/frame?d=${id}&s=${s}`)).blob();
    const u = URL.createObjectURL(blob), old = urls[id];
    urls[id] = u; seats[id].querySelector('.thumb').src = u;
    if (id === sel) $('view').src = u;
    if (old) setTimeout(() => URL.revokeObjectURL(old), 1000);
  } catch (e) {}
}
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function loop() {
  let n = 0, touched = 0;
  $('screen').addEventListener('pointerdown', () => touched = Date.now());
  $('screen').addEventListener('keydown', () => touched = Date.now());
  $('screen').addEventListener('wheel', () => touched = Date.now(), { passive: true });
  while (await refresh()) {
    if (!document.hidden && S) {
      const d = S.droplets[sel], fresh = seen[sel] !== d.seq || Date.now() - touched < 4000;
      seen[sel] = d.seq;
      if (fresh || n % 3 === 0) await frame(sel, 1);
      for (const o of S.droplets) {
        if (o.id !== sel && (seen[o.id] !== o.seq || n % 12 === 0)) { seen[o.id] = o.seq; await frame(o.id, 4); }
      }
      n++;
    }
    await sleep(Date.now() - touched < 4000 ? 250 : 500);
  }
}

$('form').onsubmit = async e => {
  e.preventDefault();
  const t = $('goal').value.trim(); if (!t) return;
  flush(); await chain;
  const j = await cmd('goal', t);
  if (j) { $('goal').value = ''; sel = j.id; draw(); frame(sel, 1); }
};
$('hold').onclick = () => cmd('hold');
$('resume').onclick = async () => { flush(); await chain; cmd('resume'); };
$('stop').onclick = $('no').onclick = () => cmd('stop');
$('yes').onclick = () => cmd('allow');
$('stopall').onclick = () => S && S.droplets.forEach(d => { if (busy(d) || ['asking', 'held'].includes(d.state)) cmd('stop', '', d.id); });
$('care').onchange = e => cmd('care', '', sel, `&on=${e.target.checked ? 1 : 0}`);
$('keysbtn').onclick = () => $('keys').showModal();
$('copykey').onclick = async () => { await navigator.clipboard.writeText(KEY); $('copykey').textContent = 'Copied'; setTimeout(() => $('copykey').textContent = 'Copy key', 1500); };

const scr = $('screen');
function at(e) {
  const r = scr.getBoundingClientRect(), f = v => Math.max(0, Math.min(1000, Math.round(v * 1000)));
  return `${f((e.clientX - r.left) / r.width)} ${f((e.clientY - r.top) / r.height)}`;
}
scr.addEventListener('click', e => { flush(); scr.focus(); hand(`${e.detail === 2 ? 'double' : 'click'} ${at(e)}`).then(refresh); });
scr.addEventListener('contextmenu', e => { e.preventDefault(); flush(); hand(`right ${at(e)}`).then(refresh); });
let wheelAt = 0;
scr.addEventListener('wheel', e => {
  e.preventDefault();
  if (Date.now() - wheelAt < 250) return; wheelAt = Date.now();
  hand(`scroll ${e.deltaY < 0 ? 'up' : 'down'} ${at(e)}`);
}, { passive: false });
const NAMED = { Enter: 'enter', Tab: 'tab', Escape: 'esc', Backspace: 'backspace', Delete: 'delete', ArrowLeft: 'left', ArrowRight: 'right',
  ArrowUp: 'up', ArrowDown: 'down', Home: 'home', End: 'end', PageUp: 'pageup', PageDown: 'pagedown' };
scr.addEventListener('keydown', e => {
  const mod = e.ctrlKey || e.metaKey ? 'ctrl+' : e.altKey ? 'alt+' : '';
  if (mod === 'ctrl+' && e.key.toLowerCase() === 'v') return;
  if (NAMED[e.key]) {
    if (e.key === 'Tab' && e.shiftKey) return;
    e.preventDefault(); flush(); hand(`key ${mod}${NAMED[e.key]}`); return;
  }
  if (e.key.length !== 1) return;
  e.preventDefault();
  if (mod) { flush(); hand(`key ${mod}${e.key.toLowerCase()}`); return; }
  typedFor = sel; typed += e.key;
  clearTimeout(flush.t); flush.t = setTimeout(flush, 60);
});
document.addEventListener('paste', e => {
  if (document.activeElement !== scr) return;
  const t = e.clipboardData.getData('text').replace(/[^\x20-\x7e\n]/g, '').slice(0, 900);
  if (t) { flush(); hand('keys ' + t); }
});
window.addEventListener('hashchange', () => { if (location.hash.length > 1) location.reload(); });

if (KEY) loop(); else { $('locked').hidden = false; $('model').hidden = $('keysbtn').hidden = $('stopall').hidden = true; }
