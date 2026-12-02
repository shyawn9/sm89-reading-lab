#!/usr/bin/env python3
"""Headless smoke test of the page script: runs dist/artifact.html's module under macOS JavaScriptCore with
stand-in (no-op) Three.js and DOM objects, then plays many strings through every stage, both tasks and the model's settings. Catches runtime errors in the app logic (not rendering).   python3 tools/../tests/smoke_page.py"""
import json, pathlib, re, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
page = (ROOT / "dist" / "artifact.html").read_text()
code = re.search(r'<script type="module">\n(.*?)\n</script>', page, re.S).group(1)
names = []
for line in code.splitlines():
    if line.startswith("import "):
        m = re.match(r"import \* as (\w+)", line)
        if m: names.append(m.group(1))
        else: names += [n.strip() for n in re.search(r"\{(.*)\}", line).group(1).split(",")]
code = "\n".join(l for l in code.splitlines() if not l.startswith("import "))

stub = r"""
const __handlers = {};
function mk(name) {
  const f = function () {};
  return new Proxy(f, {
    get(t, k) {
      if (k === Symbol.toPrimitive) return () => 0;
      if (k === 'then') return undefined;
      if (k === Symbol.iterator) return function* () {};
      if (k === 'addEventListener') return (ev, fn) => { (__handlers[name + ':' + ev] ||= []).push(fn); };
      if (k in t) return t[k];
      return mk(name + '.' + String(k));
    },
    set(t, k, v) { t[k] = v; return true; },
    apply() { return mk(name + '()'); },
    construct() { return mk('new ' + name); },
  });
}
const __els = {};
globalThis.document = { getElementById: id => (__els[id] ||= mk('#' + id)), createElement: t => mk('<' + t + '>'), querySelector: () => null, querySelectorAll: () => [], activeElement: null };
globalThis.addEventListener = (ev, fn) => { (__handlers['window:' + ev] ||= []).push(fn); };
globalThis.devicePixelRatio = 2; globalThis.innerWidth = 1400; globalThis.innerHeight = 900;
const __raf = []; globalThis.requestAnimationFrame = fn => __raf.push(fn);
globalThis.setTimeout = fn => __raf.push(fn);
globalThis.performance = { now: () => Date.now() };
""" + "\n".join(f"const {n} = mk('{n}');" for n in names)

test = r"""
// SM89-specific part: strings, settings and selections to walk through (the harness above is shared).
const words = ['pint', 'make', 'mave', 'spook', 'aisle', 'lead', 'a', 'zzxq', 'strengthsss', 'the', 'brooch'];
let frames = 0;
const settings = [ {}, { hidden: 100 }, { epoch: 0 }, { epoch: 10 }, { hidden: 100, epoch: 10 }, { criterion: 30 }, { off: [3, 17, 150] }, { hidden: 100, off: [99] } ];
const units = [{ type: 'orthIn', id: 12 }, { type: 'orthOut', id: 399 }, { type: 'hid', id: 57 }, { type: 'phon', id: 459 }, { type: 'hid', id: 199 }];
const comps = ['print', 'orth', 'hid', 'phon', 'speech', 'decide', 'artic', 'sem', 'ctx', null];
for (const s of settings) {
  Object.assign(state.cfg, { hidden: 200, epoch: 250, criterion: null, off: [] }, s);
  if (s.hidden === 100 && s.epoch == null) state.cfg.epoch = 500;
  syncControls();
  for (const task of ['name', 'decide']) for (const w of words) {
    if (!simulate(w, task)) throw new Error('did not run: ' + w);
    if (state.N !== 6 || state.events.length !== 6) throw new Error('expected six stages for ' + w);
    let i = 0;
    for (let t = 0; t <= state.N; t += 0.37) {
      const u = units[i % 5];
      state.sel = { component: comps[i % comps.length], unit: i % 3 === 0 && (u.type !== 'hid' || u.id < state.res.H) ? u : null }; if (state.sel.unit) state.sel.component = componentOf(state.sel.unit); i++;
      renderInspector(); player.t = t; renderAt(t, t, 0.016); frames++;
      const sec = player.secOf(t), back = player.cycleOf(sec); if (Math.abs(back - Math.min(t, state.N)) > 1e-3) throw new Error('time warp not invertible at ' + t + ' → ' + back);
    }
    state.sel = { component: null, unit: null }; renderInspector();
    player.guided = true; player.restart(); player.setPlaying(true); for (let j = 0; j < 40; j++) { player.advance(0.3); if (!player.playing) player.setPlaying(true); } player.guided = false; player.setPlaying(false);
    player.t = state.N; renderAt(state.N, 1, 0.016); drawLearn(); drawTypeChart();
  }
}
Object.assign(state.cfg, { hidden: 200, epoch: 250, criterion: null, off: [] }); syncControls();
for (const [w] of EXAMPLES) for (const task of ['name', 'decide']) {
  simulate(w, task); print('--- ' + w + ' (' + task + '): ' + stimLine().replace(/<[^>]+>/g, ''));
  if (task === 'name') for (const e of state.events) print('  ' + e.t + ' [' + e.kind + '] ' + e.text); else print('  6 ' + state.events[5].text);
}
simulate('pint', 'name'); for (const ep of model.epochs(200)) { state.cfg.epoch = ep; simulate('pint', 'name'); print('pint @' + ep + ': ' + stimLine().replace(/<[^>]+>/g, '')); }
state.cfg.epoch = 250;
// key-press mode: every step size must walk forward to the end and back to the start
simulate('pint');
for (const size of ['key', '1', '2']) {
  player.mode = 'step'; player.stepSize = size; player.t = 0; player.stepAnim = null;
  const seen = [0]; let guard = 0;
  while (player.t < state.N && guard++ < 400) { const to = player.stepTarget(1); if (!(to > player.t)) throw new Error('step ' + size + ' does not advance from ' + player.t); player.t = to; seen.push(to); }
  if (player.t !== state.N) throw new Error('step ' + size + ' never reaches the end');
  guard = 0; while (player.t > 0 && guard++ < 400) { const to = player.stepTarget(-1); if (!(to < player.t)) throw new Error('step back ' + size + ' stuck at ' + player.t); player.t = to; }
  print('step by ' + size + ': ' + seen.join(' → '));
}
// rapid presses: quick taps must move the goal one stage each, without waiting for any animation
player.mode = 'step'; player.stepSize = '1'; player.t = 0; player.stepAnim = null;
for (let i = 0; i < 5; i++) stepNext(1);
if (!player.stepAnim || player.stepAnim.to !== 5) throw new Error('five rapid presses reached ' + (player.stepAnim ? player.stepAnim.to : player.t) + ', not 5');
for (let i = 0; i < 3; i++) stepNext(-1);
if (player.stepAnim.to !== 2) throw new Error('rapid back presses reached ' + player.stepAnim.to + ', not 2');
for (let i = 0; i < 400 && player.stepAnim; i++) player.advance(1 / 60);
if (player.stepAnim || player.t !== 2) throw new Error('chase did not settle on 2: ' + player.t);
player.mode = 'play'; player.t = 0; player.stepAnim = null;
for (let i = 0; i < 4; i++) player.stepTo(Math.floor(player.stepBase() + 1e-6) + 1);
if (player.stepAnim.to !== 4) throw new Error('play-mode arrow presses reached ' + player.stepAnim.to + ', not 4');
player.stepAnim = null;
// reaching the end stops; only a fresh press wraps
player.mode = 'step'; player.t = state.N; if (player.stepNext(1, false) !== false || player.t !== state.N) throw new Error('held key wrapped at the end'); if (player.stepNext(1, true) !== true || player.t !== 0) throw new Error('fresh press did not wrap');
print('rapid key presses: OK');
player.mode = 'play';
print('SMOKE OK: ' + frames + ' frames across ' + settings.length + ' settings × 2 tasks × ' + words.length + ' strings');
"""

with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
    f.write(stub + "\n" + code + "\n" + test)
jsc = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc"
r = subprocess.run([jsc, f.name], capture_output=True, text=True, timeout=900)
print(r.stdout[-6000:]); print(r.stderr[-3000:], file=sys.stderr)
sys.exit(0 if "SMOKE OK" in r.stdout else 1)
