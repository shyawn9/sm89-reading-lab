// SM89-specific page logic: runs the engine, turns a run into stages and captions, and drives the stage, the
// timeline, the learning view, the inspector and the controls. Shared pieces: player.js, nav.js, ui3d.js.
import { C, refreshLabels } from './ui3d.js';
import { createPlayer, createTimeline } from './player.js';
import { createStage, GROUPS } from './stage.js';
import { model, say, num, LIST_NAMES } from './common.js';
import { PARAMS, STAGES, NO, NP, FEATURE_NAMES, ipa } from './sm89.js';

const PAPER = 'Seidenberg & McClelland (1989)';
// each checked with the engine (tests/sanity.js, tests/smoke_page.py)
const EXAMPLES = [
  ['make', 'regular'], ['mint', 'regular'], ['pint', 'exception'], ['have', 'exception, common'], ['gave', 'regular, inconsistent'],
  ['mave', 'nonword'], ['nust', 'nonword'], ['spook', 'named wrongly'], ['brooch', 'named wrongly'], ['lead', 'two pronunciations'], ['aisle', 'strange spelling'],
];
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>]/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[ch]));
const up = s => String(s).toUpperCase();
const DEFAULT_EPOCH = { 200: 250, 100: 500 };          // the epochs the paper reports for each network (pp. 530, 547)

const state = {
  word: 'pint', task: 'name', res: null, prev: null, prevWord: null, events: [], N: STAGES.length,
  cfg: { hidden: 200, epoch: 250, criterion: null, off: [] },
  sel: { component: null, unit: null },
};
const stage = createStage($('scene'));
const player = createPlayer();

const INFO = {
  print: { title: 'Print', src: 'p. 528', role: 'The letter string. The model codes it as a set of overlapping letter triples, including the two edges of the word (MAKE is _MA, MAK, AKE, KE_). Any string of letters can be coded this way.' },
  orth: { title: 'Orthographic units', src: 'pp. 527–529, 552', role: '400 units. Each has a table of ten possible first, ten middle and ten last characters, drawn at random, and is on when the string contains a triple made from its table. No unit means a letter: the spelling is the whole pattern. Left: the pattern the letters switch on. Right: the same units as re-created by feedback from the hidden units, which is what lexical decision is read from.' },
  hid: { title: 'Hidden units', src: 'pp. 526–527, 541–543', role: '200 units between spelling and sound (100 in the paper’s run that reads poorly). Each adds up learned weights from the orthographic units that are on and squashes the sum to a value between 0 and 1. Everything the model knows about words is in these weights. No hidden unit stands for a word, a letter or a sound, so they are drawn as a plain grid.' },
  phon: { title: 'Phonological units', src: 'p. 528', role: '460 units, each standing for a triple of sound features (for example vowel, fricative, stop), after Rumelhart & McClelland (1986). A pronunciation is the set of units for its phoneme triples. The outlined units are the pattern the output is being compared with; the fill is what the network produced.' },
  speech: { title: 'Speech', src: 'pp. 529, 532', role: 'Not units of the network. The simulation ends at the phonological pattern. The paper then measures how far that pattern is from the pattern of a pronunciation: the phonological error score. A lower score means a faster and more accurate response; latency is about 10 × the score plus 500 to 600 ms. The candidates here are scored one by one: the trained pronunciation, pronunciations borrowed from trained words with the same spelling body, and strings one phoneme away. That search extends the paper’s one-phoneme test and is this lab’s, not the paper’s.' },
  decide: { title: 'Decision', src: 'pp. 549–553', role: 'Not units of the network. For lexical decision the paper compares the spelling pattern fed back from the hidden units with the pattern the letters switched on: the orthographic error score. Familiar spelling patterns are re-created well. If the score is below a criterion the answer is “word”. No list of words is consulted. When words and nonwords overlap too much, the paper says readers also consult the sound pattern; it gives no rule for that, so the lab applies the criterion only.' },
  artic: { title: 'Articulation (in the theory, not built)', src: 'pp. 529, 561', role: 'In the theory, the phonological pattern feeds a system that builds an articulatory-motor program, which the motor system then executes. The paper did not build it: the error score stands in for how quickly and accurately it would work.' },
  sem: { title: 'Semantic system (in the theory, not built)', src: 'p. 526', role: 'In the paper’s general framework, spelling and sound are each linked to meaning through further sets of hidden units, and meaning can help pronounce a word. The paper calls this level “meaning”. The 1989 simulation left it out, to see how much spelling-to-sound knowledge can do alone.' },
  ctx: { title: 'Context (in the theory, not built)', src: 'p. 526', role: 'The framework also has a level for context (syntactic, semantic and pragmatic constraints), linked to meaning. It was not built.' },
};
const GHOSTS = {
  semOrth: ['Hidden units between spelling and meaning', 'The framework puts a set of hidden units between every pair of levels, with connections running both ways. This set was not built.', 'p. 526'],
  semPhon: ['Hidden units between meaning and sound', 'In the theory, meaning can also activate a pronunciation, through its own hidden units. This set was not built.', 'p. 526'],
  phonHid: ['Feedback from sound to the hidden units', 'In the theory every connection runs both ways. The simulation leaves this one out, so the sound pattern cannot influence the spelling pattern.', 'p. 526'],
};
const EVENT_FOCUS = ['print', 'orth', 'hid', 'phon', null, null];

// ------------------------------------------------------------------------------------------
// Run the model, then work out what the display needs

const statsNow = () => (model.stats[state.cfg.hidden] || {})[state.cfg.epoch] || null;
const optsNow = task => ({ hidden: state.cfg.hidden, epoch: state.cfg.epoch, criterion: state.cfg.criterion, off: state.cfg.off, task });
function simulate(w, task = state.task) {
  const res = model.simulate(w, optsNow(task));
  if (!res.ok) return false;
  if (state.res && state.res.input !== res.input) state.prevWord = state.res.input;
  state.prev = state.prevWord ? model.simulate(state.prevWord, optsNow(task)) : null;       // the string before, under the same network
  state.res = res; state.word = res.input; state.task = res.task; state.cfg.epoch = res.epoch; state.N = res.frames.length;
  stage.setRun(res, state.prev, statsNow());
  state.events = deriveEvents(res);
  player.load(state.N, { keyMarks: state.events.map(e => e.t), unitMarks: state.events.map(e => e.t) });
  $('btnName').setAttribute('aria-pressed', String(res.task === 'name')); $('btnDecide').setAttribute('aria-pressed', String(res.task === 'decide'));
  renderStatic(); drawTimelineBase(); drawLearn(); drawTypeChart(); syncControls(); renderInspector();
  $('stimLine').innerHTML = stimLine();
  const hint = $('inputHint'), warn = res.notes.filter(n => n.kind !== 'coding');
  hint.textContent = warn.map(n => n.text).join(' '); hint.className = 'hint' + (warn.length ? ' warn' : ''); hint.hidden = !warn.length;
  return true;
}
function typeOf(res) {
  if (res.listType && LIST_NAMES[res.listType] && (res.known.length || !res.listType.startsWith('tm_'))) return LIST_NAMES[res.listType];
  if (res.known.length > 1) return 'Trained word with two pronunciations';
  if (res.known.length) return res.known[0].tag.includes('STR') ? 'Trained word with a strange spelling' : 'Trained word';
  return 'Not a trained word';
}
const netName = res => `${res.H} hidden units, ${res.epoch === 0 ? 'untrained' : res.epoch + ' epochs'}`;
function stimLine() {
  const r = state.res, t = `<b>${esc(typeOf(r))}</b>`;
  if (r.task === 'decide') return `${t} · orthographic error ${num(r.orthError, 1)} against criterion ${num(r.decision.criterion, 1)} · answers <b>${r.decision.word ? 'word' : 'not a word'}</b>${r.decision.correct ? '' : ' (wrong)'} · ${netName(r)}`;
  const verdict = r.correct === null ? '' : r.correct ? ' (correct)' : ` (wrong: trained as ${esc(r.known.map(e => say(e.p)).join(' and '))})`;
  return `${t} · named <b>${esc(say(r.said))}</b>${verdict} · error ${num(r.phonError, 1)} · about ${Math.round(r.latency)} ms · ${netName(r)}`;
}
function neighbourText(r) {
  const g = r.neighbours.groups; if (!g.length) return `No trained word ends in -${up(r.neighbours.body)}.`;
  return `Trained words ending in -${up(r.neighbours.body)}: ` + g.map(x => `${x.n} say ${say(x.p)} (${x.words.slice(0, 3).map(up).join(', ')}${x.n > 3 ? '…' : ''})`).join('; ') + '.';
}
function deriveEvents(r) {
  const W = up(r.input), ev = [], add = (t, kind, text, focus) => ev.push({ t, kind, text, key: true, focus });
  const sh = stageShared();
  add(1, 'visual', `${W} is cut into overlapping letter triples: ${r.enc.triples.map(up).join(', ')} (“_” marks each end of the string). Nothing in the model stands for a whole word or for a single letter.`, 'print');
  add(2, 'visual', `Each triple switches on about 20 of the 400 orthographic units; ${r.enc.idx.length} are on. This pattern is all the model knows about the spelling.`, 'orth');
  add(3, 'path', `Every orthographic unit that is on sends its learned weights to all ${r.H} hidden units at once. ${r.hiddenOn} hidden units become strongly active.${sh ? ` ${sh.n} of them were also strongly active for ${up(sh.with)}, the string before. ${sh.n >= 0.4 * Math.min(r.hiddenOn, sh.of) ? 'Similar spellings share hidden units.' : 'Strings that look different use mostly different units.'}` : ''}${r.epoch === 0 ? ' This network is untrained, so the weights are random.' : ''}`, 'hid');
  add(4, 'path', 'The hidden units produce two patterns in the same step: the sound, over the 460 phonological units, and the spelling, fed back to the orthographic units. That is the whole computation. The model has no processing cycles (p. 527).', 'phon');
  const c = r.candidates, second = c.find(x => x !== r.best), like = (x, tail = ',') => (x && x.like && x.like.length ? `, as in ${up(x.like[0])}${tail}` : '');
  if (r.task === 'name') {
    const close = second && second.err - r.best.err < 4;
    add(5, close || r.correct === false ? 'conflict' : 'crit', `The paper scores the sound pattern against candidate pronunciations. ${say(r.best.p)}${like(r.best)} fits best, with an error score of ${num(r.best.err, 1)}${second ? `; next is ${say(second.p)}${like(second)} at ${num(second.err, 1)}` : ''}.${close ? ' The two are close: the output is a blend.' : ''}`, 'speech');
    const ms = `Error ${num(r.phonError, 1)} gives about ${Math.round(r.latency)} ms by the paper’s rule of thumb (10 × error + 500 to 600 ms).`;
    const two = r.known.length > 1 ? r.known.map(e => say(e.p)) : null;      // a homograph: trained on both pronunciations (p. 553)
    if (two && r.correct === true) add(6, 'named', `Named ${say(r.said)}: one of the two pronunciations ${W} was trained with (${two.join(' and ')}). ${ms} Without context the paper’s network also settled on one of the two, with a high error score (p. 553).`, null);
    else if (two && r.correct === false) add(6, 'named', `Named ${say(r.said)}: neither trained pronunciation. ${W} was trained with both ${two.join(' and ')}, so its feedback conflicted. ${say(r.target.p)} is the closer of the two (${num(r.target.err, 1)}, against ${num(r.best.err, 1)} for the output). The paper reports high error scores for such words (p. 553).`, null);
    else if (r.correct === true) add(6, 'named', `Named ${say(r.said)}: correct. ${ms} No word entry and no pronunciation rule was used: only the weights.`, null);
    else if (r.correct === false) add(6, 'named', `Named ${say(r.said)}${like(r.best)} instead of ${say(r.target.p)}: an error. The trained pronunciation fits worse (${num(r.target.err, 1)} against ${num(r.best.err, 1)}). ${r.epoch < DEFAULT_EPOCH[r.H] ? 'Try a later point in training.' : 'The paper’s network made errors of this kind on about 3% of its words (p. 532).'}`, null);
    else add(6, 'named', `Named ${say(r.said)}${like(r.best, '')}. ${ms} A new string is read with the same weights as the trained words.`, null);
  } else {
    add(5, 'crit', `For lexical decision the paper uses the spelling pattern fed back from the hidden units. It differs from the pattern the letters switched on by an error score of ${num(r.orthError, 1)}. Familiar spellings are re-created well and score low.`, 'decide');
    const d = r.decision;
    add(6, 'named', `${num(r.orthError, 1)} is ${d.word ? 'below' : 'above'} the criterion of ${num(d.criterion, 1)}: the model answers ${d.word ? 'WORD' : 'NOT A WORD'}${d.correct ? '' : d.isWord ? ', a miss' : ', a false alarm'}. No word entry was looked up: the decision rests on how familiar the spelling pattern is (p. 552).`, null);
  }
  return ev;
}
const stageShared = () => state.res && state.res.shared || null;

// ------------------------------------------------------------------------------------------
// Playback: the shared player drives time; this file only reacts

let lastCap = null;
player.onPlayChange = on => {
  if (lastCap === null) lastCap = 0;                 // before the first stage the caption depends on whether it is playing
  if (on) $('capGo').hidden = true;
  if (player.mode === 'step') return;
  $('playIcon').innerHTML = on ? '<path d="M3 2h4v12H3zm6 0h4v12H9z"/>' : '<path d="M4 2l10 6-10 6z"/>';
  $('play').setAttribute('aria-label', on ? 'Pause' : 'Play');
};
player.onGuidedStop = t => {
  $('capGo').hidden = false;
  const e = state.events.find(x => x.key && x.t === t);
  if (e && e.focus !== undefined) select(e.focus ? { component: e.focus } : { component: null }, true);
};
player.onEnd = () => { if (player.guided) select({ component: null }, true); };
function setMode(mode) {
  player.mode = mode; const step = mode === 'step';
  $('modePlay').setAttribute('aria-pressed', String(!step)); $('modeStep').setAttribute('aria-pressed', String(step));
  $('durWrap').hidden = step; $('stepWrap').hidden = !step;
  if (step) { if (player.guided) $('guided').click(); player.setPlaying(false); }
  $('guided').disabled = step; $('slow').disabled = step; $('guided').style.opacity = $('slow').style.opacity = step ? 0.4 : 1;
  $('capGo').hidden = !step; $('capGo').textContent = step ? 'Next ▸' : 'Continue';
  $('playIcon').innerHTML = step ? '<path d="M3 2l8 6-8 6zM12 2h2v12h-2z"/>' : '<path d="M4 2l10 6-10 6z"/>';
  $('play').setAttribute('aria-label', step ? 'Next step' : 'Play'); lastCap = 0;
}
const stepNext = (dir, wrap = false) => { if (player.stepNext(dir, wrap)) lastCap = 0; };

// ------------------------------------------------------------------------------------------
// Per-frame view handed to the stage

const view = { t: 0, time: 0, selUnit: null };
function renderAt(t, time, dt) {
  view.t = t; view.time = time; view.selUnit = state.sel.unit;
  stage.update(view, dt);
  updateDom(Math.min(state.N, Math.floor(t + 1e-6)), t);
}

// ------------------------------------------------------------------------------------------
// DOM: static parts for a run

function renderStatic() {
  $('cycleMax').textContent = state.N;
  const ol = $('moments'); ol.innerHTML = '';
  state.events.filter(e => e.key).forEach(e => {
    const li = document.createElement('li'); li.dataset.kind = e.kind; li.dataset.t = e.t;
    li.innerHTML = `<span class="c">${e.t}</span><span>${esc(e.text)}</span>`;
    li.addEventListener('click', () => player.stepTo(e.t));
    ol.appendChild(li);
  });
}
function stimulusHTML() {
  const r = state.res, d = r.decision;
  const rows = [
    ['network', `${r.H} hidden units · ${r.epoch} epochs`],
    r.known.length ? ['trained as', r.known.map(e => say(e.p)).join(' and ')] : ['trained as', 'not trained'],
    ['best-fitting pronunciation', say(r.best.p)],
    ['phonological error score', num(r.phonError)],
    ['latency (paper’s rule)', `about ${Math.round(r.latency)} ms`],
    ['orthographic error score', num(r.orthError)],
    ['decision criterion', num(d.criterion, 1)],
    ['lexical decision', d.word ? 'word' : 'not a word'],
    ['hidden units strongly active', `${r.hiddenOn} of ${r.H}`],
  ];
  if (r.known.length) rows.splice(2, 0, ['how often shown per epoch', r.known.map(e => `${Math.round(e.prob * 100)}%`).join(' and ')]);
  return `<h2>This run</h2><div class="big">${esc(up(r.input))}</div><div><span class="badge">${esc(typeOf(r))}</span></div><div class="pron" id="pron">—</div>`
    + `<dl class="kv">${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join('')}</dl>`
    + `<p>${esc(neighbourText(r))}</p>` + r.notes.map(n => `<p class="warnp">${esc(n.text)}</p>`).join('')
    + '<p class="src">Click a box to zoom in, or a unit to see what feeds it.</p>';
}

// ------------------------------------------------------------------------------------------
// Inspector: whole model, a component, or a single unit

const UNIT_TYPES = ['orthIn', 'orthOut', 'hid', 'phon'];
const componentOf = u => ({ orthIn: 'orth', orthOut: 'orth', hid: 'hid', phon: 'phon', cand: 'speech', dist: 'decide' }[u.type] || null);
function select(sel, fly = false) {
  nudge(1400);
  const prev = state.sel, unit = sel.unit && UNIT_TYPES.includes(sel.unit.type) ? sel.unit : null;
  state.sel = { component: sel.component ?? (sel.unit ? componentOf(sel.unit) : null), unit };
  if (state.sel.component || state.sel.unit) openInspector(true, false);
  applyInsets();
  if (fly || prev.component !== state.sel.component) stage.focus(state.sel.component);
  renderInspector();
}
function unitTitle(u) {
  if (u.type === 'orthIn') return `Orthographic unit ${u.id + 1}`;
  if (u.type === 'orthOut') return `Orthographic unit ${u.id + 1}, as fed back`;
  if (u.type === 'hid') return `Hidden unit ${u.id + 1}`;
  return `Phonological unit ${u.id + 1}`;
}
function tablesHTML(u) { const [a, b, c] = model.orthUnitText(u); return `<div class="tables">first: <b>${esc([...a].join(' '))}</b><br>middle: <b>${esc([...b].join(' '))}</b><br>last: <b>${esc([...c].join(' '))}</b></div>`; }
function feedsHTML(u) {
  const r = state.res, layer = u.type === 'hid' ? 'hid' : u.type === 'phon' ? 'phon' : 'orth', f = model.feeds(r, layer, u.id, 8), mx = Math.max(1e-6, ...f.items.map(x => Math.abs(x.c)));
  const nm = x => (x.from === 'orth' ? `orthographic unit ${x.u + 1}` : `hidden unit ${x.u + 1}`);
  const rows = f.items.map(x => `<div class="inrow"><span>${nm(x)}</span><span class="v">${x.c >= 0 ? '+' : '−'}${Math.abs(x.c).toFixed(2)}</span><span class="tr"><i style="${x.c >= 0 ? 'left:50%' : `right:50%`};width:${(50 * Math.abs(x.c) / mx).toFixed(1)}%;background:${x.c >= 0 ? 'var(--fg)' : 'var(--inhib)'}"></i></span></div>`).join('');
  return `<dl class="kv"><dt>activation</dt><dd>${f.act.toFixed(3)}</dd><dt>net input</dt><dd>${f.net.toFixed(2)}</dd><dt>of which its bias</dt><dd>${f.bias.toFixed(2)}</dd></dl>`
    + `<p>Its ${f.items.length} largest inputs on this run, of ${f.nSources} (${u.type === 'hid' ? 'weight from each orthographic unit that is on' : 'weight × the hidden unit’s activation'}):</p>${rows}`;
}
function unitHTML(u) {
  const r = state.res;
  if (u.type === 'orthIn' || u.type === 'orthOut') {
    const on = r.orthIn[u.id], by = r.enc.by[u.id].map(k => up(r.enc.triples[k]));
    let h = `<p>On when the string contains a letter triple made of one character from each of its three lists (“▢” is the edge of the word). The lists were drawn at random (p. 528).</p>${tablesHTML(u.id)}`
      + `<p>${on ? `On for ${esc(up(r.input))}, because of ${esc(by.join(', '))}.` : `Off for ${esc(up(r.input))}: none of its triples is in the lists.`}${r.enc.unsure[u.id] ? ' This unit could not be settled for this string (see the data note).' : ''}</p>`;
    if (u.type === 'orthOut') h += `<p>Fed back from the hidden units: ${r.orthOut[u.id].toFixed(3)} (the letters ${on ? 'switched it on' : 'left it off'}).</p>${feedsHTML(u)}`;
    return h;
  }
  if (u.type === 'hid') {
    const isOff = r.off.includes(u.id);
    return `<p>This unit has no meaning of its own. It takes part in many words, and each word uses many units (pp. 541–543).</p>${feedsHTML(u)}`
      + `<button type="button" class="mini" id="unitOff">${isOff ? 'Switch this unit back on' : 'Switch this unit off'}</button>`
      + '<p class="src">Switching a unit off holds it at zero and runs the string again, as the paper did for PINT (p. 543).</p>';
  }
  const [a, c, b] = model.phonUnitText(u.id), cmp = r.target || r.best, bits = model.encodePhon(cmp.p);
  return `<p>Stands for a triple of sound features: <b>${esc(a)}</b>, then <b>${esc(c)}</b>, then <b>${esc(b)}</b>. Many different phoneme sequences switch it on (p. 528).</p>`
    + `<p>For ${esc(say(cmp.p))} it should be ${bits[u.id] ? 'on' : 'off'}.</p>${feedsHTML(u)}`;
}
function componentLive(id) {
  const r = state.res, st = statsNow();
  if (id === 'speech') {
    const mx = Math.max(...r.candidates.map(c => c.err));
    return `<p>${r.nScored.toLocaleString('en-US')} candidate pronunciations were scored. The best ${r.candidates.length}:</p>` + r.candidates.map(c => `<div class="rowbar"><span class="nm">${esc(say(c.p))}</span><span class="tr"><i style="width:${(100 * c.err / mx).toFixed(0)}%;background:${c === r.best ? 'var(--ok)' : 'var(--path)'}"></i></span><span class="v">${num(c.err, 1)}</span></div><p class="src">${esc(c.trained ? 'the pronunciation it was trained on' : c.like && c.like.length ? 'by analogy with ' + c.like.map(up).join(', ') : c.src === 'parts' ? 'built from the vowel letters and final letters of trained words' : 'one phoneme away from a better candidate')}</p>`).join('');
  }
  if (id === 'decide' && st) return `<dl class="kv"><dt>this string</dt><dd>${num(r.orthError)}</dd><dt>criterion</dt><dd>${num(r.decision.criterion, 1)}</dd><dt>trained words, mean</dt><dd>${num(st.meanOrth)}</dd><dt>nonwords, mean</dt><dd>${num(st.meanNonwordOrth)}</dd><dt>nonwords called words</dt><dd>${Math.round(st.falseAlarms * 100)}%</dd><dt>words called nonwords</dt><dd>${Math.round(st.misses * 100)}%</dd></dl><p class="src">The last two are for the lab’s default criterion (${num(st.crit, 1)}) with this network.</p>`;
  if (id === 'hid') return `<dl class="kv"><dt>strongly active (above .5)</dt><dd>${r.hiddenOn} of ${r.H}</dd>${r.shared ? `<dt>also active for ${esc(up(r.shared.with))}</dt><dd>${r.shared.n} of its ${r.shared.of}</dd>` : ''}<dt>switched off</dt><dd>${r.off.length ? r.off.map(h => h + 1).join(', ') : 'none'}</dd></dl><p class="src">Click a unit to see its inputs or to switch it off.</p>`;
  if (id === 'orth') return `<dl class="kv"><dt>switched on by the letters</dt><dd>${r.enc.idx.length} of ${NO}</dd><dt>orthographic error score</dt><dd>${num(r.orthError)}</dd></dl><p class="src">Click a unit to see its three letter lists.</p>`;
  if (id === 'phon') { const cmp = r.target || r.best, bits = model.encodePhon(cmp.p); let n = 0; for (let j = 0; j < NP; j++) n += bits[j]; return `<dl class="kv"><dt>compared with</dt><dd>${esc(say(cmp.p))}</dd><dt>units in that pattern</dt><dd>${n} of ${NP}</dd><dt>phonological error score</dt><dd>${num(cmp.err)}</dd></dl><p class="src">Click a unit to see the sound features it stands for.</p>`; }
  if (id === 'print') return `<dl class="kv"><dt>letter triples</dt><dd>${esc(r.enc.triples.map(up).join(' '))}</dd></dl>`;
  return '';
}
function renderInspector() {
  const { component, unit } = state.sel, st = $('detailStatic');
  $('back').hidden = !component; $('momentsSec').hidden = !!component;
  if (unit && state.res) {
    const max = unit.type === 'hid' ? state.res.H : unit.type === 'phon' ? NP : NO; if (unit.id >= max) { state.sel.unit = null; return renderInspector(); }
    st.innerHTML = `<h2>${esc(INFO[component].title)}</h2><h3>${esc(unitTitle(unit))}</h3>${unitHTML(unit)}`;
    const b = $('unitOff'); if (b) b.addEventListener('click', () => { const off = state.cfg.off.includes(unit.id) ? state.cfg.off.filter(h => h !== unit.id) : [...state.cfg.off, unit.id]; setCfg({ off }); });
  } else if (component) {
    const m = INFO[component];
    st.innerHTML = `<h2>Component</h2><h3>${esc(m.title)}</h3><p>${esc(m.role)}</p><div class="src">${PAPER}, ${m.src}</div>${state.res ? componentLive(component) : ''}`;
  } else st.innerHTML = state.res ? stimulusHTML() : '';
  $('detailLive').innerHTML = '';
  stage.repaint(); lastCyc = -1;
}

let lastCyc = -1;
function updateDom(k, t) {
  $('cycleNum').textContent = k;
  const r = state.res, done = t >= state.N - 0.4, pron = $('pron');
  if (pron) { pron.className = 'pron' + (done ? ' named' : ''); pron.textContent = done ? (r.task === 'name' ? say(r.said) : r.decision.word ? 'word' : 'not a word') : (k ? '…' : '—'); }
  let cur = null; for (const e of state.events) { if (e.t <= t + 1e-6) cur = e; else break; }
  if (cur !== lastCap) {
    lastCap = cur; const cap = $('caption');
    cap.dataset.kind = cur ? cur.kind : 'visual'; if (cur) $('capText').textContent = cur.text;
    else if (player.mode === 'step') $('capText').innerHTML = 'Press <kbd>Space</kbd> or <kbd>→</kbd> to take the first step, <kbd>←</kbd> to go back. Nothing moves until you press.';
    else $('capText').textContent = (player.playing ? `${up(state.res.input)} is presented. ` : 'Press play. ') + 'This model computes its answer in one sweep, with no time course; the lab walks through that sweep one stage at a time. Hover anything to see what it does.';
  }
  $('capCyc').textContent = `stage ${k} of ${state.N}`;
  if (k !== lastCyc) {
    lastCyc = k;
    let now = null; document.querySelectorAll('#moments li').forEach(li => { const past = +li.dataset.t <= k; li.classList.toggle('past', past); li.classList.remove('now'); if (past) now = li; });
    if (now) now.classList.add('now');
  }
  timeline.draw(t);
}

// ------------------------------------------------------------------------------------------
// Timeline of the sweep (shared drawing; the rows are SM89's stages) and the learning view

const timeline = createTimeline($('tl'), player, null, { unit: 'stage' });
function drawTimelineBase() {
  const r = state.res, N = state.N, from = k => { const v = new Float32Array(N + 1); for (let c = k; c <= N; c++) v[c] = 0.75; return v; };
  const row = (name, short, color, k, label) => ({ name, short, color, type: 'steps', values: from(k), marks: [{ c: k - 1, label }] });
  timeline.drawBase([
    row('Print → letter triples', 'Print', C.visual, 1, `${r.enc.triples.length} triples`),
    row('Orthographic units', 'Orth. units', C.visual, 2, `${r.enc.idx.length} on`),
    row('Hidden units', 'Hidden', C.path, 3, `${r.hiddenOn} strongly active`),
    row('Phonological units', 'Phon. units', C.path, 4, 'sound pattern'),
    row('Spelling fed back', 'Fed back', C.visual, 4, 'same step'),
    row('Error scores', 'Scores', C.ok, 5, `sound ${num(r.phonError, 1)} · spelling ${num(r.orthError, 1)}`),
    row('Response', 'Response', C.ok, 6, r.task === 'name' ? `${say(r.said)} · about ${Math.round(r.latency)} ms` : r.decision.word ? 'word' : 'not a word'),
  ], N, false);
}
// the same string at every saved point in training (pp. 534–535, 546–548): the second time axis
const learnGeom = { xs: [] };
function drawLearn() {
  const cv = $('learn'), r = state.res; if (!cv || !r) return;
  const dpr = Math.min(2, globalThis.devicePixelRatio || 1), W = Math.max(120, Math.round((cv.clientWidth || 236) * dpr)), H = Math.max(60, Math.round((cv.clientHeight || 100) * dpr));
  cv.width = W; cv.height = H; const x = cv.getContext('2d'), s = dpr, key = r.task === 'name' ? 'phon' : 'orth';
  const pts = r.curve, n = pts.length, L = 26 * s, R = 8 * s, T = 6 * s, B = 16 * s, top = 30;
  const X = i => L + (n > 1 ? i / (n - 1) : 0) * (W - L - R), Y = v => T + (1 - Math.min(top, v) / top) * (H - T - B);
  learnGeom.xs = pts.map((p, i) => X(i) / s);
  $('learnTitle').textContent = `${key === 'phon' ? 'Sound' : 'Spelling'} error across training`;
  x.clearRect(0, 0, W, H); x.font = `${9.5 * s}px "JetBrains Mono", monospace`; x.textBaseline = 'middle';
  for (const v of [0, 10, 20, 30]) { x.fillStyle = 'rgba(140,160,220,0.14)'; x.fillRect(L, Y(v), W - L - R, 1); x.fillStyle = '#8b95b3'; x.textAlign = 'right'; x.fillText(v === 30 ? '30+' : String(v), L - 4 * s, Y(v)); }
  // all trained words, mean (from the engine's summary of each saved network)
  const st = model.stats[r.H] || {}; x.strokeStyle = 'rgba(139,149,179,0.8)'; x.setLineDash([3 * s, 3 * s]); x.lineWidth = 1.2 * s; x.beginPath();
  pts.forEach((p, i) => { const m = st[p.epoch] ? st[p.epoch][key === 'phon' ? 'meanPhon' : 'meanOrth'] : null; if (m == null) return; if (i) x.lineTo(X(i), Y(m)); else x.moveTo(X(i), Y(m)); }); x.stroke(); x.setLineDash([]);
  x.strokeStyle = key === 'phon' ? C.path : C.visual; x.lineWidth = 2 * s; x.beginPath(); pts.forEach((p, i) => { if (i) x.lineTo(X(i), Y(p[key])); else x.moveTo(X(i), Y(p[key])); }); x.stroke();
  // key: solid = this string, dashed = the mean of all trained words
  { x.textAlign = 'right'; const lab = up(r.input), wAll = x.measureText('all words').width, yk = T + 5 * s, xr = W - R;
    x.fillStyle = '#8b95b3'; x.fillText('all words', xr, yk); x.strokeStyle = 'rgba(139,149,179,0.8)'; x.setLineDash([3 * s, 3 * s]); x.lineWidth = 1.2 * s; x.beginPath(); x.moveTo(xr - wAll - 20 * s, yk); x.lineTo(xr - wAll - 5 * s, yk); x.stroke(); x.setLineDash([]);
    const x2 = xr - wAll - 28 * s; x.fillStyle = key === 'phon' ? C.path : C.visual; x.fillText(lab, x2, yk); x.strokeStyle = x.fillStyle; x.lineWidth = 2 * s; x.beginPath(); x.moveTo(x2 - x.measureText(lab).width - 20 * s, yk); x.lineTo(x2 - x.measureText(lab).width - 5 * s, yk); x.stroke(); }
  x.textAlign = 'center';
  pts.forEach((p, i) => {
    const now = p.epoch === r.epoch; x.fillStyle = now ? '#fff' : (key === 'phon' ? C.path : C.visual); x.beginPath(); x.arc(X(i), Y(p[key]), (now ? 4.5 : 3) * s, 0, 7); x.fill();
    if (now) { x.fillStyle = 'rgba(255,255,255,0.25)'; x.fillRect(X(i) - 0.5 * s, T, 1 * s, H - T - B); }
    x.fillStyle = now ? '#fff' : '#8b95b3'; x.fillText(String(p.epoch), X(i), H - 7 * s);
  });
}
// mean error by word type at each saved point (the paper's frequency × regularity picture, pp. 534–535, 548)
function drawTypeChart() {
  const cv = $('typeChart'), r = state.res; if (!cv || !r) return;
  const W = cv.width = 568, H = cv.height = 300, x = cv.getContext('2d'), st = model.stats[r.H] || {}, eps = model.epochs(r.H).filter(e => e > 0 && st[e]);
  const L = 44, R = 24, T = 52, B = 34, top = 20, X = i => L + (eps.length > 1 ? i / (eps.length - 1) : 0) * (W - L - R), Y = v => T + (1 - Math.min(top, v) / top) * (H - T - B);
  x.clearRect(0, 0, W, H); x.font = '19px "Noto Sans", sans-serif'; x.textBaseline = 'middle';
  for (const v of [0, 5, 10, 15, 20]) { x.fillStyle = 'rgba(140,160,220,0.14)'; x.fillRect(L, Y(v), W - L - R, 1); x.fillStyle = '#8b95b3'; x.textAlign = 'right'; x.fillText(String(v), L - 8, Y(v)); }
  x.textAlign = 'center'; eps.forEach((e, i) => { x.fillStyle = e === r.epoch ? '#fff' : '#8b95b3'; x.fillText(String(e), X(i), H - 14); if (e === r.epoch) { x.fillStyle = 'rgba(255,255,255,0.2)'; x.fillRect(X(i) - 1, T, 2, H - T - B); } });
  const series = [['tm_lf_exc', 'low-frequency exception', '#eef1fa', [8, 6]], ['tm_lf_reg', 'low-frequency regular', '#eef1fa', []], ['tm_hf_exc', 'high-frequency exception', '#8b95b3', [8, 6]], ['tm_hf_reg', 'high-frequency regular', '#8b95b3', []]];
  series.forEach(([k, name, colr, dash], n) => {
    x.strokeStyle = colr; x.lineWidth = 3; x.setLineDash(dash); x.beginPath(); eps.forEach((e, i) => { const v = st[e].tm[k]; if (i) x.lineTo(X(i), Y(v)); else x.moveTo(X(i), Y(v)); }); x.stroke();
    const lx = L + (n % 2) * 270, ly = 12 + Math.floor(n / 2) * 22; x.beginPath(); x.moveTo(lx, ly); x.lineTo(lx + 36, ly); x.stroke(); x.setLineDash([]); x.fillStyle = colr; x.textAlign = 'left'; x.font = '17px "Noto Sans", sans-serif'; x.fillText(name, lx + 44, ly); x.font = '19px "Noto Sans", sans-serif';
  });
  x.setLineDash([]);
  const now = st[r.epoch];
  $('typeNote').textContent = `Mean phonological error score of the paper’s test words (Taraban & McClelland, 1987; 24 of each kind) at each saved point, for the network with ${r.H} hidden units.` + (now ? ` At ${r.epoch} epochs, ${now.wrong} of ${now.n} trained words (${(100 * now.wrong / now.n).toFixed(1)}%) are named wrongly by the paper’s test.` : '') + ' Early on, exception words lag behind at both frequencies; with training the gap closes for common words first. With 100 hidden units it never closes.';
}

// ------------------------------------------------------------------------------------------
// Model controls

function rerun() { start(state.word, state.task, false); }
function optButton(box, key, o, onPick) {
  const b = document.createElement('button'); b.type = 'button'; b.className = 'opt'; b.setAttribute('role', 'radio'); b.dataset.key = key;
  b.innerHTML = `<span class="lamp"></span><span>${esc(o.label)}</span><span class="pg">${esc(o.page)}</span><small>${esc(o.note)}</small>`;
  b.addEventListener('click', () => onPick(key)); box.appendChild(b); return b;
}
const VARIANTS = {
  200: { label: '200 hidden units', page: 'p. 530', note: 'The paper’s model. Its results are reported after 250 epochs of training.' },
  100: { label: '100 hidden units', page: 'pp. 547–548', note: 'The paper’s account of poor reading: with half the hidden units the network learns the regular patterns but stays bad at exception words, even after 500 epochs.' },
};
function syncControls() {
  const c = state.cfg, std = c.hidden === 200 && c.epoch === 250 && c.criterion == null && !c.off.length;
  document.querySelectorAll('#variantList .opt').forEach(b => b.setAttribute('aria-checked', String(+b.dataset.key === c.hidden)));
  for (const id of ['epochs', 'epochList']) {
    const box = $(id); if (!box) continue; box.innerHTML = id === 'epochs' ? '<span>Trained for</span>' : '';
    for (const e of model.epochs(c.hidden)) {
      const b = document.createElement('button'); b.type = 'button'; if (id === 'epochs') b.className = 'chip'; b.setAttribute('aria-pressed', String(e === c.epoch));
      b.innerHTML = id === 'epochs' ? String(e) : `${e}<small>${e === 0 ? 'untrained' : 'epochs'}</small>`; b.addEventListener('click', () => setCfg({ epoch: e })); box.appendChild(b);
    }
    if (id === 'epochs') { const s = document.createElement('span'); s.textContent = 'epochs'; box.appendChild(s); }
  }
  const st = statsNow(), crit = c.criterion == null ? (st ? st.crit : 10) : c.criterion;
  $('crit').value = crit; $('critLbl').textContent = num(crit, 1); $('critReset').hidden = c.criterion == null;
  $('offList').textContent = c.off.length ? `Held at zero: hidden unit${c.off.length > 1 ? 's' : ''} ${c.off.map(h => h + 1).join(', ')}.` : 'None. Click a hidden unit in the diagram, then “Switch this unit off”.';
  $('offReset').hidden = !c.off.length;
  $('cfgBox').classList.toggle('on', !std); $('cfgReset').hidden = std;
  $('cfgStatus').textContent = std ? 'The paper’s model · 200 hidden units · 250 epochs' : `Changed: ${c.hidden} hidden units · ${c.epoch === 0 ? 'untrained' : c.epoch + ' epochs'}${c.criterion != null ? ` · criterion ${num(c.criterion, 1)}` : ''}${c.off.length ? ` · ${c.off.length} unit${c.off.length > 1 ? 's' : ''} off` : ''}`;
}
function setCfg(patch) {
  if (patch.hidden && patch.hidden !== state.cfg.hidden) { patch = { epoch: DEFAULT_EPOCH[patch.hidden], off: [], ...patch }; state.sel.unit = null; }
  Object.assign(state.cfg, patch); syncControls(); rerun();
}
function buildControls() {
  for (const [k, o] of Object.entries(VARIANTS).reverse()) optButton($('variantList'), k, o, key => setCfg({ hidden: +key }));
  $('cfgReset').addEventListener('click', () => setCfg({ hidden: 200, epoch: 250, criterion: null, off: [] }));
  $('crit').addEventListener('input', e => { state.cfg.criterion = +e.target.value; $('critLbl').textContent = num(state.cfg.criterion, 1); });
  $('crit').addEventListener('change', e => setCfg({ criterion: +e.target.value }));
  $('critReset').addEventListener('click', () => setCfg({ criterion: null }));
  $('offReset').addEventListener('click', () => setCfg({ off: [] }));
  const ex = $('examples');
  for (const [w, label] of EXAMPLES) {
    const b = document.createElement('button'); b.type = 'button'; b.className = 'chip'; b.innerHTML = `${w}<small>${label}</small>`;
    b.addEventListener('click', () => { $('word').value = w; start(w); }); ex.appendChild(b);
  }
  const submit = task => {
    const raw = $('word').value.trim(), clean = raw.toLowerCase().replace(/[^a-z]/g, ''), hint = $('inputHint');
    if (!clean) { hint.textContent = 'Type letters a–z. The model codes a string as letter triples, so any letters will do (p. 528).'; hint.className = 'hint warn'; hint.hidden = false; return; }
    $('word').blur(); start(clean, task);
  };
  $('readForm').addEventListener('submit', e => { e.preventDefault(); submit(state.task); });
  $('btnName').addEventListener('click', () => submit('name'));
  $('btnDecide').addEventListener('click', () => submit('decide'));
  $('learn').addEventListener('click', e => {
    const r = $('learn').getBoundingClientRect(), px = e.clientX - r.left, xs = learnGeom.xs; if (!xs.length || !state.res) return;
    let b = 0; xs.forEach((v, i) => { if (Math.abs(v - px) < Math.abs(xs[b] - px)) b = i; }); setCfg({ epoch: state.res.curve[b].epoch });
  });
  const P = PARAMS, t1 = [
    ['Orthographic units', '400', 'p. 527'], ['Characters per unit table', '10 first × 10 middle × 10 last', 'p. 528'], ['Hidden units', '200 (100 in the poor-reader run)', 'pp. 530, 547'],
    ['Phonological units', '460 · 16 per phoneme triple', 'p. 528'], ['Learning rate', String(P.learningRate), 'p. 530'], ['Momentum', String(P.momentum), 'p. 530'],
    ['Targets for on / off units', `${P.targetOn} / ${P.targetOff}`, 'p. 530'], ['Starting weights', `random, ±${P.initRange}`, 'p. 527'], ['Chance a word is shown in an epoch', 'K · log(frequency + 2)', 'p. 530'],
    ['Epochs of training', '250 (500 in the hidden-unit comparison)', 'pp. 530, 547'], ['Latency', '10 × error + 500 to 600 ms', 'p. 532'], ['Latency constant used here', `${P.latencyBase} ms`, 'lab’s choice'],
  ];
  $('t1').innerHTML = t1.map(([a, b, p]) => `<tr><td>${esc(a)} <span style="color:var(--muted)">(${p})</span></td><td>${esc(b)}</td></tr>`).join('');
  const rep = model.report;
  $('dataNote').textContent = `What is the authors’ and what is not. The word list, pronunciations, presentation probabilities and the coding of every word come from the authors’ own files (David Plaut’s archive): ${model.words.length.toLocaleString('en-US')} words, the paper’s 2,897 plus 101 added for Plaut et al. (1996). The 460 phonological units match those files exactly. The 400 letter tables were recovered from them: ${rep.tableEntriesGuessed} of ${(rep.tableEntriesCertain + rep.tableEntriesGuessed).toLocaleString('en-US')} entries could not be pinned down and are filled in at random; every trained word still gets exactly the authors’ pattern. The weights are not the authors’, which were never released: both networks were trained for this lab with the paper’s procedure (about 3% of words named wrongly; the paper reports 2.7%). The nonwords behind the lexical-decision picture are Glushko’s (1979) and McCann & Besner’s (1987) lists from the same archive; the paper used other nonwords. The search for the best-fitting pronunciation extends the paper’s one-phoneme test and is this lab’s.`;
  syncControls();
}
function start(w, task = state.task, play = true) {
  // answer the click at once, then run the model on the next frame so the page never appears to hang
  $('capText').textContent = `Running the model on “${w}”…`; lastCap = 0; const at = player.t; player.setPlaying(false);
  requestAnimationFrame(() => { const keep = state.sel.component, unit = state.sel.unit; if (!simulate(w, task)) return; if (unit) select({ component: keep, unit: play ? null : unit }); if (play) player.setPlaying(true); else { player.t = Math.min(state.N, at); lastCap = 0; nudge(); } });
}

$('play').addEventListener('click', () => { if (player.mode === 'step') { stepNext(1, true); return; } if (!player.playing && player.t >= player.N) player.restart(); player.setPlaying(!player.playing); });
$('capGo').addEventListener('click', () => (player.mode === 'step' ? stepNext(1, true) : player.setPlaying(true)));
$('restart').addEventListener('click', () => { player.restart(); lastCap = 0; player.setPlaying(true); });
$('modePlay').addEventListener('click', () => setMode('play'));
$('modeStep').addEventListener('click', () => setMode('step'));
$('stepSize').addEventListener('change', e => { player.stepSize = e.target.value; e.target.blur(); });
$('stepBack').addEventListener('click', () => player.stepTo(Math.ceil(player.stepBase() - 1e-6) - 1));
$('stepFwd').addEventListener('click', () => player.stepTo(Math.floor(player.stepBase() + 1e-6) + 1));
$('dur').addEventListener('input', e => { player.duration = +e.target.value; $('durLbl').textContent = `${player.duration} s`; });
$('slow').addEventListener('click', e => { player.slow = !player.slow; e.currentTarget.setAttribute('aria-pressed', String(player.slow)); });
$('guided').addEventListener('click', e => {
  player.guided = !player.guided; e.currentTarget.setAttribute('aria-pressed', String(player.guided));
  if (player.guided) { player.restart(); player.setPlaying(true); } else { $('capGo').hidden = true; select({ component: null }, true); }
});
$('back').addEventListener('click', () => select({ component: null }, true));
function openInspector(open, refit = true) {
  const was = !$('insp').classList.contains('closed'); if (was === open) return;
  $('insp').classList.toggle('closed', !open); $('inspOpen').classList.toggle('hide', open); if (document.body) document.body.classList.toggle('insp-open', open);
  applyInsets(); if (refit) stage.focus(stage.getSelected());
}
$('inspToggle').addEventListener('click', () => openInspector($('insp').classList.contains('closed')));
$('inspOpen').addEventListener('click', () => openInspector(true));
$('inspClose').addEventListener('click', () => { openInspector(false, false); select({ component: null }, true); });
addEventListener('keydown', e => {
  const tag = e.target && e.target.tagName, step = player.mode === 'step';
  if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
  if (e.code === 'Space' || (step && e.code === 'Enter')) { e.preventDefault(); if (tag === 'BUTTON') e.target.blur(); if (step) stepNext(1, !e.repeat); else if (!e.repeat) $('play').click(); }
  // arrows always work, in either mode, and may be tapped quickly or held down
  else if (e.code === 'ArrowRight') { e.preventDefault(); if (tag === 'BUTTON') e.target.blur(); if (step) stepNext(1); else $('stepFwd').click(); }
  else if (e.code === 'ArrowLeft') { e.preventDefault(); if (tag === 'BUTTON') e.target.blur(); if (step) stepNext(-1); else $('stepBack').click(); }
  else if (e.code === 'Escape') select({ component: null }, true);
});
addEventListener('keyup', e => { if (e.code === 'Space' && e.target && e.target.tagName === 'BUTTON') e.preventDefault(); });

// ------------------------------------------------------------------------------------------
// Hover and click on the diagram

const tip = $('tooltip'), sceneEl = $('scene');
let pointer = null, hoverDirty = false, downAt = null;
sceneEl.addEventListener('pointermove', e => { pointer = e; hoverDirty = true; if (e.buttons) nudge(); });
sceneEl.addEventListener('pointerleave', () => { tip.hidden = true; pointer = null; stage.setHover(null); });
sceneEl.addEventListener('pointerdown', e => { downAt = [e.clientX, e.clientY]; tip.hidden = true; nudge(); });
sceneEl.addEventListener('wheel', () => nudge(), { passive: true });
sceneEl.addEventListener('pointerup', e => {
  if (e.button !== 0 || !downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 5) return;
  const p = stage.pick(e.clientX, e.clientY), u = stage.resolve(p.unit);
  if (u && UNIT_TYPES.includes(u.type)) select({ unit: u });
  else if (p.component) select({ component: p.component }, true);
});
function tipHTML(title, role, live, src, action) { return `<h3>${esc(title)}</h3><p>${esc(role)}</p>${live ? `<div class="live">${esc(live)}</div>` : ''}${src ? `<div class="src">${PAPER}, ${src}</div>` : ''}${action ? `<div class="act">${action}</div>` : ''}`; }
function doHover() {
  if (!hoverDirty || !pointer || downAt && pointer.buttons) return; hoverDirty = false;
  const p = stage.pick(pointer.clientX, pointer.clientY), u = stage.resolve(p.unit), r = state.res, t = player.t;
  let html = null;
  if (u && r && (u.type === 'orthIn' || u.type === 'orthOut') && u.id < NO) {
    const [a, b, c] = model.orthUnitText(u.id), on = r.orthIn[u.id], by = r.enc.by[u.id].map(k => up(r.enc.triples[k])).join(', ');
    html = tipHTML(unitTitle(u), u.type === 'orthIn' ? 'On when the string contains a triple made of one character from each of its three lists. It stands for no single letter.' : 'The same unit, as re-created by feedback from the hidden units. The closer this panel is to the left one, the more familiar the spelling.',
      `first:  ${[...a].join(' ')}\nmiddle: ${[...b].join(' ')}\nlast:   ${[...c].join(' ')}\n${on ? `on for ${up(r.input)}: ${by}` : `off for ${up(r.input)}`}${u.type === 'orthOut' && t >= 4 ? `\nfed back: ${r.orthOut[u.id].toFixed(3)}` : ''}`, 'pp. 528, 552', 'Click to see what feeds it');
  } else if (u && r && u.type === 'hid' && u.id < r.H) html = tipHTML(unitTitle(u), 'A hidden unit has no assigned meaning. What it does exists only in its learned weights.', t >= 3 ? `activation ${r.hid[u.id].toFixed(3)} · net input ${r.hidNet[u.id].toFixed(2)}${r.off.includes(u.id) ? '\nswitched off (held at zero)' : ''}` : 'not yet computed (stage 3)', 'pp. 527, 541–543', 'Click to see its inputs, or to switch it off');
  else if (u && r && u.type === 'phon' && u.id < NP) { const [a, c, b] = model.phonUnitText(u.id), bits = model.encodePhon((r.target || r.best).p); html = tipHTML(unitTitle(u), 'Stands for a triple of sound features. A pronunciation switches on the units for all of its phoneme triples.', `${a} · ${c} · ${b}\n${t >= 4 ? `activation ${r.phon[u.id].toFixed(3)}` : 'not yet computed (stage 4)'} · in ${say((r.target || r.best).p)}: ${bits[u.id] ? 'yes' : 'no'}`, 'p. 528', 'Click to see what feeds it'); }
  else if (u && u.type === 'cand') { const c = u.c; html = tipHTML(`Candidate pronunciation ${say(c.p)}`, c.trained ? 'The pronunciation the network was trained on for this spelling.' : c.like && c.like.length ? `Borrowed from trained words with the same spelling body: ${c.like.map(up).join(', ')}.` : c.src === 'parts' ? 'Put together from how trained words pronounce these vowel letters and these final letters.' : 'Found by changing one phoneme of a better candidate, the paper’s way of testing a word, repeated.', `error score ${num(c.err)}${c === r.best ? ' · the best fit' : ''}`, 'pp. 532, 539–540'); }
  else if (u && u.type === 'dist' && r) { const st = statsNow(); html = tipHTML('Orthographic error scores for this network', `Top: where the ${model.words.length.toLocaleString('en-US')} trained words fall. Bottom: 246 pronounceable nonwords. The scale runs from 0 to 40. Green line: the criterion. White line: this string.`, st ? `this string ${num(r.orthError)} · criterion ${num(r.decision.criterion, 1)}\ntrained words, mean ${num(st.meanOrth)} · nonwords, mean ${num(st.meanNonwordOrth)}` : null, 'pp. 552–553'); }
  else if (p.conn) { const c = p.conn, w = c.bundle === 'oh'; html = tipHTML(w ? `Learned connection: orthographic unit ${c.from + 1} → hidden unit ${c.to + 1}` : `Learned connection: hidden unit ${c.from + 1} → ${c.bundle === 'hp' ? 'phonological' : 'orthographic'} unit ${c.to + 1}`, 'One of the strongest connections on this run. Only the strongest are drawn; every unit is connected to every unit of the next level.', `${w ? 'weight' : 'weight × activation'} ${c.c >= 0 ? '+' : '−'}${Math.abs(c.c).toFixed(2)} · ${c.c >= 0 ? 'excites' : 'inhibits'}`, 'p. 527'); }
  else if (p.ghost && GHOSTS[p.ghost]) { const g = GHOSTS[p.ghost]; html = tipHTML(g[0], g[1], 'part of the theory · not built', g[2]); }
  else if (p.pipe && stage.pipes[p.pipe]) { const inf = stage.pipes[p.pipe].info; html = tipHTML(inf.title, inf.role, null, inf.page); }
  else if (p.group && GROUPS[p.group]) { const G = GROUPS[p.group]; html = tipHTML(G.title, G.role, `members: ${G.members.map(k => INFO[k].title).join(', ')}`, G.page); }
  else if (p.component) { const m = INFO[p.component]; html = tipHTML(m.title, m.role, null, m.src, 'Click to zoom in'); }
  sceneEl.classList.toggle('hot', !!(u && UNIT_TYPES.includes(u.type) || p.component));
  stage.setHover(p.component);
  if (!html) { tip.hidden = true; return; }
  tip.innerHTML = html; tip.hidden = false;
  tip.style.left = Math.min(pointer.clientX + 16, innerWidth - tip.offsetWidth - 12) + 'px'; tip.style.top = Math.min(pointer.clientY + 16, innerHeight - tip.offsetHeight - 12) + 'px';
}

// ------------------------------------------------------------------------------------------
// Layout + main loop

function applyInsets() {
  nudge(1400);
  const w = sceneEl.clientWidth || innerWidth, h = sceneEl.clientHeight || innerHeight, narrow = w < 900;
  const open = !$('insp').classList.contains('closed');
  // in the overview the input card sits over an empty corner of the diagram; when zoomed in, stay clear of it
  const bar = document.querySelector('.topbar'), barH = bar && bar.offsetHeight ? bar.offsetHeight + 20 : 150;
  stage.resize(w, h, { left: open && !narrow ? 90 : 10, right: open && !narrow ? 342 : 10, top: narrow || state.sel.component ? barH : 10, bottom: narrow ? 300 : 208 });
}
function layout() {
  applyInsets(); stage.focus(stage.getSelected(), true);
  if (state.res) { drawTimelineBase(); drawLearn(); }
}
addEventListener('resize', layout);
$('dur').addEventListener('change', () => { if (state.res) drawTimelineBase(); });
if (document.fonts && document.fonts.ready && typeof document.fonts.ready.then === 'function') document.fonts.ready.then(() => { refreshLabels(); if (state.res) { stage.setRun(state.res, state.prev, statsNow()); drawTimelineBase(); drawLearn(); drawTypeChart(); } });

let lastNow = performance.now(), lastDraw = 0, lastT = -1, busyUntil = 0;
function nudge(ms = 900) { busyUntil = performance.now() + ms; }
function loop(now) {
  const dt = Math.min(0.1, Math.max(0.001, (now - lastNow) / 1000)); lastNow = now;
  player.advance(dt);
  // redraw only while something is moving; when idle, tick slowly (keeps hover alive)
  if (player.t !== lastT) busyUntil = Math.max(busyUntil, now + 800);
  const moving = player.playing || player.stepAnim || stage.isFlying() || hoverDirty || timeline.isDragging() || now < busyUntil;
  if (moving || now - lastDraw > 250) {
    lastDraw = now; lastT = player.t;
    if (state.res) renderAt(player.t, now / 1000, dt);
    doHover();
    stage.render();
  }
  requestAnimationFrame(loop);
}

buildControls();
$('word').value = 'pint';
simulate('pint');
layout();
setTimeout(() => player.setPlaying(true), 700);
requestAnimationFrame(loop);

// handle for the console and for automated checks
globalThis.__sm89 = { state, stage, player, model, simulate, select, start, setCfg, ipa, FEATURE_NAMES,
  bench: (n = 120) => { let u = 0, r = 0; for (let i = 0; i < n; i++) { const a = performance.now(); renderAt((i / n) * state.N, i / 60, 1 / 60); const b = performance.now(); stage.render(); u += b - a; r += performance.now() - b; } return { update: +(u / n).toFixed(2), draw: +(r / n).toFixed(2), calls: stage.renderer.info.render.calls }; },
  seek: t => player.seek(t) };
