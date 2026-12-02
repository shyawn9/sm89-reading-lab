// Engine checks, each tied to a page of Seidenberg & McClelland (1989). Run:
//   /System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc -m tests/sanity.js
import { SM_DATA } from '../src/data.js';
import { SM_WEIGHTS } from '../src/weights.js';
import { SM89, PARAMS, STAGES, NO, NP, forward, errorScore, initNet, makeTrainer, packNet, unpackNet, splitSpelling } from '../src/sm89.js';

const m = new SM89(SM_DATA); m.loadWeights(SM_WEIGHTS);
let pass = 0, fail = 0;
const check = (name, ok, detail = '') => { if (ok) pass++; else fail++; print(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? '  · ' + detail : ''}`); };
const run = (w, o) => m.simulate(w, o), f2 = x => x.toFixed(2);

// ---- coding (pp. 528–529) ----
const make = m.encodeOrth('make');
check('MAKE is coded as _MA, MAK, AKE, KE_ (p. 528)', make.triples.join(' ') === '_ma mak ake ke_');
check('each letter triple switches on about 20 of the 400 units (p. 528)', (() => { let s = 0, n = 0; for (const t of ['mak', 'ake', 'int', 'str', 'ave']) { const e = m.encodeOrth(t[1]); } for (const e of m.words.slice(0, 300)) { const enc = m.encodeOrth(e.w); for (let k = 0; k < enc.triples.length; k++) { let c = 0; for (const by of enc.by) if (by.includes(k)) c++; s += c; n++; } } const mean = s / n; return mean > 15 && mean < 26; })());
check('460 phonological units; a phoneme triple switches on 16 (p. 528)', m.punits.length === NP && (() => { const a = m.encodePhon('m'), b = m.encodePhon('mAk'); let n = 0; for (let j = 0; j < NP; j++) n += b[j]; return n >= 40 && n <= 48; })());
check('the word boundary never occurs in the middle of a triple (p. 528)', m.tables.every(t => t[27] === 0));
check('every table has 10 first and 10 last characters, 9–10 middle (p. 528; D3)', m.tables.every((t, u) => m.tableLetters(u, 0).length === 10 && m.tableLetters(u, 2).length === 10 && [9, 10].includes(m.tableLetters(u, 1).length)));
check('coding report: all 460 phonological units match the authors\' patterns (D2)', m.report.phonUnitsIdentical === 460);
check('a trained word has no undetermined orthographic units; some nonwords do (D3)', run('pint').enc.nUnsure === 0 && run('zzxq').enc.nUnsure > 0);

// ---- network and learning rule (pp. 527–528, 530) ----
check('parameters: 200 hidden units, ε = 0.05, α = 0.9, targets .9/.1, ±0.5 (pp. 527, 530)', PARAMS.hidden === 200 && PARAMS.learningRate === 0.05 && PARAMS.momentum === 0.9 && PARAMS.targetOn === 0.9 && PARAMS.targetOff === 0.1 && PARAMS.initRange === 0.5);
{
  const net = initNet(20, 7); let mx = 0; for (const k of ['w1', 'w2', 'w3', 'b1', 'b2', 'b3']) for (const v of net[k]) mx = Math.max(mx, Math.abs(v));
  check('initial weights and biases lie within ±0.5 (p. 527)', mx <= 0.5 && mx > 0.45);
  const enc = m.encodeOrth('make'), tp = m.encodePhon('mAk'), trial = makeTrainer(net), before = errorScore(forward(net, enc.idx).phon, tp);
  for (let i = 0; i < 30; i++) trial(enc.idx, tp, enc.bits);
  const fw = forward(net, enc.idx), after = errorScore(fw.phon, tp);
  check('back-propagation lowers both error scores on a trained item (pp. 527–528)', after < before * 0.2 && errorScore(fw.orth, enc.bits) < 20, `${f2(before)} → ${f2(after)}`);
  const again = initNet(20, 7); check('the untrained network is rebuilt identically from the seed (D5)', again.w1.every((v, i) => v === net.w1[i]) === false && initNet(20, 7).w2.every((v, i) => v === again.w2[i]));
  const pk = unpackNet(packNet(net), 20); let d = 0; for (let i = 0; i < net.w2.length; i++) d = Math.max(d, Math.abs(pk.w2[i] - net.w2[i]));
  check('8-bit weights stay close to the trained values (D8)', d < 0.05 * Math.max(...net.w2.map(Math.abs)), `largest difference ${d.toFixed(4)}`);
}
check('presentation probabilities follow p = K·log(frequency + 2): THE ≈ .93, frequency 0 = .057 (p. 530)', Math.abs(m.bySpelling.get('the')[0].prob - 0.93) < 0.01 && Math.abs(Math.min(...m.words.map(e => e.prob)) - 0.0578) < 0.001);

// ---- one sweep, no time course (p. 527) ----
{
  const r = run('pint');
  check('a run is six stages of one sweep, not processing cycles (pp. 527, 529; D16)', r.frames.length === STAGES.length && r.frames.map(f => f.stage).join() === STAGES.join());
  check('hidden units are computed before both outputs, which arrive together (p. 527)', r.frames[1].hid.every(v => v === 0) && r.frames[2].hid.some(v => v > 0) && r.frames[2].phon.every(v => v === 0) && r.frames[3].phon.some(v => v > 0) && r.frames[3].orthOut.some(v => v > 0));
  check('the response is the last stage; the error score comes before it (p. 529)', r.frames[4].phonError != null && r.frames[4].response == null && r.frames[5].response === 'pInt');
  check('latency estimate = 10 × error score + 550 ms (p. 532; D9)', Math.abs(r.latency - (10 * r.phonError + 550)) < 1e-9);
  const feeds = m.feeds(r, 'phon', 0, 500); const sum = feeds.items.reduce((s, x) => s + x.c, feeds.bias);
  check('a unit\'s separate inputs add up to its net input (p. 527)', Math.abs(sum - feeds.net) < 1e-3 && Math.abs(1 / (1 + Math.exp(-feeds.net)) - feeds.act) < 1e-5);
}

// ---- benchmarks (SPEC §8) ----
const st = m.stats[200][250], st100 = m.stats[100][500];
check('B1 about 3% of trained words wrong at 250 epochs (paper: 2.7%, p. 532)', st.wrong / st.n > 0.015 && st.wrong / st.n < 0.05, `${st.wrong} of ${st.n}`);
{
  const s = m.stats[200][250]; let wrong = 0; const fw = forward(m.net(200, 250), []);
  for (let i = 0; i < m.words.length; i += 5) { const e = m.words[i]; forward(m.net(200, 250), m.encodeOrth(e.w).idx, fw); if (!m.bestByReplacement(fw.phon, e.p).correct) wrong++; }
  check('the shipped figures are what the engine computes from the shipped weights', Math.abs(wrong / Math.ceil(m.words.length / 5) - s.wrong / s.n) < 0.02, `sample ${wrong} of ${Math.ceil(m.words.length / 5)}`);
}
check('B2 low-frequency exception words are much worse than low-frequency regular words (pp. 534–537)', st.tm.tm_lf_exc - st.tm.tm_lf_reg > 1.5, `${st.tm.tm_lf_exc} vs ${st.tm.tm_lf_reg}`);
check('B2 the difference is far smaller for high-frequency words: frequency × regularity (pp. 534–535)', (st.tm.tm_hf_exc - st.tm.tm_hf_reg) < 0.5 * (st.tm.tm_lf_exc - st.tm.tm_lf_reg), `${st.tm.tm_hf_exc} vs ${st.tm.tm_hf_reg}`);
check('B2 high-frequency words have lower error than low-frequency words (p. 535)', st.tm.tm_hf_reg < st.tm.tm_lf_reg && st.tm.tm_hf_exc < st.tm.tm_lf_exc);
check('B3 low-frequency regular inconsistent words are worse than their consistent controls (p. 537)', st.tm.tm_lf_ri > st.tm.tm_lf_ric, `${st.tm.tm_lf_ri} vs ${st.tm.tm_lf_ric}`);
check('B4 nonwords from exception words are worse than nonwords from regular words (p. 539)', st.lists.glushko_exc > st.lists.glushko_reg + 1, `${st.lists.glushko_exc} vs ${st.lists.glushko_reg}`);
check('B4 nonwords are worse than words: there is no stored pronunciation to fall back on (p. 539)', st.lists.glushko_reg > st.tm.tm_lf_reg);
{
  const e20 = m.stats[200][20];
  check('B5 early in training, high-frequency words show a regularity effect too (pp. 534–535, 546)', e20.tm.tm_hf_exc - e20.tm.tm_hf_reg > 2, `epoch 20: ${e20.tm.tm_hf_exc} vs ${e20.tm.tm_hf_reg}`);
  const eps = m.epochs(200); let mono = true; for (let i = 1; i < eps.length; i++) if (m.stats[200][eps[i]].meanPhon > m.stats[200][eps[i - 1]].meanPhon) mono = false;
  check('B5 error falls with training at every saved epoch (p. 535)', mono, eps.map(e => m.stats[200][e].meanPhon).join(' → '));
  check('saved epochs include the untrained network and the paper\'s 250 (pp. 530, 534)', eps[0] === 0 && eps.includes(250) && m.epochs(100).includes(500));
}
check('B6 with 100 hidden units every word type is worse (p. 547)', Object.keys(st.tm).every(k => st100.tm[k] > st.tm[k]));
check('B6 with 100 hidden units, high-frequency exception words stay worse even after 500 epochs (pp. 547–548)', st100.tm.tm_hf_exc - st100.tm.tm_hf_reg > 2, `${st100.tm.tm_hf_exc} vs ${st100.tm.tm_hf_reg}`);
check('B6 high-frequency regular words level off higher with 100 units (paper: 3.8 vs about 2, p. 547)', st100.tm.tm_hf_reg > st.tm.tm_hf_reg + 0.8, `${st100.tm.tm_hf_reg} vs ${st.tm.tm_hf_reg}`);
check('B7 nonwords have a higher orthographic error than trained words (paper: 15.45, p. 552)', st.meanNonwordOrth > st.meanOrth + 5, `${st.meanNonwordOrth} vs ${st.meanOrth}`);
{
  const strange = m.words.filter(e => e.tag.includes('STR')), mean = strange.reduce((s, e) => s + run(e.w).orthError, 0) / strange.length;
  check('B7 strange words overlap with nonwords (paper: 13.18, pp. 552–553)', mean > st.meanOrth + 2, f2(mean));
}
{
  const r = run('pint'), reg = r.candidates.find(c => c.p === 'pint');
  check('B8 PINT: the correct pronunciation fits far better than the regular one (paper: 6.64 vs 34.6, p. 543)', r.correct && reg && reg.err > 3 * r.phonError, `${f2(r.phonError)} vs ${reg ? f2(reg.err) : '?'}`);
}

// ---- reading the output (p. 532; D10) ----
{
  const mave = run('mave'), g = mave.candidates.find(c => c.p === 'mAv'), h = mave.candidates.find(c => c.p === 'm@v');
  check('MAVE: the reading that rhymes with GAVE fits better than the one that rhymes with HAVE (p. 540)', g && h && g.err < h.err && mave.said === 'mAv', `${g && f2(g.err)} vs ${h && f2(h.err)}`);
  check('candidates name the trained words they come from', g.like.length > 0 && h.like.includes('have'));
  const spook = run('spook');
  check('SPOOK is regularized to rhyme with BOOK, an error the paper reports (p. 532)', spook.correct === false && spook.said === 'spuk');
  check('a nonword has no correct answer to compare with', mave.correct === null && mave.target === null && mave.known.length === 0);
  check('phonemes the coding cannot tell apart count as the same pronunciation (SPEC §5)', m.samePattern('wet', 'let') && m.key('wet') === m.key('let') && !m.samePattern('wet', 'bet'));
  check('onset and body: MAKE → m | ake, QUIT → qu | it, STRING → str | ing', splitSpelling('make').join('|') === 'm|ake' && splitSpelling('quit').join('|') === 'qu|it' && splitSpelling('string').join('|') === 'str|ing');
  const have = run('have'); check('HAVE shares its body with 12 trained words pronounced the other way (p. 537)', have.neighbours.groups[0].n >= 10 && have.neighbours.groups.some(x => x.p === '@v' && x.n === 1));
}

// ---- learning view (pp. 534–535, 546–548) ----
{
  const early = run('pint', { epoch: 10 }), late = run('pint', { epoch: 250 });
  check('PINT is not yet read correctly at 10 epochs and is at 250 (pp. 546–547)', early.correct === false && late.correct === true, `said /${early.said}/ then /${late.said}/`);
  check('the curve across training has one point per saved epoch and falls', late.curve.length === m.epochs(200).length && late.curve[0].phon > late.curve[late.curve.length - 1].phon * 5);
  check('the untrained network (epoch 0) gives a meaningless output', run('make', { epoch: 0 }).phonError > 50);
  const poor = run('have', { hidden: 100, epoch: 500 }), good = run('have', { hidden: 200, epoch: 250 });
  check('HAVE has a higher error score with 100 hidden units (p. 547)', poor.phonError > good.phonError, `${f2(poor.phonError)} vs ${f2(good.phonError)}`);
  check('an epoch that was not saved falls back to the nearest saved one', run('make', { epoch: 240 }).epoch === 250 && run('make', { hidden: 100, epoch: 499 }).epoch === 500);
}

// ---- lexical decision (pp. 549–553) ----
{
  const w = run('make', { task: 'decide' }), nw = run('nust', { task: 'decide' }), strange = run('aisle', { task: 'decide' });
  check('lexical decision compares the orthographic error score with a criterion (p. 552)', w.decision.word && w.response === 'word' && !nw.decision.word && nw.response === 'not a word', `${f2(w.orthError)} and ${f2(nw.orthError)} against ${w.decision.criterion}`);
  check('a strange word can fall on the nonword side (pp. 552–553)', strange.decision.word === false && strange.decision.correct === false, f2(strange.orthError));
  check('moving the criterion changes the decision (p. 552)', run('nust', { task: 'decide', criterion: 30 }).decision.word === true && run('make', { task: 'decide', criterion: 1 }).decision.word === false);
  check('the default criterion separates the two distributions better than chance (D11)', st.falseAlarms + st.misses < 0.7, `false alarms ${st.falseAlarms}, misses ${st.misses}`);
  const hsum = a => a.reduce((s, x) => s + x, 0); check('histograms cover every trained word and all 246 nonwords (D12)', hsum(st.words) === m.words.length && hsum(st.nonwords) === 246);
}

// ---- hidden units (pp. 541–543) ----
{
  const r = run('pint'); let top = 0; for (let h = 0; h < 200; h++) if (r.hid[h] > r.hid[top]) top = h;
  const a = Array.from(r.hid).map((v, h) => [v, h]).sort((x, y) => y[0] - x[0]).slice(0, 25).map(x => x[1]);
  const effects = a.map(h => run('pint', { off: [h] }).phonError - r.phonError);
  check('switching off single hidden units changes PINT\'s error by different amounts, up or down (p. 543)', Math.max(...effects) > 0.5 && Math.min(...effects) < Math.max(...effects) / 4, `from ${f2(Math.min(...effects))} to ${f2(Math.max(...effects))}`);
  check('a switched-off unit is held at zero', run('pint', { off: [top] }).hid[top] === 0);
  check('a small share of hidden units is strongly active for a word (p. 542: 23 for LINT)', run('lint').hiddenOn > 8 && run('lint').hiddenOn < 60, String(run('lint').hiddenOn));
  const lint = run('lint'), mint = run('mint'), said = run('said'); const share = (x, y) => { let n = 0; for (let h = 0; h < 200; h++) if (x.hid[h] > 0.5 && y.hid[h] > 0.5) n++; return n; };
  check('LINT shares more active hidden units with MINT than with SAID (pp. 541–542)', share(lint, mint) > share(lint, said), `${share(lint, mint)} vs ${share(lint, said)}`);
  check('the strongest connections of a run are real weights × activations', r.links.oh.length > 50 && r.links.hp.length > 50 && r.links.ho.length > 30 && Math.abs(r.links.oh[0].c - m.net(200, 250).w1[r.links.oh[0].a * 200 + r.links.oh[0].b]) < 1e-6);
}

// ---- any input must run ----
{
  let ok = true, detail = '';
  for (const w of ['', ' ', 'a', 'I', 'zzxq', 'Strengths', 'PINT!', 'abcdefghijklmnopqrstuvwxyz', 'naïve', '12', 'qqqq', 'yyy', 'ough', 'x']) for (const o of [{}, { hidden: 100 }, { epoch: 0 }, { task: 'decide' }, { off: [0, 5, 999] }]) {
    try { const r = run(w, o); if (r.ok && (!r.frames.length || !isFinite(r.phonError) || !isFinite(r.orthError) || !r.said)) { ok = false; detail = w; } if (!r.ok && r.frames.length) ok = false; } catch (e) { ok = false; detail = `${w}: ${e}`; }
  }
  check('any input runs without crashing; an empty one is refused', ok, detail);
  check('characters that cannot be coded are dropped and reported (p. 528)', run('PINT!').input === 'pint' && run('PINT!').notes.some(n => n.kind === 'input') && run('pint').notes.length === 0);
  check('a string unlike anything trained is run and flagged (pp. 530, 561)', run('zzxq').notes.some(n => n.kind === 'fit') && run('strengths').notes.some(n => n.kind === 'range'));
}
// every Taraban & McClelland item is a trained word; chips used by the app
check('benchmark lists: 24 words of each type, all in the training list (p. 534)', Object.entries(m.lists).filter(([k]) => k.startsWith('tm_')).every(([, l]) => l.length === 24 && l.every(([w]) => m.bySpelling.has(w))));

print(`\n${pass} passed, ${fail} failed`);
if (fail) throw new Error(`${fail} checks failed`);
