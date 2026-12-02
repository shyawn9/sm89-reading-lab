// The Seidenberg & McClelland (1989) model: coding, network, learning rule, scoring. No rendering code.
// Page numbers refer to Psychological Review, 96(4), 523–568. See docs/SPEC.md for every decision (D1…).
//
//   letter string ──► 400 orthographic units ──► hidden units ──► 460 phonological units   (naming)
//                              ▲                      │
//                              └──── feedback ────────┘                                    (lexical decision)
//
// The network computes in ONE sweep (p. 527): there are no processing cycles. A "frame" here is one stage of
// that sweep, not a moment in time.

export const NO = 400, NP = 460;
export const PARAMS = {
  hidden: 200,            // p. 530
  learningRate: 0.05,     // ε, p. 530
  momentum: 0.9,          // α, p. 530 and footnote 1 (p. 528)
  targetOn: 0.9,          // p. 530
  targetOff: 0.1,         // p. 530
  initRange: 0.5,         // weights and biases start uniform in ±0.5, p. 527
  epochs: 250,            // the weights the paper reports on, pp. 529, 532
  freqDivisor: 12,        // p = ln(frequency + 2) / 12: the K of p. 530 that gives THE a probability of .93
  latencySlope: 10,       // naming latency ≈ 10 × error score + a constant of 500–600 ms, p. 532
  latencyBase: 550,       // the middle of that range (D9)
  seed: 1989,             // D5
};
export const STAGES = ['print', 'orth', 'hidden', 'output', 'score', 'response'];
const ALPHA = '_abcdefghijklmnopqrstuvwxyz';

// ---- small deterministic random numbers (so training and the untrained network can be regenerated exactly) ----
export function rng(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

// ---- the network ------------------------------------------------------------------------------------------
// w1[i*H + h]: orthographic unit i → hidden unit h          b1[h]
// w2[j*H + h]: hidden unit h → phonological unit j          b2[j]
// w3[i*H + h]: hidden unit h → orthographic unit i (feedback) b3[i]
export function makeNet(H) {
  return { H, w1: new Float32Array(NO * H), b1: new Float32Array(H), w2: new Float32Array(NP * H), b2: new Float32Array(NP), w3: new Float32Array(NO * H), b3: new Float32Array(NO), epoch: 0 };
}
export function initNet(H, seed = PARAMS.seed) {
  const net = makeNet(H), r = rng(seed + H), R = PARAMS.initRange;
  for (const k of ['w1', 'b1', 'w2', 'b2', 'w3', 'b3']) { const a = net[k]; for (let i = 0; i < a.length; i++) a[i] = (r() * 2 - 1) * R; }
  return net;
}
export const netSize = H => NO * H + H + NP * H + NP + NO * H + NO;
export function netToArray(net) {
  const out = new Float32Array(netSize(net.H)); let o = 0;
  for (const k of ['w1', 'b1', 'w2', 'b2', 'w3', 'b3']) { out.set(net[k], o); o += net[k].length; }
  return out;
}
export function netFromArray(arr, H, epoch = 0) {
  const net = makeNet(H); let o = 0;
  for (const k of ['w1', 'b1', 'w2', 'b2', 'w3', 'b3']) { net[k].set(arr.subarray(o, o + net[k].length)); o += net[k].length; }
  net.epoch = epoch; return net;
}
const logistic = x => 1 / (1 + Math.exp(-x));

// One sweep (p. 527). onIdx = indices of the active orthographic units (activation 1; the rest 0).
// off = optional list of hidden units held at zero (the paper's own test of single hidden units, p. 543).
export function forward(net, onIdx, out = null, off = null) {
  const H = net.H;
  out = out || { hid: new Float32Array(H), hidNet: new Float32Array(H), phon: new Float32Array(NP), orth: new Float32Array(NO) };
  const { hid, hidNet, phon, orth } = out, { w1, b1, w2, b2, w3, b3 } = net;
  for (let h = 0; h < H; h++) hidNet[h] = b1[h];
  for (let n = 0; n < onIdx.length; n++) { const base = onIdx[n] * H; for (let h = 0; h < H; h++) hidNet[h] += w1[base + h]; }
  for (let h = 0; h < H; h++) hid[h] = logistic(hidNet[h]);
  if (off) for (const h of off) hid[h] = 0;
  for (let j = 0; j < NP; j++) { let s = b2[j]; const base = j * H; for (let h = 0; h < H; h++) s += w2[base + h] * hid[h]; phon[j] = logistic(s); }
  for (let i = 0; i < NO; i++) { let s = b3[i]; const base = i * H; for (let h = 0; h < H; h++) s += w3[base + h] * hid[h]; orth[i] = logistic(s); }
  return out;
}

// One learning trial: back-propagation with momentum (pp. 527–528, footnote 1), weights changed after every word (D6).
// tp / to: Uint8Array bit patterns (1 = unit should be on) for the phonological and orthographic targets.
export function makeTrainer(net, lr = PARAMS.learningRate, mom = PARAMS.momentum) {
  const H = net.H, d = makeNet(H);                       // d = the previous change of every weight
  const o = forward(net, []), dP = new Float32Array(NP), dO = new Float32Array(NO), dH = new Float32Array(H);
  const ON = PARAMS.targetOn, OFF = PARAMS.targetOff;
  return function trial(onIdx, tp, to) {
    forward(net, onIdx, o);
    const { hid, phon, orth } = o, { w1, b1, w2, b2, w3, b3 } = net;
    dH.fill(0);
    for (let j = 0; j < NP; j++) { const a = phon[j], g = ((tp[j] ? ON : OFF) - a) * a * (1 - a); dP[j] = g; const base = j * H; for (let h = 0; h < H; h++) dH[h] += g * w2[base + h]; }
    for (let i = 0; i < NO; i++) { const a = orth[i], g = ((to[i] ? ON : OFF) - a) * a * (1 - a); dO[i] = g; const base = i * H; for (let h = 0; h < H; h++) dH[h] += g * w3[base + h]; }
    for (let h = 0; h < H; h++) dH[h] *= hid[h] * (1 - hid[h]);
    for (let j = 0; j < NP; j++) { const g = lr * dP[j], base = j * H; for (let h = 0; h < H; h++) { const c = g * hid[h] + mom * d.w2[base + h]; d.w2[base + h] = c; w2[base + h] += c; } const c = g + mom * d.b2[j]; d.b2[j] = c; b2[j] += c; }
    for (let i = 0; i < NO; i++) { const g = lr * dO[i], base = i * H; for (let h = 0; h < H; h++) { const c = g * hid[h] + mom * d.w3[base + h]; d.w3[base + h] = c; w3[base + h] += c; } const c = g + mom * d.b3[i]; d.b3[i] = c; b3[i] += c; }
    // input → hidden: only active inputs have a gradient, but momentum keeps every weight moving
    for (let k = 0; k < NO * H; k++) { const c = mom * d.w1[k]; d.w1[k] = c; w1[k] += c; }
    for (let n = 0; n < onIdx.length; n++) { const base = onIdx[n] * H; for (let h = 0; h < H; h++) { const c = lr * dH[h]; d.w1[base + h] += c; w1[base + h] += c; } }
    for (let h = 0; h < H; h++) { const c = lr * dH[h] + mom * d.b1[h]; d.b1[h] = c; b1[h] += c; }
  };
}

// sum of squared differences between the computed activations and a target pattern (p. 529), targets .9/.1 (D7)
export function errorScore(act, bits) {
  let e = 0; const ON = PARAMS.targetOn, OFF = PARAMS.targetOff;
  for (let i = 0; i < act.length; i++) { const d = (bits[i] ? ON : OFF) - act[i]; e += d * d; }
  return e;
}

// ---- base64 (the weights travel as text inside the page) -----------------------------------------------------
const B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
export function toBase64(bytes) {
  let s = ''; const n = bytes.length;
  for (let i = 0; i < n; i += 3) {
    const a = bytes[i], b = i + 1 < n ? bytes[i + 1] : 0, c = i + 2 < n ? bytes[i + 2] : 0;
    s += B64[a >> 2] + B64[((a & 3) << 4) | (b >> 4)] + (i + 1 < n ? B64[((b & 15) << 2) | (c >> 6)] : '=') + (i + 2 < n ? B64[c & 63] : '=');
  }
  return s;
}
const B64I = (() => { const t = new Int16Array(128).fill(-1); for (let i = 0; i < 64; i++) t[B64.charCodeAt(i)] = i; return t; })();
export function fromBase64(s) {
  let n = s.length; while (n && s[n - 1] === '=') n--;
  const out = new Uint8Array((n * 3) >> 2); let o = 0, buf = 0, bits = 0;
  for (let i = 0; i < n; i++) { buf = (buf << 6) | B64I[s.charCodeAt(i)]; bits += 6; if (bits >= 8) { bits -= 8; out[o++] = (buf >> bits) & 255; } }
  return out;
}

// ---- the model: coding of letters and phonemes, the word list, and everything a run records ----------------
export class SM89 {
  constructor(data) {
    // the training list: tag, spelling, pronunciation, presentation probability (p. 530)
    this.words = data.words.split('\n').map((l, id) => { const [tag, w, p, f] = l.split('\t'); return { id, tag, w, p, prob: +f }; });
    this.bySpelling = new Map();
    for (const e of this.words) { if (!this.bySpelling.has(e.w)) this.bySpelling.set(e.w, []); this.bySpelling.get(e.w).push(e); }
    this.lists = data.lists; this.report = data.report;

    // phonological units: Rumelhart & McClelland (1986), as the paper says on p. 528
    this.features = data.features;                          // phoneme → its value on the four dimensions
    this.phonemes = Object.keys(this.features);
    const OFF = [0, 3, 5, 8], dimOf = f => (f >= 8 ? 3 : f >= 5 ? 2 : f >= 3 ? 1 : 0);
    this.fset = {}; for (const [s, v] of Object.entries(this.features)) this.fset[s] = v.map((x, k) => OFF[k] + x);
    this.fset._ = [10];
    this.punits = [];                                       // [feature before, feature of the phoneme, feature after]
    for (let c = 0; c < 10; c++) {
      for (let a = 0; a < 10; a++) for (let b = 0; b < 10; b++) if (dimOf(a) === dimOf(b)) this.punits.push([a, c, b]);
      for (let b = 0; b < 10; b++) this.punits.push([10, c, b]);
      for (let a = 0; a < 10; a++) this.punits.push([a, c, 10]);
    }
    this.punitIndex = new Int16Array(11 * 10 * 11).fill(-1);
    this.punits.forEach(([a, c, b], j) => { this.punitIndex[(a * 10 + c) * 11 + b] = j; });
    // phonemes the coding cannot tell apart: identical on all four dimensions in the authors' patterns (SPEC §5)
    this.classOf = {}; const seen = {};
    for (const s of this.phonemes) { const key = this.features[s].join(''); (seen[key] = seen[key] || []).push(s); this.classOf[s] = key; }
    this.classes = Object.values(seen);
    this.vowels = new Set(this.phonemes.filter(s => this.features[s][0] === 2));

    // orthographic units: each has a table of first, middle and last letters (p. 528)
    this.tables = [];                                       // per unit: 3 rows of 27 flags; 1 = in the table
    this.certain = [];                                      // 1 = pinned down by the authors' data, 0 = filled in (D3)
    for (let u = 0; u < NO; u++) {
      const t = new Uint8Array(81), c = new Uint8Array(81);
      for (let k = 0; k < 3; k++) { const row = data.orthTables[u * 3 + k]; for (let x = 0; x < 27; x++) { const ch = row[x]; t[k * 27 + x] = ch === '1' || ch === 'g' ? 1 : 0; c[k * 27 + x] = ch === '1' || ch === '0' ? 1 : 0; } }
      this.tables.push(t); this.certain.push(c);
    }
    this.nets = {};                                         // hidden units → Map(epoch → network)
    this.stats = {};                                        // hidden units → { epoch → summary statistics } (tools/pack.js)
    this._analogy();
  }

  // ---- coding ----
  tableLetters(u, k, onlyCertain = false) { let s = ''; const t = this.tables[u], c = this.certain[u]; for (let x = 0; x < 27; x++) if (t[k * 27 + x] && (!onlyCertain || c[k * 27 + x])) s += ALPHA[x]; return s; }
  // A letter string → its letter triples and the orthographic units they switch on (pp. 528–529).
  encodeOrth(str) {
    const s = '_' + str + '_', triples = [], seen = new Set();
    for (let i = 0; i + 2 < s.length; i++) { const t = s.slice(i, i + 3); if (!seen.has(t)) { seen.add(t); triples.push(t); } }
    const bits = new Uint8Array(NO), by = [], unsure = new Uint8Array(NO); const idx = [];
    for (let u = 0; u < NO; u++) {
      const t = this.tables[u], c = this.certain[u]; let sure = false, maybe = false; const which = [];
      for (let n = 0; n < triples.length; n++) {
        const x0 = ALPHA.indexOf(triples[n][0]), x1 = ALPHA.indexOf(triples[n][1]), x2 = 54 + ALPHA.indexOf(triples[n][2]);
        const on = t[x0] && t[27 + x1] && t[x2], known = c[x0] && c[27 + x1] && c[x2];
        // a triple's verdict is certain when all three entries are certain, or one certain entry rules it out
        const ruledOut = (c[x0] && !t[x0]) || (c[27 + x1] && !t[27 + x1]) || (c[x2] && !t[x2]);
        if (on) which.push(n);
        if (on && known) sure = true;
        if (!known && !ruledOut) maybe = true;
      }
      if (which.length) { bits[u] = 1; idx.push(u); }
      by.push(which);
      if (maybe && !sure) unsure[u] = 1;
    }
    let nUnsure = 0; for (let u = 0; u < NO; u++) nUnsure += unsure[u];
    return { str, triples, bits, idx, by, unsure, nUnsure };
  }
  // A phoneme string → the phonological units that should be on (R&M 1986; 16 units per phoneme triple).
  encodePhon(p, bits = new Uint8Array(NP)) {
    bits.fill(0); const n = p.length, F = this.fset, PI = this.punitIndex;
    for (let i = 0; i < n; i++) {
      const a = i === 0 ? F._ : F[p[i - 1]], c = F[p[i]], b = i === n - 1 ? F._ : F[p[i + 1]];
      if (!a || !c || !b) continue;
      for (let x = 0; x < a.length; x++) for (let y = 0; y < 4; y++) for (let z = 0; z < b.length; z++) { const j = PI[(a[x] * 10 + c[y]) * 11 + b[z]]; if (j >= 0) bits[j] = 1; }
    }
    return bits;
  }
  // the same pronunciation for the coding? (phonemes with identical features are interchangeable)
  samePattern(p, q) { if (p.length !== q.length) return false; for (let i = 0; i < p.length; i++) if (this.classOf[p[i]] !== this.classOf[q[i]]) return false; return true; }

  // ---- the trained networks ----
  // pack = { nets: { '200': [{ epoch, scale: [6 numbers], data: base64 }] … }, stats } written by tools/pack.js (D8)
  loadWeights(pack) {
    for (const [H, snaps] of Object.entries(pack.nets)) {
      const m = this.nets[H] = this.nets[H] || new Map();
      for (const s of snaps) m.set(s.epoch, { packed: s });
    }
    this.stats = pack.stats || {}; this.weightsNote = pack.note || '';
  }
  addNet(net) { (this.nets[net.H] = this.nets[net.H] || new Map()).set(net.epoch, { net }); }
  epochs(H) { return [0, ...(this.nets[H] ? [...this.nets[H].keys()].filter(e => e > 0) : [])].sort((a, b) => a - b); }
  variants() { return Object.keys(this.nets).map(Number).sort((a, b) => b - a); }
  net(H, epoch) {
    const m = this.nets[H] = this.nets[H] || new Map();
    let e = m.get(epoch);
    if (!e) { if (epoch !== 0) return null; e = { net: initNet(H) }; m.set(0, e); }     // epoch 0: the untrained network, rebuilt from the seed
    if (!e.net) e.net = unpackNet(e.packed, H);
    return e.net;
  }

  // ---- candidate pronunciations by analogy (D10) ----
  // The paper scores a string against candidate pronunciations (pp. 532, 539–540); it has no procedure that reads a
  // pronunciation straight off the units. Candidates here come from the trained words: every pronunciation of the
  // string's onset letters × every pronunciation of its body (HAVE and GAVE both offer a reading of MAVE).
  _analogy() {
    const add = (map, k, v, w) => { if (!map.has(k)) map.set(k, new Map()); const m = map.get(k); if (!m.has(v)) m.set(v, { n: 0, words: [] }); const e = m.get(v); e.n++; if (e.words.length < 6) e.words.push(w); };
    this.onsetMap = new Map(); this.bodyMap = new Map(); this.nucMap = new Map(); this.codaMap = new Map(); this.phonCount = {};
    for (const e of this.words) {
      const [so, sb] = splitSpelling(e.w), [po, pr] = this.splitPron(e.p);
      add(this.onsetMap, so, po, e.w); add(this.bodyMap, sb, pr, e.w);
      const [sn, sc] = splitBody(sb); let k = 0; while (k < pr.length && this.vowels.has(pr[k])) k++;
      add(this.nucMap, sn, pr.slice(0, k), e.w); add(this.codaMap, sc, pr.slice(k), e.w);
      for (const ch of e.p) this.phonCount[ch] = (this.phonCount[ch] || 0) + 1;
    }
    // one phoneme to stand for each set the coding cannot tell apart: the commonest in the trained words
    this.reps = this.classes.map(c => c.slice().sort((a, b) => (this.phonCount[b] || 0) - (this.phonCount[a] || 0))[0]);
  }
  splitPron(p) { let i = 0; while (i < p.length && !this.vowels.has(p[i])) i++; return [p.slice(0, i), p.slice(i)]; }
  key(p) { let k = ''; for (const ch of p) k += (this.classOf[ch] || '????') + '.'; return k; }
  // the trained words that share this string's body, grouped by how the body is pronounced (the paper's neighbours, p. 537)
  neighbours(str) {
    const [, sb] = splitSpelling(str), m = this.bodyMap.get(sb);
    if (!m) return { body: sb, groups: [] };
    return { body: sb, groups: [...m.entries()].map(([p, e]) => ({ p, n: e.n, words: e.words.slice() })).sort((a, b) => b.n - a.n) };
  }
  candidatesFor(str) {
    const [so, sb] = splitSpelling(str), top = (m, n) => m ? [...m.entries()].sort((a, b) => b[1].n - a[1].n).slice(0, n) : [];
    const spellOut = t => { let r = ''; for (const ch of t) r += LETTER_SOUND[ch] || ''; return r; };
    let onsets = top(this.onsetMap.get(so), 3); onsets = onsets.filter(([, e]) => e.n >= 0.15 * onsets[0][1].n).map(([p]) => p); if (!onsets.length) onsets = [spellOut(so)];
    const out = [], seen = new Set(), push = (p, like, how) => { if (!p || seen.has(p)) return; seen.add(p); out.push({ p, like, how }); };
    const bodies = top(this.bodyMap.get(sb), 8);
    for (const [pr, e] of bodies) for (const po of onsets) push(po + pr, e.words.filter(w => w !== str).slice(0, 3), 'body');
    if (!bodies.length) {                                   // no trained word has this body: vowel letters × final letters
      const [sn, sc] = splitBody(sb);
      let nucs = top(this.nucMap.get(sn), 6).map(([p]) => p); if (!nucs.length) nucs = [spellOut(sn) || '^'];
      let codas = top(this.codaMap.get(sc), 3).map(([p]) => p); if (!codas.length) codas = [spellOut(sc)];
      for (const pn of nucs) for (const pc of codas) for (const po of onsets) push(po + pn + pc, [], 'parts');
    }
    return out;
  }

  // ---- scoring ----
  // error score of the phonological output against a candidate pronunciation (p. 529): fast form of errorScore()
  scorer(phon) {
    const ON = PARAMS.targetOn, OFF = PARAMS.targetOff, delta = new Float32Array(NP); let base = 0;
    for (let j = 0; j < NP; j++) { const a = phon[j], off = (OFF - a) * (OFF - a); base += off; delta[j] = (ON - a) * (ON - a) - off; }
    const bits = new Uint8Array(NP);
    return p => { this.encodePhon(p, bits); let e = base; for (let j = 0; j < NP; j++) if (bits[j]) e += delta[j]; return e; };
  }
  // The paper's test of a trained word (p. 532): is the output closer to the correct code than to every string that
  // differs from it by one phoneme?
  bestByReplacement(phon, target) {
    const score = this.scorer(phon); let best = { p: target, err: score(target) }; const tErr = best.err, tk = this.key(target);
    for (let i = 0; i < target.length; i++) for (const r of this.reps) {
      if (this.classOf[r] === this.classOf[target[i]]) continue;
      const q = target.slice(0, i) + r + target.slice(i + 1), e = score(q);
      if (e < best.err) best = { p: q, err: e };
    }
    return { best, targetErr: tErr, correct: this.key(best.p) === tk };
  }
  // Search for the best-fitting pronunciation: start from the candidates, then keep changing one phoneme
  // (replace, drop or add) while the error score falls (D10: the paper's one-phoneme comparison, repeated).
  decode(phon, seeds) {
    const score = this.scorer(phon), all = new Map();
    const note = (p, src, like) => { const k = this.key(p); let c = all.get(k); if (!c) { c = { p, err: score(p), src, like: like || [], key: k }; all.set(k, c); } else if (like && like.length && !c.like.length) c.like = like; return c; };
    let cur = null;
    for (const s of seeds) { const c = note(s.p, s.how, s.like); if (s.keep) { c.p = s.p; c.src = s.how; } if (!cur || c.err < cur.err) cur = c; }
    const around = (p, src) => {
      let best = null; const consider = q => { if (!q) return; const c = note(q, src); if (!best || c.err < best.err) best = c; };
      for (let i = 0; i < p.length; i++) { for (const r of this.reps) if (this.classOf[r] !== this.classOf[p[i]]) consider(p.slice(0, i) + r + p.slice(i + 1)); if (p.length > 2) consider(p.slice(0, i) + p.slice(i + 1)); }
      if (p.length < 12) for (let i = 0; i <= p.length; i++) for (const r of this.reps) consider(p.slice(0, i) + r + p.slice(i));
      return best;
    };
    for (const s of seeds) if (s.keep) around(s.p, 'one phoneme from the trained pronunciation');
    if (!cur) cur = note('^', 'start');
    for (let step = 0; step < 12; step++) { const b = around(cur.p, 'search'); if (b && b.err < cur.err - 1e-9) cur = b; else break; }
    return { best: cur, ranked: [...all.values()].sort((a, b) => a.err - b.err) };
  }

  // ---- one run ----
  // options: hidden (200 | 100), epoch (a saved point in training, 0 = untrained), task ('name' | 'decide'),
  //          criterion (lexical decision; null = the lab's default, D11), off (hidden units held at zero, p. 543)
  simulate(input, options = {}) {
    const H = options.hidden || PARAMS.hidden, epochs = this.epochs(H);
    let epoch = options.epoch == null ? PARAMS.epochs : options.epoch;
    if (!epochs.includes(epoch)) epoch = epochs.reduce((a, b) => (Math.abs(b - epoch) < Math.abs(a - epoch) ? b : a), 0);
    const task = options.task === 'decide' ? 'decide' : 'name', off = (options.off || []).filter(h => h >= 0 && h < H);
    const raw = String(input == null ? '' : input), str = raw.toLowerCase().replace(/[^a-z]/g, '').slice(0, 14), notes = [];
    if (raw.trim().toLowerCase() !== str) notes.push({ kind: 'input', text: 'Only the letters a–z can be coded: each orthographic unit responds to triples of letters (p. 528). Other characters were dropped' + (raw.replace(/[^a-zA-Z]/g, '').length > 14 ? ', and the string was cut to 14 letters.' : '.') });
    const net = this.net(H, epoch), res = { input: str, raw, ok: str.length > 0, notes, H, epoch, epochs, task, off, options: { hidden: H, epoch, task, criterion: options.criterion == null ? null : +options.criterion, off } };
    if (!res.ok) { res.frames = []; return res; }
    if (str.length < 3 || str.length > 8) notes.push({ kind: 'range', text: `The network was trained on one-syllable words of 3 or more letters (p. 530), up to 8 here. A ${str.length}-letter string is still coded and run, but nothing in training looked like it.` });

    // 1. the letter string switches on orthographic units (pp. 528–529)
    const enc = res.enc = this.encodeOrth(str);
    const known = res.known = this.bySpelling.get(str) || [];
    if (known.length) { enc.nUnsure = 0; enc.unsure.fill(0); }      // a trained word's pattern was checked against the authors' own
    if (enc.nUnsure) notes.push({ kind: 'coding', text: `${enc.nUnsure} of the 400 orthographic units could not be settled for this string: the authors' letter tables are recovered from their training patterns, and ${enc.nUnsure === 1 ? 'this unit depends' : 'these units depend'} on entries that the training words never tested.` });
    // 2–3. one sweep: hidden units, then phonological units and the fed-back orthographic pattern (p. 527)
    const fw = forward(net, enc.idx, null, off.length ? off : null);
    res.hid = fw.hid; res.hidNet = fw.hidNet; res.phon = fw.phon; res.orthOut = fw.orth; res.orthIn = enc.bits;
    res.hiddenOn = fw.hid.reduce((n, a) => n + (a > 0.5 ? 1 : 0), 0);

    // 4. scores
    res.orthError = errorScore(fw.orth, enc.bits);
    res.neighbours = this.neighbours(str);
    res.listType = null; for (const [k, v] of Object.entries(this.lists)) if (v.some(x => x[0] === str)) { res.listType = k; break; }
    const seeds = [];
    for (const e of known) seeds.push({ p: e.p, how: 'trained', like: [], keep: true });
    for (const c of this.candidatesFor(str)) seeds.push(c);
    const dec = this.decode(fw.phon, seeds), knownKeys = new Map(known.map(e => [this.key(e.p), e]));
    for (const c of dec.ranked) c.trained = knownKeys.has(c.key);
    res.best = dec.best;
    res.target = known.length ? dec.ranked.find(c => c.trained) : null;           // the better-fitting one, for a homograph
    res.correct = known.length ? res.best.trained : null;
    res.candidates = dec.ranked.filter(c => c.src !== 'search' && !c.src.startsWith('one phoneme') || c === dec.best || c.trained).slice(0, 7);
    if (!res.candidates.includes(res.best)) res.candidates.unshift(res.best);
    for (const c of dec.ranked) { if (res.candidates.length >= 6) break; if (!res.candidates.includes(c)) res.candidates.push(c); }
    res.candidates.sort((a, b) => a.err - b.err);
    res.nScored = dec.ranked.length;
    res.phonError = (res.target || res.best).err;                                   // the paper's phonological error score (p. 529)
    res.said = res.best.p;
    if (res.best.p.length < 2 || res.best.err > 16) notes.push({ kind: 'fit', text: `No pronunciation fits the output well (the best error score is ${res.best.err.toFixed(1)}; trained words average about 5). The paper reads a high error score as a slow, error-prone response (p. 529); it has no way to say what would actually be spoken (p. 561).` });
    res.latency = PARAMS.latencySlope * res.phonError + PARAMS.latencyBase;         // p. 532
    // lexical decision: the orthographic error score against a criterion (pp. 529, 549–552)
    const st = (this.stats[H] || {})[epoch];
    const crit = options.criterion != null ? +options.criterion : st ? st.crit : 10;
    res.decision = { score: res.orthError, criterion: crit, word: res.orthError < crit, isWord: known.length > 0, defaultCriterion: st ? st.crit : 10 };
    res.decision.correct = res.decision.word === res.decision.isWord;
    res.response = task === 'name' ? res.said : (res.decision.word ? 'word' : 'not a word');

    // the connections that matter most on this run (for drawing; every value is a real weight × activation)
    res.links = this.links(net, enc, fw, off);
    // the same string at every saved point in training (the learning view)
    res.curve = epochs.map(ep => {
      const n2 = this.net(H, ep), f2 = ep === epoch ? fw : forward(n2, enc.idx, null, off.length ? off : null), bits = this.encodePhon((res.target || res.best).p);
      return { epoch: ep, phon: errorScore(f2.phon, bits), orth: errorScore(f2.orth, enc.bits) };
    });

    // frames: the model has no time course (p. 527). One frame per stage of the single sweep.
    const zH = new Float32Array(H), zP = new Float32Array(NP), zO = new Float32Array(NO), zI = new Uint8Array(NO);
    res.frames = STAGES.map((stage, k) => ({
      stage, index: k,
      orthIn: k >= 1 ? enc.bits : zI, hid: k >= 2 ? fw.hid : zH, phon: k >= 3 ? fw.phon : zP, orthOut: k >= 3 ? fw.orth : zO,
      phonError: k >= 4 ? res.phonError : null, orthError: k >= 4 ? res.orthError : null,
      candidates: k >= 4 ? res.candidates : [], response: k >= 5 ? res.response : null,
    }));
    return res;
  }

  links(net, enc, fw, off) {
    const H = net.H, offSet = new Set(off || []), oh = [], hp = [], ho = [];
    const keep = (arr, item, n) => { if (arr.length < n) { arr.push(item); if (arr.length === n) arr.sort((a, b) => Math.abs(b.c) - Math.abs(a.c)); return; } if (Math.abs(item.c) <= Math.abs(arr[n - 1].c)) return; let i = n - 1; while (i > 0 && Math.abs(arr[i - 1].c) < Math.abs(item.c)) { arr[i] = arr[i - 1]; i--; } arr[i] = item; };
    for (const i of enc.idx) for (let h = 0; h < H; h++) if (!offSet.has(h)) keep(oh, { a: i, b: h, c: net.w1[i * H + h] }, 90);
    for (let j = 0; j < NP; j++) for (let h = 0; h < H; h++) { const c = net.w2[j * H + h] * fw.hid[h]; if (c) keep(hp, { a: h, b: j, c }, 110); }
    for (let i = 0; i < NO; i++) for (let h = 0; h < H; h++) { const c = net.w3[i * H + h] * fw.hid[h]; if (c) keep(ho, { a: h, b: i, c }, 70); }
    const fin = a => a.sort((x, y) => Math.abs(y.c) - Math.abs(x.c));
    return { oh: fin(oh), hp: fin(hp), ho: fin(ho) };
  }
  // what feeds one unit on this run, each source kept separate (for the inspector)
  feeds(res, layer, u, n = 8) {
    const net = this.net(res.H, res.epoch), H = res.H, items = [];
    if (layer === 'hid') { for (const i of res.enc.idx) items.push({ from: 'orth', u: i, c: net.w1[i * H + u] }); return { bias: net.b1[u], net: res.hidNet[u], act: res.hid[u], items: items.sort((a, b) => Math.abs(b.c) - Math.abs(a.c)).slice(0, n), nSources: res.enc.idx.length }; }
    const w = layer === 'phon' ? net.w2 : net.w3, b = layer === 'phon' ? net.b2 : net.b3; let sum = b[u];
    for (let h = 0; h < H; h++) { const c = w[u * H + h] * res.hid[h]; sum += c; items.push({ from: 'hid', u: h, c }); }
    return { bias: b[u], net: sum, act: (layer === 'phon' ? res.phon : res.orthOut)[u], items: items.sort((a, b) => Math.abs(b.c) - Math.abs(a.c)).slice(0, n), nSources: H };
  }
  // what an orthographic or phonological unit responds to, in words
  orthUnitText(u) { return [0, 1, 2].map(k => this.tableLetters(u, k).toUpperCase().replace('_', '▢')); }
  phonUnitText(j) { const [a, c, b] = this.punits[j]; return [FEATURE_NAMES[a], FEATURE_NAMES[c], FEATURE_NAMES[b]]; }
}

// ---- helpers --------------------------------------------------------------------------------------------------
export const FEATURE_NAMES = ['interrupted', 'continuous consonant', 'vowel', 'stop / high', 'nasal / low', 'front', 'middle', 'back', 'voiced / long', 'unvoiced / short', 'word boundary'];
const LETTER_SOUND = { b: 'b', c: 'k', d: 'd', f: 'f', g: 'g', h: 'h', j: 'J', k: 'k', l: 'l', m: 'm', n: 'n', p: 'p', q: 'k', r: 'r', s: 's', t: 't', v: 'v', w: 'w', x: 'ks', y: 'y', z: 'z', a: '@', e: 'e', i: 'i', o: 'a', u: '^' };
const isVowelLetter = (w, i) => 'aeiou'.includes(w[i]) || (w[i] === 'y' && i > 0);
// onset letters | body (from the first vowel letter on): MAKE → m | ake, QUIT → qu | it
export function splitSpelling(w) { let i = 0; while (i < w.length && !isVowelLetter(w, i)) i++; if (i > 0 && w[i - 1] === 'q' && w[i] === 'u' && i + 1 < w.length) i++; return [w.slice(0, i), w.slice(i)]; }
// body → vowel letters | the rest: ake → a | ke, own → ow | n
function splitBody(b) { let i = 0; while (i < b.length && ('aeiou'.includes(b[i]) || (i > 0 && 'yw'.includes(b[i])) || (i === 0 && b[i] === 'y'))) i++; return [b.slice(0, i), b.slice(i)]; }

// Weights travel as 8-bit numbers on a square-root scale per weight array (D8): value = sign · scale · (q / 127)²
const PARTS = ['w1', 'b1', 'w2', 'b2', 'w3', 'b3'];
export function packNet(net) {
  const n = netSize(net.H), bytes = new Uint8Array(n), scale = []; let o = 0;
  for (const k of PARTS) { const a = net[k]; let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i])); scale.push(+m.toPrecision(6)); const mm = scale[scale.length - 1] || 1; for (let i = 0; i < a.length; i++) { const q = Math.min(127, Math.round(Math.sqrt(Math.abs(a[i]) / mm) * 127)); bytes[o++] = a[i] < 0 ? 128 + q : q; } }
  return { epoch: net.epoch, scale, data: toBase64(bytes) };
}
export function unpackNet(packed, H) {
  const bytes = fromBase64(packed.data), net = makeNet(+H); let o = 0;
  PARTS.forEach((k, n) => { const a = net[k], m = packed.scale[n]; for (let i = 0; i < a.length; i++) { const b = bytes[o++], q = (b & 127) / 127; a[i] = (b & 128 ? -1 : 1) * m * q * q; } });
  net.epoch = packed.epoch; return net;
}

// phonemes as the authors' files write them → IPA, for display only
const IPA = { A: 'eɪ', E: 'i', I: 'aɪ', O: 'oʊ', U: 'u', W: 'aʊ', Y: 'ɔɪ', '@': 'æ', a: 'ɑ', e: 'ɛ', i: 'ɪ', o: 'ɔ', u: 'ʊ', '^': 'ʌ', N: 'ŋ', S: 'ʃ', Z: 'ʒ', T: 'θ', D: 'ð', C: 'tʃ', J: 'dʒ', y: 'j' };
export const ipa = p => [...p].map(ch => IPA[ch] || ch).join('');
