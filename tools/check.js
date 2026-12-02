// Compare a trained network with the paper's own figures. Run:  jsc -m tools/check.js -- <weights file> <epoch> [pack]
import { SM_DATA } from '../src/data.js';
import { SM89, forward, errorScore, netFromArray, fromBase64, packNet, unpackNet, ipa } from '../src/sm89.js';
const args = (typeof scriptArgs !== 'undefined' ? scriptArgs : arguments);
const file = args[0], EP = +(args[1] || 250), usePack = args[2] === 'pack';
const m = new SM89(SM_DATA);
let net = null;
for (const line of read(file).split('\n')) { if (!line.startsWith('SNAP ')) continue; const [, H, ep, b64] = line.split(' '); if (+ep !== EP) continue; net = netFromArray(new Float32Array(fromBase64(b64).buffer), +H, +ep); }
if (usePack) net = unpackNet(packNet(net), net.H);
const fw = forward(net, []);
let wrong = 0, sum = 0; const bad = [];
for (const e of m.words) { forward(net, m.encodeOrth(e.w).idx, fw); const r = m.bestByReplacement(fw.phon, e.p); sum += r.targetErr; if (!r.correct) { wrong++; if (bad.length < 40) bad.push(`${e.w}→${r.best.p}`); } }
print(`H=${net.H} epoch ${EP}${usePack ? ' (8-bit)' : ''}: ${wrong} of ${m.words.length} words wrong (${(100 * wrong / m.words.length).toFixed(1)}%), mean error ${(sum / m.words.length).toFixed(2)}`);
print('  ' + bad.join(' '));
const mean = (list, f) => list.reduce((s, x) => s + f(x), 0) / list.length;
const pe = ([w, p]) => { forward(net, m.encodeOrth(w).idx, fw); return errorScore(fw.phon, m.encodePhon(p)); };
const oe = ([w]) => { const enc = m.encodeOrth(w); forward(net, enc.idx, fw); return errorScore(fw.orth, enc.bits); };
for (const k of Object.keys(m.lists)) print(`  ${k.padEnd(12)} phon ${mean(m.lists[k], pe).toFixed(2)}  orth ${mean(m.lists[k], oe).toFixed(2)}`);
const tag = t => m.words.filter(e => e.tag.includes(t)).map(e => [e.w, e.p]);
print(`  all words orth ${mean(m.words.map(e => [e.w, e.p]), oe).toFixed(2)}; strange words orth ${mean(tag('STR'), oe).toFixed(2)} (n=${tag('STR').length})`);
