// Train the Seidenberg & McClelland (1989) network offline with the paper's procedure (pp. 527–531) and print
// weight snapshots. Run through tools/train.sh (macOS JavaScriptCore); see README.
//
//   jsc -m tools/train.js -- <hidden units> <epochs> <snapshot epochs, comma separated> [timing]
//
// Each snapshot is printed as one line:  SNAP <hidden> <epoch> <base64 of the Float32 weights>
import { SM_DATA } from '../src/data.js';
import { SM89, PARAMS, NO, NP, initNet, makeTrainer, netToArray, toBase64, rng, forward, errorScore } from '../src/sm89.js';

const args = (typeof scriptArgs !== 'undefined' ? scriptArgs : arguments);
const H = +(args[0] || 200), EPOCHS = +(args[1] || 250), SNAPS = new Set(String(args[2] || EPOCHS).split(',').map(Number)), timing = args[3] === 'timing';
const model = new SM89(SM_DATA), W = model.words;
const inputs = W.map(e => model.encodeOrth(e.w)), tp = W.map(e => model.encodePhon(e.p)), to = inputs.map(x => x.bits);
const net = initNet(H), trial = makeTrainer(net), rand = rng(PARAMS.seed * 7 + H);
const order = new Int32Array(W.length);
let trials = 0; const t0 = Date.now(), fw = forward(net, []);
for (let ep = 1; ep <= EPOCHS; ep++) {
  // each word has a chance of being presented that follows its frequency: p = ln(freq + 2) / 12 (p. 530)
  let n = 0; for (let i = 0; i < W.length; i++) if (rand() < W[i].prob) order[n++] = i;
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)), t = order[i]; order[i] = order[j]; order[j] = t; }   // D6: random order
  for (let k = 0; k < n; k++) { const i = order[k]; trial(inputs[i].idx, tp[i], to[i]); }
  trials += n; net.epoch = ep;
  if (SNAPS.has(ep)) print(`SNAP ${H} ${ep} ${toBase64(new Uint8Array(netToArray(net).buffer))}`);
  if (timing || ep % 25 === 0 || ep === EPOCHS) {
    let e = 0; for (let i = 0; i < W.length; i += 7) { forward(net, inputs[i].idx, fw); e += errorScore(fw.phon, tp[i]); }
    print(`# epoch ${ep}: ${trials} trials so far, ${((Date.now() - t0) / 1000).toFixed(1)} s, mean phonological error (every 7th word) ${(e / Math.ceil(W.length / 7)).toFixed(2)}`);
  }
}
