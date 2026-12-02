// SM89-specific: the shared model instance and naming helpers.
import { SM_DATA } from './data.js';
import { SM_WEIGHTS } from './weights.js';
import { SM89, ipa } from './sm89.js';

export const model = new SM89(SM_DATA);
model.loadWeights(SM_WEIGHTS);

export const say = p => '/' + ipa(p) + '/';
export const num = (a, d = 2) => (Number.isFinite(a) ? a.toFixed(d) : '–');
// the paper's own word types, for words on the Taraban & McClelland (1987) lists it used (pp. 534–537)
export const LIST_NAMES = {
  tm_hf_exc: 'High-frequency exception word', tm_hf_reg: 'High-frequency regular word', tm_lf_exc: 'Low-frequency exception word', tm_lf_reg: 'Low-frequency regular word',
  tm_hf_ri: 'High-frequency regular inconsistent word', tm_hf_ric: 'High-frequency regular word', tm_lf_ri: 'Low-frequency regular inconsistent word', tm_lf_ric: 'Low-frequency regular word',
  tm_hf_amb: 'High-frequency ambiguous word', tm_lf_amb: 'Low-frequency ambiguous word',
  glushko_reg: 'Nonword made from a regular word', glushko_exc: 'Nonword made from an exception word', nw_ctrl: 'Nonword', nw_ph: 'Nonword that sounds like a word',
};
export const smoothstep = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
