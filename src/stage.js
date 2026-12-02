// SM89-specific: the model drawn as an operable diagram. Top to bottom, print to speech (series rule; the paper's
// own diagrams run bottom to top, pp. 526–527). Layout follows the paper's grouping (docs/SPEC.md §9, D15):
//   1. shared input   – the orthographic units, which every pathway of the framework reads (p. 526)
//   2. the pathway    – hidden units and phonological units: the one pathway the paper built (pp. 526–527)
//   3. responses      – read from error scores, beside the level that produces each score (pp. 529, 552)
// The meaning and context systems are in the theory only: dashed, to the left, outside every frame.
import * as THREE from 'three';
import { C, col, makeLabel, makePlate, makeBox, Pipe, damp } from './ui3d.js';
import { createViewport } from './nav.js';
import { model, say, num, smoothstep } from './common.js';
import { NO, NP } from './sm89.js';

const UP = 0.2, USZ = 0.165, UIN = 0.115;       // unit pitch, backing square, fill square
const OC = 40, PC = 46, HR = 5;                 // columns of the orthographic and phonological grids; rows of the hidden grid
const NROWS = 5, NBIN = 40;
export const LAYOUT = {
  print: { x: 0, y: 11.1, w: 9.4, h: 2.1, title: 'Print', color: 'visual' },
  orth: { x: 0, y: 6.1, w: 17.9, h: 3.9, title: 'Orthographic units', color: 'visual' },
  hid: { x: 0, y: 0.2, w: 10.2, h: 2.9, title: 'Hidden units', color: 'path' },
  phon: { x: 0, y: -4.95, w: 10.2, h: 3.9, title: 'Phonological units', color: 'path' },
  decide: { x: 14.5, y: 6.1, w: 8.4, h: 3.9, title: 'Decision', sub: 'word or not?', color: 'ok' },
  speech: { x: 16.9, y: -4.5, w: 9.4, h: 5.2, title: 'Speech', color: 'ok' },
  artic: { x: 9.3, y: -6.0, w: 4.4, h: 1.7, title: 'Articulation', color: 'faint', ghost: true },
  sem: { x: -12.9, y: -1.5, w: 5.0, h: 3.0, title: 'Semantic system', color: 'faint', ghost: true },
  ctx: { x: -18.8, y: -1.5, w: 4.4, h: 2.2, title: 'Context', color: 'faint', ghost: true },
};
export const GROUPS = {
  input: { members: ['orth'], color: 'visual', top: true, name: 'SHARED INPUT', detail: 'the spelling pattern every pathway reads', page: 'pp. 526–528',
    title: 'Shared input: the orthographic units',
    role: 'In the paper’s framework the orthographic units feed both the hidden units that lead to phonology and the hidden units that lead to meaning (p. 526). Only the first pathway was built, but this level is the input to all of them, so it takes the series colour for shared input. The label is on the top edge because the connections leave from the bottom.' },
  path: { members: ['hid', 'phon'], color: 'path', right: 1.0, two: true, name: 'ORTHOGRAPHY → PHONOLOGY PATHWAY', detail: 'one learned network for every string', page: 'pp. 526–527',
    title: 'Orthography → phonology pathway',
    role: 'The implemented model is “the orthographic level, the phonological level, and the interlevel of hidden units between these two” (p. 526). This one pathway pronounces regular words, exception words and nonwords with the same weights. It is neither a lexical route (it has no word entries) nor a sublexical route (it has no rules and reads exception words too), so it has its own colour.' },
};
const GPAD = 0.3, GBAND = 0.8;
const upGeo = new THREE.PlaneGeometry(1, 1); upGeo.translate(0, 0.5, 0);
const leftGeo = new THREE.PlaneGeometry(1, 1); leftGeo.translate(0.5, 0, 0);
const sqGeo = new THREE.PlaneGeometry(1, 1);
const flat = (color, opacity = 1) => new THREE.MeshBasicMaterial({ color: col(color), transparent: true, opacity, depthWrite: false });
const WHITE = new THREE.Color('#ffffff'), TMP = new THREE.Color(), TMP2 = new THREE.Color(), V3 = new THREE.Vector3();
const M4 = new THREE.Matrix4(), Q4 = new THREE.Quaternion(), S3 = new THREE.Vector3(), P3 = new THREE.Vector3(), ZAX = new THREE.Vector3(0, 0, 1);

export function createStage(host) {
  const vp = createViewport(host), scene = vp.scene;
  const detail = [], fine = l => { detail.push(l); return l; };        // small captions, shown only when zoomed in
  const hits = [], hitMat = new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false, colorWrite: false });
  const addHit = (parent, w, h, x, y, userData, z = 0.03) => { const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), hitMat); m.position.set(x, y, z); m.userData = userData; parent.add(m); hits.push(m); return m; };
  const cBg = col('bg'), cPanel = col('panel'), cLine = col('line'), cText = col('text'), cMuted = col('muted'), cFaint = col('faint'), cVisual = col('visual'), cPath = col('path'), cInh = col('inhib'), cOk = col('ok');

  // dashed = part of the theory, not built into the simulation (docs/SPEC.md §10)
  function dashes(parent, pts, color, t = 0.06, z = 0.012, dash = 0.28, gap = 0.18) {
    const mat = flat(color);
    for (let i = 0; i < pts.length - 1; i++) {
      const [x1, y1] = pts[i], [x2, y2] = pts[i + 1], L = Math.hypot(x2 - x1, y2 - y1), ang = Math.atan2(y2 - y1, x2 - x1);
      for (let d = 0; d < L; d += dash + gap) {
        const len = Math.min(dash, L - d), c = d + len / 2, m = new THREE.Mesh(new THREE.PlaneGeometry(len, t), mat);
        m.position.set(x1 + Math.cos(ang) * c, y1 + Math.sin(ang) * c, z); m.rotation.z = ang; m.renderOrder = 0.6; parent.add(m);
      }
    }
  }

  // ---- components: enclosed, titled boxes ---------------------------------------------------------------
  const comps = {};
  for (const [id, L] of Object.entries(LAYOUT)) {
    const g = new THREE.Group(); g.position.set(L.x, L.y, 0); scene.add(g);
    const shadow = makePlate(L.w + 0.5, L.h + 0.5, { r: 0.45, color: '#04060b', opacity: L.ghost ? 0 : 0.9 }); shadow.position.set(0.12, -0.14, -0.8); shadow.renderOrder = -1; g.add(shadow);
    const box = makeBox(L.w, L.h, { r: 0.32, border: 0.06, fill: L.ghost ? C.bg : C.panel, stroke: L.ghost ? C.bg : C.line, ro: 0.5 }); g.add(box);
    const title = makeLabel(L.title.toUpperCase(), { size: 0.4, weight: 700, align: 'left', color: L.ghost ? C.muted : C.text }); title.position.set(-L.w / 2 + 0.36, L.h / 2 - 0.5, 0.01); g.add(title);
    if (L.sub) { const st = makeLabel(L.sub, { size: 0.3, weight: 500, align: 'left', color: C[L.color] }); st.position.set(-L.w / 2 + 0.36 + title.width() + 0.2, L.h / 2 - 0.5, 0.01); g.add(st); }
    const badge = makeLabel('', { size: 0.3, weight: 500, align: 'right', color: C.muted }); badge.position.set(L.w / 2 - 0.36, L.h / 2 - 0.5, 0.01); g.add(badge);
    if (!L.ghost) { const rule = new THREE.Mesh(new THREE.PlaneGeometry(L.w - 0.5, 0.025), flat('line')); rule.position.set(0, L.h / 2 - 0.94, 0.008); g.add(rule); }
    else { const w = L.w / 2, h = L.h / 2; dashes(g, [[-w, h], [w, h], [w, -h], [-w, -h], [-w, h]], 'muted'); }
    addHit(g, L.w, L.h, 0, 0, { component: id }, 0.005);
    comps[id] = { id, ...L, g, box, titleL: title, badge, act: 0, colorC: col(L.color), top: L.y + L.h / 2, bottom: L.y - L.h / 2, left: L.x - L.w / 2, right: L.x + L.w / 2 };
  }
  const cap = (g, text, x, y, color = C.muted, size = 0.26, align = 'left', weight = 500) => { const l = makeLabel(text, { size, weight, color, align }); l.position.set(x, y, 0.01); g.add(l); return l; };

  // ---- groups: tinted, labelled frames ---------------------------------------------------------------------
  const groups = {};
  for (const [id, G] of Object.entries(GROUPS)) {
    const m = G.members.map(k => comps[k]);
    const x0 = Math.min(...m.map(c => c.left)) - GPAD, x1 = Math.max(...m.map(c => c.right)) + GPAD + (G.right || 0);
    const band = G.two ? 1.4 : GBAND;
    const y1 = Math.max(...m.map(c => c.top)) + GPAD + (G.top ? band : 0), y0 = Math.min(...m.map(c => c.bottom)) - GPAD - (G.top ? 0 : band);
    const w = x1 - x0, h = y1 - y0, gc = col(G.color);
    const frame = makeBox(w, h, { r: 0.55, border: 0.05, fill: TMP.copy(cBg).lerp(gc, 0.06).getStyle(), stroke: TMP.copy(cBg).lerp(gc, 0.45).getStyle(), ro: -3 });
    frame.position.set((x0 + x1) / 2, (y0 + y1) / 2, -1.2); frame.border.renderOrder = -3; frame.fill.renderOrder = -2.9; scene.add(frame);
    const ly = (G.top ? y1 - band / 2 - 0.04 : y0 + band / 2 + 0.04) + (G.two ? 0.25 : 0);
    const name = makeLabel(G.name, { size: 0.44, weight: 700, color: C[G.color], align: 'left' }); name.position.set(x0 + 0.42, ly, 0.02); scene.add(name);
    const det = makeLabel(`· ${G.detail} · ${G.page}`, { size: 0.33, weight: 500, color: C.muted, align: 'left' }); scene.add(det);
    if (G.two) { det.setText(`${G.detail} · ${G.page}`); det.position.set(x0 + 0.42, ly - 0.52, 0.02); addHit(scene, Math.max(name.width(), det.width()) + 0.5, band, x0 + 0.32 + Math.max(name.width(), det.width()) / 2, ly - 0.25, { group: id }, 0.04); }
    else {
      det.position.set(x0 + 0.42 + name.width() + 0.14, ly, 0.02);
      const room = w - 0.84 - name.width() - 0.14; if (det.width() > room) det.setScale(room / det.width());
      addHit(scene, name.width() + det.width() + 0.5, band, x0 + 0.32 + (name.width() + det.width() + 0.14) / 2, ly, { group: id }, 0.04);
    }
    groups[id] = { ...G, x0, x1, y0, y1, frame };
  }

  // ---- unit grids: small unlabelled squares; fill = activation, lit backing = the pattern it is compared with ----
  function makeGrid(comp, n, hue, type) {
    const g = comps[comp].g, G = { n, hue: col(hue), type, comp, cols: 1, x0: 0, y0: 0, count: n, xs: new Float32Array(n), ys: new Float32Array(n) };
    G.back = new THREE.InstancedMesh(sqGeo, new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false }), n);
    G.fill = new THREE.InstancedMesh(sqGeo, new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false }), n);
    G.back.renderOrder = 2.2; G.fill.renderOrder = 2.4; G.back.frustumCulled = G.fill.frustumCulled = false; G.back.position.z = 0.012; G.fill.position.z = 0.016;
    g.add(G.back, G.fill);
    G.place = (cols, cx, yTop, count = n) => {
      G.cols = cols; G.count = count; G.x0 = cx - ((cols - 1) / 2) * UP; G.y0 = yTop;
      Q4.identity();
      for (let i = 0; i < count; i++) {
        const x = G.x0 + (i % cols) * UP, y = yTop - Math.floor(i / cols) * UP; G.xs[i] = x; G.ys[i] = y;
        P3.set(x, y, 0); G.back.setMatrixAt(i, M4.compose(P3, Q4, S3.set(USZ, USZ, 1))); G.fill.setMatrixAt(i, M4.compose(P3, Q4, S3.set(UIN, UIN, 1)));
      }
      G.back.count = G.fill.count = count; G.back.instanceMatrix.needsUpdate = G.fill.instanceMatrix.needsUpdate = true;
      G.rows = Math.ceil(count / cols);
      G.hit.position.set(cx, yTop - ((G.rows - 1) / 2) * UP, 0.03); G.hit.scale.set(cols * UP, G.rows * UP, 1);
    };
    G.hit = new THREE.Mesh(sqGeo, hitMat); G.hit.userData = { grid: type }; g.add(G.hit); hits.push(G.hit);
    // act: activations (or null = all zero), scale 0..1; mark: Uint8Array of units whose backing is lit; markHue
    G.paint = (act, k, mark, markAmt = 0.55, sel = -1) => {
      for (let i = 0; i < G.count; i++) {
        const a = act ? Math.min(1, act[i] * k) : 0;
        G.back.setColorAt(i, i === sel ? WHITE : mark && mark[i] ? TMP.copy(cBg).lerp(G.hue, markAmt) : TMP.copy(cBg).lerp(cLine, 0.55));
        G.fill.setColorAt(i, TMP.copy(cBg).lerp(G.hue, a > 0.02 ? 0.12 + 0.88 * a : 0).lerp(WHITE, 0.3 * a * a));
      }
      if (G.back.instanceColor) G.back.instanceColor.needsUpdate = true; if (G.fill.instanceColor) G.fill.instanceColor.needsUpdate = true;
    };
    G.world = i => [comps[comp].x + G.xs[i], comps[comp].y + G.ys[i]];
    G.at = (wx, wy) => { const c = Math.round((wx - comps[comp].x - G.x0) / UP), r = Math.round((G.y0 - (wy - comps[comp].y)) / UP), i = r * G.cols + c; return c >= 0 && c < G.cols && r >= 0 && i < G.count ? i : -1; };
    return G;
  }
  const grids = { orthIn: makeGrid('orth', NO, 'visual', 'orthIn'), orthOut: makeGrid('orth', NO, 'visual', 'orthOut'), hid: makeGrid('hid', 200, 'path', 'hid'), phon: makeGrid('phon', NP, 'path', 'phon') };
  grids.orthIn.place(OC, -4.45, 0.35); grids.orthOut.place(OC, 4.45, 0.35); grids.hid.place(OC, 0, 0.15, 200); grids.phon.place(PC, 0, 0.65);
  const caps = {
    orthIn: cap(comps.orth.g, 'switched on by the letter triples', -8.45, 0.72, C.muted, 0.3),
    orthOut: cap(comps.orth.g, 're-created by the hidden units', 0.45, 0.72, C.muted, 0.3),
    orthInN: cap(comps.orth.g, '', -0.45, 0.72, C.visual, 0.3, 'right', 600), orthOutN: cap(comps.orth.g, '', 8.45, 0.72, C.visual, 0.3, 'right', 600),
    hid: cap(comps.hid.g, '', -4.6, -1.08, C.muted, 0.3), hidN: cap(comps.hid.g, '', 4.6, -1.08, C.path, 0.3, 'right', 600),
    phon: cap(comps.phon.g, '', -4.6, -1.6, C.muted, 0.3), phonN: cap(comps.phon.g, '', 4.6, -1.6, C.path, 0.3, 'right', 600),
  };
  fine(cap(comps.hid.g, 'no unit stands for a letter, a sound or a word: only the pattern carries information (p. 528)', 0, 0.36, C.muted, 0.17, 'center'));

  // ---- print: the letter string and its letter triples ------------------------------------------------------------
  const print = { word: makeLabel('', { size: 0.66, font: 'mono', weight: 600 }), triples: makeLabel('', { size: 0.34, font: 'mono', weight: 500, color: C.visual }) };
  print.word.position.set(0, 0.0, 0.01); print.triples.position.set(0, -0.68, 0.01); comps.print.g.add(print.word, print.triples);

  // ---- speech: ranked candidate pronunciations with their error scores -----------------------------------------
  const speech = { rows: [] };
  {
    const g = comps.speech.g, w = comps.speech.w;
    speech.head = cap(g, 'candidate · error score (lower fits better)', -w / 2 + 0.36, 1.42, C.muted, 0.26);
    for (let r = 0; r < NROWS; r++) {
      const y = 0.95 - r * 0.6, row = { y };
      row.name = makeLabel('', { size: 0.42, font: 'ipa', weight: 600, align: 'left' }); row.name.position.set(-w / 2 + 0.36, y, 0.01);
      row.track = new THREE.Mesh(leftGeo, flat('line', 0.5)); row.track.position.set(-1.35, y, 0.008); row.track.scale.set(2.6, 0.2, 1);
      row.bar = new THREE.Mesh(leftGeo, flat('path')); row.bar.position.set(-1.35, y, 0.012); row.bar.scale.set(0.001, 0.2, 1);
      row.val = makeLabel('', { size: 0.36, font: 'mono', weight: 500, color: C.muted, align: 'left' }); row.val.position.set(1.4, y, 0.01);
      row.like = makeLabel('', { size: 0.26, weight: 500, color: C.muted, align: 'right' }); row.like.position.set(w / 2 - 0.3, y, 0.01);
      g.add(row.name, row.track, row.bar, row.val, row.like); addHit(g, w - 0.4, 0.56, 0, y, { unit: { type: 'cand', rank: r } });
      speech.rows.push(row);
    }
    speech.out = makeLabel('', { size: 0.44, weight: 600, align: 'left' }); speech.out.position.set(-w / 2 + 0.36, -2.18, 0.01); g.add(speech.out);
  }
  // ---- decision: the orthographic error score against a criterion (p. 552) --------------------------------------
  const dec = {};
  {
    const g = comps.decide.g, W = 7.0, x0 = -W / 2;
    dec.x = e => x0 + Math.min(NBIN, Math.max(0, e)) / NBIN * W;
    dec.bars = new THREE.InstancedMesh(upGeo, new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false }), NBIN * 2);
    dec.bars.frustumCulled = false; dec.bars.renderOrder = 2.2; dec.bars.position.z = 0.012; g.add(dec.bars);
    for (const [y, t] of [[0.0, 'trained words'], [-1.02, 'nonwords']]) { const b = new THREE.Mesh(new THREE.PlaneGeometry(W, 0.02), flat('line')); b.position.set(0, y, 0.008); g.add(b); cap(g, t, W / 2, y + 0.62, C.muted, 0.26, 'right'); }
    for (const e of [0, 10, 20, 30, 40]) fine(cap(g, String(e), dec.x(e), -1.2, C.muted, 0.18, 'center'));
    dec.crit = new THREE.Mesh(new THREE.PlaneGeometry(0.05, 1.95), flat('ok')); dec.crit.position.set(0, -0.2, 0.02); dec.crit.renderOrder = 6; g.add(dec.crit);
    dec.critL = cap(g, '', 0, 0.9, C.ok, 0.24, 'center', 600);
    dec.mark = new THREE.Mesh(new THREE.PlaneGeometry(0.07, 1.95), flat('text')); dec.mark.position.set(0, -0.2, 0.024); dec.mark.renderOrder = 6.2; g.add(dec.mark);
    dec.out = makeLabel('', { size: 0.33, weight: 600, align: 'left' }); dec.out.position.set(x0 - 0.3, -1.6, 0.01); g.add(dec.out);
    addHit(g, W + 0.4, 2.1, 0, -0.2, { unit: { type: 'dist' } });
  }
  // ---- in the theory, not built (p. 526, 529, 561) ------------------------------------------------------------------
  const ghostText = (id, lines) => lines.forEach((t, i) => { const l = makeLabel(t, { size: 0.28, weight: 500, color: C.muted }); l.position.set(0, comps[id].h / 2 - 1.0 - i * 0.42, 0.01); comps[id].g.add(l); });
  ghostText('sem', ['reading via word meaning', 'part of the theory', 'not built']);
  ghostText('ctx', ['part of the theory', 'not built']);
  comps.artic.titleL.setScale(0.8); { const l = makeLabel('in the theory · not built', { size: 0.26, weight: 500, color: C.muted }); l.position.set(0, -0.35, 0.01); comps.artic.g.add(l); }
  const mini = [];
  function ghostLink(a, b, withHidden, key) {
    if (withHidden) {
      const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2, w = 2.0, h = 0.56;
      dashes(scene, [a, [mx - (b[0] > a[0] ? w / 2 : -w / 2) * 0.0, my + (a[1] > b[1] ? h / 2 : -h / 2)]], 'muted', 0.045, 0.03);
      dashes(scene, [[mx, my - (a[1] > b[1] ? h / 2 : -h / 2)], b], 'muted', 0.045, 0.03);
      dashes(scene, [[mx - w / 2, my + h / 2], [mx + w / 2, my + h / 2], [mx + w / 2, my - h / 2], [mx - w / 2, my - h / 2], [mx - w / 2, my + h / 2]], 'muted', 0.04, 0.03, 0.2, 0.14);
      const l = makeLabel('hidden units', { size: 0.24, weight: 500, color: C.muted }); l.position.set(mx, my, 0.04); scene.add(l);
      addHit(scene, w, h, mx, my, { ghost: key }, 0.2); mini.push(l);
    } else dashes(scene, [a, b], 'muted', 0.045, 0.03);
  }
  ghostLink([comps.sem.x + 0.6, comps.sem.top], [comps.orth.left + 1.0, comps.orth.bottom], true, 'semOrth');
  ghostLink([comps.sem.right, comps.sem.y - 0.9], [comps.phon.left, comps.phon.y - 0.4], true, 'semPhon');
  ghostLink([comps.ctx.right, comps.ctx.y], [comps.sem.left, comps.sem.y], false);
  // feedback from sound to the hidden units: in the theory, not implemented (p. 526)
  { const x = comps.phon.right + 0.7; dashes(scene, [[comps.phon.right, comps.phon.y + 1.2], [x, comps.phon.y + 1.2], [x, comps.hid.y], [comps.hid.right, comps.hid.y]], 'muted', 0.045, 0.03);
    addHit(scene, 0.9, comps.hid.y - comps.phon.y - 1.2, x, (comps.hid.y + comps.phon.y + 1.2) / 2, { ghost: 'phonHid' }, 0.2);
    const l1 = makeLabel('sound → hidden feedback', { size: 0.26, weight: 500, color: C.muted, align: 'left' }); l1.position.set(groups.path.x1 + 0.25, comps.hid.y - 0.55, 0.02); scene.add(l1);
    const l2 = makeLabel('in the theory · not built', { size: 0.26, weight: 500, color: C.muted, align: 'left' }); l2.position.set(groups.path.x1 + 0.25, comps.hid.y - 0.93, 0.02); scene.add(l2); }
  dashes(scene, [[comps.phon.right, comps.artic.y], [comps.artic.left, comps.artic.y]], 'muted', 0.045, 0.03);
  dashes(scene, [[comps.artic.right, comps.artic.y], [comps.speech.left, comps.artic.y]], 'muted', 0.045, 0.03);

  // ---- pathways ---------------------------------------------------------------------------------------------------
  const pipes = {}, chips = {};
  const PATHS = [
    // id, from [x, y], to [x, y], kind, colour, title, role, page
    ['PO', [0, comps.print.bottom], [0, comps.orth.top], 'exc', 'visual', 'Print → orthographic units', 'The string is cut into overlapping letter triples (with a mark for each end of the word). Every orthographic unit whose table contains one of the triples switches on. This coding is fixed, not learned.', 'p. 528'],
    ['OH', [-4.45, comps.orth.bottom], [-1.6, comps.hid.top], 'plain', 'path', 'Orthographic units → hidden units', 'Every orthographic unit is connected to every hidden unit by a learned weight, positive or negative. A hidden unit adds up the weights from the units that are on, plus its bias.', 'p. 527'],
    ['HO', [1.6, comps.hid.top], [4.45, comps.orth.bottom], 'plain', 'path', 'Hidden units → orthographic units (feedback)', 'The hidden units send learned weights back to the orthographic units and re-create the spelling pattern. How well they re-create it is the orthographic error score, the basis of lexical decision.', 'pp. 527, 552'],
    ['HP', [0, comps.hid.bottom], [0, comps.phon.top], 'plain', 'path', 'Hidden units → phonological units', 'Every hidden unit is connected to every phonological unit by a learned weight. This is the only way spelling reaches sound in the simulation.', 'p. 527'],
    ['PS', [comps.phon.right, comps.phon.y + 0.2], [comps.speech.left, comps.phon.y + 0.2], 'exc', 'ok', 'Phonological units → speech', 'The simulation stops at the phonological pattern. The paper scores that pattern against candidate pronunciations (the phonological error score) and reads speed and accuracy from the score.', 'pp. 529, 532'],
    ['OD', [comps.orth.right, comps.orth.y], [comps.decide.left, comps.orth.y], 'exc', 'ok', 'Orthographic units → decision', 'For lexical decision the paper compares the pattern the letters switched on with the pattern fed back from the hidden units: the orthographic error score.', 'p. 552'],
  ];
  for (const [id, a, b, kind, color, title, role, page] of PATHS) {
    const A = new THREE.Vector3(a[0], a[1], 0.03), B = new THREE.Vector3(b[0], b[1], 0.03), dx = B.x - A.x, dy = B.y - A.y, horiz = Math.abs(dx) > Math.abs(dy), k = 0.4 * Math.max(Math.abs(dx), Math.abs(dy));
    const p = new Pipe(scene, { kind, color, radius: 0.055 });
    p.setEnds(A, B, horiz ? new THREE.Vector3(Math.sign(dx) * k, 0, 0.3) : new THREE.Vector3(0, Math.sign(dy) * k, 0.3), horiz ? new THREE.Vector3(-Math.sign(dx) * k, 0, 0.3) : new THREE.Vector3(0, -Math.sign(dy) * k, 0.3));
    p.info = { title, role, page }; pipes[id] = p;
    addHit(scene, Math.abs(dx) + 0.7, Math.abs(dy) + 0.5, (A.x + B.x) / 2, (A.y + B.y) / 2, { pipe: id }, 0.2);
  }
  const chip = (id, text, x, y, align, color) => { const l = makeLabel(text, { size: 0.3, font: 'mono', weight: 600, color: C[color], align }); l.position.set(x, y, 0.45); scene.add(l); chips[id] = l; return l; };
  chip('PO', 'about 20 units per letter triple', 0.4, (comps.print.bottom + groups.input.y1) / 2 + 0.02, 'left', 'visual');
  chip('OH', '', groups.path.x0 - 0.25, comps.hid.y + 0.85, 'right', 'path');
  chip('HO', '', groups.path.x1 + 0.25, comps.hid.y + 0.85, 'left', 'path');
  chip('HP', '', groups.path.x0 - 0.25, (comps.hid.bottom + comps.phon.top) / 2, 'right', 'path');
  // the strongest learned connections on this run: one thin bar each (white = excites, violet = inhibits)
  const MAXL = 300, lines = { list: [], key: '' };
  lines.mesh = new THREE.InstancedMesh(leftGeo, new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false, opacity: 0.9 }), MAXL);
  lines.mesh.renderOrder = 1.5; lines.mesh.frustumCulled = false; lines.mesh.count = 0; lines.mesh.position.z = 0.02; scene.add(lines.mesh);

  scene.traverse(o => { if ((o.isMesh || o.isLine) && o.renderOrder === 0) o.renderOrder = 3; });

  // ---- per-run static setup ---------------------------------------------------------------------------------------
  let run = null, prev = null, targetBits = new Uint8Array(NP), prevMark = null, runId = 0, paintKey = '';
  function setRun(res, before, stats) {
    run = res; prev = before && before.ok && before.H === res.H && before.input !== res.input ? before : null; runId++; paintKey = '';
    const H = res.H, cols = H / HR;
    grids.hid.place(cols, 0, 0.15, H);
    print.word.setText(res.input.toUpperCase()); print.word.setScale(res.input.length > 9 ? 9 / res.input.length : 1);
    const tr = res.enc.triples.map(t => t.toUpperCase()).join('  '); print.triples.setText(tr); print.triples.setScale(1); const tw = print.triples.width(); print.triples.setScale(tw > 8.6 ? 8.6 / tw : 1);
    comps.print.badge.setText(`${res.enc.triples.length} letter triples`);
    comps.orth.badge.setText('400 units · each responds to many letter triples'); comps.hid.badge.setText(`${H} units`); comps.phon.badge.setText('460 units');
    chips.OH.setText(`${(NO * H).toLocaleString('en-US')} learned weights ↓`); chips.HO.setText(`↑ ${(NO * H).toLocaleString('en-US')} learned weights`); chips.HP.setText(`${(NP * H).toLocaleString('en-US')} learned weights ↓`);
    model.encodePhon((res.target || res.best).p, targetBits);
    prevMark = null; if (prev) { prevMark = new Uint8Array(H); for (let h = 0; h < H; h++) prevMark[h] = prev.hid[h] > 0.5 ? 1 : 0; }
    let shared = 0; if (prev) for (let h = 0; h < H; h++) if (prevMark[h] && res.hid[h] > 0.5) shared++;
    run.shared = prev ? { n: shared, with: prev.input, of: prev.hiddenOn } : null;
    // the strongest connections, as bars between the box edges at the units' columns
    lines.list = []; let n = 0;
    const add = (bundle, x1, y1, x2, y2, c, from, to, norm) => {
      if (n >= MAXL) return; const len = Math.hypot(x2 - x1, y2 - y1), mag = Math.min(1, Math.abs(c) / norm);
      P3.set(x1, y1, 0); Q4.setFromAxisAngle(ZAX, Math.atan2(y2 - y1, x2 - x1)); S3.set(len, 0.014 + 0.05 * mag, 1);
      lines.mesh.setMatrixAt(n, M4.compose(P3, Q4, S3)); lines.list.push({ bundle, x1, y1, x2, y2, c, from, to, mag }); n++;
    };
    const L = res.links, nrm = a => Math.max(1e-6, ...a.slice(0, 1).map(x => Math.abs(x.c)));
    for (const l of L.oh.slice(0, 70)) add('oh', grids.orthIn.world(l.a)[0], comps.orth.bottom, grids.hid.world(l.b)[0], comps.hid.top, l.c, l.a, l.b, nrm(L.oh));
    for (const l of L.ho.slice(0, 50)) add('ho', grids.hid.world(l.a)[0], comps.hid.top, grids.orthOut.world(l.b)[0], comps.orth.bottom, l.c, l.a, l.b, nrm(L.ho));
    for (const l of L.hp.slice(0, 90)) add('hp', grids.hid.world(l.a)[0], comps.hid.bottom, grids.phon.world(l.b)[0], comps.phon.top, l.c, l.a, l.b, nrm(L.hp));
    lines.mesh.count = n; lines.mesh.instanceMatrix.needsUpdate = true; lines.key = '';
    // candidate rows
    const maxErr = Math.max(20, ...res.candidates.slice(0, NROWS).map(c => c.err));
    speech.rows.forEach((row, r) => {
      const c = res.candidates[r]; row.c = c || null;
      for (const o of [row.name, row.track, row.bar, row.val, row.like]) o.visible = !!c; if (!c) return;
      row.name.setText(say(c.p)); row.name.setScale(1); const nw = row.name.width(); row.name.setScale(nw > 2.8 ? 2.8 / nw : 1);
      row.len = 2.6 * Math.min(1, c.err / maxErr); row.val.setText(num(c.err, 1));
      row.like.setScale(1).setText(c.trained ? 'trained' : c.like && c.like.length ? `as in ${c.like[0].toUpperCase()}` : ''); if (row.like.width() > 2.0) row.like.setScale(2.0 / row.like.width());
    });
    // lexical decision: where trained words and nonwords fall for this network (computed by the engine, tools/pack.js)
    const hs = stats ? [stats.words, stats.nonwords] : [[], []];
    for (let k = 0; k < 2; k++) {
      const mx = Math.max(1, ...hs[k]);
      for (let b = 0; b < NBIN; b++) {
        P3.set(dec.x(b) + 0.01, k === 0 ? 0.01 : -1.01, 0); Q4.identity(); S3.set(6.0 / NBIN - 0.02, Math.max(0.0001, 0.55 * (hs[k][b] || 0) / mx), 1);
        dec.bars.setMatrixAt(k * NBIN + b, M4.compose(P3, Q4, S3)); dec.bars.setColorAt(k * NBIN + b, k === 0 ? TMP.copy(cBg).lerp(cVisual, 0.55) : TMP.copy(cBg).lerp(cMuted, 0.7));
      }
    }
    dec.bars.instanceMatrix.needsUpdate = true; if (dec.bars.instanceColor) dec.bars.instanceColor.needsUpdate = true;
    dec.crit.position.x = dec.x(res.decision.criterion); dec.critL.position.x = dec.x(res.decision.criterion); dec.critL.setText(`criterion ${num(res.decision.criterion, 1)}`);
    dec.mark.position.x = dec.x(res.orthError);
  }

  // ---- per-frame update -------------------------------------------------------------------------------------------
  let selected = null, hovered = null, lodOn = null, selUnit = null;
  function update(view, dt) {
    if (!run) return;
    const { t, time } = view, res = run, name = res.task === 'name';
    const a1 = smoothstep(0, 0.6, t), a2 = smoothstep(1.15, 2, t), a3 = smoothstep(2.3, 3, t), a4 = smoothstep(3.3, 4, t), a5 = smoothstep(4, 5, t), a6 = smoothstep(5, 5.6, t);
    print.word.setOpacity(0.25 + 0.75 * a1); print.triples.setOpacity(smoothstep(0.3, 1, t));
    // unit grids (repainted only when something they show has changed)
    const su = view.selUnit, q = x => Math.round(x * 40), key = `${runId}|${q(a2)}|${q(a3)}|${q(a4)}|${su ? su.type + su.id : ''}`;
    if (key !== paintKey) {
      paintKey = key; const sel = ty => (su && su.type === ty ? su.id : -1);
      grids.orthIn.paint(res.orthIn, a2, null, 0, sel('orthIn'));
      grids.orthOut.paint(res.orthOut, a4, a2 > 0.5 ? res.orthIn : null, 0.5, sel('orthOut'));
      grids.hid.paint(res.hid, a3, prevMark, 0.5, sel('hid'));
      grids.phon.paint(res.phon, a4, a4 > 0.02 ? targetBits : null, 0.5, sel('phon'));
    }
    caps.orthInN.setText(a2 > 0.5 ? `${res.enc.idx.length} of 400 on` : ''); caps.orthOutN.setText(a4 > 0.9 ? `error score ${num(res.orthError)}` : '');
    caps.hid.setText(a3 > 0.5 ? (res.shared ? `outlined: ${res.shared.with.toUpperCase()}’s active units · ${res.shared.n} shared` : res.off.length ? `${res.off.length} unit${res.off.length > 1 ? 's' : ''} switched off` : 'filled = active on this run') : '');
    caps.hidN.setText(a3 > 0.5 ? `${res.hiddenOn} strongly active` : '');
    { const room = 9.0 - caps.hidN.width(); caps.hid.setScale(1); if (caps.hid.width() > room) caps.hid.setScale(room / caps.hid.width()); }
    caps.phon.setText(a4 > 0.5 ? `outlined: ${res.target ? 'trained' : 'best fit'} ${say((res.target || res.best).p)}` : '');
    caps.phonN.setText(a5 > 0.5 ? `error score ${num(res.phonError)}` : '');
    // learned connections
    const lk = `${runId}|${q(a3)}|${q(a4)}|${view.hotLine || ''}`;
    if (lk !== lines.key) {
      lines.key = lk;
      lines.list.forEach((l, i) => {
        const on = l.bundle === 'oh' ? smoothstep(2, 2.6, t) * (1 - 0.55 * a4) : a4 > 0 ? smoothstep(3, 3.6, t) : 0;
        lines.mesh.setColorAt(i, TMP.copy(cBg).lerp(l.c > 0 ? cText : cInh, on * (0.18 + 0.72 * l.mag)));
      });
      if (lines.mesh.instanceColor) lines.mesh.instanceColor.needsUpdate = true;
    }
    // pathways: one pulse per pathway, during the stage in which it carries the signal
    const pulse = (id, k, sig, dim = 1) => { const f = t - k; pipes[id].update(t >= k ? sig : 0, f >= 0 && f <= 1 ? f : -1, 1, 0, time, { dim }); };
    pulse('PO', 1, 1); pulse('OH', 2, Math.min(1, 0.4 + res.hiddenOn / 40)); pulse('HO', 3, 0.8); pulse('HP', 3, 0.9);
    pulse('PS', 4, 1, name ? 1 : 0.45); pulse('OD', 4, 1, name ? 0.45 : 1);
    // speech
    speech.rows.forEach((row, r) => {
      if (!row.c) return; const best = row.c === res.best, said = best && name && a6 > 0.5;
      row.bar.scale.x = Math.max(0.001, row.len * a5); row.bar.material.color.copy(said ? cOk : best ? TMP.copy(cPath).lerp(WHITE, 0.25) : TMP.copy(cPath).lerp(cBg, 0.35));
      row.name.setOpacity(a5); row.val.setOpacity(a5 > 0.6 ? 1 : 0); row.like.setOpacity(a5 > 0.6 ? 1 : 0); row.track.material.opacity = 0.5 * a5;
      row.name.setColor(said ? cOk : best ? cText : cMuted); row.val.setColor(said ? cOk : best ? cText : cMuted);
    });
    speech.head.setOpacity(a5);
    const wrong = res.correct === false;
    speech.out.setText(a6 > 0.5 ? (name ? `named ${say(res.said)}${wrong ? ' · an error' : ''} · about ${Math.round(res.latency)} ms` : 'not asked to read aloud') : a5 > 0.5 ? 'best fit so far …' : '');
    speech.out.setColor(a6 > 0.5 && name ? cOk : cMuted);
    // decision
    const d = res.decision;
    dec.mark.material.opacity = a5; 
    dec.out.setScale(1).setText(a5 < 0.5 ? '' : `${num(res.orthError, 1)} is ${d.word ? 'below' : 'above'} the criterion` + (a6 > 0.5 ? (name ? ` (“${d.word ? 'word' : 'not a word'}”)` : ` → ${d.word ? 'WORD' : 'NOT A WORD'}`) : ''));
    if (dec.out.width() > 7.6) dec.out.setScale(7.6 / dec.out.width());
    dec.out.setColor(!name && a6 > 0.5 ? cOk : cMuted);
    // box borders: lit when the component has just been computed, when hovered, when selected
    const lit = { print: a1, orth: Math.max(a2, 0), hid: a3, phon: a4, speech: name ? a6 : a5 * 0.5, decide: name ? a5 * 0.5 : a6 };
    for (const id in comps) {
      const cm = comps[id]; if (cm.ghost) continue;
      cm.hov = damp(cm.hov || 0, hovered === id ? 1 : 0, dt, 0.08);
      cm.box.setStroke(TMP.copy(cLine).lerp(cm.colorC, Math.min(1, (lit[id] || 0) * 0.85)).lerp(WHITE, Math.min(0.85, (selected === id ? 0.45 : 0) + cm.hov * 0.35)));
    }
    const ppu = vp.pixelsPerUnit(), want = lodOn === null ? ppu > 52 : lodOn ? ppu > 48 : ppu > 52;
    if (want !== lodOn) { lodOn = want; for (const l of detail) l.visible = want; }
    vp.tick(dt);
  }

  // ---- camera, picking ----------------------------------------------------------------------------------------------
  function bounds(id) {
    if (id && comps[id]) { const c = comps[id]; return [c.left - 0.8, c.right + 0.8, c.bottom - 0.8, c.top + 0.8]; }
    let b = [1e9, -1e9, 1e9, -1e9];
    for (const c of Object.values(comps)) b = [Math.min(b[0], c.left), Math.max(b[1], c.right), Math.min(b[2], c.bottom), Math.max(b[3], c.top)];
    for (const G of Object.values(groups)) b = [Math.min(b[0], G.x0), Math.max(b[1], G.x1), Math.min(b[2], G.y0), Math.max(b[3], G.y1)];
    return [b[0] - 0.4, b[1] + 0.4, b[2] - 0.4, b[3] + 0.4];
  }
  function focus(id, instant = false) { selected = id || null; vp.frame(bounds(id), instant); }
  function pick(clientX, clientY) {
    const hs = vp.pick(clientX, clientY, hits), find = k => { const h = hs.find(x => x.object.userData[k]); return h ? h.object.userData[k] : null; };
    const res = { unit: find('unit'), pipe: find('pipe'), component: find('component'), group: find('group'), ghost: find('ghost'), conn: null };
    const wp = vp.worldAt(clientX, clientY), gk = find('grid');
    if (gk && wp && run) { const i = grids[gk].at(wp.x, wp.y); if (i >= 0) res.unit = { type: gk, id: i }; }
    if (!res.unit && wp && run && lines.list.length && (wp.y < comps.orth.bottom && wp.y > comps.hid.top || wp.y < comps.hid.bottom && wp.y > comps.phon.top)) {
      let best = null, bd = 0.09;
      for (const l of lines.list) {
        const dx = l.x2 - l.x1, dy = l.y2 - l.y1, k = Math.min(1, Math.max(0, ((wp.x - l.x1) * dx + (wp.y - l.y1) * dy) / (dx * dx + dy * dy)));
        const d = Math.hypot(wp.x - (l.x1 + k * dx), wp.y - (l.y1 + k * dy)); if (d < bd) { bd = d; best = l; }
      }
      res.conn = best;
    }
    return res;
  }
  function resolve(u) { if (!u) return null; if (u.type === 'cand') { const c = speech.rows[u.rank].c; return c ? { type: 'cand', c } : null; } return { ...u }; }
  return { renderer: vp.renderer, scene, camera: vp.camera, controls: vp.controls, comps, pipes, grids, setRun, update, render: vp.render, resize: vp.resize, focus, pick, resolve, isFlying: vp.isFlying,
    getSelected: () => selected, setHover: id => { hovered = id; }, repaint: () => { paintKey = ''; } };
}
