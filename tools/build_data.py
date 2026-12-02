#!/usr/bin/env python3
"""Build src/data.js for the SM89 lab from the authors' files (docs/SPEC.md, "Data").

Source: David Plaut's public archive of the networks of Plaut, McClelland, Seidenberg & Patterson (1996),
https://www.cnbc.cmu.edu/~plaut/xerion/xerion-3.1-nets-share.tar.gz, unpacked into data/plaut-xerion/share/.
It holds the training list of Seidenberg & McClelland (1989) as those authors kept it in 1994-96:

  SM.list      2,998 lines: experiment tag, spelling, pronunciation, presentation probability
               (= ln(Kucera-Francis frequency + 2) / 12, the 1989 paper's formula, p. 530)
  SM-orig.ex   the same 2,998 words in the 1989 coding: 400 orthographic and 460 phonological units each
  *.list       the word and nonword lists of the experiments the papers simulate

What this script works out, and checks:
  1. the 460 phonological units, rebuilt from Rumelhart & McClelland (1986, Table 5 and pp. 14-15 of the
     technical-report version): checked against the 460 columns of SM-orig.ex;
  2. the 400 orthographic units' letter tables (10 first, 10 middle, 10 last letters each; 1989 paper, p. 528):
     the paper's tables were random and were never published, so they are recovered from SM-orig.ex by
     constraint propagation. (The data show that 10 symbols were drawn from 26 letters + the word-boundary
     symbol for every table, and a boundary drawn for the middle table was dropped: middle tables have 9 or
     10 letters.) Entries the 2,998 words do not pin down are filled in at random (fixed seed) so
     that every training word still gets exactly the authors' pattern; those entries are marked as guesses.

Run from the project folder:  python3 -I tools/build_data.py
"""
import collections, json, pathlib, random, re, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SHARE = ROOT / "data" / "plaut-xerion" / "share"
SEED = 1989

# ---------------------------------------------------------------- the training list
def read_list(name):
    rows = []
    for line in (SHARE / name).read_text().splitlines():
        f = line.rstrip().split("\t")
        if len(f) < 4 or not f[1]:
            continue
        rows.append((f[0].strip(), f[1].strip(), f[2].strip(), float(f[3])))
    return rows

# the lists write "ch" as tS and "j" as dZ; inside the lab every phoneme is one character (C and J)
def one_char(p):
    return p.replace("tS", "C").replace("dZ", "J")

words = [(t, w, one_char(p), f) for t, w, p, f in read_list("SM.list")]
assert len(words) == 2998, len(words)

ex = [e for e in (SHARE / "SM-orig.ex").read_text().split(";") if e.strip()]
assert len(ex) == len(words)
ORTH, PHON = [], []
for e in ex:
    a, b = e.split(",")
    o, p = re.findall(r"\d", a), re.findall(r"\d", b)
    assert len(o) == 400 and len(p) == 460
    ORTH.append(frozenset(i for i, v in enumerate(o) if v == "1"))
    PHON.append(frozenset(i for i, v in enumerate(p) if v == "1"))

# ---------------------------------------------------------------- 1. phonological units
# Rumelhart & McClelland (1986), Table 5: each phoneme has one value on each of four dimensions.
# dimension 1: 0 interrupted consonant, 1 continuous consonant, 2 vowel
# dimension 2: 0 stop / fricative / high, 1 nasal / liquid-semivowel / low
# dimension 3: 0 front, 1 middle, 2 back
# dimension 4: 0 voiced / long, 1 unvoiced / short
FEATURES = {}
def put(symbols, d1, d2, d3, d4):
    for s in symbols:
        FEATURES[s] = (d1, d2, d3, d4)
put("b", 0, 0, 0, 0); put("p", 0, 0, 0, 1); put("d", 0, 0, 1, 0); put("t", 0, 0, 1, 1); put("g", 0, 0, 2, 0); put("k", 0, 0, 2, 1)
put("m", 0, 1, 0, 0); put("n", 0, 1, 1, 0); put("N", 0, 1, 2, 0)
put("vD", 1, 0, 0, 0); put("fT", 1, 0, 0, 1); put("z", 1, 0, 1, 0); put("s", 1, 0, 1, 1); put("ZJ", 1, 0, 2, 0); put("SC", 1, 0, 2, 1)
put("wl", 1, 1, 0, 0); put("r", 1, 1, 1, 0); put("y", 1, 1, 2, 0); put("h", 1, 1, 2, 1)
put("E", 2, 0, 0, 0); put("i", 2, 0, 0, 1); put("O", 2, 0, 1, 0); put("^", 2, 0, 1, 1); put("U", 2, 0, 2, 0); put("u", 2, 0, 2, 1)
put("A", 2, 1, 0, 0); put("e", 2, 1, 0, 1); put("I", 2, 1, 1, 0); put("@", 2, 1, 1, 1); put("W", 2, 1, 2, 0); put("ao", 2, 1, 2, 1)
# Not in Table 5: the vowel of BOY (Y in the lists). SM-orig.ex codes it exactly like the vowel of BITE (checked below).
put("Y", 2, 1, 1, 0)
OFF = [0, 3, 5, 8]; BOUNDARY = 10
dim_of = lambda f: max(k for k in range(4) if OFF[k] <= f)
def fset(ph):
    return {BOUNDARY} if ph == "_" else {OFF[k] + v for k, v in enumerate(FEATURES[ph])}
# the 460 units (R&M 1986, p. 15): for each feature of the central phoneme, the 26 pairs of context features
# on the same dimension, plus 10 with a word boundary before and 10 with a word boundary after
PUNITS = []
for c in range(10):
    for f1 in range(10):
        for f3 in range(10):
            if dim_of(f1) == dim_of(f3):
                PUNITS.append((f1, c, f3))
    for f3 in range(10):
        PUNITS.append((BOUNDARY, c, f3))
    for f1 in range(10):
        PUNITS.append((f1, c, BOUNDARY))
assert len(PUNITS) == 460
def encode_phon(p):
    s = "_" + p + "_"; on = set()
    for i in range(1, len(s) - 1):
        a, b, c = fset(s[i - 1]), fset(s[i]), fset(s[i + 1])
        for j, (f1, f2, f3) in enumerate(PUNITS):
            if f1 in a and f2 in b and f3 in c:
                on.add(j)
    return frozenset(on)

mine = [encode_phon(p) for _, _, p, _ in words]
N = len(words)
col = lambda sets, j: frozenset(w for w in range(N) if j in sets[w])
mine_cols = collections.Counter(col(mine, j) for j in range(460))
data_cols = collections.Counter(col(PHON, j) for j in range(460))
same = sum((mine_cols & data_cols).values())
exact_words = sum(len(mine[w]) == len(PHON[w]) for w in range(N))
print(f"phonology: {same} of 460 unit columns identical to the authors' (as a multiset); "
      f"{exact_words} of {N} words have the same number of active units")
unmatched_d = list((data_cols - mine_cols).elements()); unmatched_m = list((mine_cols - data_cols).elements())
for d in unmatched_d:
    best = min(unmatched_m, key=lambda m: len(m ^ d))
    diff = sorted(words[w][1] for w in (best ^ d))
    print(f"   an authors' unit differs from the nearest rebuilt unit on {len(diff)} words: {diff[:12]}")
PHON_REPORT = {"identical": same, "words_same_count": exact_words}

# ---------------------------------------------------------------- 2. orthographic units
A0 = "_abcdefghijklmnopqrstuvwxyz"; A1 = "abcdefghijklmnopqrstuvwxyz"; ALPHA = [A0, A1, A0]
triples = [sorted(set(("_" + w + "_")[i:i + 3] for i in range(len(w)))) for _, w, _, _ in words]

MIN = [10, 9, 10]      # a middle table has 9 letters when the boundary symbol was drawn for it and dropped
def propagate(S, on, off_triples):
    """S: dict (pos, letter) -> True/False. Returns False on contradiction."""
    val = lambda k, c: S.get((k, c))
    changed = True
    while changed:
        changed = False
        for k in range(3):                              # a full table excludes everything else
            ins = [c for c in ALPHA[k] if val(k, c)]
            if len(ins) > 10: return False
            und = [c for c in ALPHA[k] if val(k, c) is None]
            if len(ins) == 10 and und:
                for c in und: S[(k, c)] = False
                changed = True
            elif len(ins) + len(und) < MIN[k]: return False
            elif len(ins) + len(und) == MIN[k] and und:
                for c in und: S[(k, c)] = True
                changed = True
        for t in off_triples:
            v = [val(k, t[k]) for k in range(3)]
            if False in v: continue
            n = v.count(True)
            if n == 3: return False
            if n == 2:
                k = v.index(None); S[(k, t[k])] = False; changed = True
        for ts in on:
            cand = [t for t in ts if t not in off_triples and all(val(k, t[k]) is not False for k in range(3))]
            if not cand: return False
            if any(all(val(k, t[k]) for k in range(3)) for t in cand): continue
            for k in range(3):
                cs = set(t[k] for t in cand)
                if len(cs) == 1:
                    c = cs.pop()
                    if val(k, c) is None: S[(k, c)] = True; changed = True
    return True

def complete(S0, on, off_triples, rng):
    """Fill the undecided entries so every table has 10 letters and all words keep their pattern."""
    for attempt in range(400):
        S = dict(S0)
        order = [(k, c) for k in range(3) for c in ALPHA[k] if S.get((k, c)) is None]
        rng.shuffle(order)
        # first make sure every 'on' word is explained
        ok = True
        for ts in on:
            if any(all(S.get((k, t[k])) for k in range(3)) for t in ts): continue
            cand = [t for t in ts if t not in off_triples and all(S.get((k, t[k])) is not False for k in range(3))]
            rng.shuffle(cand); done = False
            for t in cand:
                T = dict(S)
                for k in range(3): T[(k, t[k])] = True
                if propagate(T, on, off_triples): S = T; done = True; break
            if not done: ok = False; break
        if not ok: continue
        want = [10, 10 if rng.random() < 17 / 27 else 9, 10]      # P(no boundary among 10 of 27 symbols) = 17/27
        for (k, c) in order:
            if S.get((k, c)) is not None: continue
            if sum(1 for x in ALPHA[k] if S.get((k, x))) >= want[k]: S[(k, c)] = False; continue
            T = dict(S); T[(k, c)] = True
            if propagate(T, on, off_triples): S = T
            else:
                S[(k, c)] = False
                if not propagate(S, on, off_triples): ok = False; break
        if ok and propagate(S, on, off_triples) and all(MIN[k] <= sum(1 for c in ALPHA[k] if S.get((k, c))) <= 10 for k in range(3)) and all(S.get((k, c)) is not None for k in range(3) for c in ALPHA[k]):
            return S
    return None

rng = random.Random(SEED)
TABLES, stats = [], collections.Counter()
for u in range(400):
    on = [triples[w] for w in range(N) if u in ORTH[w]]
    off_triples = set(t for w in range(N) if u not in ORTH[w] for t in triples[w])
    S = {}
    assert propagate(S, on, off_triples), f"unit {u}: the 10/10/10 scheme does not fit"
    forced = dict(S)
    full = complete(S, on, off_triples, rng)
    assert full is not None, f"unit {u}: no completion found"
    rows = []
    for k in range(3):
        row = ""
        for c in A0:                                   # 27 columns; '_' is never in the middle table
            if c not in ALPHA[k]: row += "0"; continue
            f, v = forced.get((k, c)), full[(k, c)]
            row += ("1" if v else "0") if f is not None else ("g" if v else "x")
            stats["certain" if f is not None else "guessed"] += 1
            if v: stats["in_certain" if f is not None else "in_guessed"] += 1
        rows.append(row)
    TABLES.append(rows)

def encode_orth(w):
    on = set()
    for t in set(("_" + w + "_")[i:i + 3] for i in range(len(w))):
        for u, rows in enumerate(TABLES):
            if all(rows[k][A0.index(t[k])] in "1g" for k in range(3)):
                on.add(u)
    return frozenset(on)
bad = [words[w][1] for w in range(N) if encode_orth(words[w][1]) != ORTH[w]]
assert not bad, f"{len(bad)} training words not reproduced: {bad[:10]}"
total_in = stats['in_certain'] + stats['in_guessed']
print(f"orthography: all {N} training words reproduce the authors' 400-unit patterns exactly; "
      f"{stats['in_certain']} of {total_in} table entries are pinned down by the data, {stats['in_guessed']} are filled in")
mean_on = sum(len(o) for o in ORTH) / N

# ---------------------------------------------------------------- 3. benchmark lists
def tagged(name, conv=None):
    out = collections.OrderedDict()
    for t, w, p, f in read_list(name):
        out.setdefault(t, []).append([w, one_char(p)])
    return out
tm = tagged("tarabanALL.list"); gl = tagged("glushkoNW.list"); bn = tagged("besnerNW.list")
LISTS = {
    # Taraban & McClelland (1987), Experiment 1: the stimuli of the paper's Figures 3, 4, 7, 12-14, 16, 21
    "tm_hf_exc": tm["HFE"] + tm["HFEEXPT"], "tm_hf_reg": tm["HEC"], "tm_lf_exc": tm["LFE"] + tm["LFEEXPT"], "tm_lf_reg": tm["LEC"],
    "tm_hf_ri": tm["HRI"], "tm_hf_ric": tm["HFRIC"], "tm_lf_ri": tm["LFRI"], "tm_lf_ric": tm["LRIC"] + tm["LRICCON"],
    "tm_hf_amb": tm["HFAMB"], "tm_lf_amb": tm["LFAMB"],
    # Glushko (1979) nonwords: from regular words (GPR) and from exception words (GPE), with regular pronunciations
    "glushko_reg": gl["GPR"], "glushko_exc": gl["GPE"],
    # McCann & Besner (1987) nonwords: pseudohomophones (sound like a word) and their controls. Not used in the 1989
    # paper; here they only widen the pool of pronounceable nonwords for the lexical-decision view (D12).
    "nw_ctrl": bn["ctrl"], "nw_ph": bn["ph"],
}
inlist = {w for _, w, _, _ in words}
for k, v in LISTS.items():
    if k.startswith("tm_"):
        assert all(w in inlist for w, _ in v), k
print("lists:", {k: len(v) for k, v in LISTS.items()})

# ---------------------------------------------------------------- write
data = {
    "source": "Plaut's archive of the PMSP96 networks (xerion-3.1-nets-share): SM.list, SM-orig.ex, tarabanALL.list, glushkoNW.list, besnerNW.list",
    "words": "\n".join(f"{t}\t{w}\t{p}\t{f:.7g}" for t, w, p, f in words),
    "features": {k: list(v) for k, v in FEATURES.items()},
    "orthTables": [r for rows in TABLES for r in rows],        # 3 rows of 27 per unit: 1/0 certain, g/x filled in
    "lists": LISTS,
    "report": {"phonUnitsIdentical": PHON_REPORT["identical"], "tableEntriesCertain": stats["in_certain"], "tableEntriesGuessed": stats["in_guessed"],
               "meanOrthOn": round(mean_on, 1), "meanPhonOn": round(sum(len(p) for p in PHON) / N, 1)},
}
(ROOT / "src" / "data.js").write_text("// Generated by tools/build_data.py from the authors' files. Do not edit.\nexport const SM_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")
print("wrote src/data.js", (ROOT / "src" / "data.js").stat().st_size // 1024, "KB")
