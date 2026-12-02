# SM89 Reading Lab: specification

Source: Seidenberg, M. S., & McClelland, J. L. (1989). A distributed, developmental model of word recognition and
naming. *Psychological Review, 96*(4), 523–568. Every page number below is a journal page of that paper unless it
names another source. "R&M" is Rumelhart & McClelland (1986), *On learning the past tenses of English verbs*
(the chapter the paper points to for its phonological units, p. 528).

## Model sheet

| Field | Value |
|---|---|
| Label | SM89 (`Reading/Models/SM89.md`) |
| Full citation | Seidenberg & McClelland (1989), *Psychological Review, 96*(4), 523–568 |
| Version in scope; out of scope | The network the paper implements: 400 orthographic → 200 hidden → 460 phonological units, with feedback from the hidden to the orthographic units (pp. 526–527). Out of scope: PMSP96 and every later triangle model (their own labs), the 1990 reply to Besner et al., Patterson et al.'s (1989) lesion study, and other groups' re-implementations. |
| Simulations / variants built; default | Default: 200 hidden units, 250 epochs (pp. 530–532). Variants: 100 hidden units trained for 500 epochs, the paper's account of poor readers (pp. 547–548); the network at saved points in training (0, 10, 20, 30, 50, 100, 150, 250 epochs; pp. 534–535, 546–547); single hidden units switched off (p. 543). Not built: the 400-unit run (footnote 10, p. 548), the square-root-frequency replication (pp. 562–563) and the priming runs that keep training on TINT's neighbours (pp. 540–541). See D13. |
| Tasks and buttons | Naming: **Read aloud**. Lexical decision: **Word or not?** |
| Classification | Reading aloud and lexical decision. Letters → phonological features (and letters → letters, by feedback). Distributed, position-free ("coarse-coded") patterns at every level (p. 528). Knowledge is learned by back-propagation (pp. 527–528). **One feedforward sweep with no time course** (p. 527). Response measure: an error score, which the paper relates to latency (pp. 529, 532). One pathway built. |
| Central claims | C1. One mechanism, with no lexicon and no pronunciation rules, pronounces regular words, exception words and nonwords (pp. 523, 525, 548–549). C2. What it knows is stored in connection weights learned from the spellings and sounds of a vocabulary, so output is graded by a word's frequency and by the consistency of its neighbours (pp. 525, 533–537). C3. The same network accounts for learning to read and for poor reading: effects of regularity shrink with training, and stay with too few hidden units (pp. 546–548). C4. Lexical decision needs no word entries: it is a judgement of how familiar the spelling pattern is, read from the orthographic error score (pp. 549–553). |
| Groups | Shared input: the orthographic units (pp. 526–528). Orthography → phonology pathway: hidden units and phonological units (pp. 526–527). Response: the error scores and what is read from them (pp. 529, 532, 552). |
| In the theory, not built | Meaning (semantic) units, context units and the hidden units that link them to spelling and sound (p. 526); feedback from the phonological units to the hidden units (p. 526); the system that turns the phonological pattern into an articulatory-motor program, and its execution (pp. 529, 561). |
| Main stage | The network itself: which orthographic units a string switches on, the hidden pattern, the phonological pattern and the fed-back spelling pattern, the strongest learned connections on this run, and the ranked candidate pronunciations with their error scores. |
| Learning view | Yes: C3 is about the course of learning. |
| Data source | The authors' own files, from David Plaut's archive of the PMSP96 networks: the word list with pronunciations and presentation probabilities, and every word already coded in SM89's 400 + 460 units. |
| Trained weights | Trained here with the paper's procedure (the authors' weights were never released). Labelled in the app. |
| Example chips | Regular, exception, regular inconsistent, low- and high-frequency pairs, a homograph, nonwords made from regular and from exception words, a strange word, and words this network gets wrong. Checked with the engine (§ Example chips). |
| New hues, channels, names | Blue `#5c7cfa` for the "Orthography → phonology pathway" (chosen by the user, U1). New channel: an outline on a unit marks the pattern the output is compared with. Names: Orthographic units, Hidden units, Phonological units (the paper's terms), Semantic system (series name; the paper says "meaning"), Context, Speech, Decision. |
| Project | Folder `Comps/Comps/sm89-visualizer`; repository `sm89-reading-lab` (U2); preview port 8767; debug handle `__sm89`. |

## 1. Classification

| Question | Answer | Page |
|---|---|---|
| Tasks | Naming (reading aloud) and lexical decision | 523, 529 |
| Input and output | A letter string → a pattern over 460 phonological units; by feedback, also a pattern over the 400 orthographic units | 527 |
| Representations | Distributed and position-free: each unit responds to many letter triples or to one triple of phonetic features; no unit stands for a letter, phoneme or word | 528 |
| Knowledge | Learned: back-propagation on 2,897 words | 527–531 |
| Processing | One deterministic sweep: hidden units, then both outputs. The theory is interactive and noisy; the simulation is not, "for simplicity" | 527 |
| Time | None. Phonological activations "are computed in a single step" and stand for the asymptote of a cascaded process | 529 |
| Response measure | Phonological error score (naming); orthographic error score against a criterion (lexical decision). Latency ≈ 10 × error score + a constant of 500–600 ms in most simulations | 529, 532, 552 |
| Pathways | One built: orthography → hidden → phonology. Pathways through meaning are in the theory only | 526 |

## 2. Architecture

| Component | Units | Connects to | Kind | Page |
|---|---|---|---|---|
| Orthographic units | 400; each has a table of 10 first, 10 middle and 10 last characters (letters or the word-boundary sign, which never occurs in the middle) and is on when the string contains one of its 1,000 triples. A triple switches on about 20 units | every hidden unit | learned signed weights | 527–528 |
| Hidden units | 200 (100 in the variant); no assigned meaning | every phonological unit; every orthographic unit (feedback) | learned signed weights | 527, 530 |
| Phonological units | 460; each stands for a triple of phonetic features (the feature before, a feature of the phoneme, the feature after), as in R&M; a phoneme triple switches on 16 units | (output) | | 528 |
| Biases | one per hidden, phonological and orthographic unit | | learned | 527 |
| Not built | meaning and context units and their hidden units; phonological → hidden feedback; articulation | | | 526, 529, 561 |

The paper's diagram of the whole framework has orthography and phonology at the bottom and meaning and context
above them; the implemented part is drawn bottom-up as well (pp. 526–527). The lab draws it top to bottom
(series rule).

## 3. Equations

- Net input to a unit: `net_i = Σ_j w_ij · a_j + bias_i` (p. 527).
- Activation: the logistic function, `a_i = 1 / (1 + e^(−net_i))` (p. 527).
- Sweep: orthographic pattern → hidden units → phonological units and fed-back orthographic units (p. 527).
- Error on one word: `E = Σ (t − a)²` over the phonological and the orthographic units (p. 528).
- Learning: `Δw_ij = −ε · ∂E/∂w_ij`, computed by back-propagation, plus `α` times the previous change of that weight (momentum; p. 528 and footnote 1).
- Presentation probability of a word in an epoch: `p = K · log(frequency + 2)` (p. 530).
- Phonological error score: sum of squared differences between the computed phonological activations and a target pattern (p. 529). Orthographic error score: the same between the fed-back orthographic pattern and the input pattern (pp. 529, 552).
- Naming latency ≈ `10 × phonological error score + 500 to 600 ms`; the constant changes from experiment to experiment (p. 532).
- Lexical decision: "word" if the orthographic error score is below a criterion the reader sets from experience; otherwise "nonword" (p. 552). When the word and nonword scores overlap too much, readers are said to consult the phonological output as well (pp. 552–553); the paper gives no rule for that, so the lab shows both scores and applies only the criterion.

## 4. Parameters

| Parameter | Value | Page |
|---|---|---|
| Orthographic units | 400 | 527 |
| Table size per orthographic unit | 10 first × 10 middle × 10 last | 528 |
| Hidden units | 200 (100 in the poor-reader run; 400 tried) | 530, 547, 548 |
| Phonological units | 460, 16 per phoneme triple | 528 |
| Learning rate ε | 0.05 | 530 |
| Momentum α | 0.9 | 530 |
| Targets | 0.9 for on, 0.1 for off | 530 |
| Initial weights and biases | random, between ±0.5 | 527 |
| Training set | 2,897 words (13 homographs entered twice) | 530 |
| K | set so THE has p ≈ .93; a word of frequency 1 has ≈ .09; frequency 0, .057 | 530 |
| Epochs | 250 (about 150,000 trials); 500 in the hidden-unit comparison | 530, 547 |
| Latency | 10 × error + 500–600 ms | 532 |

The paper names four free parameters: the number of orthographic units, the table size, the learning rate and
the number of hidden units (p. 530).

## 5. Coding

- **Orthography** (pp. 528–529). MAKE is `_MA, MAK, AKE, KE_`. A unit is on if any of the string's triples is in its tables. Any letter string can be coded.
- **Phonology** (p. 528; R&M). Each phoneme is a value on four dimensions (interrupted / continuous consonant / vowel; stop or high / nasal or low; front / middle / back; voiced or long / unvoiced or short). A unit is a triple (feature of the phoneme before, feature of the phoneme, feature of the phoneme after), where the two outer features come from the same dimension, or one of them is the word boundary: 460 units. In the authors' coded patterns some phonemes have identical features, so the coding cannot tell them apart: v/ð, f/θ, ʒ/dʒ, ʃ/tʃ, w/l, and the vowel pairs listed in D4. The paper says only that the representations have "saturation and ambiguity limits" (p. 528); the lab shows such ties as ties.
- **Reading a response off the output** (p. 532). The paper does not decode the output. It compares the output with the correct code and with every string that differs from it by one phoneme, and counts the word as right when the correct code fits best. For nonwords it reports error scores for chosen pronunciations (pp. 539–540).

## 6. Training (pp. 527–531)

2,897 monosyllabic words of three or more letters from Kučera & Francis (1967) plus words from the simulated
experiments. In each epoch every word is presented with probability `p`; about 600 words per epoch. After each
presentation the weights change. 250 epochs.

## 7. Variants in the paper

| Variant | Change | Result in the paper | Page | In the lab |
|---|---|---|---|---|
| Course of learning | the same network at 10, 20 … 250 epochs | regularity effects large early; gone for high-frequency words by 250 epochs | 534–535, 546 | epoch selector |
| Fewer hidden units | 100, 500 epochs | every word type worse; exceptions stay worse than regulars at both frequencies. High-frequency regular words level off near 3.8 (about 2 with 200 units) | 547–548 | switch |
| Single hidden units zeroed | one unit held at 0 for PINT | error rises or falls depending on the unit | 543 | inspector action |
| 400 hidden units | | "similar" | 548 fn. 10 | not built (D13) |
| Square-root frequencies | | frequency effects replicate | 562–563 | not built (D13) |
| Priming | extra training trials on a neighbour of TINT | TINT's error moves | 540–541 | not built (D13) |

## 8. Benchmarks

| # | Benchmark in the paper | Page | This network (200 units, 250 epochs unless said) |
|---|---|---|---|
| B1 | 77 of 2,897 words (2.7%) wrong by the one-phoneme test, 14 of them regularizations | 532 | 96 of 2,998 (3.2%) |
| B2 | Frequency × regularity: low-frequency exception words much worse than low-frequency regular words (difference 2.48); high-frequency difference small | 534–537 | LF: 7.75 vs 4.18. HF: 3.55 vs 2.96 |
| B3 | Regular inconsistent words a little worse than regular consistent ones at low frequency | 537 | LF 4.63 vs 4.04 |
| B4 | Nonwords from exception words (Glushko, 1979) worse than nonwords from regular words | 539 | 12.72 vs 8.92 |
| B5 | Early in training both frequency bands show a regularity effect | 534–535, 546 | epoch 20: HF 7.97 vs 4.72; LF 13.79 vs 8.62 |
| B6 | 100 hidden units: worse overall; high-frequency exception words still worse at 500 epochs | 547–548 | HF regular 4.20; HF exception 7.20 |
| B7 | Lexical decision: nonwords have a higher orthographic error (mean 15.45) than words; low-frequency strange words (13.18) overlap with them | 552–553 | all trained words 9.0; strange words 13.4; Glushko nonwords 13.3; all nonwords 19.5 |
| B8 | PINT: correct pronunciation fits far better than the regularized one (6.64 vs 34.6) | 543 | checked in `tests/sanity.js` |

## 9. Groups (they decide layout and colour)

| Group | Components | Why | Page |
|---|---|---|---|
| Shared input | Orthographic units | The level every pathway of the framework reads: it feeds the hidden units to phonology and, in the theory, the hidden units to meaning | 526 |
| Orthography → phonology pathway | Hidden units, phonological units | "the orthographic level, the phonological level, and the interlevel of hidden units between these two" is the implemented model; the hidden units exist to mediate this mapping | 526–527 |
| Response | Speech (phonological error score), Decision (orthographic error score and criterion) | The error scores are the paper's link from the network's output to behaviour, not units of the network | 529, 532, 552 |
| In the theory, not built | Semantic system, Context, their hidden units, phonological → hidden feedback, articulation | Drawn dashed | 526, 529 |

The fed-back spelling pattern is shown inside the Orthographic units box (the feedback returns to those same
units, p. 527), in a second panel beside the pattern the letters switched on (D15).

Drawing choices fixed while checking the page at 1440 × 900:

- The strongest learned connections on a run are thin lines between the boxes: white excites, violet inhibits,
  thicker is stronger. The pathway's blue and the series' violet are too close to tell apart on a thin line, so an
  exciting connection is white rather than the pathway's own colour.
- The pathway's label sits on two lines under its boxes (its name is as wide as the frame); the shared-input label
  sits on the frame's top edge, because the connections leave from the bottom.
- A unit's lit outline marks the pattern it is compared with: in the hidden units, the units that were strongly
  active for the string run just before; in the phonological units, the trained (or best-fitting) pronunciation.

## 10. Theory versus implementation

| In the theory | In the simulation | Authors' reason | Page |
|---|---|---|---|
| Meaning and context processors, each linked to the others through hidden units, all connections two-way | removed | a first step; the paper is about spelling and sound | 526 |
| Feedback from phonology to the hidden units | not implemented | simplification; so phonology cannot affect the spelling pattern | 526 |
| Gradual, noisy, cascaded activation | one deterministic sweep | makes learning feasible to simulate; the result equals the asymptote of a cascaded process | 527, 529 |
| Articulatory-motor program built from the phonological pattern and executed | not implemented; the error score stands for how fast and accurate it would be | scope | 529, 561 |

## 11. Decisions

| # | The paper leaves open | Reading chosen | Why |
|---|---|---|---|
| D1 | The training list is not printed | The authors' own list from Plaut's archive (`SM.list`): 2,998 words = SM89's 2,897 plus 101 added for the 1996 paper; the two cannot be told apart in the file | It is the authors' list, with their pronunciations and probabilities. Labelled in the app |
| D2 | The phonological unit list is "see R&M" | Rebuilt from R&M's feature table and their rule for the 460 units; checked against the authors' coded patterns: all 460 unit columns and all 2,998 words agree | Exact |
| D3 | The 400 random letter tables were never published | Recovered from the authors' coded patterns (`SM-orig.ex`): 10,878 of the 11,866 table entries are pinned down; the other 988 are filled in at random (fixed seed) under the 10/10/10 scheme. Every training word reproduces the authors' pattern exactly; a new string can have a few undetermined units, which the app reports | The tables are random by design, so any tables consistent with the data are an equally valid instance; reporting the undetermined units keeps it honest |
| D4 | Mapping of the archive's phoneme symbols to R&M's | tS → one unit pattern (tʃ), dZ → dʒ; ɔɪ (boy) is coded like aɪ; ɑ (pot) and ɔ (caught) share a code | Found by matching the authors' patterns |
| D5 | Random seed | 1989 | Repeatable |
| D6 | When weights change, and the order of words within an epoch | After every word; order shuffled each epoch | "On each learning trial … the weights are adjusted" (p. 527) |
| D7 | Targets used for error scores | 0.9 / 0.1, as in training | Reported scores below 4.6 for words with about 56 active units are impossible against 1 / 0 |
| D8 | (ours) How the weights travel in the page | 8-bit numbers on a square-root scale per weight array | 96 instead of 93 words wrong, mean error unchanged; keeps the page near 3 MB |
| D9 | The latency constant "500–600 ms" | 550 ms | Middle of the range; shown as an estimate |
| D10 | No procedure reads a pronunciation off the output | Candidates by analogy with trained words (each pronunciation of the onset letters × each pronunciation of the body; if the body is new, vowel letters × final letters), plus, for a trained word, every string one phoneme away from it (the paper's test). Then the best candidate is improved one phoneme at a time while the error falls | The paper's own comparison, repeated. The app says the search is the lab's |
| D11 | The lexical-decision criterion | Default: the value that makes the fewest mistakes on the trained words against the lab's nonword pool, for the network in use; adjustable | The paper says the criterion comes from experience with words and nonwords (p. 552) |
| D12 | The paper's nonword stimuli are not available | Pool of 246 pronounceable nonwords from the authors' archive: Glushko's (1979) 86 and McCann & Besner's (1987) 160 | Stand-in; labelled |
| D13 | Which variants to ship | 200 and 100 hidden units; 7 and 5 saved epochs | Each saved network adds 0.2–0.35 MB. The 400-unit run, the square-root run and priming are left out |
| D14 | 100-unit default epoch | 500 | The paper trained that run for 500 epochs (p. 547) |
| D15 | Layout | One centred column (one pathway): print, orthographic units (two panels), hidden units, phonological units; responses to the right of the level that produces their score; the unbuilt systems to the left, outside every frame | Series rules; a single pathway is not split |
| D16 | Frames for a model without time | Six stages of the one sweep: print, orthographic units, hidden units, both outputs together, error scores, response | Brief §4; outputs are computed in the same step (p. 527) |
| D17 | Word types shown for an input | The paper's labels for words on the Taraban & McClelland (1987) lists it used; for anything else, the counts of trained words that share the body, by pronunciation | The paper's terms; no label is invented |

## 12. Facts from the user's notes, checked against the PDF

| Topic | From the notes | Page | Verified? |
|---|---|---|---|
| Units | 400 orthographic, 200 hidden, 460 phonological | 527 | Yes |
| Not implemented | no semantic or context processor | 526–527 | Yes; also no phonology → hidden feedback (p. 526) |
| Coding | 16 phonological units per phoneme triple; 10 × 10 × 10 tables, about 20 units per letter triple | 528 | Yes |
| Training | 2,897 words, 13 homographs twice, 2,884 unique spellings; p = K log(frequency + 2); .93, .09, .057; 250 epochs | 530 | Yes |
| Free parameters | orthographic units, table size, learning rate, hidden units | 529–530 | Yes (p. 530) |
| Measures | phonological error for naming, orthographic error for lexical decision; latency ≈ 10 × error + 500–600 ms | 529, 532 | Yes |
| Accuracy | 77 of 2,897 (2.7%) | 532 | Yes |
| Regular inconsistent | 5.63 vs 4.48 on the Seidenberg, McRae & Jared items | 544–545 | Yes |
| Poor readers | 100 hidden units, 500 epochs | 546–548 | Yes |
| Lexical decision | overlap grows when strange words are included | 550–554 | Yes; nonword mean 15.45, low-frequency strange words 13.18 (p. 552) |
| Secondary note (Plaut, 1997) | "97.7% of 2897 words correct" | 532 | The paper's figure is 2.7% wrong, i.e. 97.3% right |

## 13. Where each central claim shows (done-means 4)

1. **C1, one mechanism.** Run MINT, then PINT, then the nonword MAVE: the same boxes and the same weights are used; the hidden-unit box reports how many active units the string shares with the previous one; no step consults a word list or a rule.
2. **C2, graded by frequency and consistency.** PINT's candidate list shows /paɪnt/ and the regular /pɪnt/ with their error scores; MAVE shows the reading that rhymes with GAVE ahead of the one that rhymes with HAVE; a low-frequency exception word has a higher error score than a high-frequency one.
3. **C3, learning and poor reading.** With PINT or HAVE loaded, step the training selector from 10 to 250 epochs: the regular reading wins early and the correct one later. Switch to 100 hidden units: exception words keep a high error score.
4. **C4, lexical decision without entries.** Press Word or not? for a word and for a nonword: the fed-back spelling pattern, its error score and the criterion decide; a strange word such as AISLE can fall on the wrong side.

## 14. Decisions by the user

| Date | Decision |
|---|---|
| 2026-12-02 | Build SM89 before PMSP96. |
| 2026-12-02 | U1. The orthography → phonology pathway (hidden units, phonological units) is blue `#5c7cfa` and is called "Orthography → phonology pathway". The orthographic units are the shared input (cyan). |
| 2026-12-02 | U2. Public repository name: `sm89-reading-lab` (https://shyawn9.github.io/sm89-reading-lab/). |
