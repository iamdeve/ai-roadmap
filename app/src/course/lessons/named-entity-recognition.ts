// 07 · Named Entity Recognition: finding people, organisations, places and
// dates in text. Token labels and the BIO scheme, a labelled dataset built
// from sentence patterns with unseen names and unseen patterns held back for
// the test, entity-level precision / recall / F1, a gazetteer baseline, a
// feature-based tagger, LSTM against BiLSTM, Viterbi decoding with BIO rules
// (what a CRF adds), aligning word labels to subword tokens for Transformers,
// and returning entities with character offsets as JSON.
//
// Every output below was printed by Python 3.13 with scikit-learn 1.10,
// PyTorch 2.15.0 and tokenizers 0.23 on a 4-core CPU (run, not typed).
// Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_TASK = String.raw`# What NER does: find the names in a sentence and say what kind they are
text = "Ayesha Khan joined Indus Data Labs in Lahore on 3 March 2024 ."
tokens = text.split()
labels = ["B-PER", "I-PER", "O", "B-ORG", "I-ORG", "I-ORG", "O", "B-LOC", "O", "B-DATE", "I-DATE", "I-DATE", "O"]
for tok, lab in zip(tokens, labels):
    print(f"   {tok:<9} {lab}")
def spans(labels):                                  # BIO labels -> (type, first token, last token)
    out, start, kind = [], None, None
    for i, lab in enumerate(labels + ["O"]):
        if start is not None and not lab.startswith("I-" + kind):
            out.append((kind, start, i - 1)); start = None
        if lab.startswith("B-") or (lab.startswith("I-") and start is None):   # a stray I- starts an entity too
            start, kind = i, lab[2:]
    return out
for kind, a, b in spans(labels):
    print(f"{kind:<5} {' '.join(tokens[a:b + 1])}")`;
const OUT_TASK = String.raw`   Ayesha    B-PER
   Khan      I-PER
   joined    O
   Indus     B-ORG
   Data      I-ORG
   Labs      I-ORG
   in        O
   Lahore    B-LOC
   on        O
   3         B-DATE
   March     I-DATE
   2024      I-DATE
   .         O
PER   Ayesha Khan
ORG   Indus Data Labs
LOC   Lahore
DATE  3 March 2024`;
const PY_BIO = String.raw`# Why B- and I-: two names side by side
toks = "She met Ali Raza Hamza at noon".split()
io  = ["O", "O", "I-PER", "I-PER", "I-PER", "O", "O"]   # IO tags: one blob, the boundary is lost
bio = ["O", "O", "B-PER", "I-PER", "B-PER", "O", "O"]   # BIO: B- marks where each name starts
print("IO  ->", [" ".join(toks[a:b + 1]) for _, a, b in spans(io)])
print("BIO ->", [" ".join(toks[a:b + 1]) for _, a, b in spans(bio)])
def invalid(labels):                                # I-X must follow B-X or I-X
    return sum(1 for prev, cur in zip(["O"] + labels, labels)
               if cur.startswith("I-") and prev[2:] != cur[2:])
print("invalid transitions in [O, I-PER, I-PER]:", invalid(["O", "I-PER", "I-PER"]))
print("invalid transitions in [B-ORG, I-LOC]:", invalid(["B-ORG", "I-LOC"]))
print("labels for 4 types with BIO:", 2 * 4 + 1, "  with BILOU (adds L- last and U- single):", 4 * 4 + 1)`;
const OUT_BIO = String.raw`IO  -> ['Ali Raza Hamza']
BIO -> ['Ali Raza', 'Hamza']
invalid transitions in [O, I-PER, I-PER]: 1
invalid transitions in [B-ORG, I-LOC]: 1
labels for 4 types with BIO: 9   with BILOU (adds L- last and U- single): 17`;
const PY_DATA = String.raw`# A labelled dataset, built from templates, with unseen names kept for the test
import random, collections
random.seed(0)
FIRST = "Ayesha Bilal Sana Usman Hira Kamran Zainab Imran Maria Daniel Fatima Omar Nadia Hassan Sara Ahmed Laura James Noor Tariq Emma Ali Mehwish Faisal Rabia Junaid Amna Saad Iqra Waqas".split()
LAST = "Khan Malik Sheikh Butt Qureshi Chaudhry Siddiqui Ahmed Raza Iqbal Smith Brown Ali Shah Hussain Mirza Baig Akhtar Javed Aslam".split()
CITY = "Lahore Karachi Islamabad Multan Peshawar Faisalabad Quetta Sialkot Toronto London Dubai Boston Berlin Riyadh Doha Sydney Austin Oslo Madrid Lisbon".split()
ORGW = "Indus Crescent Falcon Zenith Orbit Summit Cedar Nova Apex Harbor Meridian Lotus Vertex Beacon Pioneer Atlas Silverline Greenfield Bluewave Ridge".split()
ORGS = "Labs Systems Bank Foods Textiles Motors Solutions Pharma Logistics Media".split()
MONTH = "January February March April May June July August September October November December".split()
def split_half(words):
    w = words[:]; random.shuffle(w); return w[: len(w) * 2 // 3], w[len(w) * 2 // 3:]
NAMES = {k: split_half(v) for k, v in (("first", FIRST), ("last", LAST), ("city", CITY), ("org", ORGW))}
TEMPLATES = [
    "{PER} joined {ORG} in {LOC} on {DATE} .", "{PER} works at {ORG} .", "{ORG} opened an office in {LOC} .",
    "On {DATE} , {PER} flew from {LOC} to {LOC} .", "{PER} and {PER} founded {ORG} in {DATE} .",
    "The meeting with {PER} is in {LOC} on {DATE} .", "{ORG} hired {PER} as head of sales .",
    "Send the invoice to {PER} at {ORG} before {DATE} .", "{PER} moved to {LOC} last year .",
    "Shares of {ORG} rose after {DATE} .", "I spoke to {PER} about the {LOC} project .",
    "{ORG} and {ORG} signed a deal in {LOC} .", "Our client {PER} lives in {LOC} .",
    "The {LOC} branch of {ORG} closes on {DATE} .", "Please call {PER} tomorrow .",
    "{PER} from {ORG} will visit {LOC} in {DATE} .", "Deliveries to {LOC} start on {DATE} .",
    "{ORG} reported a loss for {DATE} .", "Thanks , {PER} !", "{PER} left {ORG} to start a company .",
    "Ask {PER} whether {ORG} paid .", "Traffic in {LOC} was bad today .", "{PER} says {ORG} wants a demo .",
    "Is {PER} still in {LOC} ?", "{ORG} moved its head office to {LOC} in {DATE} .", "Meet {PER} outside the {ORG} building .",
    "We shipped the order to {LOC} on {DATE} .", "Congratulations {PER} on the new role at {ORG} !",
    "Rain is expected in {LOC} until {DATE} .", "My manager {PER} approved it .",
    "The report is late again .", "We need more data before Friday .", "Can you check the numbers ?",
    "The new model works well .", "Lunch is at one .", "Please review my pull request .",
]
random.shuffle(TEMPLATES)
SPLIT_T = (TEMPLATES[:24], TEMPLATES[24:])          # 24 sentence patterns for training, 12 kept back
def entity(kind, part):
    if kind == "PER":
        n = [random.choice(NAMES["first"][part])] + ([random.choice(NAMES["last"][part])] if random.random() < 0.8 else [])
    elif kind == "LOC":
        n = [random.choice(NAMES["city"][part])]
    elif kind == "ORG":                             # sometimes a city is part of a company name
        head = random.choice(NAMES["city"][part]) if random.random() < 0.25 else random.choice(NAMES["org"][part])
        n = [head, random.choice(ORGS)]
    else:
        n = random.choice([[str(random.randint(1, 28)), random.choice(MONTH), str(random.randint(2015, 2026))],
                           [random.choice(MONTH), str(random.randint(2015, 2026))]])
    return n, ["B-" + kind] + ["I-" + kind] * (len(n) - 1)
def make(n, part, templates=0):
    data = []
    for _ in range(n):
        toks, labs = [], []
        for piece in random.choice(SPLIT_T[templates]).split():
            if piece[0] == "{":
                w, l = entity(piece[1:-1], part)
                if random.random() < 0.1: w = [x.lower() for x in w]   # chat text: names typed in lower case
                toks += w; labs += l
            else:
                toks.append(piece); labs.append("O")
        data.append((toks, labs))
    return data
train, test_seen = make(2000, 0), make(500, 0)      # seen names, seen sentence patterns
test = make(500, 1, templates=1)                    # unseen names AND unseen sentence patterns
c = collections.Counter(l for _, ls in train for l in ls)
print(f"train {len(train):,} sentences, {sum(c.values()):,} tokens; test {len(test)} sentences with unseen names and patterns")
print("label counts:", ", ".join(f"{k} {v:,}" for k, v in sorted(c.items(), key=lambda kv: -kv[1])))
print(" ".join(f"{t}/{l}" for t, l in zip(*train[1])))
all_o = sum(l == "O" for _, ls in test for l in ls) / sum(len(ls) for _, ls in test)
print(f"tagging every token O: token accuracy {all_o:.1%}, entities found 0")`;
const OUT_DATA = String.raw`train 2,000 sentences, 17,870 tokens; test 500 sentences with unseen names and patterns
label counts: O 11,078, B-PER 1,209, B-ORG 990, I-ORG 990, I-DATE 982, I-PER 981, B-LOC 972, B-DATE 668
James/B-PER Qureshi/I-PER from/O Summit/B-ORG Logistics/I-ORG will/O visit/O boston/B-LOC in/O october/B-DATE 2016/I-DATE ./O
tagging every token O: token accuracy 59.8%, entities found 0`;
const PY_SCORE = String.raw`# Scoring NER: whole entities, exact boundaries and type
def prf(gold_sents, pred_sents):
    tp = fp = fn = 0
    for g, p in zip(gold_sents, pred_sents):
        G, P = set(spans(g)), set(spans(p))         # an entity counts only if type, start and end all match
        tp += len(G & P); fp += len(P - G); fn += len(G - P)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)
gold = ["B-PER", "I-PER", "O", "B-ORG", "I-ORG", "I-ORG", "O", "B-LOC", "O", "B-DATE", "I-DATE", "I-DATE", "O"]
pred = ["B-PER", "O",     "O", "B-ORG", "I-ORG", "I-ORG", "O", "B-ORG", "O", "B-DATE", "I-DATE", "I-DATE", "O"]
tok_acc = sum(a == b for a, b in zip(gold, pred)) / len(gold)
print(f"token accuracy {tok_acc:.1%}")
print("entity precision %.3f, recall %.3f, F1 %.3f" % prf([gold], [pred]))
print("gold:", spans(gold)); print("pred:", spans(pred))`;
const OUT_SCORE = String.raw`token accuracy 84.6%
entity precision 0.500, recall 0.500, F1 0.500
gold: [('PER', 0, 1), ('ORG', 3, 5), ('LOC', 7, 7), ('DATE', 9, 11)]
pred: [('PER', 0, 0), ('ORG', 3, 5), ('ORG', 7, 7), ('DATE', 9, 11)]`;
const PY_GAZ = String.raw`# Baseline 1: a dictionary (gazetteer) of names seen in training
lookup = {}
for toks, labs in train:
    for kind, a, b in spans(labs):
        lookup[tuple(toks[a:b + 1])] = kind
def tag_with_dictionary(toks):
    labs, i = ["O"] * len(toks), 0
    while i < len(toks):
        for n in (3, 2, 1):                         # longest match first
            k = tuple(toks[i:i + n])
            if k in lookup:
                labs[i:i + n] = ["B-" + lookup[k]] + ["I-" + lookup[k]] * (n - 1); i += n - 1; break
        i += 1
    return labs
print(f"dictionary holds {len(lookup):,} names")
for name, data in (("seen names", test_seen), ("unseen names", test)):
    p, r, f = prf([l for _, l in data], [tag_with_dictionary(t) for t, _ in data])
    print(f"{name:<13} precision {p:.3f}, recall {r:.3f}, F1 {f:.3f}")`;
const OUT_GAZ = String.raw`dictionary holds 1,176 names
seen names    precision 0.897, recall 0.855, F1 0.876
unseen names  precision 0.559, recall 0.103, F1 0.174`;
const PY_FEAT = String.raw`# Baseline 2: one classifier per token, with hand-made features about the word and its neighbours
import time, warnings; warnings.filterwarnings("ignore")
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
def shape(w):                                       # "Lahore" -> "Xx", "2024" -> "d", "of" -> "x"
    s = "".join("X" if c.isupper() else "x" if c.islower() else "d" if c.isdigit() else c for c in w)
    return "".join(c for i, c in enumerate(s) if i == 0 or c != s[i - 1])
def feats(toks, i, use_word=True):
    f = {"shape": shape(toks[i]), "suffix3": toks[i][-3:].lower(), "first": i == 0,
         "prev": toks[i - 1].lower() if i else "<s>", "next": toks[i + 1].lower() if i + 1 < len(toks) else "</s>",
         "prev2": toks[i - 2].lower() if i > 1 else "<s>", "prev_shape": shape(toks[i - 1]) if i else "<s>"}
    if use_word: f["word"] = toks[i].lower()
    return f
def fit_tagger(use_word):
    dv = DictVectorizer()
    X = dv.fit_transform([feats(t, i, use_word) for t, _ in train for i in range(len(t))])
    y = [l for _, ls in train for l in ls]
    return dv, LogisticRegression(max_iter=3000, C=5).fit(X, y)
def tag(model, data, use_word):
    dv, clf = model
    return [list(clf.predict(dv.transform([feats(t, i, use_word) for i in range(len(t))]))) for t, _ in data]
for use_word in (True, False):
    t = time.time(); model = fit_tagger(use_word)
    res = [prf([l for _, l in d], tag(model, d, use_word))[2] for d in (test_seen, test)]
    print(f"features {'with' if use_word else 'without'} the word itself: F1 seen {res[0]:.3f}, unseen {res[1]:.3f}  ({time.time() - t:.0f} s)")
lr_model = fit_tagger(False)
pred_lr = tag(lr_model, test, False)
print("invalid BIO transitions in its unseen-name predictions:", sum(invalid(p) for p in pred_lr))`;
const OUT_FEAT = String.raw`features with the word itself: F1 seen 1.000, unseen 0.747  (0 s)
features without the word itself: F1 seen 1.000, unseen 0.737  (0 s)
invalid BIO transitions in its unseen-name predictions: 75`;
const PY_LSTM = String.raw`# A neural tagger: word + shape embeddings into an LSTM, reading left-only or both ways
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(4)
TAGS = sorted({l for _, ls in train for l in ls}); T2I = {t: i for i, t in enumerate(TAGS)}
wc = collections.Counter(w.lower() for t, _ in train for w in t)
W2I = {w: i + 2 for i, w in enumerate(wc)}          # 0 = pad, 1 = unknown word
S2I = {s: i + 1 for i, s in enumerate(sorted({shape(w) for t, _ in train for w in t}))}
def batchify(data, word_dropout=0.0):
    L = max(len(t) for t, _ in data)
    W, S, Y = (torch.zeros(len(data), L, dtype=torch.long) for _ in range(3))
    Y -= 100                                        # -100 = padding, ignored by the loss
    for i, (t, ls) in enumerate(data):
        for j, (w, l) in enumerate(zip(t, ls)):
            W[i, j] = 1 if random.random() < word_dropout else W2I.get(w.lower(), 1)
            S[i, j], Y[i, j] = S2I.get(shape(w), 0), T2I[l]
    return W, S, Y
class Tagger(nn.Module):
    def __init__(self, both_ways):
        super().__init__()
        self.w, self.s = nn.Embedding(len(W2I) + 2, 64, padding_idx=0), nn.Embedding(len(S2I) + 1, 16)
        self.lstm = nn.LSTM(80, 64, batch_first=True, bidirectional=both_ways)
        self.out = nn.Linear(128 if both_ways else 64, len(TAGS))
    def forward(self, W, S):
        return self.out(self.lstm(torch.cat([self.w(W), self.s(S)], -1))[0])
def train_tagger(both_ways):
    torch.manual_seed(0); random.seed(1); m = Tagger(both_ways)
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    for epoch in range(12):
        random.shuffle(train)
        for k in range(0, len(train), 32):
            W, S, Y = batchify(train[k:k + 32], word_dropout=0.25)   # hide 25% of words so context must be learned
            loss = F.cross_entropy(m(W, S).reshape(-1, len(TAGS)), Y.reshape(-1), ignore_index=-100)
            opt.zero_grad(); loss.backward(); opt.step()
    return m
def predict(m, data):
    W, S, _ = batchify(data)
    with torch.no_grad(): lp = F.log_softmax(m(W, S), -1)
    return lp, [[TAGS[j] for j in lp[i, :len(t)].argmax(-1)] for i, (t, _) in enumerate(data)]
for both_ways in (False, True):
    t0 = time.time(); m = train_tagger(both_ways)
    f = [prf([l for _, l in d], predict(m, d)[1])[2] for d in (test_seen, test)]
    print(f"{'BiLSTM (both ways)' if both_ways else 'LSTM (left only)':<19} F1 seen {f[0]:.3f}, unseen {f[1]:.3f}  ({time.time() - t0:.0f} s)")
bilstm = m
lp, pred_nn = predict(bilstm, test)
print("invalid BIO transitions in its unseen-name predictions:", sum(invalid(p) for p in pred_nn))`;
const OUT_LSTM = String.raw`LSTM (left only)    F1 seen 1.000, unseen 0.575  (4 s)
BiLSTM (both ways)  F1 seen 1.000, unseen 0.763  (5 s)
invalid BIO transitions in its unseen-name predictions: 76`;
const PY_VIT = String.raw`# Decoding with rules: never output an I-X that does not follow B-X or I-X (Viterbi)
import numpy as np
allowed = np.array([[not (b.startswith("I-") and a[2:] != b[2:]) for b in TAGS] for a in TAGS])   # allowed[prev, next]
start_ok = np.array([not t.startswith("I-") for t in TAGS])
def viterbi(logp):                                  # logp: (length, tags) log-probabilities from the tagger
    n, k = logp.shape
    score = np.where(start_ok, logp[0], -np.inf); back = np.zeros((n, k), dtype=int)
    for i in range(1, n):
        cand = score[:, None] + np.where(allowed, 0, -np.inf)   # (prev, next)
        back[i] = cand.argmax(0); score = cand.max(0) + logp[i]
    path = [int(score.argmax())]
    for i in range(n - 1, 0, -1): path.append(int(back[i, path[-1]]))
    return [TAGS[j] for j in path[::-1]]
pred_v = [viterbi(lp[i, :len(t)].numpy()) for i, (t, _) in enumerate(test)]
gold = [l for _, l in test]
for name, p in (("best tag per token", pred_nn), ("Viterbi with BIO rules", pred_v)):
    pr, rc, f = prf(gold, p)
    print(f"{name:<23} invalid {sum(invalid(x) for x in p):>3}, precision {pr:.3f}, recall {rc:.3f}, F1 {f:.3f}")
print(f"allowed transitions: {int(allowed.sum())} of {allowed.size}")`;
const OUT_VIT = String.raw`best tag per token      invalid  76, precision 0.762, recall 0.764, F1 0.763
Viterbi with BIO rules  invalid   0, precision 0.821, recall 0.774, F1 0.797
allowed transitions: 46 of 64`;
const PY_SUB = String.raw`# Transformers read subwords, labels belong to words: aligning the two
from tokenizers import Tokenizer, models, trainers, pre_tokenizers
wp = Tokenizer(models.WordPiece(unk_token="[UNK]"))
wp.pre_tokenizer = pre_tokenizers.Whitespace()
wp.train(["corpus.txt"], trainers.WordPieceTrainer(vocab_size=3000, special_tokens=["[UNK]"], show_progress=False))
words = "Zainab Siddiqui joined Bluewave Pharma in Faisalabad .".split()
labels = ["B-PER", "I-PER", "O", "B-ORG", "I-ORG", "O", "B-LOC", "O"]
enc = wp.encode(words, is_pretokenized=True)
first_only, previous = [], None
for tok, wid in zip(enc.tokens, enc.word_ids):
    first_only.append(labels[wid] if wid != previous else -100)   # label the first piece, ignore the rest
    previous = wid
print(f"{len(words)} words -> {len(enc.tokens)} subword tokens")
for tok, wid, lab in zip(enc.tokens, enc.word_ids, first_only):
    print(f"   {tok:<10} word {wid}  label {lab}")
print("pieces of each word:", [sum(1 for w in enc.word_ids if w == i) for i in range(len(words))])`;
const OUT_SUB = String.raw`8 words -> 27 subword tokens
   Z          word 0  label B-PER
   ##ain      word 0  label -100
   ##ab       word 0  label -100
   S          word 1  label I-PER
   ##idd      word 1  label -100
   ##i        word 1  label -100
   ##qu       word 1  label -100
   ##i        word 1  label -100
   join       word 2  label O
   ##ed       word 2  label -100
   B          word 3  label B-ORG
   ##l        word 3  label -100
   ##ue       word 3  label -100
   ##w        word 3  label -100
   ##ave      word 3  label -100
   P          word 4  label I-ORG
   ##h        word 4  label -100
   ##arm      word 4  label -100
   ##a        word 4  label -100
   in         word 5  label O
   F          word 6  label B-LOC
   ##a        word 6  label -100
   ##is       word 6  label -100
   ##al       word 6  label -100
   ##ab       word 6  label -100
   ##ad       word 6  label -100
   .          word 7  label O
pieces of each word: [3, 5, 2, 5, 4, 1, 6, 1]`;
const PY_OUT = String.raw`# The output an app wants: entities with character offsets, as JSON
import json
def to_entities(text, labels):
    toks, pos, offsets = text.split(), 0, []
    for t in toks:                                  # where each token starts and ends in the original text
        start = text.index(t, pos); offsets.append((start, start + len(t))); pos = start + len(t)
    return [{"type": k, "text": text[offsets[a][0]:offsets[b][1]], "start": offsets[a][0], "end": offsets[b][1]}
            for k, a, b in spans(labels)]
msg = "Can Nadia Shah confirm that Zenith Motors paid before 12 June 2025 ?"   # names and wording never seen in training
toks = msg.split()
W, S, _ = batchify([(toks, ["O"] * len(toks))])
with torch.no_grad():
    lp1 = F.log_softmax(bilstm(W, S), -1)[0].numpy()
labs = viterbi(lp1)
print(" ".join(f"{t}/{l}" for t, l in zip(toks, labs)))
for e in to_entities(msg, labs): print(json.dumps(e))`;
const OUT_OUT = String.raw`Can/O Nadia/B-PER Shah/I-PER confirm/O that/O Zenith/B-ORG Motors/I-ORG paid/O before/O 12/B-DATE June/I-DATE 2025/I-DATE ?/O
{"type": "PER", "text": "Nadia Shah", "start": 4, "end": 14}
{"type": "ORG", "text": "Zenith Motors", "start": 28, "end": 41}
{"type": "DATE", "text": "12 June 2025", "start": 54, "end": 66}`;
const NER_PY_PRACTICE = String.raw`# P1. BIO tags by hand ("Dr" is a title, not part of the name)
toks = "Dr Sara Malik visited Crescent Bank in Quetta".split()
tags = ["O", "B-PER", "I-PER", "O", "B-ORG", "I-ORG", "O", "B-LOC"]
print("P1.", " ".join(f"{t}/{g}" for t, g in zip(toks, tags)))

# P2. Entity-level scores: 10 gold entities, 8 predicted, 6 match exactly
tp, n_pred, n_gold = 6, 8, 10
p, r = tp / n_pred, tp / n_gold
print(f"P2. precision {p:.3f}, recall {r:.3f}, F1 {2 * p * r / (p + r):.3f}")

# P3. How many labels for 6 entity types?
k = 6
print(f"P3. BIO {2 * k + 1} labels, BILOU {4 * k + 1} labels")

# P4. Count invalid transitions (I-X must follow B-X or I-X)
seq = ["B-PER", "I-ORG", "O", "I-LOC", "I-LOC"]
bad = sum(1 for prev, cur in zip(["O"] + seq, seq) if cur.startswith("I-") and prev[2:] != cur[2:])
print("P4. invalid transitions:", bad)

# P5. Align word labels to subword pieces: 3 words split into 2, 1 and 3 pieces
pieces, labels = [2, 1, 3], ["B-LOC", "O", "B-ORG"]
first_only, all_pieces = [], []
for n, lab in zip(pieces, labels):
    first_only += [lab] + [-100] * (n - 1)
    all_pieces += [lab] + [lab.replace("B-", "I-")] * (n - 1)
print("P5. first piece only:", first_only)
print("P5. every piece:     ", all_pieces)`;
const NER_OUT_PRACTICE = String.raw`P1. Dr/O Sara/B-PER Malik/I-PER visited/O Crescent/B-ORG Bank/I-ORG in/O Quetta/B-LOC
P2. precision 0.750, recall 0.600, F1 0.667
P3. BIO 13 labels, BILOU 25 labels
P4. invalid transitions: 2
P5. first piece only: ['B-LOC', -100, 'O', 'B-ORG', -100, -100]
P5. every piece:      ['B-LOC', 'I-LOC', 'O', 'B-ORG', 'I-ORG', 'I-ORG']`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['what NER does', PY_TASK],
  ['BIO tags', PY_BIO],
  ['a labelled dataset', PY_DATA],
  ['entity-level scoring', PY_SCORE],
  ['a gazetteer baseline', PY_GAZ],
  ['a feature-based tagger', PY_FEAT],
  ['LSTM vs BiLSTM tagger', PY_LSTM],
  ['Viterbi decoding with BIO rules', PY_VIT],
  ['subword label alignment', PY_SUB],
  ['entities with character offsets', PY_OUT],
  ['practice: solutions', NER_PY_PRACTICE],
];
const code = PARTS.map(([t, src], i) => `# ${i + 1}. ${t}\n${src}`).join('\n\n');
/** Code-panel lines of part k (1-based), header to last line. */
const part = (k: number): number[] => {
  const a = lineOf(code, `# ${k}. `);
  const b = k < PARTS.length ? lineOf(code, `# ${k + 1}. `) - 2 : code.split('\n').length;
  return Array.from({ length: b - a + 1 }, (_, i) => a + i);
};

// ---------------------------------------------------------------- interview and practice cards
/** A left-aligned card: a question or an exercise, then its answer. */
const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const NER_QA = [
  card('1. What is named entity recognition?', 'Finding spans of text that name things and giving each a type: person, organisation, location, date, product, and so on. It is a token-level task: every token gets a label, and runs of labels become entities (step 1). It powers search filters, CRM auto-fill, invoice reading and the extraction step of many RAG systems.'),
  card('2. Explain BIO tagging.', 'B-X starts an entity of type X, I-X continues it, O is outside. B- is needed to split two names that touch: with only I- tags “Ali Raza Hamza” is one blob; with BIO it is “Ali Raza” and “Hamza” (step 2). k types need 2k + 1 labels; BILOU adds last and single-token tags, 4k + 1.'),
  card('3. How is NER evaluated?', 'At entity level: an entity counts only if its type, start and end all match (the seqeval / CoNLL rule), then precision, recall and F1. Token accuracy flatters: 84.6% of tokens right while only 2 of 4 entities were right (step 4, practice 2).'),
  card('4. Why not just use a list of names?', 'A gazetteer only knows names it has seen: F1 0.876 on seen names, 0.174 on unseen ones (recall 0.103). New people and companies appear every day; a model must use context and word shape. Lists are still useful as extra features or for fixed catalogues such as product codes (step 5).'),
  card('5. What features did classic NER models use?', 'The word, its shape (Xx, d, XX), prefixes and suffixes, whether it starts the sentence, and the neighbouring words. A per-token logistic regression with these reached F1 0.747 on unseen names and patterns, and 0.737 without the word itself: context and shape do most of the work (step 6).'),
  card('6. Why do bidirectional models help NER?', 'The type often depends on words after the name: “Zenith ___” could be a person or a company until you see “Motors”. A left-only LSTM scored F1 0.575 on unseen names; a BiLSTM 0.763. Same reason encoders (BERT) are used for NER, not decoders (step 7).'),
  card('7. What does a CRF or Viterbi decoding add?', 'Per-token classifiers can output impossible sequences, such as I-ORG after O (76 of them here). Decoding the best whole sequence under transition rules removed all of them and raised F1 from 0.763 to 0.797. A CRF layer learns these transition scores instead of hard-coding them (step 8).'),
  card('8. How do you do NER with a Transformer and subword tokens?', 'Tokenise the pre-split words, use word_ids() to map pieces to words, give the first piece the word’s label and -100 to the rest (ignored by the loss), then read predictions from first pieces. “Faisalabad” became 6 pieces with a small vocabulary (step 9, practice 5).'),
  card('9. How would you handle a new entity type with little data?', 'Write clear annotation guidelines, label a few hundred examples (an LLM can pre-label, people correct), fine-tune a pretrained encoder, and evaluate by entity-level F1 on texts from a different source than the training data. For a quick start, prompt an LLM to return JSON spans and measure it on the same labelled set (steps 3 and 10).'),
  card('10. What goes wrong in production NER?', 'Unseen names and new writing styles (lower-case chat text, which is in this data), entity boundaries (“Dr”, “Ltd”), types that depend on context (“Karachi” the city vs “Karachi Foods” the company), and character offsets that drift after cleaning. Return character offsets from the original text (step 10).'),
];

const NER_PRACTICE_CARDS = [
  card('P1. BIO by hand', 'Tag: Dr Sara Malik visited Crescent Bank in Quetta. (Treat “Dr” as a title, not part of the name.)'),
  card('P2. Entity F1', '10 gold entities, the model predicts 8, and 6 match exactly. Precision, recall, F1?'),
  card('P3. Label count', 'How many labels for 6 entity types with BIO? With BILOU?'),
  card('P4. Invalid tags', 'How many invalid transitions in B-PER, I-ORG, O, I-LOC, I-LOC?'),
  card('P5. Subword labels', 'Three words, labels B-LOC, O, B-ORG, split into 2, 1 and 3 pieces. Labels per piece, first-piece-only and every-piece styles?'),
  card('Check yourself', 'P1: O B-PER I-PER O B-ORG I-ORG O B-LOC. P2: 0.750, 0.600, 0.667. P3: 13 and 25. P4: 2 (I-ORG after B-PER, I-LOC after O). P5: B-LOC −100 O B-ORG −100 −100; B-LOC I-LOC O B-ORG I-ORG I-ORG.', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '07-named-entity-recognition',
  code,
  factsTitle: 'Named entity recognition',
  factsFoot: 'Label every token (BIO), score whole entities, test on names the model has never seen, and decode whole sequences so the tags make sense.',
  steps: [
  {
    label: 'The task',
    title: 'What NER does: find the names and say what they are',
    kind: 'Concept',
    body: [
      '<strong>Named entity recognition</strong> (NER) finds the stretches of text that name something and gives each a <strong>type</strong>: a person (PER), an organisation (ORG), a location (LOC), a date (DATE), and in other projects products, amounts, drugs or invoice numbers.',
      'Unlike text classification, which gives one label to a whole text, NER gives a label to <strong>every token</strong>. In “Ayesha Khan joined Indus Data Labs in Lahore on 3 March 2024 .” there are 13 tokens and 4 entities, one of them three tokens long. Runs of labels are then joined back into entities.',
      'NER is the extraction step behind a lot of everyday software: filling a CRM from an email, reading supplier, date and total from an invoice, filters in a search box, and pulling names and dates out of documents before they go into a RAG index.',
    ],
    example: { title: 'From tokens to entities', steps: [
      'Split the text into tokens.',
      'Give each token a label.',
      'Join runs of labels into entities.',
      'Return each entity with its type (and position, step 10).',
    ] },
    note: { title: 'In AI', text: 'The standard benchmark is CoNLL-2003 (news, with PER, ORG, LOC and MISC). Fine-tuned encoders such as BERT score around 92 to 94 entity F1 on it; that is the level “good NER” means in interviews.' },
    plain: [
      { term: 'named entity', means: 'A word or phrase that names a specific thing.', everyday: 'The proper nouns in a sentence.', ai: 'PER, ORG, LOC, DATE, PRODUCT.' },
      { term: 'sequence labelling', means: 'Giving a label to every item in a sequence.', everyday: 'Marking each word in a text with a highlighter colour.', ai: 'NER, part-of-speech tagging.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Tokens', value: '13' },
      { label: 'Entities', value: '4' },
      { label: 'Longest entity', value: '3 tokens' },
      { label: 'Labels', value: 'one per token', hot: true },
    ],
    view: () => row(
      table({ title: 'entities found', cols: ['text'],
        rows: [['Ayesha Khan'], ['Indus Data Labs'], ['Lahore'], ['3 March 2024']], lead: (i) => ['PER', 'ORG', 'LOC', 'DATE'][i] }),
      col(codeBox(PY_TASK, 'python', 'ner_task.py'), output(OUT_TASK, { title: 'Output', tone: (i) => (i >= 13 ? 'keep' : '') })),
    ),
  },
  {
    label: 'BIO tags',
    title: 'BIO tags: where each entity starts and stops',
    kind: 'Concept',
    body: [
      'Labelling each token with just its type (IO tagging) loses the boundary between two names that touch. In “She met Ali Raza Hamza at noon” (two people), IO tags give one blob, “Ali Raza Hamza”. <strong>BIO</strong> fixes it: <strong>B-</strong>PER begins a person, <strong>I-</strong>PER continues one, <strong>O</strong> is outside any entity. Now it reads “Ali Raza” and “Hamza”.',
      'BIO has rules: I-X may only follow B-X or I-X. “O, I-PER” and “B-ORG, I-LOC” are <strong>invalid</strong>, and a model that predicts each token alone will produce them (step 8 fixes this). With k types there are 2k + 1 labels: 9 for 4 types.',
      '<strong>BILOU</strong> (also called BIOES) adds L- for the last token and U- for a single-token entity: 17 labels for 4 types. It gives the model clearer boundary signals and sometimes scores a little higher, at the cost of more labels to learn.',
    ],
    example: { title: 'Tag it', steps: [
      'Ali → B-PER (a person starts).',
      'Raza → I-PER (same person).',
      'Hamza → B-PER (a new person).',
      'at → O.',
    ] },
    note: { title: 'Watch out', text: 'When you convert model output back to entities, decide what a stray I- means. The common rule (used here) treats it as the start of a new entity; the strict rule drops it. Use the same rule when you score, or your numbers will not match the library’s.' },
    plain: [
      { term: 'BIO', means: 'Begin, Inside, Outside: labels that mark entity boundaries.', everyday: 'Brackets around each name.', ai: 'The standard NER label format.' },
      { term: 'BILOU / BIOES', means: 'BIO plus Last and Unit (single-token) labels.', everyday: 'Marking the end of each name too.', ai: 'spaCy’s internal scheme.' },
    ],
    lines: part(2),
    facts: [
      { label: 'IO result', value: '1 blob', hot: true },
      { label: 'BIO result', value: '2 names' },
      { label: 'Labels, 4 types, BIO', value: '9' },
      { label: 'Labels, 4 types, BILOU', value: '17' },
    ],
    view: () => row(
      table({ title: 'She met Ali Raza Hamza', cols: ['Ali', 'Raza', 'Hamza'],
        rows: [['I-PER', 'I-PER', 'I-PER'], ['B-PER', 'I-PER', 'B-PER']], lead: (i) => ['IO', 'BIO'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_BIO, 'python', 'bio_tags.py'), output(OUT_BIO, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Data',
    title: 'Labelled data, with unseen names kept for the test',
    kind: 'Step',
    body: [
      'Real NER data is hand-labelled and expensive, and the usual public sets cannot be downloaded here, so this lesson builds its own: 36 sentence patterns (“{PER} from {ORG} will visit {LOC} in {DATE} .”) filled with names, companies, cities and dates, with 10% of names typed in lower case as people do in chat. It is a teaching set, simpler than real text, but it lets us test the one thing that matters.',
      'That thing is <strong>generalisation</strong>. Training uses 2,000 sentences from two thirds of the names and 24 patterns. The main test uses 500 sentences with <strong>only unseen names and unseen patterns</strong>; a second test (“seen”) reuses training names and patterns. A model that memorised names will look perfect on the second and fail on the first.',
      'Most tokens are O: 11,078 of 17,870 in training. Tagging every token O gives <strong>59.8%</strong> token accuracy and finds zero entities, so token accuracy is the wrong score (next step). In real text O is often 80% to 90% of tokens.',
    ],
    example: { title: 'A good NER test set', steps: [
      'Names that never appear in training.',
      'Writing from a different source or period.',
      'Some lower-case and messy text.',
      'Labelled with the same written guidelines.',
    ] },
    note: { title: 'In AI', text: 'Annotation guidelines decide the answer to questions like “is Dr part of the name?” or “is Karachi in Karachi Foods a location?”. Two careful people still disagree on some spans; measure that agreement before blaming the model.' },
    plain: [
      { term: 'generalisation', means: 'Doing well on examples unlike the training ones.', everyday: 'Reading a new author, not just the textbook.', ai: 'Unseen-name F1 in this lesson.' },
      { term: 'annotation guidelines', means: 'The written rules people follow when labelling.', everyday: 'A style guide for markers.', ai: 'What makes labels consistent.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Train sentences', value: '2,000' },
      { label: 'Test (unseen)', value: '500' },
      { label: 'O tokens', value: '11,078 of 17,870' },
      { label: 'All-O token accuracy', value: '59.8%', hot: true },
    ],
    view: () => row(
      table({ title: 'training labels', cols: ['tokens'],
        rows: [['11,078'], ['1,209'], ['990'], ['990'], ['982'], ['981'], ['972'], ['668']], lead: (i) => ['O', 'B-PER', 'B-ORG', 'I-ORG', 'I-DATE', 'I-PER', 'B-LOC', 'B-DATE'][i], rowTone: (i) => (i === 0 ? 'hot' : '') }),
      col(codeBox(PY_DATA, 'python', 'ner_data.py'), output(OUT_DATA, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Scoring',
    title: 'Scoring NER: whole entities, exact match',
    kind: 'Concept',
    body: [
      'NER is scored on <strong>entities</strong>, not tokens. An entity counts as right only if its type, first token and last token all match the gold one; then precision, recall and F1 as in text classification. This is the CoNLL rule, and it is what the seqeval library computes.',
      'Two small mistakes show why. The prediction cut “Ayesha Khan” to “Ayesha” and called Lahore an ORG. That is 11 of 13 tokens right, <strong>84.6%</strong> token accuracy. But only 2 of 4 entities are right: precision, recall and F1 all <strong>0.500</strong>. The half-found name counts as one wrong prediction and one missed entity.',
      'Exact match is strict on purpose: an app that stores “Ayesha” as the customer has the wrong customer. Some teams also report partial-match or per-type scores to see where the errors are, but the headline number is exact-match entity F1.',
    ],
    example: { title: 'One sentence, scored', steps: [
      'Gold: PER 0-1, ORG 3-5, LOC 7, DATE 9-11.',
      'Predicted: PER 0-0, ORG 3-5, ORG 7, DATE 9-11.',
      'Matches: ORG and DATE → TP 2.',
      'FP 2, FN 2 → precision 0.5, recall 0.5, F1 0.5.',
    ] },
    note: { title: 'Watch out', text: 'scikit-learn’s classification_report on flattened token labels is not NER evaluation; it scores tokens and counts O. Use seqeval (or this lesson’s prf) for entity-level numbers.' },
    plain: [
      { term: 'exact match', means: 'Type and both boundaries must be right.', everyday: 'A date counts only if day, month and year are right.', ai: 'CoNLL / seqeval scoring.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Token accuracy', value: '84.6%' },
      { label: 'Entity F1', value: '0.500', hot: true },
      { label: 'Entities right', value: '2 of 4' },
      { label: 'Half a name counts as', value: '1 FP + 1 FN' },
    ],
    view: () => row(
      table({ title: 'the same prediction, two scores', cols: ['score'],
        rows: [['84.6%'], ['0.500']], lead: (i) => ['token accuracy', 'entity F1'][i], rowTone: (i) => (i === 1 ? 'hot' : 'drop') }),
      col(codeBox(PY_SCORE, 'python', 'ner_scoring.py'), output(OUT_SCORE, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Dictionary',
    title: 'Baseline 1: a list of known names (gazetteer)',
    kind: 'Step',
    body: [
      'The simplest NER is a lookup: collect every entity seen in training (1,176 of them) and tag any match in new text, longest match first. On sentences with <strong>seen names</strong> it scores F1 <strong>0.876</strong>, not 1.0, because of lower-case names and names that are part of a company (“Karachi” in “Karachi Foods”).',
      'On <strong>unseen names</strong> it collapses to F1 <strong>0.174</strong>, recall 0.103. The few hits are dates, whose numbers and months repeat; every new person, company and city is missed. A list cannot know a name it has not seen, and new names are the whole point of NER.',
      'Lists are still useful: for closed sets (your product codes, your 200 branch cities), as a feature for a model, or to pre-label data for people to correct. They are a baseline, not a solution.',
    ],
    example: { title: 'When a list is enough', steps: [
      'The set of names is fixed and known (product SKUs).',
      'You can keep the list up to date.',
      'Names are not ambiguous in your texts.',
      'Otherwise, use it as a feature, not the model.',
    ] },
    note: { title: 'In AI', text: 'Production systems often combine both: spaCy’s EntityRuler adds pattern and list matches alongside the statistical model, so known codes are always found and new names are still caught.' },
    plain: [
      { term: 'gazetteer', means: 'A list of known names used for lookup.', everyday: 'A phone book.', ai: 'Dictionaries, EntityRuler patterns.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Names in the list', value: '1,176' },
      { label: 'F1, seen names', value: '0.876' },
      { label: 'F1, unseen names', value: '0.174', hot: true },
      { label: 'Recall, unseen', value: '0.103' },
    ],
    view: () => row(
      table({ title: 'gazetteer', cols: ['precision', 'recall', 'F1'],
        rows: [['0.897', '0.855', '0.876'], ['0.559', '0.103', '0.174']], lead: (i) => ['seen names', 'unseen names'][i], rowTone: (i) => (i === 1 ? 'drop' : '') }),
      col(codeBox(PY_GAZ, 'python', 'gazetteer.py'), output(OUT_GAZ, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Features',
    title: 'Baseline 2: a classifier per token, with context features',
    kind: 'Step',
    body: [
      'Classic NER (before deep learning) gave each token a set of <strong>features</strong> and trained a classifier. Here: the word’s <strong>shape</strong> (“Lahore” → Xx, “2024” → d), its last three letters, whether it starts the sentence, and the words before and after it. A logistic regression on these takes under a second to train.',
      'On unseen names and patterns it scores F1 <strong>0.747</strong>. Removing the word itself barely matters (<strong>0.737</strong>): the model leans on shape and neighbours (“joined ___”, “in ___”, “___ Motors”), which carry over to new names. That is the lesson for any NER model: it must learn context, not names.',
      'Its weakness: each token is decided alone, so the sequence can break the BIO rules. Its predictions on the unseen test have <strong>75</strong> invalid transitions, such as I-ORG right after O.',
    ],
    example: { title: 'Features of “Zenith” in “… that Zenith Motors paid”', steps: [
      'shape Xx, suffix “ith”, not first word.',
      'prev “that”, next “motors”.',
      'prev2 “confirm”, prev shape x.',
      'Model output: B-ORG.',
    ] },
    note: { title: 'In AI', text: 'This feature set plus a CRF (step 8) was the state of the art until about 2015, and it is still a sensible choice when you need a tiny, fast, explainable tagger.' },
    plain: [
      { term: 'word shape', means: 'A pattern of upper, lower and digit characters.', everyday: 'Seeing a capitalised word mid-sentence.', ai: 'A strong signal for names and numbers.' },
      { term: 'context window', means: 'The neighbouring words used as features.', everyday: 'Guessing a word from the words around it.', ai: 'prev, next, prev2 features.' },
    ],
    lines: part(6),
    facts: [
      { label: 'F1, seen', value: '1.000' },
      { label: 'F1, unseen', value: '0.747', hot: true },
      { label: 'Without the word', value: '0.737' },
      { label: 'Invalid transitions', value: '75' },
    ],
    view: () => row(
      table({ title: 'feature tagger, entity F1', cols: ['seen', 'unseen'],
        rows: [['1.000', '0.747'], ['1.000', '0.737']], lead: (i) => ['with the word', 'without the word'][i], colTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_FEAT, 'python', 'feature_tagger.py'), output(OUT_FEAT, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'BiLSTM',
    title: 'A neural tagger: why reading both ways matters',
    kind: 'Step',
    body: [
      'A neural tagger embeds each word (plus its shape) and runs an LSTM over the sentence (the RNNs lesson), then classifies every position. Unseen words all map to one “unknown” vector, so during training 25% of words are hidden on purpose (<strong>word dropout</strong>) to force the model to learn from context.',
      'Read left to right only, it scores F1 <strong>0.575</strong> on unseen names. Read both ways (a <strong>BiLSTM</strong>), <strong>0.763</strong>, a little above the feature tagger. The reason is the same as the encoder/decoder test in the Transformer Architecture lesson: “Zenith” is a person or a company depending on the word after it.',
      'Today the both-ways reader is usually a pretrained Transformer encoder (BERT, RoBERTa, DeBERTa) with a token-classification head. It brings knowledge of names and language from pretraining, which is how it reaches the low 90s on CoNLL-2003. Steps 9 and 10 cover what changes in practice.',
    ],
    example: { title: 'Why “Zenith” needs the right side', steps: [
      'Left: “Can … confirm that Zenith” → could be a person.',
      'Right: “Motors paid” → a company.',
      'Left-only model: has to guess.',
      'BiLSTM or encoder: sees both.',
    ] },
    note: { title: 'Watch out', text: 'Pad batches and ignore padded positions in the loss (label -100 here); otherwise the model is trained to predict padding and the loss looks better than it is.' },
    plain: [
      { term: 'BiLSTM', means: 'Two LSTMs, one reading forward and one backward, joined.', everyday: 'Reading a sentence, then reading it back.', ai: 'The NER workhorse before BERT.' },
      { term: 'word dropout', means: 'Hiding random words during training.', everyday: 'Practising with some words blanked out.', ai: 'Helps with unseen words.' },
    ],
    lines: part(7),
    facts: [
      { label: 'LSTM, left only', value: '0.575' },
      { label: 'BiLSTM', value: '0.763', hot: true },
      { label: 'Feature tagger', value: '0.747' },
      { label: 'Training time', value: 'about 5 s' },
    ],
    view: () => row(
      table({ title: 'entity F1', cols: ['seen', 'unseen'],
        rows: [['1.000', '0.575'], ['1.000', '0.763']], lead: (i) => ['LSTM, left only', 'BiLSTM'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_LSTM, 'python', 'bilstm_tagger.py'), output(OUT_LSTM, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Viterbi',
    title: 'Decoding whole sequences: what a CRF adds',
    kind: 'Step',
    body: [
      'Taking the best tag for each token on its own left <strong>76</strong> invalid transitions in the BiLSTM’s output. Instead, choose the best <strong>whole sequence</strong> that obeys the BIO rules. <strong>Viterbi</strong> does this efficiently: walk left to right keeping, for each tag, the best score of any valid path ending there, then trace back.',
      'Here the rules forbid 18 of the 64 tag pairs (8 tags: the data has no I-LOC because every city is one word). Same model, same probabilities, only the decoding changed: invalid transitions <strong>0</strong>, precision 0.762 → 0.821, F1 <strong>0.763 → 0.797</strong>.',
      'A <strong>CRF</strong> (conditional random field) layer goes one step further: it <strong>learns</strong> a score for every tag pair during training (high for B-PER → I-PER, very low for O → I-ORG) and decodes with the same Viterbi algorithm. BiLSTM-CRF was the standard NER model before BERT.',
    ],
    example: { title: 'Viterbi in four moves', steps: [
      'Start: only B- or O tags allowed.',
      'Each step: best previous tag that may lead here.',
      'Add this token’s log-probability.',
      'At the end, follow the back-pointers.',
    ] },
    note: { title: 'In AI', text: 'With BERT-style encoders the gain from a CRF is usually small, because the encoder already sees the whole sentence; many fine-tuned NER models use plain per-token classification plus a simple repair rule for stray I- tags.' },
    plain: [
      { term: 'Viterbi', means: 'An algorithm that finds the best path through a grid of choices.', everyday: 'Planning the fastest route stop by stop.', ai: 'Decoding for CRFs, HMMs, speech.' },
      { term: 'CRF', means: 'A layer that scores whole tag sequences using learned pair scores.', everyday: 'Grammar rules for labels.', ai: 'BiLSTM-CRF taggers.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Invalid, per token', value: '76' },
      { label: 'Invalid, Viterbi', value: '0' },
      { label: 'F1 per token', value: '0.763' },
      { label: 'F1 with Viterbi', value: '0.797', hot: true },
    ],
    view: () => row(
      table({ title: 'same BiLSTM, two decoders', cols: ['invalid', 'precision', 'F1'],
        rows: [['76', '0.762', '0.763'], ['0', '0.821', '0.797']], lead: (i) => ['best tag per token', 'Viterbi + BIO rules'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_VIT, 'python', 'viterbi.py'), output(OUT_VIT, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Subwords',
    title: 'Transformers read subwords; labels belong to words',
    kind: 'Step',
    body: [
      'A Transformer tagger reads <strong>subword tokens</strong> (the Tokenization lesson), but the labels are per word. With a WordPiece vocabulary of 3,000 trained on the course text, 8 words became <strong>27</strong> pieces: “Faisalabad” is 6 pieces (F ##a ##is ##al ##ab ##ad), “Zainab” 3. A full-size vocabulary splits less, but names are often split.',
      'The usual fix: use the tokenizer’s <strong>word_ids</strong> to see which word each piece came from, give the <strong>first piece</strong> the word’s label, and give every other piece <strong>-100</strong> so the loss ignores it. At prediction time, read the label from each word’s first piece.',
      'The other choice labels every piece (B-LOC, I-LOC, I-LOC, …). It gives more training signal but needs care when turning predictions back into words. Either works if training and decoding use the same rule.',
    ],
    example: { title: 'Aligning “Zainab”', steps: [
      'Pieces: Z, ##ain, ##ab (word 0).',
      'Labels: B-PER, -100, -100.',
      'Loss: only on “Z”.',
      'Prediction for the word: the label at “Z”.',
    ] },
    note: { title: 'In AI', text: 'In Hugging Face this is tokenizer(words, is_split_into_words=True) and word_ids(); AutoModelForTokenClassification and DataCollatorForTokenClassification then handle the rest. Forgetting the alignment silently shifts every label and is the most common bug in NER fine-tuning.' },
    plain: [
      { term: 'word_ids', means: 'For each subword piece, the index of the word it came from.', everyday: 'Page numbers telling you which chapter a page is in.', ai: 'tokenizer(...).word_ids().' },
      { term: '-100 label', means: 'A label value the loss ignores.', everyday: 'A question marked “not graded”.', ai: 'ignore_index in cross_entropy.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Words', value: '8' },
      { label: 'Subword pieces', value: '27', hot: true },
      { label: '“Faisalabad”', value: '6 pieces' },
      { label: 'Labelled pieces', value: '8 (first of each)' },
    ],
    view: () => row(
      table({ title: 'pieces per word', cols: ['pieces'],
        rows: [['3'], ['5'], ['2'], ['5'], ['4'], ['1'], ['6'], ['1']], lead: (i) => ['Zainab', 'Siddiqui', 'joined', 'Bluewave', 'Pharma', 'in', 'Faisalabad', '.'][i] }),
      col(codeBox(PY_SUB, 'python', 'subword_labels.py'), output(OUT_SUB, { title: 'Output', tone: (i) => ([1, 4, 9, 11, 16, 20, 21, 27].includes(i) ? 'keep' : '') })),
    ),
  },
  {
    label: 'Output',
    title: 'The output an app wants: entities with character offsets',
    kind: 'Step',
    body: [
      'An app does not want BIO tags; it wants a list of entities with their type, text and <strong>character offsets</strong> in the original string, so it can highlight them or store them. Here the trained BiLSTM with Viterbi read a sentence with names and wording it had never seen: “Can Nadia Shah confirm that Zenith Motors paid before 12 June 2025 ?”',
      'It returned PER “Nadia Shah” at characters 4 to 14, ORG “Zenith Motors” at 28 to 41, DATE “12 June 2025” at 54 to 66, as JSON. Offsets must come from the original text: if you cleaned or lower-cased the text first, map the positions back, or highlights land in the wrong place.',
      'For new projects there are three routes: a ready pipeline (spaCy, or a fine-tuned BERT NER model from Hugging Face) for standard types; fine-tuning your own encoder for custom types; or prompting an LLM to return JSON spans. Whichever you pick, measure it with entity-level F1 on your own labelled test set before trusting it.',
    ],
    example: { title: 'Choosing a route', steps: [
      'Standard types, quick start: spaCy or a pretrained NER model.',
      'Custom types, high volume: fine-tune an encoder.',
      'Few examples, low volume: LLM with JSON output.',
      'All three: score on your own test set.',
    ] },
    note: { title: 'Watch out', text: 'LLMs often return entity text that is not exactly in the input (fixed spelling, changed case) and no offsets. Check that each returned string is found in the text, and compute offsets yourself.' },
    plain: [
      { term: 'character offset', means: 'Where an entity starts and ends, counted in characters.', everyday: 'Line and column numbers in an editor.', ai: 'start and end in spaCy and Hugging Face output.' },
    ],
    lines: part(10),
    facts: [
      { label: 'PER', value: 'Nadia Shah (4 to 14)' },
      { label: 'ORG', value: 'Zenith Motors (28 to 41)' },
      { label: 'DATE', value: '12 June 2025 (54 to 66)' },
      { label: 'Names seen in training', value: 'none', hot: true },
    ],
    view: () => row(
      col(
        table({ title: 'returned entities', cols: ['text', 'start', 'end'],
          rows: [['Nadia Shah', '4', '14'], ['Zenith Motors', '28', '41'], ['12 June 2025', '54', '66']], lead: (i) => ['PER', 'ORG', 'DATE'][i] }),
        callout('Tag every token, score whole entities, test on unseen names, decode whole sequences.', 'hot'),
      ),
      col(codeBox(PY_OUT, 'python', 'entities_json.py'), output(OUT_OUT, { title: 'Output', tone: (i) => (i >= 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about named entity recognition',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 3 and 6 come up most: BIO tags, entity-level scoring, and why bidirectional models win. Be ready to tag a sentence by hand and to score a prediction at entity level (practice 1 and 2).',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'When you describe an NER system, say how you will test on names the model has never seen. It is the question interviewers are waiting for, and most candidates skip it.' },
    view: () => row(col(...NER_QA.slice(0, 5)), col(...NER_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no libraries.',
      'Exercises 1, 2 and 4 are the whiteboard questions; 5 is the alignment step you will write when fine-tuning a Transformer for NER.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Add a character-level feature to the BiLSTM in step 7 (embed each word’s characters and run a small CNN or LSTM over them, as in the Lample 2016 tagger). Does unseen-name F1 go past 0.80 before Viterbi?' },
    lines: part(11),
    view: () => row(
      col(...NER_PRACTICE_CARDS),
      col(
        codeBox(NER_PY_PRACTICE, 'python', 'practice.py'),
        output(NER_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
