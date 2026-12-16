// 07 · Tokenization: how text becomes the numbers a model reads. Characters,
// words and subwords and the unknown-word problem, normalisation and UTF-8
// bytes, byte-pair encoding by hand and trained on this course's own text,
// encoding new words with learned merges, WordPiece (BERT) and greedy longest
// match, a real byte-level BPE tokenizer with ids, offsets, special tokens,
// padding and truncation, choosing the vocabulary size, counting tokens for
// context windows and cost, and the traps (spaces, case, numbers, the wrong
// tokenizer).
//
// Every output below was printed by Python 3.13 with the Hugging Face
// tokenizers library 0.23.3 (run, not typed). The corpus is the text of the
// course's own lessons in sections 01 to 06, read from the repo by part 1, so
// numbers can shift a little as lessons change. Snippets share one session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_TOKENS = String.raw`# Text to numbers: characters, words or pieces
import re, glob, html
texts = []
for f in sorted(glob.glob("app/src/course/lessons/*.ts")):     # run from the repo root
    src = open(f, encoding="utf-8").read()
    if re.search(r"id: '0[1-6]-", src):                          # sections 01 to 06
        for s in re.findall(r"'((?:[^'\\\n]|\\.){60,})'", src):
            texts.append(html.unescape(re.sub(r"<[^>]+>", "", s.replace("\\'", "'"))))
corpus = "\n".join(texts)
open("corpus.txt", "w", encoding="utf-8").write(corpus)
print("corpus:", f"{len(corpus):,} characters,", f"{len(corpus.split()):,} words")
s = "Tokenizers turn text into numbers."
print("characters:", len(s), list(s[:8]))
print("words:", s.split())
words = re.findall(r"\w+|[^\w\s]", corpus.lower())
cut = int(len(words) * 0.9)
vocab = set(words[:cut])
unseen = [w for w in words[cut:] if w not in vocab]
print("word vocabulary:", f"{len(vocab):,}")
print("unseen words in the last 10%:", f"{len(unseen):,} of {len(words) - cut:,} ({len(unseen) / (len(words) - cut):.1%})")
print("examples:", sorted(w for w in set(unseen) if w.isalpha())[:6])
print("character vocabulary:", len(set(corpus)))`;
const OUT_TOKENS = String.raw`corpus: 798,233 characters, 147,022 words
characters: 34 ['T', 'o', 'k', 'e', 'n', 'i', 'z', 'e']
words: ['Tokenizers', 'turn', 'text', 'into', 'numbers.']
word vocabulary: 6,488
unseen words in the last 10%: 582 of 19,890 (2.9%)
examples: ['abuse', 'accelerator', 'according', 'allowing', 'aloud', 'ambiguous']
character vocabulary: 171`;
const PY_BYTES = String.raw`# Before splitting: normalise, pre-split, think in bytes
import unicodedata
a, b = "café", "café"                 # é as one code point, or e + accent
print("same text?", a == b, "| lengths", len(a), len(b), "| after NFC:", unicodedata.normalize("NFC", b) == a)
print("NFKC:", unicodedata.normalize("NFKC", "ﬁne ①"))
for t in ["hello", "café", "سلام", "你好", "👋"]:
    print(f"{t}: {len(t)} characters, {len(t.encode('utf-8'))} UTF-8 bytes")
# a simplified version of GPT-2's pre-splitting pattern: a space stays glued to the next word
pat = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+")
print(pat.findall("I've trained 3 models, haven't I?"))`;
const OUT_BYTES = String.raw`same text? False | lengths 4 5 | after NFC: True
NFKC: fine 1
hello: 5 characters, 5 UTF-8 bytes
café: 4 characters, 5 UTF-8 bytes
سلام: 4 characters, 8 UTF-8 bytes
你好: 2 characters, 6 UTF-8 bytes
👋: 1 characters, 4 UTF-8 bytes
['I', "'ve", ' trained', ' 3', ' models', ',', ' haven', "'t", ' I', '?']`;
const PY_BPE1 = String.raw`# Byte-pair encoding by hand: merge the most frequent pair, repeat
from collections import Counter
def pair_counts(words):
    c = Counter()
    for w, n in words.items():
        s = w.split()
        for p in zip(s, s[1:]):
            c[p] += n
    return c
def merge(words, pair):
    pat = re.compile(r"(?<!\S)" + re.escape(" ".join(pair)) + r"(?!\S)")
    return {pat.sub("".join(pair), w): n for w, n in words.items()}
toy = {"l o w _": 5, "l o w e r _": 2, "n e w e s t _": 6, "w i d e s t _": 3}   # _ marks a word's end
for step in range(1, 7):
    c = pair_counts(toy)
    best = max(c, key=c.get)
    toy = merge(toy, best)
    print(step, best, c[best], "->", " | ".join(toy))`;
const OUT_BPE1 = String.raw`1 ('e', 's') 9 -> l o w _ | l o w e r _ | n e w es t _ | w i d es t _
2 ('es', 't') 9 -> l o w _ | l o w e r _ | n e w est _ | w i d est _
3 ('est', '_') 9 -> l o w _ | l o w e r _ | n e w est_ | w i d est_
4 ('l', 'o') 7 -> lo w _ | lo w e r _ | n e w est_ | w i d est_
5 ('lo', 'w') 7 -> low _ | low e r _ | n e w est_ | w i d est_
6 ('n', 'e') 6 -> low _ | low e r _ | ne w est_ | w i d est_`;
const PY_BPE2 = String.raw`# Train BPE on the course text and watch words shrink
import time
freq = Counter(re.findall(r"[a-z]+", corpus.lower()))
words = {" ".join(w) + " _": n for w, n in freq.items()}
def per_word(words):
    return sum(len(w.split()) * n for w, n in words.items()) / sum(words.values())
merges, t0 = [], time.time()
print("merges 0: tokens per word", round(per_word(words), 2))
for k in range(1, 1001):
    c = pair_counts(words)
    best = max(c, key=c.get)
    merges.append(best)
    words = merge(words, best)
    if k in (10, 100, 300, 1000):
        print(f"merges {k}: tokens per word {per_word(words):.2f}")
print("first 10 merges:", ["".join(p) for p in merges[:10]])
print("merges 991-1000:", ["".join(p) for p in merges[990:]])
print(f"trained in {time.time() - t0:.0f} s")`;
const OUT_BPE2 = String.raw`merges 0: tokens per word 5.27
merges 10: tokens per word 4.31
merges 100: tokens per word 2.84
merges 300: tokens per word 2.12
merges 1000: tokens per word 1.49
first 10 merges: ['e_', 's_', 't_', 'th', 'n_', 'd_', 'er', 'the_', 'in', 'an']
merges 991-1000: ['query_', 'while_', 'tten_', 'outputs_', 'sting_', 'ars_', 'printed_', 'scik', 'scikit_', 'stri']
trained in 9 s`;
const PY_ENCODE = String.raw`# Encoding a new word: apply the merges in the order they were learned
rank = {p: i for i, p in enumerate(merges)}
def bpe(word):
    s = list(word) + ["_"]
    while len(s) > 1:
        pairs = [(rank.get(p, 10**9), i) for i, p in enumerate(zip(s, s[1:]))]
        r, i = min(pairs)
        if r == 10**9:
            break
        s[i:i + 2] = [s[i] + s[i + 1]]
    return s
for w in ["learning", "tokenization", "backpropagation", "jalalpur", "zzz"]:
    print(w, "->", bpe(w))
print("decoded:", "".join(bpe("tokenization")).replace("_", " "))`;
const OUT_ENCODE = String.raw`learning -> ['learning_']
tokenization -> ['tok', 'en', 'i', 'z', 'ation_']
backpropagation -> ['back', 'pro', 'pa', 'g', 'ation_']
jalalpur -> ['j', 'al', 'al', 'p', 'ur', '_']
zzz -> ['z', 'z', 'z_']
decoded: tokenization `;
const PY_WP = String.raw`# WordPiece (BERT): ## marks a piece inside a word; greedy longest match
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, normalizers, decoders
wp = Tokenizer(models.WordPiece(unk_token="[UNK]"))
wp.normalizer = normalizers.BertNormalizer(lowercase=True)
wp.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
wp.train(["corpus.txt"], trainers.WordPieceTrainer(vocab_size=3000, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"], show_progress=False))
vocab = wp.get_vocab()
def wordpiece(word):                   # what the library does, written out
    out, start = [], 0
    while start < len(word):
        end = len(word)
        while end > start:
            piece = word[start:end] if start == 0 else "##" + word[start:end]
            if piece in vocab:
                break
            end -= 1
        if end == start:
            return ["[UNK]"]           # no piece fits: the whole word is unknown
        out.append(piece)
        start = end
    return out
for w in ["tokenization", "backpropagation", "misclassified", "jalalpur", "سلام"]:
    print(w, "->", wordpiece(w), "| library:", wp.encode(w).tokens)
print("vocabulary:", wp.get_vocab_size(), "| pieces starting with ##:", sum(t.startswith("##") for t in vocab))`;
const OUT_WP = String.raw`tokenization -> ['token', '##ization'] | library: ['token', '##ization']
backpropagation -> ['backpropagation'] | library: ['backpropagation']
misclassified -> ['mis', '##class', '##if', '##ied'] | library: ['mis', '##class', '##if', '##ied']
jalalpur -> ['j', '##al', '##al', '##p', '##ur'] | library: ['j', '##al', '##al', '##p', '##ur']
سلام -> ['[UNK]'] | library: ['[UNK]']
vocabulary: 3000 | pieces starting with ##: 718`;
const PY_LIB = String.raw`# A real tokenizer: byte-level BPE, ids, offsets, special tokens, padding
from tokenizers import processors
bpe_tok = Tokenizer(models.BPE())
bpe_tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
bpe_tok.decoder = decoders.ByteLevel()
bpe_tok.train(["corpus.txt"], trainers.BpeTrainer(vocab_size=4000, special_tokens=["<pad>", "<bos>", "<eos>"],
              initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
e = bpe_tok.encode("The model overfits.")
print("tokens:", e.tokens)
print("ids:", e.ids)
print("offsets:", e.offsets)
print("decoded:", bpe_tok.decode(e.ids))
print("Urdu, no unknowns:", bpe_tok.encode("سلام").tokens)
bpe_tok.post_processor = processors.TemplateProcessing(single="<bos> $A <eos>", special_tokens=[("<bos>", 1), ("<eos>", 2)])
bpe_tok.enable_padding(pad_id=0, pad_token="<pad>")
bpe_tok.enable_truncation(max_length=8)
for e in bpe_tok.encode_batch(["Attention is all you need.", "Hi", "A very long sentence that will not fit in eight tokens."]):
    print(e.ids, e.attention_mask)
bpe_tok.no_padding(); bpe_tok.no_truncation(); bpe_tok.post_processor = None`;
const OUT_LIB = String.raw`tokens: ['The', 'Ġmodel', 'Ġoverf', 'its', '.']
ids: [346, 377, 3189, 569, 16]
offsets: [(0, 3), (3, 9), (9, 15), (15, 18), (18, 19)]
decoded: The model overfits.
Urdu, no unknowns: ['Ø', '³', 'Ù', 'Ħ', 'Ø', '§', 'Ù', 'ħ']
[1, 2796, 297, 531, 345, 747, 16, 2] [1, 1, 1, 1, 1, 1, 1, 1]
[1, 42, 75, 2, 0, 0, 0, 0] [1, 1, 1, 1, 0, 0, 0, 0]
[1, 35, 1766, 998, 2418, 372, 1650, 2] [1, 1, 1, 1, 1, 1, 1, 1]`;
const PY_VOCAB = String.raw`# Vocabulary size: shorter sequences against a bigger embedding table
held = open("corpus.txt", encoding="utf-8").read()[-80000:]
n_words = len(held.split())
urdu = "مصنوعی ذہانت سیکھنا آسان ہے"          # "learning AI is easy"
print("vocab | tokens per word | 2,048 tokens hold | embedding params at d=768 | tokens per character: English, Urdu")
for v in (300, 1000, 4000, 16000):
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.train(["corpus.txt"], trainers.BpeTrainer(vocab_size=v, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    tpw = len(t.encode(held).ids) / n_words
    u = len(t.encode(urdu).ids) / len(urdu)
    en = len(t.encode(held).ids) / len(held)
    print(f"{v:>6,} | {tpw:.2f} | {2048 / tpw:,.0f} words | {v * 768:,} | {en:.2f}, {u:.2f}")`;
const OUT_VOCAB = String.raw`vocab | tokens per word | 2,048 tokens hold | embedding params at d=768 | tokens per character: English, Urdu
   300 | 4.11 | 499 words | 230,400 | 0.72, 1.85
 1,000 | 2.25 | 912 words | 768,000 | 0.40, 1.85
 4,000 | 1.59 | 1,288 words | 3,072,000 | 0.28, 1.85
16,000 | 1.39 | 1,477 words | 12,288,000 | 0.24, 1.85`;
const PY_COUNT = String.raw`# Counting tokens: context windows and cost
tpw = len(bpe_tok.encode(held).ids) / n_words
prompt = 1500                                     # tokens sent per request
answer = 400                                      # tokens generated per request
price_in, price_out = 3.00, 15.00                 # example prices in $ per million tokens
requests = 10_000
cost = requests * (prompt * price_in + answer * price_out) / 1e6
print(f"words per token on this text: {1 / tpw:.2f}")
print(f"a 1,500-token prompt holds about {prompt / tpw:,.0f} words")
print(f"{requests:,} requests: {requests * prompt:,} input + {requests * answer:,} output tokens = $" + format(cost, ",.2f"))
print(f"an 8,192-token window, minus a 1,000-token answer, holds {(8192 - 1000) / tpw:,.0f} words of context")`;
const OUT_COUNT = String.raw`words per token on this text: 0.63
a 1,500-token prompt holds about 943 words
10,000 requests: 15,000,000 input + 4,000,000 output tokens = $105.00
an 8,192-token window, minus a 1,000-token answer, holds 4,522 words of context`;
const PY_TRAPS = String.raw`# Traps: spaces, case, numbers, and the wrong tokenizer
for s in ["hello", " hello", "Hello", "HELLO"]:
    print(repr(s), bpe_tok.encode(s).tokens)
for s in ["2026", "12345678", "3.14159"]:
    print(s, bpe_tok.encode(s).tokens)
s = "The loss went down.  "
print("round trip exact:", bpe_tok.decode(bpe_tok.encode(s).ids) == s)
ids = bpe_tok.encode("gradient descent").ids
print("same ids, wrong tokenizer:", ids, "->", wp.decode(ids))`;
const OUT_TRAPS = String.raw`'hello' ['he', 'l', 'lo']
' hello' ['Ġhel', 'lo']
'Hello' ['H', 'el', 'lo']
'HELLO' ['H', 'E', 'L', 'LO']
2026 ['2026']
12345678 ['12', '3', '45', '67', '8']
3.14159 ['3', '.', '1', '41', '5', '9']
round trip exact: True
same ids, wrong tokenizer: [938, 2142, 2078] -> ##ages spot sales`;
const TOK_PY_PRACTICE = String.raw`# P1. One BPE step: which pair is merged first?
from collections import Counter
words = {"h u g _": 10, "p u g _": 5, "p u n _": 12, "b u n _": 4, "h u g s _": 5}
c = Counter()
for w, n in words.items():
    s = w.split()
    for p in zip(s, s[1:]):
        c[p] += n
print("P1", c.most_common(3))
# P2. Characters and UTF-8 bytes
for t in ["AI", "naïve", "ذہانت"]:
    print("P2", t, len(t), len(t.encode("utf-8")))
# P3. Apply learned merges, in order, to "lowest"
merges = [("e", "s"), ("es", "t"), ("l", "o"), ("lo", "w"), ("est", "_")]
s = list("lowest") + ["_"]
for a, b in merges:
    i = 0
    while i < len(s) - 1:
        if s[i] == a and s[i + 1] == b:
            s[i:i + 2] = [a + b]
        else:
            i += 1
print("P3", s)
# P4. WordPiece greedy longest match with a tiny vocabulary
vocab = {"un", "##aff", "##able", "##a", "##ff", "aff", "able"}
def wp(word):
    out, i = [], 0
    while i < len(word):
        for j in range(len(word), i, -1):
            piece = word[i:j] if i == 0 else "##" + word[i:j]
            if piece in vocab:
                out.append(piece); i = j; break
        else:
            return ["[UNK]"]
    return out
print("P4", wp("unaffable"), wp("unable"))
# P5. Embedding table size and API cost
print("P5", f"{50_257 * 768:,} params", "$" + format((2_000 * 3_000 * 3 + 2_000 * 500 * 15) / 1e6, ".2f"))`;
const TOK_OUT_PRACTICE = String.raw`P1 [(('u', 'g'), 20), (('p', 'u'), 17), (('u', 'n'), 16)]
P2 AI 2 2
P2 naïve 5 6
P2 ذہانت 5 10
P3 ['low', 'est_']
P4 ['un', '##aff', '##able'] ['un', '##able']
P5 38,597,376 params $33.00`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['text to tokens', PY_TOKENS],
  ['normalising and bytes', PY_BYTES],
  ['BPE by hand', PY_BPE1],
  ['training BPE', PY_BPE2],
  ['encoding with merges', PY_ENCODE],
  ['WordPiece', PY_WP],
  ['a real tokenizer', PY_LIB],
  ['vocabulary size', PY_VOCAB],
  ['counting tokens and cost', PY_COUNT],
  ['traps', PY_TRAPS],
  ['practice: solutions', TOK_PY_PRACTICE],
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

const TOK_QA = [
  card('1. What is a token, and why not use words or characters?', 'A token is the unit a model reads, turned into an id. Words give a huge vocabulary and unknown words (2.9% of the held-out course text was unseen, step 1). Characters never fail but make sequences long. Subwords sit between: common words stay whole, rare ones split into known pieces.'),
  card('2. Explain how BPE is trained.', 'Start from characters (or bytes). Count every adjacent pair across the corpus, weighted by word frequency, merge the most frequent pair into a new symbol, and repeat until the vocabulary is the size you want. The merges, in order, are the tokenizer (step 3: e+s, then es+t, then est+_).'),
  card('3. How does BPE encode a word it never saw?', 'Split it into characters, then apply the learned merges in the order they were learned until none applies. A new word becomes known pieces, so nothing is unknown: “jalalpur” became j, al, al, p, ur (step 5).'),
  card('4. BPE vs WordPiece vs Unigram?', 'BPE merges the most frequent pair (GPT, Llama). WordPiece picks the pair that most raises the likelihood, roughly count(ab) ÷ (count(a)·count(b)), and encodes by greedy longest match with ## for inner pieces (BERT). Unigram (SentencePiece) starts big and prunes pieces that least hurt the likelihood (T5).'),
  card('5. What is byte-level BPE and why do GPT models use it?', 'The base alphabet is the 256 byte values, not characters, so any text in any language or emoji can be encoded and there is never an unknown token. The cost: languages missing from the training text cost more, about 2 tokens per Urdu letter here (step 8).'),
  card('6. How do you choose the vocabulary size?', 'Bigger means fewer tokens per word (4.11 at 300, 1.39 at 16,000 on held-out text) so more text fits in the context and runs cost less, but a bigger embedding and output layer and rarer pieces with less training each. Real models use about 30k (BERT) to 50k (GPT-2) to 128k (Llama 3) and more for many languages.'),
  card('7. What do padding, truncation and the attention mask do?', 'Batches need equal lengths. Short inputs are padded with a pad id and the attention mask marks those positions 0 so the model ignores them; long ones are cut to the maximum length. Special tokens like [CLS], [SEP] or bos/eos are added by the post-processor (step 7).'),
  card('8. Why do “hello” and “ hello” give different tokens?', 'Byte-level BPE keeps the leading space as part of the token (Ġ in GPT-2), and case changes the bytes too, so “hello”, “ hello”, “Hello” and “HELLO” all split differently (step 10). It matters for prompts, few-shot formatting and when you compare token counts.'),
  card('9. Why are LLMs bad at counting letters or doing arithmetic on long numbers?', 'They never see the letters: “strawberry” is a few tokens, not ten characters, and 12345678 split as 12, 3, 45, 67, 8 here (step 10), so digit positions are inconsistent. Some tokenizers split numbers into single digits to help with maths.'),
  card('10. How do you estimate the cost of an LLM feature?', 'Count tokens with the model’s own tokenizer, not words: input tokens × input price + output tokens × output price, per request, times requests. 10,000 requests of 1,500 in and 400 out at example prices of $3 and $15 per million came to $105 (step 9).'),
];

const TOK_PRACTICE_CARDS = [
  card('P1. First BPE merge', 'Words: hug ×10, pug ×5, pun ×12, bun ×4, hugs ×5. Count the pairs. Which is merged first?'),
  card('P2. Bytes', 'How many characters and UTF-8 bytes are “AI”, “naïve” and “ذہانت”?'),
  card('P3. Apply merges', 'Merges in order: e+s, es+t, l+o, lo+w, est+_. Encode “lowest_”.'),
  card('P4. WordPiece', 'Vocabulary: un, ##aff, ##able, ##a, ##ff, aff, able. Greedy longest match on “unaffable” and “unable”.'),
  card('P5. Sizing', 'GPT-2 has 50,257 tokens and d = 768: how many embedding parameters? And 2,000 requests of 3,000 input and 500 output tokens at $3 and $15 per million?'),
  card('Check yourself', 'P1: (u, g) with 20 beats (p, u) 17 and (u, n) 16. P3: low, est_. P4: un ##aff ##able and un ##able. P5: 38,597,376 and $33.00.', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '07-tokenization',
  code,
  factsTitle: 'Tokenization',
  factsFoot: 'A model never sees letters or words, only token ids: count in tokens, and use the model’s own tokenizer.',
  steps: [
  {
    label: 'Tokens',
    title: 'Text to numbers: characters, words or pieces',
    kind: 'Concept',
    body: [
      'A model can only do arithmetic on numbers, so text is first cut into <strong>tokens</strong> and each token is replaced by its id in a fixed list, the <strong>vocabulary</strong>. The tokenizer is the first and last thing in every language model: ids in, ids out.',
      'There are three ways to cut. <strong>Characters</strong>: a tiny vocabulary (171 different characters in the course text) and nothing is ever unknown, but sequences get long. <strong>Words</strong>: short sequences, but a huge vocabulary, and words never seen in training are a problem. Training a word vocabulary on the first 90% of the course text and reading the last 10%, <strong>2.9%</strong> of the words were unseen (582 of 19,890), ordinary words like “accelerator” and “ambiguous”.',
      'Modern models use <strong>subwords</strong>: common words stay whole, rare words split into known pieces. The rest of this lesson builds that, starting from this course’s own text (147,022 words, saved as corpus.txt for later parts).',
    ],
    example: { title: 'One sentence, three ways', steps: [
      'Characters: 34 tokens for “Tokenizers turn text into numbers.”',
      'Words: 5, with the full stop stuck to “numbers.”',
      'Subwords (step 7): about one token per common word, more for rare ones.',
      'Rule of thumb for English: 1 token ≈ ¾ of a word with a large vocabulary.',
    ] },
    note: { title: 'In AI', text: 'Everything about an LLM is counted in tokens: the context window, the price, the speed (tokens per second) and the training data (trillions of tokens). Knowing how text becomes tokens explains a lot of odd model behaviour.' },
    plain: [
      { term: 'token', means: 'One unit of text the model reads, stored as an id.', everyday: 'A puzzle piece.', ai: '“ model” is one token in GPT-style tokenizers.' },
      { term: 'vocabulary', means: 'The fixed list of all tokens, each with an id.', everyday: 'A numbered dictionary.', ai: 'GPT-2 has 50,257 entries.' },
      { term: 'out-of-vocabulary (OOV)', means: 'A word the tokenizer has no entry for.', everyday: 'A word not in your dictionary.', ai: 'Subwords and bytes remove the problem.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Course text', value: '147,022 words' },
      { label: 'Word vocabulary', value: '6,488' },
      { label: 'Unseen words, last 10%', value: '2.9%', hot: true },
      { label: 'Characters used', value: '171' },
    ],
    view: () => row(
      table({ title: 'three ways to cut text', cols: ['vocabulary', 'sequence', 'unknowns'],
        rows: [['small (171)', 'long', 'none'], ['huge (6,488+)', 'short', '2.9% unseen'], ['chosen size', 'medium', 'none']],
        lead: (i) => ['characters', 'words', 'subwords'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 1 ? 'drop' : '') }),
      col(codeBox(PY_TOKENS, 'python', 'tokens.py'), output(OUT_TOKENS, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Bytes',
    title: 'Before splitting: normalise, pre-split, think in bytes',
    kind: 'Step',
    body: [
      'Text that looks the same can be stored differently. “café” can be 4 code points (é as one) or 5 (e plus an accent mark): Python says the two are <strong>not equal</strong> until both are <strong>normalised</strong> (NFC). NFKC goes further and folds look-alikes, so the ligature “ﬁ” becomes “fi” and “①” becomes “1”. Tokenizers normalise first so the same word always gets the same tokens.',
      'Computers store text as <strong>UTF-8 bytes</strong>: 1 byte for English letters, 2 for é and for Urdu or Arabic letters (“سلام” is 4 characters, 8 bytes), 3 for Chinese, 4 for an emoji. Byte-level tokenizers (step 7) start from these 256 byte values, which is why they can read any language.',
      'Next comes <strong>pre-splitting</strong>: cutting text into rough chunks so merges never cross them. GPT-2 uses a pattern that keeps contractions apart and glues a space to the start of the next word: “ trained”, “ 3”, “ haven”, “’t”.',
    ],
    example: { title: 'Pipeline of every tokenizer', steps: [
      'Normalise: Unicode form, maybe lower-case, strip accents (BERT uncased).',
      'Pre-split: words, spaces, punctuation, digits.',
      'Model: BPE, WordPiece or Unigram cuts each chunk into tokens.',
      'Post-process: add special tokens like [CLS] or <bos>.',
    ] },
    note: { title: 'Watch out', text: 'Lower-casing and stripping accents shrink the vocabulary but lose information (“US” and “us” become one word). Cased models keep case; check which one your model uses, and never normalise differently from how the tokenizer was trained.' },
    plain: [
      { term: 'Unicode normalisation', means: 'Rewriting text into one standard form.', everyday: 'Writing all dates as YYYY-MM-DD.', ai: 'NFC or NFKC before tokenising.' },
      { term: 'UTF-8', means: 'The common way to store text as 1 to 4 bytes per character.', everyday: 'Short letters for common sounds, longer for rare ones.', ai: 'The base alphabet of byte-level BPE.' },
      { term: 'pre-tokenization', means: 'A rough first split before the real tokenizer runs.', everyday: 'Cutting a cake into slices before cutting bites.', ai: 'Stops merges across words.' },
    ],
    lines: part(2),
    facts: [
      { label: '“café” forms', value: '4 or 5 code points' },
      { label: '“سلام”', value: '4 chars, 8 bytes', hot: true },
      { label: 'Emoji', value: '4 bytes' },
      { label: 'Byte values', value: '256' },
    ],
    view: () => row(
      table({ title: 'characters and UTF-8 bytes', cols: ['characters', 'bytes'],
        rows: [['5', '5'], ['4', '5'], ['4', '8'], ['2', '6'], ['1', '4']], lead: (i) => ['hello', 'café', 'سلام', '你好', '👋'][i], rowTone: (i) => (i === 2 ? 'hot' : '') }),
      col(codeBox(PY_BYTES, 'python', 'bytes.py'), output(OUT_BYTES, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 7 ? 'keep' : '') })),
    ),
  },
  {
    label: 'BPE by hand',
    title: 'Byte-pair encoding: merge the most frequent pair, repeat',
    kind: 'Step',
    body: [
      '<strong>Byte-pair encoding (BPE)</strong> learns pieces from data. Start with every word split into characters plus an end-of-word mark (_), each word weighted by how often it appears: low ×5, lower ×2, newest ×6, widest ×3.',
      'Count every pair of neighbouring symbols. “e s” appears in newest (6) and widest (3): <strong>9</strong>. Merge the most frequent pair into one new symbol everywhere, add it to the vocabulary, and count again. After merges e+s, es+t and est+_ the ending “est_” is one token; then l+o and lo+w make “low”.',
      'Each merge adds one token, so you stop when the vocabulary reaches the size you chose. The list of merges, <strong>in order</strong>, is the trained tokenizer. Ties (s+t also had 9) are broken by a fixed rule, here the first pair seen.',
    ],
    example: { title: 'The six merges', steps: [
      '1. e + s (9) → es,  2. es + t (9) → est,  3. est + _ (9) → est_.',
      '4. l + o (7) → lo,  5. lo + w (7) → low.',
      '6. n + e (6) → ne.',
      'Now “newest” is ne w est_: 3 tokens instead of 7.',
    ] },
    note: { title: 'In AI', text: 'This is the method of Sennrich et al. (2016) for translation. GPT-2, GPT-4, Llama and most LLMs use BPE, run on bytes instead of characters and trained on huge corpora, with 50,000 to 200,000 merges.' },
    plain: [
      { term: 'BPE', means: 'Learning tokens by repeatedly merging the most frequent neighbouring pair.', everyday: 'Making shorthand for letter pairs you write most often.', ai: 'The tokenizer of GPT and Llama models.' },
      { term: 'merge rule', means: 'One learned instruction: join these two symbols.', everyday: 'A shorthand entry: “th” is one squiggle.', ai: 'GPT-2 has 50,000 of them.' },
    ],
    lines: part(3),
    facts: [
      { label: 'First merge', value: 'e + s (9)', hot: true },
      { label: '“newest”', value: '7 → 3 tokens' },
      { label: 'Stop when', value: 'vocabulary full' },
      { label: 'Tokenizer is', value: 'ordered merges' },
    ],
    view: () => row(
      table({ title: 'pair counts before merge 1', cols: ['count', 'from'],
        rows: [['9', 'newest 6 + widest 3'], ['9', 'newest 6 + widest 3'], ['8', 'newest 6 + lower 2'], ['7', 'low 5 + lower 2']],
        lead: (i) => ['e s', 's t', 'w e', 'l o'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_BPE1, 'python', 'bpe_by_hand.py'), output(OUT_BPE1, { title: 'Output', tone: (i) => (i === 2 || i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Train BPE',
    title: 'Train BPE on the course text and watch words shrink',
    kind: 'Step',
    body: [
      'The same two functions, run on every word of the course (lower-cased letters only). Before any merge the average word is <strong>5.27</strong> tokens (its letters plus the end mark). After 100 merges it is 2.84, after 300 it is 2.12, and after <strong>1,000</strong> merges <strong>1.49</strong>, all in about 10 seconds.',
      'The first merges are the most common endings and words of English: e_, s_, t_, th, then the_ as merge 8. Later merges are whole course words: query_, outputs_, printed_, scikit_. A tokenizer reflects its training text: a model trained on code learns tokens for indentation and keywords.',
      'Each merge helps less than the one before, because the most frequent pairs are taken first. That shape decides the vocabulary size trade-off in step 8.',
    ],
    example: { title: 'Tokens per word as merges grow', steps: [
      '0 merges: 5.27.',
      '100 merges: 2.84 (almost halved).',
      '300 merges: 2.12.',
      '1,000 merges: 1.49.',
    ] },
    note: { title: 'Watch out', text: 'This loop recounts every pair after each merge, which is fine for 1,000 merges on 6,000 words and far too slow for real corpora. Real trainers update only the counts a merge changes and are written in Rust or C++, which is why you use a library (step 7).' },
    plain: [
      { term: 'compression', means: 'Fewer tokens for the same text.', everyday: 'Zipping a file.', ai: 'Tokens per word, or characters per token.' },
      { term: 'training corpus', means: 'The text a tokenizer or model learns from.', everyday: 'The books you learned a language from.', ai: 'Decides which pieces become whole tokens.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Merges 0', value: '5.27 tokens/word' },
      { label: 'Merges 100', value: '2.84' },
      { label: 'Merges 1,000', value: '1.49', hot: true },
      { label: 'Merge 8', value: 'the_' },
    ],
    view: () => row(
      table({ title: 'tokens per word on the course text', cols: ['tokens per word'],
        rows: [['5.27'], ['4.31'], ['2.84'], ['2.12'], ['1.49']], lead: (i) => `${[0, 10, 100, 300, 1000][i].toLocaleString('en')} merges`, rowTone: (i) => (i === 4 ? 'keep' : '') }),
      col(codeBox(PY_BPE2, 'python', 'train_bpe.py'), output(OUT_BPE2, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Encode',
    title: 'Encoding a new word: apply the merges in learned order',
    kind: 'Step',
    body: [
      'To encode a word, split it into characters and apply the merges: always the pair with the <strong>earliest</strong> merge rank first, until no pair has a rule. The result is the same pieces training would have made.',
      'Frequent words come out whole: “learning” is one token. Rarer ones split into known pieces: “tokenization” → tok, en, i, z, ation_. A word the corpus never contained still works: “jalalpur” → j, al, al, p, ur, _. Nothing is ever unknown, because single characters are always in the vocabulary.',
      '<strong>Decoding</strong> is joining the pieces and turning _ back into a space. Encoding then decoding must give back the original text, which is the first test of any tokenizer.',
    ],
    example: { title: 'Encoding “zzz”', steps: [
      'Start: z, z, z, _.',
      'Rules: z+_ exists (rare word endings), z+z does not.',
      'Result: z, z, z_.',
      'Three tokens for three letters: rare text costs more tokens.',
    ] },
    note: { title: 'In AI', text: 'Because rare words cost more tokens, names, typos, code and non-English text all use up the context window and the budget faster. Some odd model errors come from a word split into unexpected pieces.' },
    plain: [
      { term: 'merge rank', means: 'The position of a merge in the learned list.', everyday: 'Which shorthand you learned first.', ai: 'Lower rank is applied first.' },
      { term: 'decode', means: 'Turning ids back into text.', everyday: 'Reading shorthand back aloud.', ai: 'Done for every generated token.' },
    ],
    lines: part(5),
    facts: [
      { label: '“learning”', value: '1 token' },
      { label: '“tokenization”', value: '5 tokens' },
      { label: '“jalalpur”', value: '6 tokens', hot: true },
      { label: 'Unknown tokens', value: 'none' },
    ],
    view: () => row(
      table({ title: 'learned merges at work', cols: ['pieces'],
        rows: [['learning_'], ['tok · en · i · z · ation_'], ['back · pro · pa · g · ation_'], ['j · al · al · p · ur · _']],
        lead: (i) => ['learning', 'tokenization', 'backpropagation', 'jalalpur'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_ENCODE, 'python', 'encode.py'), output(OUT_ENCODE, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'WordPiece',
    title: 'WordPiece (BERT): ## pieces and greedy longest match',
    kind: 'Step',
    body: [
      '<strong>WordPiece</strong>, used by BERT, also builds pieces from characters, but picks the merge that most improves the likelihood of the data, roughly count(ab) ÷ (count(a) × count(b)). That favours pairs that belong together over pairs that are just common.',
      'It marks pieces <strong>inside</strong> a word with ##: “tokenization” → token, ##ization. Encoding is <strong>greedy longest match</strong>: take the longest vocabulary entry that starts the word, then the longest ## entry for the rest, and so on. The 15-line function here gives exactly what the library gives.',
      'If no piece fits, the <strong>whole word</strong> becomes [UNK]: the Urdu “سلام” did, because its letters were not in this English corpus. That is the weakness byte-level BPE fixes.',
    ],
    example: { title: 'Greedy on “misclassified”', steps: [
      'Longest vocabulary entry at the start: mis.',
      'Longest ## entry next: ##class.',
      'Then ##if, then ##ied.',
      'Result: mis ##class ##if ##ied.',
    ] },
    note: { title: 'In AI', text: 'BERT’s original vocabulary has 30,522 WordPiece tokens with special tokens [CLS], [SEP], [MASK], [PAD] and [UNK]. A third method, Unigram (in SentencePiece, used by T5 and many multilingual models), starts big and prunes pieces instead of merging.' },
    plain: [
      { term: 'WordPiece', means: 'A subword method that merges by likelihood and encodes by longest match.', everyday: 'Breaking a long word at the biggest familiar parts.', ai: 'BERT’s tokenizer.' },
      { term: '## prefix', means: 'Marks a piece that continues a word.', everyday: 'A hyphen at the start of a syllable.', ai: '“##ization”.' },
      { term: '[UNK]', means: 'The unknown token, used when nothing fits.', everyday: 'A blank where you could not read a word.', ai: 'Loses the word entirely.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Vocabulary trained', value: '3,000' },
      { label: '## pieces', value: '718' },
      { label: 'My code = library', value: 'yes', hot: true },
      { label: '“سلام”', value: '[UNK]' },
    ],
    view: () => row(
      table({ title: 'WordPiece on the course text', cols: ['pieces'],
        rows: [['token ##ization'], ['backpropagation'], ['mis ##class ##if ##ied'], ['j ##al ##al ##p ##ur'], ['[UNK]']],
        lead: (i) => ['tokenization', 'backpropagation', 'misclassified', 'jalalpur', 'سلام'][i], rowTone: (i) => (i === 4 ? 'drop' : '') }),
      col(codeBox(PY_WP, 'python', 'wordpiece.py'), output(OUT_WP, { title: 'Output', tone: (i) => (i === 4 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Library',
    title: 'A real tokenizer: byte-level BPE, ids, offsets, padding',
    kind: 'Step',
    body: [
      'The Hugging Face <strong>tokenizers</strong> library trains a byte-level BPE with 4,000 tokens on the course text in about a second. “The model overfits.” becomes The, Ġmodel, Ġoverf, its, . where <strong>Ġ</strong> stands for a leading space, just as in GPT-2. Each token has an id and an <strong>offset</strong>, its character span in the original text, which you need to highlight answers or entities.',
      'Because the alphabet is bytes, Urdu works with no unknowns: “سلام” becomes 8 byte tokens (shown as odd symbols), and decoding gives the word back exactly.',
      'For a batch the <strong>post-processor</strong> adds special tokens (<bos> id 1, <eos> id 2), <strong>truncation</strong> cuts long inputs to the maximum (8 here), and <strong>padding</strong> fills short ones with the pad id 0. The <strong>attention mask</strong> is 1 for real tokens and 0 for padding, so the model ignores the pads.',
    ],
    example: { title: 'Three inputs, one batch of length 8', steps: [
      '“Attention is all you need.”: 8 tokens exactly, mask all 1.',
      '“Hi”: bos, H, i, eos, then four pads; mask 1 1 1 1 0 0 0 0.',
      'Long sentence: cut to 8, keeping bos and eos.',
      'All rows now stack into one tensor.',
    ] },
    note: { title: 'Watch out', text: 'Truncation silently drops text. Check how many inputs hit the maximum length; for long documents, split into chunks with overlap instead of cutting the end off.' },
    plain: [
      { term: 'byte-level BPE', means: 'BPE whose starting alphabet is the 256 byte values.', everyday: 'Spelling anything with a fixed set of blocks.', ai: 'GPT-2, GPT-4, Llama 3.' },
      { term: 'offsets', means: 'Where each token starts and ends in the original string.', everyday: 'Page and line numbers for a quote.', ai: 'Used for highlighting and NER.' },
      { term: 'attention mask', means: '1 for real tokens, 0 for padding.', everyday: 'Greying out empty seats.', ai: 'Stops the model reading pads.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Vocabulary', value: '4,000' },
      { label: 'Ġ means', value: 'a leading space' },
      { label: 'Urdu unknowns', value: 'none', hot: true },
      { label: 'Pad mask', value: '0' },
    ],
    view: () => row(
      table({ title: 'a padded batch, max length 8', cols: ['ids', 'attention mask'],
        rows: [['1 2796 297 531 345 747 16 2', '1 1 1 1 1 1 1 1'], ['1 42 75 2 0 0 0 0', '1 1 1 1 0 0 0 0'], ['1 35 1766 998 2418 372 1650 2', '1 1 1 1 1 1 1 1']],
        lead: (i) => ['fits', 'padded', 'truncated'][i], rowTone: (i) => (i === 1 ? 'keep' : i === 2 ? 'hot' : '') }),
      col(codeBox(PY_LIB, 'python', 'real_tokenizer.py'), output(OUT_LIB, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : i === 6 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Vocab size',
    title: 'Vocabulary size: shorter sequences against a bigger table',
    kind: 'Step',
    body: [
      'Four byte-level BPE tokenizers trained on the same text and measured on held-out text. With 300 tokens a word costs <strong>4.11</strong> tokens; with 16,000 it costs <strong>1.39</strong>. Fewer tokens means more text fits in the context (2,048 tokens hold 499 words or 1,477 words) and less compute per word, since attention cost grows with sequence length.',
      'The price is a bigger <strong>embedding table</strong> (and output layer): vocabulary × model width, 12.3 million parameters at 16,000 × 768. Very rare tokens also get few training examples, so their vectors are poor. Returns shrink: going from 4,000 to 16,000 only cut 1.59 to 1.39.',
      'Language matters. Trained on English, every size spends about <strong>1.85 tokens per Urdu character</strong>, against 0.24 to 0.72 for English. Text in under-represented languages costs several times more tokens, so it is slower, more expensive and fits less in the context. Multilingual models use larger vocabularies for this reason.',
    ],
    example: { title: 'Real vocabulary sizes', steps: [
      'BERT: 30,522 WordPiece.',
      'GPT-2: 50,257 byte-level BPE.',
      'Llama 3: 128,256.',
      'GPT-4o: about 200,000.',
    ] },
    note: { title: 'In AI', text: 'A common interview follow-up: the embedding and output layers of GPT-2 small hold 50,257 × 768 = 38.6 million of its 124 million parameters (they share weights). In small models the vocabulary is a large part of the model.' },
    plain: [
      { term: 'vocabulary size', means: 'How many different tokens a tokenizer has.', everyday: 'How many words your dictionary lists.', ai: '30k to 200k in real models.' },
      { term: 'fertility', means: 'Average tokens per word.', everyday: 'How many syllables you need per word.', ai: 'Higher for languages a tokenizer saw less of.' },
    ],
    lines: part(8),
    facts: [
      { label: '300 tokens', value: '4.11 per word' },
      { label: '16,000 tokens', value: '1.39 per word', hot: true },
      { label: 'Urdu, any size', value: '1.85 per char' },
      { label: 'Table at 16k × 768', value: '12.3M params' },
    ],
    view: () => row(
      table({ title: 'held-out course text', cols: ['tokens/word', '2,048 tokens hold', 'table at d=768'],
        rows: [['4.11', '499 words', '0.23M'], ['2.25', '912 words', '0.77M'], ['1.59', '1,288 words', '3.1M'], ['1.39', '1,477 words', '12.3M']],
        lead: (i) => `${['300', '1,000', '4,000', '16,000'][i]} tokens`, rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_VOCAB, 'python', 'vocab_size.py'), output(OUT_VOCAB, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Counting',
    title: 'Counting tokens: context windows and cost',
    kind: 'Step',
    body: [
      'LLM limits and prices are in tokens, so estimate in tokens. On this text the 4,000-token tokenizer gives <strong>0.63 words per token</strong> (the text is full of numbers and code names); large tokenizers on plain English give about 0.75. A 1,500-token prompt holds about 943 words here.',
      'Cost is <strong>input tokens × input price + output tokens × output price</strong>. Output is usually priced several times higher than input. With example prices of $3 and $15 per million tokens, 10,000 requests of 1,500 tokens in and 400 out cost <strong>$105</strong>: $45 of input and $60 of output, so the shorter answers cost more.',
      'The context window holds the prompt <strong>and</strong> the answer. An 8,192-token window with 1,000 tokens kept for the answer leaves about 4,522 words for instructions, documents and chat history.',
    ],
    example: { title: 'Budget a feature in four lines', steps: [
      'Count tokens of a typical prompt with the model’s own tokenizer.',
      'Estimate answer length in tokens.',
      'Multiply each by its price per million, add, times requests.',
      'Add room for retries and longer inputs (say 20%).',
    ] },
    note: { title: 'Watch out', text: 'The prices here are examples, not any provider’s list price; check the current price page. And count with the right tokenizer: the same text can differ by 20% or more between model families.' },
    plain: [
      { term: 'context window', means: 'The most tokens a model can take in at once, prompt plus answer.', everyday: 'How much fits on one page.', ai: '8k to over 1 million tokens.' },
      { term: 'input and output tokens', means: 'Tokens you send and tokens the model writes.', everyday: 'Postage there and back.', ai: 'Priced separately.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Words per token here', value: '0.63' },
      { label: 'Plain English, big vocab', value: '≈ 0.75' },
      { label: '10,000 requests', value: '$105', hot: true },
      { label: 'Of which output', value: '$60' },
    ],
    view: () => row(
      table({ title: '10,000 requests, example prices', cols: ['tokens', '$ per million', 'cost'],
        rows: [['15,000,000', '3', '$45'], ['4,000,000', '15', '$60'], ['19,000,000', '', '$105']], lead: (i) => ['input', 'output', 'total'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_COUNT, 'python', 'count_tokens.py'), output(OUT_COUNT, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Traps',
    title: 'Traps: spaces, case, numbers and the wrong tokenizer',
    kind: 'Step',
    body: [
      '“hello”, “ hello”, “Hello” and “HELLO” all tokenize differently (he·l·lo, Ġhel·lo, H·el·lo, H·E·L·LO). To a model these are different inputs. A trailing space at the end of a prompt can change what comes next, because the next word would normally carry its own leading space.',
      '<strong>Numbers</strong> split unevenly: 2026 is one token, 12345678 is 12·3·45·67·8 and 3.14159 is six pieces. The model never sees aligned digits, one reason long arithmetic and letter counting are hard for LLMs. Some tokenizers (Llama 3 groups at most 3 digits; others use single digits) split numbers on purpose.',
      'Use the tokenizer that the model was trained with. The same ids decoded with a different tokenizer gave “##ages spot sales” instead of “gradient descent”: no error, just nonsense, which is why loading a model and its tokenizer from the same checkpoint matters.',
    ],
    example: { title: 'A checklist before training or serving', steps: [
      'Round-trip test: decode(encode(text)) == text.',
      'Same tokenizer files as the model checkpoint.',
      'Same special tokens and chat template.',
      'Check token counts on real inputs, including other languages.',
    ] },
    note: { title: 'In AI', text: 'Chat models wrap messages in special tokens (a chat template). Formatting a prompt by hand with the wrong template is a common cause of weak answers from open models; tokenizer.apply_chat_template in transformers does it correctly.' },
    plain: [
      { term: 'round trip', means: 'Encoding then decoding gives the original back.', everyday: 'Translating there and back without changes.', ai: 'Byte-level BPE is exact.' },
      { term: 'chat template', means: 'The fixed format with special tokens for chat messages.', everyday: 'A form with labelled boxes.', ai: 'Each model family has its own.' },
    ],
    lines: part(10),
    facts: [
      { label: '“hello” forms', value: '4 different splits' },
      { label: '12345678', value: '5 uneven pieces', hot: true },
      { label: 'Round trip', value: 'exact' },
      { label: 'Wrong tokenizer', value: 'silent nonsense' },
    ],
    view: () => row(
      col(
        table({ title: 'same word, different tokens', cols: ['tokens'],
          rows: [['he · l · lo'], ['Ġhel · lo'], ['H · el · lo'], ['H · E · L · LO']], lead: (i) => ['“hello”', '“ hello”', '“Hello”', '“HELLO”'][i] }),
        callout('Count in tokens, with the model’s own tokenizer.', 'hot'),
      ),
      col(codeBox(PY_TRAPS, 'python', 'traps.py'), output(OUT_TRAPS, { title: 'Output', tone: (i) => (i === 5 ? 'hot' : i === 8 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about tokenization',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 4 and 6 are the classics: train BPE out loud, compare BPE with WordPiece, and argue a vocabulary size. Be ready to do a BPE merge on paper (practice 1 and 3).',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Say “tokens”, not “words”, whenever you talk about context length or cost, and name the tokenizer. Interviewers listen for whether you know the two differ.' },
    view: () => row(col(...TOK_QA.slice(0, 5)), col(...TOK_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need only Python.',
      'Exercises 1, 3 and 4 are the hand-run merge and longest-match questions asked in NLP interviews.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Train a byte-level BPE on text in Urdu or another language you read (copy a few news pages into a file), then measure tokens per word for that language with your tokenizer and with the English one from step 7.' },
    lines: part(11),
    view: () => row(
      col(...TOK_PRACTICE_CARDS),
      col(
        codeBox(TOK_PY_PRACTICE, 'python', 'practice.py'),
        output(TOK_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
