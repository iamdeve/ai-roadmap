// 08 · Open-Source LLMs: using models whose weights you can download.
// Licences compared for a real product, the safetensors format by hand and
// why pickle files are risky, chat templates of four families, a memory fit
// calculator, sharded model repos, benchmark contamination checks, your own
// eval with confidence intervals, self-host vs API costs, choosing a model by
// constraints, and one client for local and hosted servers.
//
// Every output below was printed by Python 3.13 with PyTorch 2.15.0,
// safetensors 0.8 and Jinja2 3.1 on a 4-core CPU (run, not typed). Licence
// terms and model configs were taken from their published pages in December
// 2026. Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_LIC = String.raw`# Open weights come with a licence. Summarised from each model's licence page
# (December 2026); read the licence itself before you ship anything.
LICENCES = {   # model family:         (licence,                   commercial, user cap,          other conditions)
    'Llama 4':              ('Llama 4 Community License', True, '700M monthly users', 'show "Built with Llama"; derived model names start with "Llama"; multimodal use not licensed in the EU'),
    'Gemma 3':              ('Gemma Terms of Use',        True, None,                 'follow the prohibited-use policy; pass the terms on'),
    'Gemma 4':              ('Apache 2.0',                True, None,                 'keep the licence and notices'),
    'Qwen3':                ('Apache 2.0',                True, None,                 'keep the licence and notices'),
    'Qwen2.5-72B':          ('Qwen License',              True, '100M monthly users', 'separate licence above the cap'),
    'Mistral Small 3.1':    ('Apache 2.0',                True, None,                 'keep the licence and notices'),
    'DeepSeek-R1':          ('MIT',                       True, None,                 'keep the copyright notice'),
    'Phi-4':                ('MIT',                       True, None,                 'keep the copyright notice'),
    'gpt-oss':              ('Apache 2.0',                True, None,                 'keep the licence and notices'),
}

def check(users, eu_multimodal=False, own_name=True):
    for model, (lic, commercial, cap, cond) in LICENCES.items():
        problems = []
        if cap and users > int(cap.split('M')[0]) * 1_000_000: problems.append(f'over the {cap} cap')
        if model == 'Llama 4' and eu_multimodal: problems.append('multimodal use in the EU')
        if model == 'Llama 4' and own_name: problems.append('fine-tune must be named "Llama ..."')
        print(f'  {model:<18} {lic:<26} {"OK" if not problems else "check: " + "; ".join(problems)}')

print('A product with 150M monthly users, fine-tuned model under its own name:')
check(150_000_000)
apache_mit = sum(lic in ('Apache 2.0', 'MIT') for lic, *_ in LICENCES.values())
print(f'{apache_mit} of {len(LICENCES)} families here are Apache 2.0 or MIT (OSI open-source licences)')`;
const OUT_LIC = String.raw`A product with 150M monthly users, fine-tuned model under its own name:
  Llama 4            Llama 4 Community License  check: fine-tune must be named "Llama ..."
  Gemma 3            Gemma Terms of Use         OK
  Gemma 4            Apache 2.0                 OK
  Qwen3              Apache 2.0                 OK
  Qwen2.5-72B        Qwen License               check: over the 100M monthly users cap
  Mistral Small 3.1  Apache 2.0                 OK
  DeepSeek-R1        MIT                        OK
  Phi-4              MIT                        OK
  gpt-oss            Apache 2.0                 OK
6 of 9 families here are Apache 2.0 or MIT (OSI open-source licences)`;
const PY_SAFE = String.raw`# safetensors, by hand: 8 bytes of header length, a JSON header, then raw numbers.
# Nothing in the file can run code when you load it.
import json, struct, pickle, numpy as np, torch
from safetensors.numpy import load_file

tensors = {'tok.weight': np.arange(6, dtype=np.float32).reshape(2, 3), 'norm.bias': np.ones(3, dtype=np.float16)}
header, offset, blobs = {'__metadata__': {'format': 'np'}}, 0, []
for name, t in tensors.items():
    raw = t.astype(t.dtype.newbyteorder('<')).tobytes()        # little-endian, row-major
    header[name] = {'dtype': {'float32': 'F32', 'float16': 'F16'}[t.dtype.name], 'shape': list(t.shape),
                    'data_offsets': [offset, offset + len(raw)]}
    blobs.append(raw); offset += len(raw)
h = json.dumps(header, separators=(',', ':')).encode()
with open('tiny.safetensors', 'wb') as f:
    f.write(struct.pack('<Q', len(h)) + h + b''.join(blobs))

data = open('tiny.safetensors', 'rb').read()
n = struct.unpack('<Q', data[:8])[0]
print(f'file {len(data)} bytes = 8 (length) + {n} (JSON header) + {len(data) - 8 - n} (numbers)')
print('header:', data[8:8 + n].decode())
print('read back by the safetensors library:', {k: v.tolist() for k, v in load_file('tiny.safetensors').items()})

# Why not pickle (.bin / .pt)? Loading a pickle can call any function.
class NotWeights:
    def __reduce__(self): return (print, ('  !! this line ran while the file was loading',))
open('model.bin', 'wb').write(pickle.dumps({'w': NotWeights()}, protocol=2))
print('pickle.load:'); pickle.load(open('model.bin', 'rb'))
try:
    torch.load('model.bin', weights_only=True)
except Exception as e:
    print('torch.load(weights_only=True) refuses it:', type(e).__name__)`;
const OUT_SAFE = String.raw`file 198 bytes = 8 (length) + 160 (JSON header) + 30 (numbers)
header: {"__metadata__":{"format":"np"},"tok.weight":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},"norm.bias":{"dtype":"F16","shape":[3],"data_offsets":[24,30]}}
read back by the safetensors library: {'tok.weight': [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], 'norm.bias': [1.0, 1.0, 1.0]}
pickle.load:
  !! this line ran while the file was loading
torch.load(weights_only=True) refuses it: UnpicklingError`;
const PY_TPL = String.raw`# Same messages, four families, four different chat templates. Each model must
# get the exact format it was trained on. Hugging Face stores it as a Jinja
# template in tokenizer_config.json; apply_chat_template renders it.
from jinja2 import Template
messages = [{'role': 'system', 'content': 'Answer in one line.'}, {'role': 'user', 'content': 'What is RAG?'}]

TEMPLATES = {
    'ChatML (Qwen)': ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
                      "<|im_start|>assistant\n", '<|im_end|>'),
    'Llama 3':       ("<|begin_of_text|>{% for m in messages %}<|start_header_id|>{{ m.role }}<|end_header_id|>\n\n"
                      "{{ m.content }}<|eot_id|>{% endfor %}<|start_header_id|>assistant<|end_header_id|>\n\n", '<|eot_id|>'),
    'Mistral':       ("<s>[INST] {{ messages[0].content }}\n\n{{ messages[1].content }} [/INST]", '</s>'),
    'Gemma':         ("<bos><start_of_turn>user\n{{ messages[0].content }}\n\n{{ messages[1].content }}<end_of_turn>\n"
                      "<start_of_turn>model\n", '<end_of_turn>'),
}
for name, (tpl, stop) in TEMPLATES.items():
    text = Template(tpl, keep_trailing_newline=True).render(messages=messages)
    print(f'--- {name}  (stops at {stop})'); print(text.replace('\n', '\\n'))
print('Mistral and Gemma have no system role here: the system text is put inside the first user turn.')`;
const OUT_TPL = String.raw`--- ChatML (Qwen)  (stops at <|im_end|>)
<|im_start|>system\nAnswer in one line.<|im_end|>\n<|im_start|>user\nWhat is RAG?<|im_end|>\n<|im_start|>assistant\n
--- Llama 3  (stops at <|eot_id|>)
<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nAnswer in one line.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nWhat is RAG?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n
--- Mistral  (stops at </s>)
<s>[INST] Answer in one line.\n\nWhat is RAG? [/INST]
--- Gemma  (stops at <end_of_turn>)
<bos><start_of_turn>user\nAnswer in one line.\n\nWhat is RAG?<end_of_turn>\n<start_of_turn>model\n
Mistral and Gemma have no system role here: the system text is put inside the first user turn.`;
const PY_MEM = String.raw`# Will it fit? Memory = weights + KV cache (+ about 10% for the runtime).
# Weights: parameters x bytes per weight. KV cache: 2 x layers x kv_heads x head_dim x context x bytes.
MODELS = {   # published configs: parameters, layers, KV heads, head size
    'Llama 3.1 8B':  (8.03e9, 32, 8, 128),
    'Qwen3 32B':     (32.8e9, 64, 8, 128),
    'Mixtral 8x7B':  (46.7e9, 32, 8, 128),
    'Llama 3.3 70B': (70.6e9, 80, 8, 128),
}
BITS = {'16-bit': 16, '8-bit': 8.5, '4-bit': 4.85}              # GGUF Q8_0 and Q4_K_M average bits per weight

def gb(params, layers, kv, hd, bits, context=8192, kv_bytes=2):
    weights = params * bits / 8
    kv_cache = 2 * layers * kv * hd * context * kv_bytes
    return 1.1 * (weights + kv_cache) / 1e9

print(f'{"":<14}' + ''.join(f'{b:>9}' for b in BITS) + '   (GB with an 8k-token context)')
for name, cfg in MODELS.items():
    sizes = [gb(*cfg, bits) for bits in BITS.values()]
    print(f'{name:<14}' + ''.join(f'{s:>9.1f}' for s in sizes), ' fits 24 GB at:', ', '.join(b for b, s in zip(BITS, sizes) if s <= 24) or 'none')
print(f'KV cache of Llama 3.1 8B at 128k context: {2 * 32 * 8 * 128 * 131072 * 2 / 1e9:.1f} GB on its own')`;
const OUT_MEM = String.raw`                 16-bit    8-bit    4-bit   (GB with an 8k-token context)
Llama 3.1 8B       18.8     10.6      6.5  fits 24 GB at: 16-bit, 8-bit, 4-bit
Qwen3 32B          74.5     40.7     24.2  fits 24 GB at: none
Mixtral 8x7B      103.9     55.8     32.3  fits 24 GB at: none
Llama 3.3 70B     158.3     85.5     50.0  fits 24 GB at: none
KV cache of Llama 3.1 8B at 128k context: 17.2 GB on its own`;
const PY_REPO = String.raw`# What a model repo holds, and how big weights are split into shards with an index.
import os, json, torch
from safetensors.torch import save_file, load_file
sd = torch.load('ckpt/base.pt')                                # the small GPT's weights
sd = {k: v.contiguous() for k, v in sd.items() if k != 'head.weight'}   # tied: stored once
os.makedirs('repo', exist_ok=True)
limit, shards, cur, size = 2_000_000, [], {}, 0                # bytes per shard (real repos: about 5 GB)
for k, v in sd.items():
    b = v.numel() * v.element_size()
    if cur and size + b > limit: shards.append(cur); cur, size = {}, 0
    cur[k] = v; size += b
shards.append(cur)
weight_map = {}
for i, s in enumerate(shards):
    fname = f'model-{i + 1:05d}-of-{len(shards):05d}.safetensors'
    save_file(s, f'repo/{fname}'); weight_map.update({k: fname for k in s})
json.dump({'weight_map': weight_map}, open('repo/model.safetensors.index.json', 'w'), indent=1)
json.dump({'num_hidden_layers': 4, 'hidden_size': 128, 'vocab_size': 2048, 'tie_word_embeddings': True},
          open('repo/config.json', 'w'))
for f in sorted(os.listdir('repo')):
    print(f'{f:<38} {os.path.getsize("repo/" + f):>9,} bytes')
idx = json.load(open('repo/model.safetensors.index.json'))['weight_map']
loaded = {}
for f in sorted(set(idx.values())): loaded.update(load_file(f'repo/{f}'))
print(f'loaded {len(loaded)} tensors from {len(set(idx.values()))} shards; identical:', all(torch.equal(loaded[k], sd[k]) for k in sd))`;
const OUT_REPO = String.raw`config.json                                   93 bytes
model-00001-of-00003.safetensors       1,910,736 bytes
model-00002-of-00003.safetensors       1,852,752 bytes
model-00003-of-00003.safetensors         528,368 bytes
model.safetensors.index.json               3,126 bytes
loaded 52 tensors from 3 shards; identical: True`;
const PY_CONT = String.raw`# Benchmark contamination: was the test text in the training data? Check
# 8-word overlaps. The "benchmark" is 50 sentences: 20 copied from the training
# part of the course text, 10 copied with every 4th word changed, 20 held out.
import re, random
text = open('corpus.txt').read()
cut = int(0.9 * len(text)); train_text, held_text = text[:cut], text[cut:]
def sentences(t): return [s for s in re.split(r'(?<=[.!?])\s+', t) if 12 <= len(s.split()) <= 40]
random.seed(0)
leaked = random.sample(sentences(train_text), 30)
def reword(s): return ' '.join('the' if i % 4 == 3 else w for i, w in enumerate(s.split()))   # every 4th word changed
bench = ([(s, 'leaked') for s in leaked[:20]] + [(reword(s), 'reworded') for s in leaked[20:]]
         + [(s, 'clean') for s in random.sample(sentences(held_text), 20)])

def grams(t, n=8):
    w = re.findall(r"[a-z0-9']+", t.lower()); return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
train_grams = grams(train_text)
for kind in ('leaked', 'reworded', 'clean'):
    shares = [len(grams(s) & train_grams) / max(1, len(grams(s))) for s, k in bench if k == kind]
    flagged = sum(x >= 0.5 for x in shares)
    print(f'{kind:<9} {len(shares)} sentences: average 8-word overlap {sum(shares) / len(shares):.2f}, flagged {flagged}')
print('the reworded copies are still contamination, but an exact n-gram check misses them')`;
const OUT_CONT = String.raw`leaked    20 sentences: average 8-word overlap 1.00, flagged 20
reworded  10 sentences: average 8-word overlap 0.01, flagged 0
clean     20 sentences: average 8-word overlap 0.00, flagged 0
the reworded copies are still contamination, but an exact n-gram check misses them`;
const PY_EVAL = String.raw`# Your own eval beats a leaderboard. Two simple "models" (unigram and bigram word
# counts from the training text) answer 2,000 next-word questions from held-out
# text. Accuracy with a bootstrap 95% interval, and the paired difference.
from collections import Counter, defaultdict
words = re.findall(r"[a-z']+|[.,]", train_text.lower())
held = re.findall(r"[a-z']+|[.,]", held_text.lower())
uni = Counter(words).most_common(1)[0][0]
follow = defaultdict(Counter)
for a, b in zip(words, words[1:]): follow[a][b] += 1
qs = random.sample(range(len(held) - 1), 2000)
a_right = np.array([held[i + 1] == uni for i in qs])
b_right = np.array([held[i + 1] == (follow[held[i]].most_common(1)[0][0] if follow[held[i]] else uni) for i in qs])
rng = np.random.default_rng(0)
def ci(x):
    boots = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
    return np.percentile(boots, [2.5, 97.5])
for name, r in [('unigram', a_right), ('bigram', b_right)]:
    lo, hi = ci(r); print(f'{name:<8} accuracy {r.mean():.1%}  (95% interval {lo:.1%} to {hi:.1%})')
lo, hi = ci(b_right.astype(float) - a_right)
print(f'bigram minus unigram, same questions: {(b_right.mean() - a_right.mean()):+.1%} (95% interval {lo:+.1%} to {hi:+.1%})')
print(f'with only 100 questions the interval would be about {2 * 1.96 * np.sqrt(0.2 * 0.8 / 100):.0%} wide')`;
const OUT_EVAL = String.raw`unigram  accuracy 8.8%  (95% interval 7.6% to 10.1%)
bigram   accuracy 12.3%  (95% interval 10.8% to 13.8%)
bigram minus unigram, same questions: +3.5% (95% interval +1.8% to +5.2%)
with only 100 questions the interval would be about 16% wide`;
const PY_COST = String.raw`# Self-host or call an API? All prices below are ASSUMPTIONS for the sum,
# not quotes: put in your own GPU price, measured throughput and API price.
gpu_per_hour = 2.00              # assumed: one rented 80 GB GPU, USD per hour
tokens_per_sec = 1500            # assumed: output tokens per second with batching, for a ~8B model
api_per_million = 0.60           # assumed: API price per million output tokens for a similar model
hours = 24 * 30
capacity = tokens_per_sec * 3600 * hours / 1e6                  # million tokens a month if always busy
print(f'one GPU: {gpu_per_hour * hours:,.0f} dollars a month, up to {capacity:,.0f}M tokens a month')
for use in (0.05, 0.25, 1.0):
    m = capacity * use
    print(f'  {use:>4.0%} busy: {m:>7,.0f}M tokens  self-host {gpu_per_hour * hours / m:>5.2f} vs API {api_per_million:.2f} dollars per M')
breakeven = gpu_per_hour * hours / api_per_million
print(f'break-even: {breakeven:,.0f}M tokens a month ({breakeven / capacity:.0%} busy), before engineers, monitoring and spare capacity')`;
const OUT_COST = String.raw`one GPU: 1,440 dollars a month, up to 3,888M tokens a month
    5% busy:     194M tokens  self-host  7.41 vs API 0.60 dollars per M
   25% busy:     972M tokens  self-host  1.48 vs API 0.60 dollars per M
  100% busy:   3,888M tokens  self-host  0.37 vs API 0.60 dollars per M
break-even: 2,400M tokens a month (62% busy), before engineers, monitoring and spare capacity`;
const PY_PICK = String.raw`# Pick a model by your constraints, not by its leaderboard rank. Published sizes
# and native context lengths; memory from step 4's 4-bit estimate.
CANDIDATES = {   # parameters (B), native context, licence
    'Llama 3.1 8B':       (8.0, 131072, 'Llama 3.1 Community'),
    'Qwen3 8B':           (8.2, 32768, 'Apache 2.0'),
    'Gemma 3 12B':        (12.2, 131072, 'Gemma Terms of Use'),
    'Phi-4 (14B)':        (14.7, 16384, 'MIT'),
    'gpt-oss-20b':        (21.0, 131072, 'Apache 2.0'),
    'Mistral Small 3.1':  (24.0, 131072, 'Apache 2.0'),
    'Qwen3 32B':          (32.8, 32768, 'Apache 2.0'),
}
need = {'memory_gb': 16, 'context': 32768, 'licences': ('Apache 2.0', 'MIT')}
print(f'needs: runs in {need["memory_gb"]} GB at 4-bit, at least {need["context"]:,} tokens, Apache 2.0 or MIT')
for name, (b, ctx, lic) in CANDIDATES.items():
    mem = 1.1 * b * 1e9 * 4.85 / 8 / 1e9
    why = [w for w, bad in [(f'{mem:.2f} GB', mem > need['memory_gb']), (f'{ctx:,} context', ctx < need['context']),
                            (lic, lic not in need['licences'])] if bad]
    print(f'  {name:<18} {"keep" if not why else "drop: " + ", ".join(why)}')`;
const OUT_PICK = String.raw`needs: runs in 16 GB at 4-bit, at least 32,768 tokens, Apache 2.0 or MIT
  Llama 3.1 8B       drop: Llama 3.1 Community
  Qwen3 8B           keep
  Gemma 3 12B        drop: Gemma Terms of Use
  Phi-4 (14B)        drop: 16,384 context
  gpt-oss-20b        keep
  Mistral Small 3.1  drop: 16.01 GB
  Qwen3 32B          drop: 21.87 GB`;
const PY_SERVE = String.raw`# Local servers (Ollama, vLLM, llama.cpp) speak the same OpenAI-style chat API,
# so one client works for both; only the base URL and model name change.
# Below: the request, and how a streamed reply (server-sent events) is read.
def chat_request(base_url, model, messages):
    return {'url': base_url + '/chat/completions',
            'json': {'model': model, 'messages': messages, 'stream': True, 'max_tokens': 200}}
for base, model in [('http://localhost:11434/v1', 'qwen3:8b'), ('https://api.example.com/v1', 'your-model-name')]:
    r = chat_request(base, model, messages); print(r['url'], '| model:', r['json']['model'])

stream = '''data: {"choices":[{"delta":{"role":"assistant"}}]}
data: {"choices":[{"delta":{"content":"RAG fetches "}}]}
data: {"choices":[{"delta":{"content":"documents, then answers from them."}}]}
data: {"choices":[{"delta":{},"finish_reason":"stop"}]}
data: [DONE]'''                                                  # an example stream in this format
reply, finish = '', None
for line in stream.splitlines():
    payload = line.removeprefix('data: ')
    if payload == '[DONE]': break
    choice = json.loads(payload)['choices'][0]
    reply += choice['delta'].get('content', ''); finish = choice.get('finish_reason') or finish
print('streamed reply:', repr(reply), '| finish_reason:', finish)`;
const OUT_SERVE = String.raw`http://localhost:11434/v1/chat/completions | model: qwen3:8b
https://api.example.com/v1/chat/completions | model: your-model-name
streamed reply: 'RAG fetches documents, then answers from them.' | finish_reason: stop`;
const OSL_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only the math module).
import math

# P1. memory for a 14B model at 4-bit (4.85 bits per weight), plus 10%
print('P1 weights', round(14e9 * 4.85 / 8 / 1e9, 2), 'GB; with 10% runtime', round(1.1 * 14e9 * 4.85 / 8 / 1e9, 1), 'GB')

# P2. KV cache: 32 layers, 8 KV heads, head size 128, 32,768 tokens, 16-bit
print('P2 KV cache', round(2 * 32 * 8 * 128 * 32768 * 2 / 1e9, 2), 'GB')

# P3. safetensors: header length 88, one F16 tensor of shape [4, 8]
data = 4 * 8 * 2
print(f'P3 data {data} bytes; file {8 + 88 + data} bytes; data_offsets [0, {data}]')

# P4. break-even: GPU $1.50 an hour all month vs API $0.40 per million tokens
print(f'P4 GPU {1.5 * 24 * 30:,.0f} dollars a month; break-even {1.5 * 24 * 30 / 0.40:,.0f} million tokens a month')

# P5. 95% interval for 75% accuracy on 400 questions
half = 1.96 * math.sqrt(0.75 * 0.25 / 400)
print(f'P5 plus or minus {half:.1%}: {0.75 - half:.1%} to {0.75 + half:.1%}')`;
const OSL_OUT_PRACTICE = String.raw`P1 weights 8.49 GB; with 10% runtime 9.3 GB
P2 KV cache 4.29 GB
P3 data 64 bytes; file 160 bytes; data_offsets [0, 64]
P4 GPU 1,080 dollars a month; break-even 2,700 million tokens a month
P5 plus or minus 4.2%: 70.8% to 79.2%`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['licences for a real product', PY_LIC],
  ['safetensors by hand, and pickle', PY_SAFE],
  ['chat templates of four families', PY_TPL],
  ['will it fit: weights plus KV cache', PY_MEM],
  ['shards and the index', PY_REPO],
  ['benchmark contamination', PY_CONT],
  ['your own eval with intervals', PY_EVAL],
  ['self-host vs API', PY_COST],
  ['choosing by constraints', PY_PICK],
  ['one client, local or hosted', PY_SERVE],
  ['practice: solutions', OSL_PY_PRACTICE],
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

const OSL_QA = [
  card('1. Open weights vs open source: what is the difference?', 'Open weights means you can download and run the model, under its licence. Open source in the OSI sense also means no restrictions on who uses it or for what. Apache 2.0 and MIT models (Qwen3, Mistral Small, DeepSeek-R1, Phi-4, gpt-oss) qualify; Llama’s and Gemma 3’s custom licences add conditions, so they are open weights. Training data is rarely released either way (step 1).'),
  card('2. What should you check in a model licence before shipping?', 'Commercial use, user caps (Llama 4: 700M monthly users; Qwen2.5-72B: 100M), attribution and naming rules (Llama: “Built with Llama”, derived names start with “Llama”), regional limits (Llama 4 multimodal in the EU), the acceptable-use policy, and whether you must pass the terms on. A 150M-user product hit two problems in step 1.'),
  card('3. Why safetensors instead of .bin or .pt files?', 'A .bin/.pt file is a pickle, and loading a pickle can run any code: the file in step 2 printed a line while loading. safetensors is 8 bytes of header length, a JSON header (dtype, shape, byte offsets), then raw little-endian numbers, so loading only reads data. It also loads fast and can be memory-mapped. If you must load a pickle, use torch.load(weights_only=True).'),
  card('4. Why does the chat template matter for open models?', 'Each family was trained on its own format and stop token: ChatML (<|im_end|>), Llama 3 (<|eot_id|>), Mistral [INST] … [/INST] (</s>), Gemma <start_of_turn> (<end_of_turn>). Some have no system role. A wrong template or stop token gives worse answers or text that never stops. Use tokenizer.apply_chat_template or the server’s chat endpoint (step 3).'),
  card('5. How do you estimate GPU memory for a model?', 'Weights = parameters × bytes per weight (2 for 16-bit, about 1.06 for 8-bit, about 0.6 for 4-bit Q4_K_M), plus KV cache = 2 × layers × KV heads × head size × context × bytes, plus about 10% overhead. Llama 3.1 8B fits 24 GB even at 16-bit; Qwen3 32B needs 24.2 GB at 4-bit; Llama 3.1 8B’s KV cache alone is 17.2 GB at 128k tokens (step 4).'),
  card('6. What files are in a Hugging Face model repo?', 'config.json (architecture numbers), weights as safetensors shards (model-00001-of-0000N) with model.safetensors.index.json mapping each tensor to its shard, tokenizer.json and tokenizer_config.json (including the chat template), and often generation_config.json. Tied weights are stored once (step 5).'),
  card('7. What is benchmark contamination and how do you check for it?', 'Test questions that leaked into training data make scores look better than real ability. Check n-gram overlap (for example 8- or 13-word runs) between test items and the training data. It catches exact copies (20 of 20 here) but not reworded ones (0 of 10), so also use fresh or private test sets (step 6).'),
  card('8. How do you compare two models fairly?', 'Run both on the same questions from your own task, report accuracy with a confidence interval, and look at the paired difference. With 2,000 questions the bigram baseline beat unigram by 3.5 points with a 95% interval of +1.8 to +5.2; with 100 questions the interval would be about 16 points wide (step 7).'),
  card('9. When is self-hosting cheaper than an API?', 'When the GPU is busy most of the time. With assumed prices ($2/hour GPU, 1,500 tokens/s, $0.60 per million API tokens) self-hosting cost $7.41 per million at 5% use and $0.37 at 100%; break-even was 62% busy, before staff and spare capacity. Other reasons to self-host: data must stay in-house, fine-tuned or custom models, offline use (step 8).'),
  card('10. How would you choose an open model for a product?', 'Start from constraints: memory budget, context length, licence, languages, latency. Filter (step 9 kept Qwen3 8B and gpt-oss-20b for 16 GB, 32k context, Apache/MIT), then run your own eval on real examples and measure speed on your hardware. Serve it behind an OpenAI-style API (Ollama, vLLM, llama.cpp) so the app can switch models by changing the base URL and model name (step 10).'),
];

const OSL_PRACTICE_CARDS = [
  card('P1. Will it fit?', 'A 14B model at 4-bit (4.85 bits per weight). Weights in GB, and the total with 10% runtime overhead?'),
  card('P2. KV cache', '32 layers, 8 KV heads, head size 128, a 32,768-token context, 16-bit cache. How many GB?'),
  card('P3. Read a safetensors file', 'The first 8 bytes say the header is 88 bytes. It holds one F16 tensor of shape [4, 8]. How many data bytes, the data_offsets, and the file size?'),
  card('P4. Break-even', 'A GPU costs $1.50 an hour, all month (720 hours). An API costs $0.40 per million tokens. Break-even tokens per month?'),
  card('P5. Eval interval', 'A model gets 75% right on 400 questions. 95% interval using 1.96 × √(p(1 − p)/n)?'),
  card('Check yourself', 'P1: 8.49 GB, 9.3 GB. P2: 4.29 GB. P3: 64 bytes, [0, 64], 160 bytes. P4: 2,700 million tokens. P5: ±4.2%, 70.8% to 79.2%.', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '08-open-source-llms',
  code,
  factsTitle: 'Open-source LLMs',
  factsFoot: 'Read the licence, load safetensors, use the model’s own chat template, check memory before you download, and judge models on your own eval and your own costs.',
  steps: [
  {
    label: 'Licences',
    title: 'Open weights and their licences',
    kind: 'Concept',
    body: [
      '<strong>Open-weight</strong> models (Llama, Gemma, Qwen, Mistral, DeepSeek, Phi, gpt-oss) can be downloaded and run on your own hardware. What you may do with them is set by the <strong>licence</strong>, and they differ a lot.',
      'Apache 2.0 and MIT are standard open-source licences: use them commercially, keep the notices. Llama 4’s Community License needs a separate licence above <strong>700M monthly users</strong>, asks you to show “Built with Llama”, makes fine-tuned model names start with “Llama”, and does not license its multimodal models in the EU. Qwen2.5-72B’s licence has a <strong>100M</strong> user cap.',
      'For a product with 150M monthly users that ships a fine-tune under its own name, two of nine families need a closer look; <strong>6 of 9</strong> are plain Apache 2.0 or MIT. This is a summary for learning, not legal advice: the licence text itself decides.',
    ],
    example: { title: 'Licence checklist', steps: [
      'Commercial use allowed?',
      'User or revenue caps?',
      'Attribution and naming rules?',
      'Region limits and acceptable-use policy?',
    ] },
    note: { title: 'Watch out', text: '“Open” rarely includes the training data or code. Fine-tunes inherit the base model’s licence, and a dataset you train on can carry its own terms.' },
    plain: [
      { term: 'open weights', means: 'The trained parameters are downloadable.', everyday: 'The recipe’s result, not the recipe.', ai: 'Llama, Gemma, Qwen on Hugging Face.' },
      { term: 'Apache 2.0', means: 'A permissive open-source licence with a patent grant.', everyday: 'Use it, keep the label.', ai: 'Qwen3, Mistral Small, gpt-oss.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Llama 4 user cap', value: '700M monthly' },
      { label: 'Qwen2.5-72B cap', value: '100M monthly' },
      { label: 'Apache 2.0 or MIT', value: '6 of 9', hot: true },
      { label: 'Checked', value: 'December 2026' },
    ],
    view: () => row(
      table({ title: '150M users, own model name', cols: ['licence', 'result'],
        rows: [['Llama 4 Community', 'naming rule'], ['Gemma Terms of Use', 'OK'], ['Qwen License', 'over cap'], ['Apache 2.0', 'OK'], ['MIT', 'OK']], lead: (i) => ['Llama 4', 'Gemma 3', 'Qwen2.5-72B', 'Qwen3', 'DeepSeek-R1'][i], rowTone: (i) => (i === 0 || i === 2 ? 'hot' : 'keep') }),
      col(codeBox(PY_LIC, 'python', 'licences.py'), output(OUT_LIC, { title: 'Output', tone: (i) => (i === 1 || i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'safetensors',
    title: 'safetensors by hand, and why pickle files are risky',
    kind: 'Step',
    body: [
      'A <strong>safetensors</strong> file is three parts: 8 bytes giving the header length, a <strong>JSON header</strong> with each tensor’s dtype, shape and byte range, then the raw numbers, little-endian, one after another. The file written here by hand is 198 bytes = 8 + 160 + 30, and the safetensors library reads it back correctly.',
      'Older checkpoints (<code>pytorch_model.bin</code>, <code>.pt</code>) are Python <strong>pickles</strong>, and loading a pickle can call any function. The file here printed “this line ran while the file was loading” the moment <code>pickle.load</code> opened it; a malicious file could run anything. <code>torch.load(weights_only=True)</code> refused it.',
      'Prefer safetensors from the model’s official repo. Since the header says where every tensor is, loaders can also memory-map the file and read only what they need, which makes big models load faster.',
    ],
    example: { title: 'Read a header yourself', steps: [
      'n = first 8 bytes as a little-endian integer.',
      'header = JSON of the next n bytes.',
      'Each tensor: dtype, shape, data_offsets.',
      'Its numbers: bytes 8 + n + begin to 8 + n + end.',
    ] },
    note: { title: 'In AI', text: 'Hugging Face scans uploaded pickles and marks unsafe ones, and newer PyTorch defaults torch.load to weights_only=True. GGUF (llama.cpp) is another non-executable format, with the tokenizer and settings packed in.' },
    plain: [
      { term: 'safetensors', means: 'A weights file with a JSON header and raw numbers only.', everyday: 'A labelled box of numbers, nothing that moves.', ai: 'model.safetensors.' },
      { term: 'pickle', means: 'Python’s object format, which can run code when loaded.', everyday: 'A parcel that can open itself.', ai: '.bin / .pt checkpoints.' },
    ],
    lines: part(2),
    facts: [
      { label: 'File', value: '198 bytes' },
      { label: 'Header', value: '160 bytes JSON' },
      { label: 'Pickle ran code', value: 'yes', hot: true },
      { label: 'weights_only=True', value: 'refused' },
    ],
    view: () => row(
      table({ title: 'tiny.safetensors', cols: ['bytes'],
        rows: [['8'], ['160'], ['30']], lead: (i) => ['header length (u64)', 'JSON header', 'raw numbers'][i] }),
      col(codeBox(PY_SAFE, 'python', 'safetensors_by_hand.py'), output(OUT_SAFE, { title: 'Output', tone: (i) => (i === 4 ? 'drop' : i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Templates',
    title: 'Every family has its own chat template',
    kind: 'Step',
    body: [
      'The same two messages render four different ways. <strong>ChatML</strong> (Qwen and others) wraps turns in <code>&lt;|im_start|&gt;</code> … <code>&lt;|im_end|&gt;</code>. <strong>Llama 3</strong> uses header tokens and <code>&lt;|eot_id|&gt;</code>. <strong>Mistral</strong> wraps the user turn in [INST] … [/INST]. <strong>Gemma</strong> uses <code>&lt;start_of_turn&gt;</code> and calls the assistant “model”.',
      'In these formats Mistral and Gemma have no system role: the system text goes inside the first user turn. Each format also has its own <strong>stop token</strong>. Send a Llama model the ChatML format and it sees unfamiliar text; set the wrong stop token and the answer runs on into a made-up next turn.',
      'The template lives in <code>tokenizer_config.json</code> as a Jinja template, which is what this code renders. <code>tokenizer.apply_chat_template(messages, add_generation_prompt=True)</code> does it for you, and local servers apply it when you call their chat endpoint.',
    ],
    example: { title: 'Symptoms of a wrong template', steps: [
      'Answers are worse than the model card promises.',
      'The model writes “User:” turns itself.',
      'Generation never stops until max_tokens.',
      'Special tokens show up in the text.',
    ] },
    note: { title: 'Watch out', text: 'Fine-tune with the same template you will serve with. A model fine-tuned on ChatML but served with its base family’s template is a common, silent cause of bad results.' },
    plain: [
      { term: 'stop token', means: 'The special token that ends the assistant’s turn.', everyday: '“Over” on a radio.', ai: '<|eot_id|>, <|im_end|>.' },
      { term: 'Jinja', means: 'A text template language.', everyday: 'A mail-merge letter.', ai: 'chat_template in tokenizer_config.json.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Families shown', value: '4' },
      { label: 'Stop tokens', value: '4 different', hot: true },
      { label: 'No system role', value: 'Mistral, Gemma' },
      { label: 'Stored in', value: 'tokenizer_config.json' },
    ],
    view: () => row(
      table({ title: 'stop token by family', cols: ['ends a turn with'],
        rows: [['<|im_end|>'], ['<|eot_id|>'], ['</s>'], ['<end_of_turn>']], lead: (i) => ['ChatML (Qwen)', 'Llama 3', 'Mistral', 'Gemma'][i] }),
      col(codeBox(PY_TPL, 'python', 'chat_templates.py'), output(OUT_TPL, { title: 'Output', tone: (i) => (i === 8 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Memory',
    title: 'Will it fit? Weights plus KV cache',
    kind: 'Step',
    body: [
      'Memory needed = <strong>weights</strong> (parameters × bits per weight ÷ 8) + <strong>KV cache</strong> (2 × layers × KV heads × head size × context × bytes) + about 10% for the runtime. Configs come from each model’s config.json.',
      'With an 8k-token context, Llama 3.1 8B needs 18.8 GB at 16-bit, 10.6 at 8-bit and <strong>6.5 GB</strong> at 4-bit, so it fits a 24 GB card at every precision. Qwen3 32B needs 24.2 GB even at 4-bit, just over. Mixtral (32.3) and Llama 3.3 70B (50.0) need bigger or several GPUs.',
      'Long context changes the sum: Llama 3.1 8B’s KV cache alone is <strong>17.2 GB</strong> at 128k tokens, more than its 4-bit weights. Grouped-query attention (8 KV heads instead of 32) already makes it 4 times smaller than it would be.',
    ],
    example: { title: 'Llama 3.1 8B at 4-bit, 8k context', steps: [
      'Weights: 8.03B × 4.85 ÷ 8 = 4.87 GB.',
      'KV: 2 × 32 × 8 × 128 × 8,192 × 2 = 1.07 GB.',
      'Sum 5.94 GB, plus 10% = 6.5 GB.',
      'Fits an 8 GB card with little room to spare.',
    ] },
    note: { title: 'In AI', text: 'MoE models need memory for all experts (Mixtral: 46.7B) but run at the speed of their active parameters (12.9B). Apple-silicon Macs share memory between CPU and GPU, which is why 32 to 64 GB laptops run surprisingly large models.' },
    plain: [
      { term: 'bits per weight', means: 'Average storage per parameter after quantisation.', everyday: 'How many digits you keep per number.', ai: 'Q4_K_M ≈ 4.85, Q8_0 ≈ 8.5.' },
      { term: 'KV cache', means: 'Saved keys and values of past tokens.', everyday: 'Notes so you don’t reread the whole chat.', ai: 'Grows with context length.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Llama 3.1 8B, 4-bit', value: '6.5 GB' },
      { label: 'Qwen3 32B, 4-bit', value: '24.2 GB' },
      { label: 'Llama 3.3 70B, 4-bit', value: '50.0 GB' },
      { label: '8B KV at 128k', value: '17.2 GB', hot: true },
    ],
    view: () => row(
      table({ title: 'GB with an 8k context', cols: ['16-bit', '8-bit', '4-bit'],
        rows: [['18.8', '10.6', '6.5'], ['74.5', '40.7', '24.2'], ['103.9', '55.8', '32.3'], ['158.3', '85.5', '50.0']], lead: (i) => ['Llama 3.1 8B', 'Qwen3 32B', 'Mixtral 8x7B', 'Llama 3.3 70B'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_MEM, 'python', 'memory_fit.py'), output(OUT_MEM, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Repo files',
    title: 'Inside a model repo: config, shards and the index',
    kind: 'Step',
    body: [
      'A model on the Hugging Face Hub is a git repo. Big weights are split into <strong>shards</strong> named <code>model-00001-of-00003.safetensors</code>, and <code>model.safetensors.index.json</code> says which shard holds each tensor. Here the small GPT’s weights, with a 2 MB limit per shard, became 3 shards; real repos use about 5 GB.',
      'Reading the index and loading every shard gave back all 52 tensors, identical to the originals. The tied output layer is stored once: safetensors refuses two names for the same memory, which is why the code drops <code>head.weight</code> before saving.',
      'Other files you will meet: <code>config.json</code> (layers, width, heads, context), <code>tokenizer.json</code> and <code>tokenizer_config.json</code> (vocabulary and chat template) and <code>generation_config.json</code> (default temperature and stop tokens).',
    ],
    example: { title: 'Before you download 140 GB', steps: [
      'Read config.json: layers, width, context.',
      'Sum the shard sizes on the Files page.',
      'Check the licence and chat template.',
      'Or pick a quantised version (GGUF, AWQ).',
    ] },
    note: { title: 'Watch out', text: 'Pin a revision (commit hash) when you load from the Hub in production; repos can change. Gated models need you to accept the licence on the website and use an access token kept out of your code.' },
    plain: [
      { term: 'shard', means: 'One piece of a weights file split for size.', everyday: 'Volume 2 of 3.', ai: 'model-00002-of-00003.safetensors.' },
      { term: 'config.json', means: 'The model’s architecture numbers.', everyday: 'The spec sheet.', ai: 'Read by from_pretrained.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Shards', value: '3' },
      { label: 'Tensors', value: '52' },
      { label: 'Round trip', value: 'identical', hot: true },
      { label: 'Real shard size', value: 'about 5 GB' },
    ],
    view: () => row(
      table({ title: 'repo files', cols: ['bytes'],
        rows: [['93'], ['1,910,736'], ['1,852,752'], ['528,368'], ['3,126']], lead: (i) => ['config.json', 'shard 1 of 3', 'shard 2 of 3', 'shard 3 of 3', 'index.json'][i] }),
      col(codeBox(PY_REPO, 'python', 'shards_and_index.py'), output(OUT_REPO, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Contamination',
    title: 'Benchmark contamination: was the test in the training data?',
    kind: 'Step',
    body: [
      'Leaderboard scores mean little if the test questions were in the training data. A standard check counts how many of a test item’s <strong>8-word runs</strong> also appear in the training text (papers use 8 to 13 words).',
      'On a 50-sentence “benchmark”, the 20 sentences copied from the training part had overlap 1.00 and were <strong>all flagged</strong>; the 20 held-out sentences had 0.00. But 10 copies with every 4th word changed had overlap 0.01 and <strong>none were flagged</strong>, though they are still leaked.',
      'So an exact-overlap check finds copy-paste leaks but not paraphrased ones. That is why newer benchmarks keep private test sets or add fresh questions over time, and why your own eval on your own data (next step) matters most.',
    ],
    example: { title: 'Checking an item', steps: [
      'Split the item into 8-word runs.',
      'Look each up in the training n-gram set.',
      'Share found ≥ 0.5 → flag it.',
      'Report scores with and without flagged items.',
    ] },
    note: { title: 'In AI', text: 'Model makers often publish contamination analyses, but you rarely have their training data to check. Treat a big jump on an old public benchmark with suspicion and test on recent or private questions.' },
    plain: [
      { term: 'contamination', means: 'Test data present in training data.', everyday: 'Seeing the exam paper beforehand.', ai: 'Inflated benchmark scores.' },
      { term: 'n-gram', means: 'A run of n consecutive words.', everyday: 'A phrase of n words.', ai: '8- to 13-gram overlap checks.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Exact copies flagged', value: '20 of 20' },
      { label: 'Reworded flagged', value: '0 of 10', hot: true },
      { label: 'Clean flagged', value: '0 of 20' },
      { label: 'Window', value: '8 words' },
    ],
    view: () => row(
      table({ title: '8-word overlap with training', cols: ['average', 'flagged'],
        rows: [['1.00', '20 of 20'], ['0.01', '0 of 10'], ['0.00', '0 of 20']], lead: (i) => ['copied', 'copied, reworded', 'held out'][i], rowTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_CONT, 'python', 'contamination.py'), output(OUT_CONT, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Your eval',
    title: 'Your own eval, with confidence intervals',
    kind: 'Step',
    body: [
      'Pick models by testing them on your task. Here two simple models answer the same <strong>2,000</strong> next-word questions from held-out text: unigram gets 8.8% (95% interval 7.6% to 10.1%), bigram 12.3% (10.8% to 13.8%).',
      'The <strong>paired</strong> difference on the same questions is +3.5 points, interval +1.8 to +5.2: it does not cross 0, so bigram is really better. The intervals come from the <strong>bootstrap</strong>: resample the questions with replacement 2,000 times and see how much the score moves.',
      'With only 100 questions the interval would be about 16 points wide, too wide to tell most models apart. A few hundred well-chosen examples from your real use is the usual starting point.',
    ],
    example: { title: 'A small eval set for an app', steps: [
      'Collect 200 to 500 real inputs.',
      'Write the expected answer or a check for each.',
      'Run every candidate model with the same prompt.',
      'Compare paired results with intervals.',
    ] },
    note: { title: 'In AI', text: 'For open-ended answers, use checks you can code (JSON valid, contains the right ID) where possible, and a strong model as a judge with a clear rubric where not; check the judge against a sample of human ratings.' },
    plain: [
      { term: 'bootstrap', means: 'Resampling your data to see how much a score could vary.', everyday: 'Re-running the vote with random repeats.', ai: 'Confidence intervals for evals.' },
      { term: 'paired comparison', means: 'Comparing two models on the same items.', everyday: 'Same exam, two students.', ai: 'Cancels out item difficulty.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Questions', value: '2,000' },
      { label: 'Unigram', value: '8.8%' },
      { label: 'Bigram', value: '12.3%' },
      { label: 'Difference', value: '+3.5 (+1.8 to +5.2)', hot: true },
    ],
    view: () => row(
      table({ title: 'next-word accuracy', cols: ['accuracy', '95% interval'],
        rows: [['8.8%', '7.6% to 10.1%'], ['12.3%', '10.8% to 13.8%'], ['+3.5', '+1.8 to +5.2']], lead: (i) => ['unigram', 'bigram', 'difference'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_EVAL, 'python', 'own_eval.py'), output(OUT_EVAL, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Cost',
    title: 'Self-host or call an API?',
    kind: 'Step',
    body: [
      'The sum uses <strong>assumed</strong> numbers you should replace with your own: a GPU at $2.00 an hour, 1,500 output tokens per second with batching for an 8B-class model, and an API at $0.60 per million tokens. One GPU then costs $1,440 a month and can produce up to 3,888M tokens.',
      'Cost per million tokens depends on how busy the GPU is: <strong>$7.41</strong> at 5% use, $1.48 at 25%, $0.37 at 100%. Break-even is 2,400M tokens a month, <strong>62% busy</strong>, before paying for engineers, monitoring and spare capacity for peaks.',
      'So most apps start on an API. Self-hosting pays off with steady high volume, or when data must stay in your network, you need a fine-tuned or unusual model, or the app must run offline.',
    ],
    example: { title: 'Do the sum for your app', steps: [
      'Tokens per request × requests per month.',
      'API: tokens × price (input and output separately).',
      'Self-host: GPU hours needed at measured throughput.',
      'Add people and spare capacity, then compare.',
    ] },
    note: { title: 'Watch out', text: 'Measure throughput on your own prompts: long prompts, long outputs and strict latency targets all lower tokens per second. A benchmark figure from a blog is not your number.' },
    plain: [
      { term: 'utilisation', means: 'The share of time the GPU is doing work.', everyday: 'How full the bus is.', ai: 'Drives self-host cost per token.' },
      { term: 'throughput', means: 'Tokens produced per second across all users.', everyday: 'Customers served per hour.', ai: 'Raised by batching (vLLM).' },
    ],
    lines: part(8),
    facts: [
      { label: 'GPU a month', value: '$1,440 (assumed)' },
      { label: 'At 5% busy', value: '$7.41 per M' },
      { label: 'At 100% busy', value: '$0.37 per M' },
      { label: 'Break-even', value: '62% busy', hot: true },
    ],
    view: () => row(
      table({ title: 'dollars per million tokens', cols: ['self-host', 'API'],
        rows: [['7.41', '0.60'], ['1.48', '0.60'], ['0.37', '0.60']], lead: (i) => ['5% busy', '25% busy', '100% busy'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_COST, 'python', 'self_host_vs_api.py'), output(OUT_COST, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Choosing',
    title: 'Choose by constraints, then by your eval',
    kind: 'Step',
    body: [
      'Leaderboards rank models on someone else’s tasks. Start from your <strong>constraints</strong>: here a 16 GB machine at 4-bit, at least 32,768 tokens of context, and an Apache 2.0 or MIT licence.',
      'Of seven popular models, <strong>Qwen3 8B</strong> and <strong>gpt-oss-20b</strong> pass. Llama 3.1 8B and Gemma 3 12B fail only on licence type, Phi-4 on its 16,384-token context, Mistral Small 3.1 by 0.01 GB of memory and Qwen3 32B at 21.87 GB.',
      'Then run your eval (step 7) on the survivors and measure speed on your own hardware. Near-misses are worth a second look: a smaller context or a slightly tighter quantisation might be fine for your use.',
    ],
    example: { title: 'Typical constraints', steps: [
      'Memory and hardware (laptop, one GPU, CPU only).',
      'Context length and languages.',
      'Licence and data rules.',
      'Latency and cost per request.',
    ] },
    note: { title: 'In AI', text: 'Model cards list native context, languages and intended use. For many app tasks (extraction, classification, short chat), a well-prompted 7B to 14B model is enough; test that before paying for a bigger one.' },
    plain: [
      { term: 'constraint', means: 'A requirement a choice must meet.', everyday: 'Budget and size when buying a car.', ai: 'Memory, context, licence.' },
      { term: 'native context', means: 'The context length a model was trained for.', everyday: 'The page size it is used to.', ai: 'max_position_embeddings.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Candidates', value: '7' },
      { label: 'Pass', value: 'Qwen3 8B, gpt-oss-20b', hot: true },
      { label: 'Closest miss', value: 'Mistral Small 3.1' },
      { label: 'Memory limit', value: '16 GB at 4-bit' },
    ],
    view: () => row(
      table({ title: '16 GB, 32k context, Apache or MIT', cols: ['result'],
        rows: [['licence'], ['keep'], ['licence'], ['context'], ['keep'], ['memory'], ['memory']], lead: (i) => ['Llama 3.1 8B', 'Qwen3 8B', 'Gemma 3 12B', 'Phi-4', 'gpt-oss-20b', 'Mistral Small 3.1', 'Qwen3 32B'][i], rowTone: (i) => (i === 1 || i === 4 ? 'keep' : '') }),
      col(codeBox(PY_PICK, 'python', 'choose_model.py'), output(OUT_PICK, { title: 'Output', tone: (i) => (i === 2 || i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Serving',
    title: 'One client for local and hosted models',
    kind: 'Step',
    body: [
      'Ollama, vLLM and llama.cpp’s server all offer an <strong>OpenAI-style</strong> <code>/v1/chat/completions</code> endpoint. So one client can talk to a model on your laptop (<code>http://localhost:11434/v1</code> for Ollama) or a hosted API: only the base URL and model name change.',
      'With <code>stream: true</code> the reply comes as <strong>server-sent events</strong>: lines starting <code>data: </code>, each with a small JSON piece (<code>delta.content</code>), ending with a finish reason and <code>data: [DONE]</code>. Joining the pieces of the example stream gives “RAG fetches documents, then answers from them.” with finish_reason <strong>stop</strong>.',
      'In a Node backend, read the stream and forward each piece to the browser; keep the model name and base URL in config so you can switch between local and hosted without code changes.',
    ],
    example: { title: 'Run one locally', steps: [
      'Install Ollama and pull a model (for example qwen3:8b).',
      'Point your client’s base URL at localhost:11434/v1.',
      'Send the same messages you send the hosted API.',
      'Compare answers and speed on your eval set.',
    ] },
    note: { title: 'In AI', text: 'vLLM is built for many users at once (continuous batching, paged KV cache); Ollama and llama.cpp are built for one machine and quantised GGUF files. Both apply the model’s chat template for you.' },
    plain: [
      { term: 'OpenAI-compatible API', means: 'A server that accepts the same request format as OpenAI’s chat API.', everyday: 'A plug that fits the same socket.', ai: 'Ollama, vLLM, llama.cpp.' },
      { term: 'server-sent events', means: 'A stream of “data:” lines over one HTTP response.', everyday: 'A ticker tape.', ai: 'Streaming LLM replies.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Ollama base URL', value: 'localhost:11434/v1' },
      { label: 'Endpoint', value: '/chat/completions' },
      { label: 'Stream format', value: 'data: lines' },
      { label: 'Finish reason', value: 'stop', hot: true },
    ],
    view: () => row(
      col(
        table({ title: 'what changes between servers', cols: ['local', 'hosted'],
          rows: [['localhost:11434/v1', 'api.example.com/v1'], ['qwen3:8b', 'your-model-name'], ['same', 'same']], lead: (i) => ['base URL', 'model', 'request body'][i] }),
        callout('Read the licence, load safetensors, use the model’s own template, size the memory first, and pick by your own eval and costs.', 'hot'),
      ),
      col(codeBox(PY_SERVE, 'python', 'one_client.py'), output(OUT_SERVE, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about open-source LLMs',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 3, 5 and 9 come up most: open weights vs open source, safetensors vs pickle, will it fit, and self-host vs API. Be ready to size a model’s memory on a whiteboard (practice 1 and 2).',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'When asked “which model would you use?”, answer with constraints first (memory, context, licence, cost), then say you would run your own eval. It sounds like someone who has shipped.' },
    view: () => row(col(...OSL_QA.slice(0, 5)), col(...OSL_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need only the math module.',
      'Exercises 1 and 2 are the memory sums; 3 reads a file format; 4 is the cost decision; 5 tells you how much to trust an eval score.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Install Ollama, pull a small model and point the one-client code from step 10 at it. Write 20 questions from your own work, run them on the local model and on a hosted one, and compare accuracy and seconds per answer.' },
    lines: part(11),
    view: () => row(
      col(...OSL_PRACTICE_CARDS),
      col(
        codeBox(OSL_PY_PRACTICE, 'python', 'practice.py'),
        output(OSL_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
