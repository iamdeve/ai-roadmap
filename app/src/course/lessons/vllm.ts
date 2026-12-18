// 12 · vLLM: serving open models fast to many users.
// GPU memory and the KV cache budget, continuous batching, PagedAttention,
// prefix caching, the OpenAI-compatible server, streaming, load testing,
// quantization and tensor parallelism, speculative decoding, and structured
// outputs.
//
// vLLM itself needs a supported GPU and model downloads, and the machine that
// ran this lesson had neither. So the snippets work out vLLM's ideas with plain
// Python and NumPy (memory sums, a scheduler and queue simulation, block
// tables), and steps 5, 6 and 10 call a small stand-in server on localhost
// that speaks the same OpenAI-compatible API as "vllm serve", using the
// official openai client. The stand-in's replies are fixed text. Every output
// below was printed by running the code (Python 3.13, openai 3.73, NumPy 2.5);
// timings come from one run. Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_MEM = String.raw`import json, time, random, threading, math
import numpy as np
# vLLM needs an NVIDIA (or other supported) GPU and model downloads, and this machine has neither.
# So every snippet works out vLLM's ideas with plain Python, and the server in steps 5-6 is a small stand-in
# that speaks the same OpenAI-compatible API that "vllm serve" exposes.

# 1. Memory: what is left for the KV cache after the weights, and how many requests fit
gpu_gb, util = 24, 0.90                                 # a 24 GB GPU; vLLM's gpu_memory_utilization defaults to 0.9
params, bytes_w = 8e9, 2                                # an 8B model in bf16
layers, kv_heads, head_dim, bytes_kv = 32, 8, 128, 2    # Llama-3-8B shape (grouped-query attention: 8 KV heads)
weights_gb = params * bytes_w / 1e9
kv_per_token = 2 * layers * kv_heads * head_dim * bytes_kv   # keys and values, every layer
kv_gb = gpu_gb * util - weights_gb - 1.0                # about 1 GB kept for activations and CUDA graphs (a rough figure)
tokens = int(kv_gb * 1e9 // kv_per_token)
print(f'weights {weights_gb:.0f} GB | KV cache space {kv_gb:.1f} GB | {kv_per_token // 1024} KB per token -> {tokens:,} tokens')
for ctx in (2_000, 8_000, 32_000):
    print(f'  requests of {ctx:>6,} tokens that fit at once: {tokens // ctx}')`;
const OUT_MEM = String.raw`weights 16 GB | KV cache space 4.6 GB | 128 KB per token -> 35,095 tokens
  requests of  2,000 tokens that fit at once: 17
  requests of  8,000 tokens that fit at once: 4
  requests of 32,000 tokens that fit at once: 1`;
const PY_BATCH = String.raw`# 2. Static batching against continuous batching, with 8 slots
rng = random.Random(2)
lengths = [rng.choice([20, 40, 80, 400]) for _ in range(64)]   # output tokens per request: most short, some long
def static(lengths, slots=8):
    steps, finish = 0, []
    for i in range(0, len(lengths), slots):
        batch = lengths[i:i + slots]
        finish += [steps + max(batch)] * len(batch)    # everyone waits for the longest in the batch
        steps += max(batch)
    return steps, finish
def continuous(lengths, slots=8):
    queue, running, steps, finish = list(lengths), [], 0, []
    while queue or running:
        while queue and len(running) < slots:          # refill free slots every step
            running.append(queue.pop(0))
        steps += 1
        running = [r - 1 for r in running]
        finish += [steps] * sum(r == 0 for r in running)
        running = [r for r in running if r > 0]
    return steps, finish
for name, f in (('static', static), ('continuous', continuous)):
    steps, finish = f(lengths)
    print(f'{name:10}: {steps:5,} decode steps for 64 requests | {sum(lengths) / steps:4.1f} tokens per step | average finish at step {sum(finish) / len(finish):,.0f}')`;
const OUT_BATCH = String.raw`static    : 2,560 decode steps for 64 requests |  4.1 tokens per step | average finish at step 1,280
continuous: 1,500 decode steps for 64 requests |  7.0 tokens per step | average finish at step 585`;
const PY_PAGED = String.raw`# 3. PagedAttention: KV memory in fixed blocks, given out as a sequence grows
block = 16                                             # tokens per block (vLLM uses 16 on most GPUs)
max_len = 4_096
seq_lens = [rng.randint(50, 1_500) for _ in range(100)]
reserved = len(seq_lens) * max_len                     # old way: reserve the maximum length for every request
paged = sum(math.ceil(n / block) * block for n in seq_lens)
used = sum(seq_lens)
print(f'100 requests, {used:,} tokens really used')
print(f'reserve {max_len:,} each: {reserved:,} token slots, {100 * (1 - used / reserved):.0f}% wasted')
print(f'blocks of {block}:      {paged:,} token slots, {100 * (1 - used / paged):.1f}% wasted (only in each last block)')
free = list(range(1000)); rng.shuffle(free)
table = [free.pop() for _ in range(math.ceil(70 / block))]
print(f'a 70-token sequence -> block table {table} (blocks need not sit next to each other)')`;
const OUT_PAGED = String.raw`100 requests, 68,799 tokens really used
reserve 4,096 each: 409,600 token slots, 83% wasted
blocks of 16:      69,568 token slots, 1.1% wasted (only in each last block)
a 70-token sequence -> block table [34, 134, 165, 174, 98] (blocks need not sit next to each other)`;
const PY_PREFIX = String.raw`# 4. Prefix caching: requests that start the same way share the KV blocks of that start
system = 1_000                                         # a 1,000-token system prompt shared by every request
questions = [rng.randint(20, 60) for _ in range(500)]  # each user question
without = sum(system + q for q in questions)
with_cache = system + sum(questions)                  # the shared blocks are computed once, then found by hash
print(f'500 requests: prefill {without:,} tokens without prefix caching, {with_cache:,} with it ({without / with_cache:.0f}x less)')
def block_hashes(tokens):                              # each full block is keyed by its tokens and everything before it
    out, h = [], 0
    for i in range(0, len(tokens) - len(tokens) % block, block):
        h = hash((h, tuple(tokens[i:i + block]))); out.append(h)
    return out
a = list(range(1_000)) + [7] * 40; b = list(range(1_000)) + [9] * 30; c = [5] + list(range(1_000))
print('blocks shared with request a: b', len(set(block_hashes(a)) & set(block_hashes(b))), '| c', len(set(block_hashes(a)) & set(block_hashes(c))),
      '(one token added at the start changes every block)')`;
const OUT_PREFIX = String.raw`500 requests: prefill 519,550 tokens without prefix caching, 20,550 with it (25x less)
blocks shared with request a: b 62 | c 0 (one token added at the start changes every block)`;
const PY_API = String.raw`# 5. The OpenAI-compatible server: a stand-in on localhost, called with the official openai client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from openai import OpenAI
REPLY = 'Your parcel leaves Lahore today and should arrive on Friday.'
class StandIn(BaseHTTPRequestHandler):                 # answers like "vllm serve" would, with a fixed reply
    def log_message(self, *a): pass
    def do_GET(self):
        body = json.dumps({'object': 'list', 'data': [{'id': 'shop-assistant', 'object': 'model'}]}).encode()
        self.send_response(200); self.send_header('Content-Type', 'application/json'); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        words = REPLY.split(' ')
        choices = (req.get('structured_outputs') or {}).get('choice')
        if choices: words = [choices[0]]
        prompt_tokens = sum(len(m['content'].split()) for m in req['messages'])
        if not req.get('stream'):
            body = json.dumps({'id': 'chat-1', 'object': 'chat.completion', 'model': req['model'],
                'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': ' '.join(words)}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': prompt_tokens, 'completion_tokens': len(words), 'total_tokens': prompt_tokens + len(words)}}).encode()
            self.send_response(200); self.send_header('Content-Type', 'application/json'); self.end_headers(); self.wfile.write(body); return
        self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.end_headers()
        time.sleep(0.15)                               # stand-in for the prefill
        for i, w in enumerate(words):
            chunk = {'id': 'chat-1', 'object': 'chat.completion.chunk', 'model': req['model'],
                     'choices': [{'index': 0, 'delta': {'content': (' ' if i else '') + w}, 'finish_reason': None}]}
            self.wfile.write(f'data: {json.dumps(chunk)}\n\n'.encode()); self.wfile.flush(); time.sleep(0.02)
        self.wfile.write(b'data: [DONE]\n\n')
server = ThreadingHTTPServer(('127.0.0.1', 0), StandIn)
threading.Thread(target=server.serve_forever, daemon=True).start()
client = OpenAI(base_url=f'http://127.0.0.1:{server.server_port}/v1', api_key='EMPTY')   # vLLM ignores the key unless you set --api-key
print('models:', [m.id for m in client.models.list()])
r = client.chat.completions.create(model='shop-assistant', temperature=0.2, max_tokens=100,
        messages=[{'role': 'system', 'content': 'You answer shop questions briefly.'}, {'role': 'user', 'content': 'Mera parcel kab ayega?'}])
print('answer:', r.choices[0].message.content)
print('finish_reason:', r.choices[0].finish_reason, '| usage: prompt', r.usage.prompt_tokens, 'completion', r.usage.completion_tokens, 'total', r.usage.total_tokens)`;
const OUT_API = String.raw`models: ['shop-assistant']
answer: Your parcel leaves Lahore today and should arrive on Friday.
finish_reason: stop | usage: prompt 9 completion 10 total 19`;
const PY_STREAM = String.raw`# 6. Streaming: time to first token, then one small chunk at a time
t0 = time.perf_counter(); first = None; pieces = []
stream = client.chat.completions.create(model='shop-assistant', stream=True, messages=[{'role': 'user', 'content': 'Mera parcel kab ayega?'}])
for chunk in stream:
    if chunk.choices[0].delta.content:
        first = first or time.perf_counter() - t0
        pieces.append(chunk.choices[0].delta.content)
total = time.perf_counter() - t0
print(f'{len(pieces)} chunks | first token after {first * 1000:.0f} ms | whole answer after {total * 1000:.0f} ms')
print('first 4 chunks:', pieces[:4])`;
const OUT_STREAM = String.raw`10 chunks | first token after 158 ms | whole answer after 357 ms
first 4 chunks: ['Your', ' parcel', ' leaves', ' Lahore']`;
const PY_LOAD = String.raw`# 7. Load testing: latency stays flat until the server is near capacity, then queues grow
def load_test(rate, capacity=50.0, seconds=600, seed=7):  # requests per second arriving; the server finishes 50 a second at most
    r = random.Random(seed); t, free_at, lat = 0.0, 0.0, []
    while t < seconds:
        t += r.expovariate(rate)
        service = r.uniform(0.6, 1.4) / capacity        # time this request occupies the server's capacity
        start = max(t, free_at); free_at = start + service
        lat.append(free_at - t + 0.8)                  # plus 0.8 s of its own generation time
    lat = np.array(lat)
    return np.percentile(lat, 50), np.percentile(lat, 95), np.percentile(lat, 99)
for rate in (10, 30, 45, 49):
    p50, p95, p99 = load_test(rate)
    print(f'{rate:2} requests/s ({rate / 50:.0%} of capacity): p50 {p50:5.2f} s, p95 {p95:5.2f} s, p99 {p99:5.2f} s')`;
const OUT_LOAD = String.raw`10 requests/s (20% of capacity): p50  0.82 s, p95  0.84 s, p99  0.85 s
30 requests/s (60% of capacity): p50  0.83 s, p95  0.88 s, p99  0.91 s
45 requests/s (90% of capacity): p50  0.89 s, p95  1.31 s, p99  1.55 s
49 requests/s (98% of capacity): p50  1.28 s, p95  4.51 s, p99  5.01 s`;
const PY_FIT = String.raw`# 8. Will it fit? Weights per GPU with quantization and tensor parallelism
def plan(name, params_b, bits, gpus, gpu_gb=80, util=0.9):
    weights = params_b * bits / 8                       # GB
    per_gpu = weights / gpus                            # tensor parallelism splits every layer across the GPUs
    left = gpu_gb * util - per_gpu
    verdict = 'the weights do not fit' if left <= 0 else f'only {left:.1f} GB left per GPU, too little for the KV cache' if left < 4 else f'{left:5.1f} GB left per GPU for the KV cache'
    print(f'{name:24} {weights:5.0f} GB of weights on {gpus} x {gpu_gb} GB -> {verdict}')
plan('70B bf16', 70, 16, 1)
plan('70B bf16, TP=2', 70, 16, 2)
plan('70B bf16, TP=4', 70, 16, 4)
plan('70B 4-bit (AWQ), 1 GPU', 70, 4, 1)
plan('8B bf16 on a 24 GB GPU', 8, 16, 1, gpu_gb=24)`;
const OUT_FIT = String.raw`70B bf16                   140 GB of weights on 1 x 80 GB -> the weights do not fit
70B bf16, TP=2             140 GB of weights on 2 x 80 GB -> only 2.0 GB left per GPU, too little for the KV cache
70B bf16, TP=4             140 GB of weights on 4 x 80 GB ->  37.0 GB left per GPU for the KV cache
70B 4-bit (AWQ), 1 GPU      35 GB of weights on 1 x 80 GB ->  37.0 GB left per GPU for the KV cache
8B bf16 on a 24 GB GPU      16 GB of weights on 1 x 24 GB ->   5.6 GB left per GPU for the KV cache`;
const PY_SPEC = String.raw`# 9. Speculative decoding: a small draft guesses k tokens, the big model checks them in one pass
def expected_tokens(alpha, k):                         # accepted guesses plus the one token the big model always adds
    return (1 - alpha ** (k + 1)) / (1 - alpha)
for alpha in (0.5, 0.7, 0.9):
    print(f'draft right {alpha:.0%} of the time: ' + ', '.join(f'k={k} -> {expected_tokens(alpha, k):.2f}' for k in (2, 4, 8)) + ' tokens per big-model pass')
r = random.Random(9); passes = made = 0
while made < 10_000:                                   # check the formula by simulation, alpha 0.7, k 4
    accepted = 0
    while accepted < 4 and r.random() < 0.7: accepted += 1
    made += accepted + 1; passes += 1
print(f'simulated alpha 0.7, k 4: {made / passes:.2f} tokens per pass | checked by the big model, so quality is unchanged')`;
const OUT_SPEC = String.raw`draft right 50% of the time: k=2 -> 1.75, k=4 -> 1.94, k=8 -> 2.00 tokens per big-model pass
draft right 70% of the time: k=2 -> 2.19, k=4 -> 2.77, k=8 -> 3.20 tokens per big-model pass
draft right 90% of the time: k=2 -> 2.71, k=4 -> 4.10, k=8 -> 6.13 tokens per big-model pass
simulated alpha 0.7, k 4: 2.79 tokens per pass | checked by the big model, so quality is unchanged`;
const PY_STRUCT = String.raw`# 10. Structured outputs: mask every token the format does not allow, then sample
vocab = ['positive', 'negative', 'neutral', 'Positive!', 'maybe', 'I', 'think', '{', '}']
logits = np.array([1.2, 0.4, 0.3, 2.5, 1.9, 2.2, 1.0, 0.1, 0.1])  # an unconstrained model prefers 'Positive!'
allowed = {'positive', 'negative'}
masked = np.where([w in allowed for w in vocab], logits, -np.inf)
p = np.exp(masked - masked.max()); p /= p.sum()
print('free choice:', vocab[int(logits.argmax())], '| with choice=[positive, negative]:', vocab[int(p.argmax())], f'(p={p.max():.2f})')
r = client.chat.completions.create(model='shop-assistant', messages=[{'role': 'user', 'content': 'Review: great fabric! Sentiment?'}],
        extra_body={'structured_outputs': {'choice': ['positive', 'negative']}})
print('stand-in server, answer with structured_outputs:', r.choices[0].message.content)
server.shutdown()`;
const OUT_STRUCT = String.raw`free choice: Positive! | with choice=[positive, negative]: positive (p=0.69)
stand-in server, answer with structured_outputs: positive`;
const VLM_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. KV cache per token for a 70B model: 80 layers, 8 KV heads, head size 128, bf16 (2 bytes)
per_token = 2 * 80 * 8 * 128 * 2
print(f'P1 {per_token // 1024} KB per token; a 4,000-token request needs {per_token * 4000 / 1e9:.2f} GB')

# P2. A 1,000-token sequence in blocks of 16 tokens
blocks = -(-1000 // 16)
print(f'P2 {blocks} blocks, {blocks * 16:,} slots, {blocks * 16 - 1000} wasted')

# P3. 200 requests share a 2,000-token system prompt and each adds a 50-token question
print(f'P3 prefill without prefix caching {200 * (2000 + 50):,} tokens; with it {2000 + 200 * 50:,}')

# P4. Static batch of 4 requests that need 10, 10, 10 and 200 output tokens
slot_steps = 4 * 200; useful = 10 + 10 + 10 + 200
print(f'P4 {slot_steps} slot-steps, {useful} useful: {100 * useful / slot_steps:.0f}% of the batch is used')

# P5. Speculative decoding, draft right 80% of the time, k = 4 guesses
a, k = 0.8, 4
print(f'P5 {(1 - a ** (k + 1)) / (1 - a):.2f} tokens per big-model pass')`;
const VLM_OUT_PRACTICE = String.raw`P1 320 KB per token; a 4,000-token request needs 1.31 GB
P2 63 blocks, 1,008 slots, 8 wasted
P3 prefill without prefix caching 410,000 tokens; with it 12,000
P4 800 slot-steps, 230 useful: 29% of the batch is used
P5 3.36 tokens per big-model pass`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['memory budget', PY_MEM],
  ['continuous batching', PY_BATCH],
  ['PagedAttention', PY_PAGED],
  ['prefix caching', PY_PREFIX],
  ['OpenAI-compatible server', PY_API],
  ['streaming', PY_STREAM],
  ['load testing', PY_LOAD],
  ['will it fit', PY_FIT],
  ['speculative decoding', PY_SPEC],
  ['structured outputs', PY_STRUCT],
  ['practice: solutions', VLM_PY_PRACTICE],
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

const VLM_QA = [
  card('1. What is vLLM, and why use it instead of model.generate()?', 'An open-source engine for serving LLMs fast to many users at once. It manages the KV cache in pages (PagedAttention), batches requests continuously, caches shared prompt prefixes, and exposes an OpenAI-compatible HTTP server with "vllm serve". model.generate() handles one batch at a time and wastes GPU time and memory; vLLM can serve several times more requests on the same GPU. It also has an offline LLM class for batch jobs.'),
  card('2. How do you work out how many requests fit on a GPU?', 'Take the GPU memory times gpu_memory_utilization (0.9 by default), subtract the weights and some working memory, and divide what is left by the KV cache per token: 2 times layers times KV heads times head size times bytes. For an 8B model in bf16 on a 24 GB GPU that is about 4.6 GB, 128 KB a token, so about 35,000 tokens: 17 requests of 2,000 tokens or one of 32,000 (step 1). --max-model-len limits the longest request.'),
  card('3. What is continuous batching?', 'Instead of running a fixed batch until its longest request ends, the scheduler adds new requests to free slots at every step. In our simulation with 8 slots, 64 requests took 1,500 steps instead of 2,560 and finished on average at step 585 instead of 1,280 (step 2). It raises throughput and cuts waiting, because short requests are not stuck behind long ones.'),
  card('4. What is PagedAttention?', 'It stores the KV cache in fixed-size blocks, such as 16 tokens, and gives a sequence a new block only when it needs one, tracked in a block table like pages in an operating system. Reserving the maximum length for each request wasted 83% of memory in our example; blocks wasted 1.1% (step 3). Less waste means more requests at once, and blocks can be shared between requests.'),
  card('5. What does prefix caching do, and how do you get the most from it?', 'Requests that start with the same tokens reuse the KV blocks of that start, found by a hash of each block and everything before it. 500 requests with a shared 1,000-token system prompt needed 25 times less prefill (step 4). Put fixed content first and changing content last: one token added at the start changes every block. It cuts time to first token, not the speed of each new token.'),
  card('6. How does an app talk to vLLM?', 'Through its OpenAI-compatible API: /v1/models, /v1/chat/completions, /v1/completions and /v1/embeddings. Point the official openai client at base_url ending in /v1 with your key (vLLM checks it only if started with --api-key). The answer has choices, finish_reason and usage with prompt and completion tokens (step 5). So an app can switch between a hosted API and your own server by changing a URL.'),
  card('7. Which numbers do you measure when load testing an LLM server?', 'Time to first token (TTFT), time per output token (or inter-token latency), end-to-end latency at p50, p95 and p99, throughput in tokens and requests per second, and error rate. Test at several request rates. In our queue simulation, p95 latency rose from 0.84 s at 20% of capacity to 4.51 s at 98% (step 7). Plan to run well below the point where the tail starts to climb.'),
  card('8. A 70B model does not fit on one GPU. What are your options?', 'Quantize it (4-bit AWQ or GPTQ: about 35 GB of weights, which fits one 80 GB GPU), or split it with tensor parallelism (--tensor-parallel-size). At bf16, 140 GB on 2 x 80 GB GPUs left only 2 GB each for the KV cache, too little; 4 GPUs left 37 GB each (step 8). Pipeline parallelism splits layers across GPUs or machines. Check quality after quantizing.'),
  card('9. What is speculative decoding?', 'A small draft model, or extra heads, guesses the next k tokens, and the big model checks them all in one pass, keeping the ones it agrees with plus one of its own. If the draft is right 70% of the time and k is 4, each big-model pass gives about 2.77 tokens instead of 1 (step 9). Quality is unchanged because the big model decides; the gain depends on how often the draft is right.'),
  card('10. How do you make an open model return valid JSON or one of a set of labels?', 'Use structured outputs: the engine masks every token that would break the format before sampling. With a choice list, a model that preferred “Positive!” could only say positive or negative (step 10). In vLLM pass response_format with a JSON schema, or extra_body {"structured_outputs": {"choice": [...]}} or {"json": schema}; the older guided_json and guided_choice fields were removed. Still validate the result in your code.'),
];

const VLM_PRACTICE_CARDS = [
  card('P1. KV memory', 'A 70B model has 80 layers, 8 KV heads and a head size of 128, in bf16. How much KV cache does one token need, and a 4,000-token request?'),
  card('P2. Blocks', 'A sequence has 1,000 tokens and blocks hold 16. How many blocks, and how many slots are wasted?'),
  card('P3. Prefix caching', '200 requests share a 2,000-token system prompt and each adds a 50-token question. How many tokens are prefilled with and without prefix caching?'),
  card('P4. Static batching', 'A static batch has 4 requests needing 10, 10, 10 and 200 output tokens. What share of the batch’s slot-steps does useful work?'),
  card('P5. Speculative decoding', 'A draft model is right 80% of the time and guesses 4 tokens. How many tokens does each big-model pass give on average?'),
  card('Say it out loud', 'In one minute: “We want to serve an open 8B model to our app’s users. How would you set it up with vLLM, and how would you know it can handle the traffic?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '12-vllm',
  code,
  factsTitle: 'vLLM',
  factsFoot: 'vLLM serves open LLMs to many users at once. It budgets GPU memory for the KV cache, stores that cache in pages (PagedAttention), batches requests continuously, reuses shared prompt prefixes, and exposes an OpenAI-compatible API with streaming, structured outputs, quantization, tensor parallelism and speculative decoding.',
  steps: [
  {
    label: 'Memory budget',
    title: 'The memory budget: weights first, and what is left holds the KV cache for every running request',
    kind: 'Concept',
    body: [
      '<strong>vLLM</strong> is an open-source engine for serving LLMs to many users at once. You start it with <strong>vllm serve</strong> and a model name, and your app calls it like a hosted API.',
      'On a GPU, the weights go in first. vLLM takes <strong>gpu_memory_utilization</strong> of the memory (0.9 by default) and gives what is left after the weights and working memory to the <strong>KV cache</strong>. For an 8B model in bf16 on a 24 GB GPU: 16 GB of weights, about <strong>4.6 GB</strong> of cache.',
      'Each token needs keys and values in every layer: 2 × 32 layers × 8 KV heads × 128 × 2 bytes = <strong>128 KB</strong>. So about 35,000 tokens fit: <strong>17</strong> requests of 2,000 tokens at once, but only <strong>1</strong> of 32,000.',
    ],
    example: { title: 'Flags that change the budget', steps: [
      '--gpu-memory-utilization: share of GPU memory to use',
      '--max-model-len: longest request allowed',
      '--max-num-seqs: most requests running at once',
      '--quantization or a quantized model: smaller weights',
    ] },
    note: { title: 'In practice', text: 'If vLLM fails to start with an out-of-memory error, lower --max-model-len first: many models default to a very long context that your app never uses. 08 Context Windows explains why GQA (fewer KV heads) shrinks the cache.' },
    plain: [
      { term: 'serving engine', means: 'Software that runs a model for many users.', everyday: 'A restaurant kitchen, not a home cook.', ai: 'vLLM, TGI, SGLang.' },
      { term: 'KV cache', means: 'Saved keys and values of tokens so far.', everyday: 'Notes on everything said so far.', ai: 'Per-request memory.' },
      { term: 'gpu_memory_utilization', means: 'The share of GPU memory vLLM may use.', everyday: 'How full you fill the fridge.', ai: 'Default 0.9.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Weights', value: '16 GB' },
      { label: 'KV cache space', value: '4.6 GB' },
      { label: 'Per token', value: '128 KB' },
      { label: '2,000-token requests', value: '17 at once', hot: true },
    ],
    view: () => row(
      table({ title: '8B bf16 on a 24 GB GPU', cols: ['fit at once'],
        rows: [['17'], ['4'], ['1']], lead: (i) => ['2,000-token requests', '8,000-token requests', '32,000-token requests'][i], rowTone: (i) => (i === 2 ? 'drop' : '') }),
      col(codeBox(PY_MEM, 'python', 'memory_budget.py'), output(OUT_MEM, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Continuous batching',
    title: 'Continuous batching: fill a free slot the moment a request finishes',
    kind: 'Step',
    body: [
      'With <strong>static batching</strong>, a batch runs until its longest request is done, so short answers wait for long ones and their slots sit idle. With <strong>continuous batching</strong>, the scheduler adds a waiting request to any free slot at every step.',
      'We simulated 64 requests, mostly short with some 400-token answers, on 8 slots. Static took <strong>2,560 steps</strong> and made 4.1 tokens per step. Continuous took <strong>1,500 steps</strong> and made 7.0 tokens per step.',
      'Users waited less too: the average request finished at step <strong>585</strong> instead of 1,280. This one change is a big part of why serving engines beat a loop around model.generate().',
    ],
    example: { title: 'One step of the scheduler', steps: [
      'Drop requests that finished',
      'Admit waiting requests into free slots and memory',
      'Run one step for every running request',
      'Stream each new token to its user',
    ] },
    note: { title: 'In practice', text: 'vLLM also splits long prompts into chunks (chunked prefill), so one huge prompt does not stall everyone else’s next token.' },
    plain: [
      { term: 'static batching', means: 'A batch runs until its longest request ends.', everyday: 'A bus that leaves only when the last passenger is done.', ai: 'Naive batching.' },
      { term: 'continuous batching', means: 'Requests join and leave at every step.', everyday: 'A taxi rank: a car leaves, the next one pulls in.', ai: 'In-flight batching.' },
      { term: 'throughput', means: 'Tokens made per second across all users.', everyday: 'Customers served per hour.', ai: 'tokens/s.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Static', value: '2,560 steps' },
      { label: 'Continuous', value: '1,500 steps', hot: true },
      { label: 'Tokens per step', value: '4.1 vs 7.0' },
      { label: 'Average finish', value: '1,280 vs 585' },
    ],
    view: () => row(
      table({ title: '64 requests, 8 slots', cols: ['steps', 'tokens per step'],
        rows: [['2,560', '4.1'], ['1,500', '7.0']], lead: (i) => ['static', 'continuous'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_BATCH, 'python', 'batching.py'), output(OUT_BATCH, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : 'drop') })),
    ),
  },
  {
    label: 'PagedAttention',
    title: 'PagedAttention: KV memory in small blocks, handed out as a sequence grows',
    kind: 'Step',
    body: [
      'Older servers reserved one long piece of memory per request, sized for the longest possible answer. Most requests end far shorter, so most of that memory was never used.',
      '<strong>PagedAttention</strong> stores the cache in fixed <strong>blocks</strong>, such as 16 tokens, and gives a sequence a new block only when it needs one. A <strong>block table</strong> maps the sequence to its blocks, which can sit anywhere, like pages in an operating system.',
      'For 100 requests using 68,799 tokens, reserving 4,096 each wasted <strong>83%</strong> of the memory. Blocks of 16 wasted <strong>1.1%</strong>, only in each last block. Less waste means more requests at once.',
    ],
    example: { title: 'A 70-token sequence', steps: [
      'Needs 5 blocks of 16 tokens',
      'Block table: 34, 134, 165, 174, 98',
      'Gets a 6th block at token 81',
      'Blocks return to the pool when it ends',
    ] },
    note: { title: 'In practice', text: 'Blocks also make sharing cheap: requests with the same prompt start can point to the same blocks (next step), and parallel samples share their prompt’s blocks.' },
    plain: [
      { term: 'block', means: 'A fixed slice of KV memory for a few tokens.', everyday: 'A page in a notebook.', ai: 'block_size.' },
      { term: 'block table', means: 'Which blocks a sequence uses, in order.', everyday: 'A book’s index of page numbers.', ai: 'Page table.' },
      { term: 'fragmentation', means: 'Memory reserved but not used.', everyday: 'Empty seats on a booked bus.', ai: 'Waste.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Tokens used', value: '68,799' },
      { label: 'Reserve max', value: '83% wasted' },
      { label: 'Blocks of 16', value: '1.1% wasted', hot: true },
      { label: '70 tokens', value: '5 blocks' },
    ],
    view: () => row(
      table({ title: '100 requests', cols: ['slots', 'wasted'],
        rows: [['409,600', '83%'], ['69,568', '1.1%']], lead: (i) => ['reserve 4,096 each', 'blocks of 16'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_PAGED, 'python', 'paged_attention.py'), output(OUT_PAGED, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Prefix caching',
    title: 'Prefix caching: requests that start the same way reuse the same KV blocks',
    kind: 'Step',
    body: [
      'Most app requests start with the same system prompt, tool list or document. With <strong>prefix caching</strong>, vLLM keys each full block by a hash of its tokens and all tokens before it. A new request that starts the same way finds those blocks and skips computing them.',
      '500 requests with a shared 1,000-token system prompt needed <strong>519,550</strong> prefill tokens without the cache and <strong>20,550</strong> with it, 25 times less. That cuts time to first token and GPU work.',
      'The hash includes everything before a block, so request b, with the same first 1,000 tokens, shared 62 blocks. Request c, with one token added at the start, shared <strong>none</strong>.',
    ],
    example: { title: 'Prompt order for caching', steps: [
      'System prompt and rules first',
      'Tool definitions next',
      'Documents or history after',
      'The changing question last',
    ] },
    note: { title: 'In practice', text: 'Never put a timestamp or user id at the top of the prompt; it breaks the cache for everything after it. Hosted APIs reward the same order with cheaper cached tokens.' },
    plain: [
      { term: 'prefix', means: 'The start of a prompt.', everyday: 'The fixed opening of a form letter.', ai: 'Shared tokens.' },
      { term: 'prefill', means: 'Processing the prompt before the first new token.', everyday: 'Reading the question before answering.', ai: 'Compute-heavy phase.' },
      { term: 'block hash', means: 'An id for a block and all before it.', everyday: 'A chapter id that includes the book so far.', ai: 'Cache key.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Without cache', value: '519,550 tokens' },
      { label: 'With cache', value: '20,550', hot: true },
      { label: 'Same start', value: '62 blocks shared' },
      { label: 'One token added first', value: '0 shared' },
    ],
    view: () => row(
      table({ title: 'prefill for 500 requests', cols: ['tokens'],
        rows: [['519,550'], ['20,550']], lead: (i) => ['no prefix caching', 'prefix caching'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_PREFIX, 'python', 'prefix_caching.py'), output(OUT_PREFIX, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : '') })),
    ),
  },
  {
    label: 'OpenAI API',
    title: 'The OpenAI-compatible server: your app calls it with the same client it would use for a hosted API',
    kind: 'Step',
    body: [
      '<strong>vllm serve</strong> starts an HTTP server with the same routes as OpenAI’s API: <strong>/v1/models</strong>, <strong>/v1/chat/completions</strong>, /v1/completions and /v1/embeddings. It applies the model’s chat template for you.',
      'We ran a small <strong>stand-in</strong> server with the same routes and called it with the official <strong>openai</strong> client, base_url pointing at /v1. The list of models, the answer, <strong>finish_reason</strong> and <strong>usage</strong> (9 prompt and 10 completion tokens) came back in the usual shape.',
      'So switching an app from a hosted model to your own server can be a change of URL and model name. vLLM checks the key only if you start it with --api-key.',
    ],
    example: { title: 'Serving an open model', steps: [
      'vllm serve the model name, with your flags',
      'Point base_url at the server’s /v1',
      'Set --api-key and put it behind HTTPS',
      'Watch the metrics endpoint for load',
    ] },
    note: { title: 'In practice', text: 'Usage counts let you track cost per request on your own GPUs as you would on a hosted API. vLLM also has an offline LLM class for batch jobs with no server.' },
    plain: [
      { term: 'OpenAI-compatible', means: 'Same routes and JSON as OpenAI’s API.', everyday: 'A plug that fits the same socket.', ai: '/v1/chat/completions.' },
      { term: 'finish_reason', means: 'Why the answer stopped.', everyday: 'Finished, or ran out of time.', ai: 'stop or length.' },
      { term: 'usage', means: 'Tokens in and out for a request.', everyday: 'The meter reading.', ai: 'prompt_tokens.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Routes', value: '/v1/...' },
      { label: 'Client', value: 'openai, base_url changed', hot: true },
      { label: 'finish_reason', value: 'stop' },
      { label: 'Usage', value: '9 in, 10 out' },
    ],
    view: () => row(
      table({ title: 'routes vLLM serves', cols: ['for'],
        rows: [['list loaded models'], ['chat with messages'], ['plain text completion'], ['vectors for search']], lead: (i) => ['/v1/models', '/v1/chat/completions', '/v1/completions', '/v1/embeddings'][i] }),
      col(codeBox(PY_API, 'python', 'openai_api.py'), output(OUT_API, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Streaming',
    title: 'Streaming: the first token arrives early, and the rest follow in small chunks',
    kind: 'Step',
    body: [
      'With <strong>stream=True</strong> the server sends <strong>server-sent events</strong>: each chunk carries a small delta of text, and the stream ends with data: [DONE].',
      'From our stand-in, the first token arrived after <strong>158 ms</strong> (it waits 0.15 s to act like the prompt’s prefill) and the whole answer after 357 ms, in 10 chunks.',
      'Two numbers describe how fast it feels: <strong>time to first token</strong>, mostly the prefill, and <strong>time per output token</strong>, the decode speed. Users mind the first more.',
    ],
    example: { title: 'Streaming in a web app', steps: [
      'Backend calls with stream=True',
      'Forward each delta to the browser',
      'Show text as it arrives',
      'Handle a cancelled request',
    ] },
    note: { title: 'In practice', text: 'If the user closes the page, stop reading the stream; vLLM then aborts the request and frees its KV blocks for others.' },
    plain: [
      { term: 'SSE', means: 'A one-way stream of events over HTTP.', everyday: 'A live news ticker.', ai: 'text/event-stream.' },
      { term: 'TTFT', means: 'Time to the first token.', everyday: 'Time until someone picks up the phone.', ai: 'Prefill latency.' },
      { term: 'TPOT', means: 'Time per output token after the first.', everyday: 'How fast they talk.', ai: 'Decode speed.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Chunks', value: '10' },
      { label: 'First token', value: '158 ms', hot: true },
      { label: 'Whole answer', value: '357 ms' },
      { label: 'Ends with', value: 'data: [DONE]' },
    ],
    view: () => row(
      table({ title: 'one streamed answer', cols: ['time'],
        rows: [['158 ms'], ['357 ms']], lead: (i) => ['first token', 'last token'][i] }),
      col(codeBox(PY_STREAM, 'python', 'streaming.py'), output(OUT_STREAM, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Load testing',
    title: 'Load testing: latency stays flat until the server is nearly full, then the tail shoots up',
    kind: 'Step',
    body: [
      'Before launch, send requests at several rates and measure <strong>p50, p95 and p99</strong> latency, TTFT, throughput and errors. Averages hide the slow requests your users complain about.',
      'We simulated a server that can finish 50 requests a second. At 20% and 60% of capacity, p95 latency stayed under <strong>0.9 s</strong>. At 90% it was 1.31 s, and at 98% it was <strong>4.51 s</strong>, with p99 at 5.01 s: requests were queueing.',
      'Plan capacity so normal traffic sits well below the point where the tail climbs, and add replicas or GPUs before you get there.',
    ],
    example: { title: 'A load test plan', steps: [
      'Use real prompt and answer lengths',
      'Step up the request rate',
      'Record TTFT, TPOT, p95, p99, errors',
      'Find the rate where p95 breaks your target',
    ] },
    note: { title: 'In practice', text: 'vLLM ships benchmark scripts and a Prometheus metrics endpoint with running and waiting requests and KV cache use. Waiting requests above zero for long means you need more capacity.' },
    plain: [
      { term: 'p95', means: '95% of requests are faster than this.', everyday: 'Almost every customer waits less than this.', ai: 'Tail latency.' },
      { term: 'capacity', means: 'The most work the server can finish per second.', everyday: 'Seats in a restaurant per hour.', ai: 'Max throughput.' },
      { term: 'queueing', means: 'Requests waiting for a free slot.', everyday: 'A line at the counter.', ai: 'Waiting requests.' },
    ],
    lines: part(7),
    facts: [
      { label: '20% load p95', value: '0.84 s' },
      { label: '90% load p95', value: '1.31 s' },
      { label: '98% load p95', value: '4.51 s', hot: true },
      { label: '98% load p99', value: '5.01 s' },
    ],
    view: () => row(
      table({ title: 'p95 latency by load', cols: ['p50', 'p95'],
        rows: [['0.82 s', '0.84 s'], ['0.83 s', '0.88 s'], ['0.89 s', '1.31 s'], ['1.28 s', '4.51 s']], lead: (i) => ['20%', '60%', '90%', '98%'][i], rowTone: (i) => (i === 3 ? 'drop' : '') }),
      col(codeBox(PY_LOAD, 'python', 'load_test.py'), output(OUT_LOAD, { title: 'Output', tone: (i) => (i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Will it fit?',
    title: 'Will it fit? Quantization and tensor parallelism for models bigger than one GPU',
    kind: 'Step',
    body: [
      'A 70B model in bf16 has <strong>140 GB</strong> of weights. It does not fit one 80 GB GPU. Split across 2 GPUs with <strong>tensor parallelism</strong> (--tensor-parallel-size 2), the weights fit but leave only <strong>2 GB</strong> each for the KV cache, too little to serve anyone.',
      'On 4 GPUs it leaves 37 GB each. A <strong>4-bit</strong> version (such as AWQ or GPTQ) is 35 GB and leaves the same 37 GB on one GPU, at some cost in quality that you must measure.',
      'An 8B model in bf16 fits a 24 GB GPU with 5.6 GB to spare. Choose the smallest setup that meets your quality and latency targets.',
    ],
    example: { title: 'Ways to split or shrink', steps: [
      'Tensor parallelism: split each layer across GPUs',
      'Pipeline parallelism: split layers across GPUs or machines',
      'Quantized weights: AWQ, GPTQ, FP8',
      'A smaller model, fine-tuned for the task',
    ] },
    note: { title: 'In practice', text: 'Tensor parallelism needs fast links between GPUs in one machine. 08 Model Quantization covers how 4-bit and 8-bit work and how to check what quality you lose.' },
    plain: [
      { term: 'tensor parallelism', means: 'Each layer split across several GPUs.', everyday: 'Four cooks each making part of every dish.', ai: '--tensor-parallel-size.' },
      { term: 'pipeline parallelism', means: 'Different layers on different GPUs.', everyday: 'An assembly line.', ai: '--pipeline-parallel-size.' },
      { term: 'AWQ', means: 'A 4-bit weight quantization method.', everyday: 'A compressed photo that still looks right.', ai: 'Quantized model.' },
    ],
    lines: part(8),
    facts: [
      { label: '70B bf16', value: '140 GB' },
      { label: 'TP=2', value: '2 GB left, too little', hot: true },
      { label: 'TP=4', value: '37 GB left each' },
      { label: '4-bit, 1 GPU', value: '37 GB left' },
    ],
    view: () => row(
      table({ title: 'on 80 GB GPUs', cols: ['left for KV cache'],
        rows: [['does not fit'], ['2 GB each, too little'], ['37 GB each'], ['37 GB']], lead: (i) => ['70B bf16, 1 GPU', '70B bf16, 2 GPUs', '70B bf16, 4 GPUs', '70B 4-bit, 1 GPU'][i], rowTone: (i) => (i < 2 ? 'drop' : 'keep') }),
      col(codeBox(PY_FIT, 'python', 'will_it_fit.py'), output(OUT_FIT, { title: 'Output', tone: (i) => (i < 2 ? 'drop' : i < 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Speculative decoding',
    title: 'Speculative decoding: a small model guesses ahead, the big model checks several tokens in one pass',
    kind: 'Step',
    body: [
      'Decoding makes one token per pass of the big model, and each pass is limited by reading the weights from memory. <strong>Speculative decoding</strong> lets a small <strong>draft</strong> (a small model, extra heads, or n-grams from the prompt) guess k tokens, then the big model checks all of them in one pass.',
      'It keeps the guesses it agrees with, plus one token of its own. If the draft is right 70% of the time and guesses 4, each pass gives about <strong>2.77</strong> tokens; our simulation gave 2.79.',
      'The big model decides every token, so quality is unchanged. The gain falls when the draft is often wrong (50% right gives under 2) and costs extra compute, so it helps most when the GPU is not already busy.',
    ],
    example: { title: 'Tokens per big-model pass, k = 4', steps: [
      'Draft right 50%: 1.94',
      'Draft right 70%: 2.77',
      'Draft right 90%: 4.10',
      'No draft: 1',
    ] },
    note: { title: 'In practice', text: 'Speculative decoding works best for predictable text such as code edits and extraction. Measure latency and throughput under your real load before keeping it on.' },
    plain: [
      { term: 'draft model', means: 'A small fast model that guesses ahead.', everyday: 'An assistant drafting a letter for the boss to check.', ai: 'Speculator.' },
      { term: 'acceptance rate', means: 'How often the guesses are kept.', everyday: 'How often the draft needs no edits.', ai: 'alpha.' },
      { term: 'memory-bound', means: 'Speed limited by reading memory, not maths.', everyday: 'Waiting for books from the shelf, not reading them.', ai: 'Decode phase.' },
    ],
    lines: part(9),
    facts: [
      { label: '70% right, k 4', value: '2.77 tokens' },
      { label: 'Simulated', value: '2.79', hot: true },
      { label: '90% right, k 8', value: '6.13' },
      { label: 'Quality', value: 'unchanged' },
    ],
    view: () => row(
      table({ title: 'tokens per big-model pass', cols: ['k = 2', 'k = 4', 'k = 8'],
        rows: [['1.75', '1.94', '2.00'], ['2.19', '2.77', '3.20'], ['2.71', '4.10', '6.13']], lead: (i) => ['draft right 50%', 'draft right 70%', 'draft right 90%'][i] }),
      col(codeBox(PY_SPEC, 'python', 'speculative.py'), output(OUT_SPEC, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Structured outputs',
    title: 'Structured outputs: allow only the tokens that keep the answer in the right format',
    kind: 'Step',
    body: [
      'Open models often add words around a label or break JSON. <strong>Structured outputs</strong> fix this inside the engine: before each token is picked, every token that would break the format gets a probability of zero.',
      'Our tiny example model preferred “Positive!”. With the choice limited to positive or negative, it could only say <strong>positive</strong> (probability 0.69 among the two).',
      'In vLLM, pass <strong>response_format</strong> with a JSON schema, or extra_body with <strong>structured_outputs</strong> holding a choice list, a JSON schema, a regex or a grammar. The older guided_json and guided_choice fields were removed. Our stand-in server only echoes the first choice.',
    ],
    example: { title: 'What you can enforce', steps: [
      'choice: one of a list of labels',
      'json: a JSON schema, from a Pydantic model',
      'regex: such as a date or phone pattern',
      'grammar: a small language such as SQL',
    ] },
    note: { title: 'Interview tip', text: 'Tie it together: memory budget and KV cache per token, continuous batching, PagedAttention, prefix caching and prompt order, the OpenAI-compatible API and streaming, load tests with p95 and p99, quantization or tensor parallelism for big models, speculative decoding, and structured outputs for reliable parsing.' },
    plain: [
      { term: 'structured outputs', means: 'The engine forces a format while generating.', everyday: 'A form with only tick boxes.', ai: 'Constrained decoding.' },
      { term: 'token mask', means: 'Turning off tokens that break the format.', everyday: 'Greying out invalid buttons.', ai: 'Logits set to minus infinity.' },
      { term: 'JSON schema', means: 'A description of the JSON you expect.', everyday: 'A template for a form.', ai: 'response_format.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Free choice', value: 'Positive!' },
      { label: 'Constrained', value: 'positive', hot: true },
      { label: 'Probability', value: '0.69' },
      { label: 'Old fields', value: 'removed in vLLM' },
    ],
    view: () => row(
      col(
        table({ title: 'label for “great fabric!”', cols: ['answer'],
          rows: [['Positive!'], ['positive']], lead: (i) => ['no constraint', 'choice: positive, negative'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
        callout('Budget memory for the KV cache, let continuous batching and paged blocks pack the GPU, put shared prompt parts first, call it through the OpenAI-compatible API with streaming, load test for p95 and p99, quantize or split big models, and force formats with structured outputs.', 'hot'),
      ),
      col(codeBox(PY_STRUCT, 'python', 'structured_outputs.py'), output(OUT_STRUCT, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : 'keep') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about vLLM',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 3, 4 and 5 come up most: how many requests fit, continuous batching, PagedAttention and prefix caching. Be ready to work out KV cache memory per token on a whiteboard.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe how you would serve an open model for your app: the GPU and memory budget, the flags you set, how the app calls it, the load test you would run, and what you would change if p95 latency was too high.' },
    view: () => row(col(...VLM_QA.slice(0, 5)), col(...VLM_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercise 1 is KV memory; 2 is blocks; 3 is prefix caching; 4 is static batching; 5 is speculative decoding.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'On a cloud GPU (rented by the hour), start vllm serve with a small open model such as a 1B to 8B instruct model. Point a script using the openai client at it, then load test at three request rates with real prompt lengths and record TTFT, p95 latency and tokens per second. Write down the highest rate that keeps p95 under your target.' },
    lines: part(11),
    view: () => row(
      col(...VLM_PRACTICE_CARDS),
      col(
        codeBox(VLM_PY_PRACTICE, 'python', 'practice.py'),
        output(VLM_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
