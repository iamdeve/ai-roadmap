// 12 · Ollama: open models on your own machine.
// GGUF files and quantization levels, the local REST API, streaming, context
// length (num_ctx) and silent truncation, keep_alive and load time, Modelfiles,
// structured output with a JSON schema, tool calling, embeddings, and the
// OpenAI-compatible API for moving to a server.
//
// Ollama runs on your own computer and downloads models from its registry; the
// machine that ran this lesson could do neither. So step 1 is plain arithmetic,
// and from step 2 the snippets call a small stand-in server on localhost that
// answers Ollama's REST API (/api/tags, /api/chat, /api/embed, /api/ps, /v1)
// with scripted replies, a hashed-word embedding and made-up timings (load
// 0.4 s, 40 tokens a second). The ollama and openai Python clients are the real
// ones. Every output below was printed by running the code (Python 3.13,
// ollama 0.6.5, openai 3.73, pydantic 2.14). Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_GGUF = String.raw`import json, time, threading, hashlib, re, datetime
import numpy as np
# Ollama runs on your own computer and downloads models from its registry; this machine has neither, so the
# lesson works out sizes with plain Python and, from step 2, calls a small stand-in server on localhost that
# answers Ollama's REST API with scripted replies and made-up timings. The ollama and openai clients are real.

# 1. GGUF quantization: how big a model file is, and whether it fits your laptop
levels = {'F16': 16, 'Q8_0': 8.5, 'Q5_K_M': 5.7, 'Q4_K_M': 4.85}   # average bits per weight (approximate)
for name, params in (('3B', 3.2e9), ('8B', 8.0e9), ('70B', 70.6e9)):
    print(f'{name:>3}: ' + ' | '.join(f'{q} {params * b / 8 / 1e9:5.1f} GB' for q, b in levels.items()))
ram = 16
print(f'on a {ram} GB laptop (about {ram * 0.6:.0f} GB free for a model): 8B Q4_K_M fits, 8B F16 does not, 70B needs a big server')`;
const OUT_GGUF = String.raw` 3B: F16   6.4 GB | Q8_0   3.4 GB | Q5_K_M   2.3 GB | Q4_K_M   1.9 GB
 8B: F16  16.0 GB | Q8_0   8.5 GB | Q5_K_M   5.7 GB | Q4_K_M   4.8 GB
70B: F16 141.2 GB | Q8_0  75.0 GB | Q5_K_M  50.3 GB | Q4_K_M  42.8 GB
on a 16 GB laptop (about 10 GB free for a model): 8B Q4_K_M fits, 8B F16 does not, 70B needs a big server`;
const PY_API = String.raw`# 2. The Ollama server and its REST API, called with the official ollama Python client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ollama
MODELS = {'llama3.2:3b': 2.0e9, 'nomic-embed-text': 0.27e9}
loaded = {}                                           # model -> unload time
def tokens(text): return max(1, round(len(text.split()) * 1.3))   # rough: about 1.3 tokens per English word
STOP = {'how', 'many', 'for', 'to', 'a', 'the', 'you', 'can', 'we', 'and', 'on', 'within', 'across', 'in'}
def embed(text, dim=256):                            # stand-in embedding: hashed words, normalised (a real one has 768 numbers)
    v = np.zeros(dim)
    for w in re.findall(r'[a-z]+', text.lower()):
        if w in STOP: continue
        w = w[:-1] if w.endswith('s') else w
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1
    return (v / (np.linalg.norm(v) or 1)).round(4).tolist()
def reply_for(req):
    msgs = req['messages']; last = msgs[-1]
    system = ' '.join((m.get('content') or '') for m in msgs if m['role'] == 'system')
    if last['role'] == 'tool':
        return {'role': 'assistant', 'content': f'Order 4417 is {json.loads(last["content"])["status"]} and should arrive on Thursday.'}
    if req.get('tools') and 'order' in (last.get('content') or '').lower():
        oid = re.findall(r'\d+', (last.get('content') or ''))[0]
        return {'role': 'assistant', 'content': '', 'tool_calls': [{'function': {'name': 'get_order_status', 'arguments': {'order_id': oid}}}]}
    if isinstance(req.get('format'), dict):
        return {'role': 'assistant', 'content': json.dumps({'sentiment': 'negative', 'topic': 'delivery', 'urgent': True})}
    if 'Roman Urdu' in system:
        return {'role': 'assistant', 'content': 'Aap ka parcel Thursday tak pohanch jayega.'}
    if 'deliver to' in ' '.join((m.get('content') or '') for m in msgs[1:] if m['role'] == 'user'):
        return {'role': 'assistant', 'content': 'I will send it to Multan.'}
    return {'role': 'assistant', 'content': 'Your parcel left Lahore today and should arrive on Thursday.'}
class StandIn(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, obj, code=200):
        body = json.dumps(obj).encode(); self.send_response(code)
        self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        now = time.time()
        if self.path == '/api/tags':
            self.send({'models': [{'name': m, 'model': m, 'size': int(s), 'digest': hashlib.sha256(m.encode()).hexdigest(), 'modified_at': '2026-12-01T10:00:00Z',
                                   'details': {'format': 'gguf', 'quantization_level': 'Q4_K_M' if 'llama' in m else 'F16'}} for m, s in MODELS.items()]})
        elif self.path == '/api/ps':
            self.send({'models': [{'name': m, 'model': m, 'size': int(MODELS[m]), 'size_vram': int(MODELS[m]),
                                   'expires_at': datetime.datetime.fromtimestamp(t, datetime.timezone.utc).isoformat()} for m, t in loaded.items() if t > now]})
    def load(self, model, keep_alive):
        start = time.time()
        if loaded.get(model, 0) <= start: time.sleep(0.4)  # stand-in for reading the model file into memory
        if keep_alive is None: secs = 300                # default: 5 minutes
        elif isinstance(keep_alive, (int, float)): secs = float(keep_alive)
        else: secs = float(keep_alive[:-1]) * (60 if keep_alive.endswith('m') else 1)
        if secs == 0: loaded.pop(model, None)
        else: loaded[model] = time.time() + secs
        return int((time.time() - start) * 1e9)
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path == '/api/embed':
            load = self.load(req['model'], req.get('keep_alive'))
            inputs = req['input'] if isinstance(req['input'], list) else [req['input']]
            return self.send({'model': req['model'], 'embeddings': [embed(t) for t in inputs], 'load_duration': load, 'prompt_eval_count': sum(tokens(t) for t in inputs)})
        if self.path == '/v1/chat/completions':
            msg = reply_for(req)
            return self.send({'id': 'chatcmpl-1', 'object': 'chat.completion', 'model': req['model'], 'choices': [{'index': 0, 'message': msg, 'finish_reason': 'stop'}],
                              'usage': {'prompt_tokens': sum(tokens((m.get('content') or '')) for m in req['messages']), 'completion_tokens': tokens(msg['content']), 'total_tokens': 0}})
        num_ctx = (req.get('options') or {}).get('num_ctx', 4096)   # Ollama's default is 4k below 24 GB of VRAM
        msgs = list(req['messages'])
        while sum(tokens((m.get('content') or '')) for m in msgs) > num_ctx and len(msgs) > 2:
            msgs.pop(1)                                   # too long: the oldest messages after the system prompt are dropped
        req = dict(req, messages=msgs)
        load = self.load(req['model'], req.get('keep_alive'))
        msg = reply_for(req); n_out = tokens(msg['content']) if msg['content'] else 8
        stats = {'total_duration': load + n_out * 25_000_000 + 60_000_000, 'load_duration': load, 'prompt_eval_count': sum(tokens((m.get('content') or '')) for m in msgs),
                 'prompt_eval_duration': 60_000_000, 'eval_count': n_out, 'eval_duration': n_out * 25_000_000}   # made-up speed: 40 tokens a second
        base = {'model': req['model'], 'created_at': '2026-12-18T10:00:00Z'}
        if req.get('stream', True) is False:
            return self.send(dict(base, message=msg, done=True, done_reason='stop', **stats))
        self.send_response(200); self.send_header('Content-Type', 'application/x-ndjson'); self.end_headers()
        time.sleep(0.06)                                  # stand-in for reading the prompt
        words = msg['content'].split(' ')
        for i, w in enumerate(words):
            line = dict(base, message={'role': 'assistant', 'content': (' ' if i else '') + w}, done=False)
            self.wfile.write((json.dumps(line) + '\n').encode()); self.wfile.flush(); time.sleep(0.025)
        self.wfile.write((json.dumps(dict(base, message={'role': 'assistant', 'content': ''}, done=True, done_reason='stop', **stats)) + '\n').encode())
server = ThreadingHTTPServer(('127.0.0.1', 0), StandIn)
threading.Thread(target=server.serve_forever, daemon=True).start()
host = f'http://127.0.0.1:{server.server_port}'      # a real Ollama listens on http://localhost:11434
client = ollama.Client(host=host)
print('local models:', [(m.model, m.details.quantization_level, f'{m.size / 1e9:.1f} GB') for m in client.list().models])
r = client.chat(model='llama3.2:3b', messages=[{'role': 'user', 'content': 'Mera parcel kab ayega?'}], stream=False)
print('answer:', r.message.content)
print(f'stats: {r.prompt_eval_count} prompt tokens, {r.eval_count} new tokens, {r.eval_count / r.eval_duration * 1e9:.0f} tokens/s, load {r.load_duration / 1e9:.2f} s')`;
const OUT_API = String.raw`local models: [('llama3.2:3b', 'Q4_K_M', '2.0 GB'), ('nomic-embed-text', 'F16', '0.3 GB')]
answer: Your parcel left Lahore today and should arrive on Thursday.
stats: 5 prompt tokens, 13 new tokens, 40 tokens/s, load 0.40 s`;
const PY_STREAM = String.raw`# 3. Streaming: one JSON object per line, and the last one says done with the stats
t0 = time.perf_counter(); first = None; parts = []
for chunk in client.chat(model='llama3.2:3b', messages=[{'role': 'user', 'content': 'Mera parcel kab ayega?'}], stream=True):
    if chunk.message.content:
        first = first or time.perf_counter() - t0; parts.append(chunk.message.content)
    if chunk.done:
        last = chunk
print(f'{len(parts)} chunks | first after {first * 1000:.0f} ms | last chunk: done={last.done}, done_reason={last.done_reason}, eval_count={last.eval_count}')
print('text:', ''.join(parts))`;
const OUT_STREAM = String.raw`10 chunks | first after 63 ms | last chunk: done=True, done_reason=stop, eval_count=13
text: Your parcel left Lahore today and should arrive on Thursday.`;
const PY_CTX = String.raw`# 4. Context length: a prompt longer than num_ctx loses its oldest messages, with no error
history = [{'role': 'system', 'content': 'You are a shop assistant.'},
           {'role': 'user', 'content': 'Please deliver to Multan, not Lahore.'}]
history += [{'role': 'user' if i % 2 else 'assistant', 'content': 'Some chat about sizes and colours. ' * 40} for i in range(14)]
history.append({'role': 'user', 'content': 'Where will you send my order?'})
for ctx in (4096, 8192):
    r = client.chat(model='llama3.2:3b', messages=history, options={'num_ctx': ctx}, stream=False)
    print(f'num_ctx {ctx}: {r.prompt_eval_count:,} prompt tokens kept of {sum(tokens(m["content"]) for m in history):,} -> {r.message.content!r}')
kv = 2 * 28 * 8 * 128 * 2                               # KV cache per token for a 3B Llama 3.2: 28 layers, 8 KV heads, head size 128, 16-bit
print(f'KV cache memory: {kv * 4096 / 1e9:.2f} GB at 4k, {kv * 32768 / 1e9:.2f} GB at 32k')`;
const OUT_CTX = String.raw`num_ctx 4096: 4,070 prompt tokens kept of 4,390 -> 'Your parcel left Lahore today and should arrive on Thursday.'
num_ctx 8192: 4,390 prompt tokens kept of 4,390 -> 'I will send it to Multan.'
KV cache memory: 0.47 GB at 4k, 3.76 GB at 32k`;
const PY_KEEP = String.raw`# 5. keep_alive: a call after unloading waits for the load; later calls reuse the loaded model
for label, ka in (('keep_alive=0', 0), ('next call', None), ('call after that', None)):
    t = time.perf_counter()
    r = client.chat(model='llama3.2:3b', messages=[{'role': 'user', 'content': 'hi'}], stream=False, keep_alive=ka)
    print(f'{label:16} load {r.load_duration / 1e9:.2f} s | total {time.perf_counter() - t:.2f} s')
print('ollama ps:', [(m.model, f'unloads in {(m.expires_at.timestamp() - time.time()) / 60:.0f} minutes') for m in client.ps().models], '(the default keep_alive)')`;
const OUT_KEEP = String.raw`keep_alive=0     load 0.00 s | total 0.00 s
next call        load 0.40 s | total 0.40 s
call after that  load 0.00 s | total 0.00 s
ollama ps: [('llama3.2:3b', 'unloads in 5 minutes')] (the default keep_alive)`;
const PY_MODELFILE = String.raw`# 6. A Modelfile: a base model plus your settings and system prompt, saved under a new name
modelfile = '''FROM llama3.2:3b
PARAMETER temperature 0.3
PARAMETER num_ctx 8192
SYSTEM """You are the assistant for a Pakistani clothing shop. Reply in Roman Urdu, in one sentence."""'''
spec = {'from': None, 'parameters': {}, 'system': None}
for line in modelfile.splitlines():                   # read it the way "ollama create shop-helper -f Modelfile" does
    key, _, rest = line.partition(' ')
    if key == 'FROM': spec['from'] = rest
    elif key == 'PARAMETER': k, v = rest.split(); spec['parameters'][k] = float(v) if '.' in v else int(v)
    elif key == 'SYSTEM': spec['system'] = rest.strip('"')
print('shop-helper =', spec['from'], '+', spec['parameters'])
r = client.chat(model=spec['from'], messages=[{'role': 'system', 'content': spec['system']}, {'role': 'user', 'content': 'When will my parcel come?'}],
                options=spec['parameters'], stream=False)
print('answer:', r.message.content)`;
const OUT_MODELFILE = String.raw`shop-helper = llama3.2:3b + {'temperature': 0.3, 'num_ctx': 8192}
answer: Aap ka parcel Thursday tak pohanch jayega.`;
const PY_JSON = String.raw`# 7. Structured output: pass a JSON schema as format, then validate the answer
from pydantic import BaseModel, ValidationError
from typing import Literal
class Ticket(BaseModel):
    sentiment: Literal['positive', 'negative']
    topic: Literal['delivery', 'size', 'quality', 'payment']
    urgent: bool
r = client.chat(model='llama3.2:3b', format=Ticket.model_json_schema(), options={'temperature': 0}, stream=False,
                messages=[{'role': 'user', 'content': 'Classify: "Parcel 9 din se nahi aya, I need it for a wedding on Sunday!"'}])
print('raw:', r.message.content)
print('validated:', Ticket.model_validate_json(r.message.content))
try:
    Ticket.model_validate_json('{"sentiment": "angry", "topic": "delivery", "urgent": true}')
except ValidationError as e:
    print('a bad answer is caught:', e.errors()[0]['loc'], e.errors()[0]['type'])`;
const OUT_JSON = String.raw`raw: {"sentiment": "negative", "topic": "delivery", "urgent": true}
validated: sentiment='negative' topic='delivery' urgent=True
a bad answer is caught: ('sentiment',) literal_error`;
const PY_TOOLS = String.raw`# 8. Tool calling: the model asks for a function, your code runs it, the model answers with the result
def get_order_status(order_id: str) -> dict:
    """Look up an order in the shop database (made up here)."""
    return {'order_id': order_id, 'status': 'shipped', 'courier': 'TCS'}
messages = [{'role': 'user', 'content': 'Where is my order 4417?'}]
r = client.chat(model='llama3.2:3b', messages=messages, tools=[get_order_status], stream=False)
call = r.message.tool_calls[0]
print('model asks to call:', call.function.name, dict(call.function.arguments))
result = {'get_order_status': get_order_status}[call.function.name](**call.function.arguments)
messages += [r.message, {'role': 'tool', 'content': json.dumps(result), 'tool_name': call.function.name}]
print('final answer:', client.chat(model='llama3.2:3b', messages=messages, tools=[get_order_status], stream=False).message.content)`;
const OUT_TOOLS = String.raw`model asks to call: get_order_status {'order_id': '4417'}
final answer: Order 4417 is shipped and should arrive on Thursday.`;
const PY_EMBED = String.raw`# 9. Embeddings for local search with /api/embed
faq = ['Delivery takes 3 to 5 working days across Pakistan.', 'You can exchange a size within 7 days.', 'We accept cash on delivery and bank transfer.']
e = client.embed(model='nomic-embed-text', input=faq + ['how many days for delivery'])
vecs = np.array(e.embeddings)
scores = vecs[:3] @ vecs[3]
print(f'{len(e.embeddings)} vectors of {vecs.shape[1]} numbers in one call')
for s, q in sorted(zip(scores, faq), reverse=True):
    print(f'  {s:.2f}  {q}')`;
const OUT_EMBED = String.raw`4 vectors of 256 numbers in one call
  0.63  Delivery takes 3 to 5 working days across Pakistan.
  0.41  You can exchange a size within 7 days.
  0.32  We accept cash on delivery and bank transfer.`;
const PY_OPENAI = String.raw`# 10. OpenAI compatibility: the same app code talks to Ollama on a laptop or vLLM on a server
from openai import OpenAI
def ask(base_url, model):
    c = OpenAI(base_url=base_url, api_key='ollama')    # Ollama ignores the key, but the client needs one
    return c.chat.completions.create(model=model, messages=[{'role': 'user', 'content': 'Mera parcel kab ayega?'}]).choices[0].message.content
print('Ollama /v1:', ask(host + '/v1', 'llama3.2:3b'))
settings = {'laptop': ('http://localhost:11434/v1', 'llama3.2:3b'), 'production': ('http://your-vllm-server:8000/v1', 'your-model-name')}
print('switch by config only:', {k: v[0] for k, v in settings.items()})
server.shutdown()`;
const OUT_OPENAI = String.raw`Ollama /v1: Your parcel left Lahore today and should arrive on Thursday.
switch by config only: {'laptop': 'http://localhost:11434/v1', 'production': 'http://your-vllm-server:8000/v1'}`;
const OLL_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. A 14B model as a GGUF file: Q4_K_M (about 4.85 bits per weight) and Q8_0 (about 8.5)
print(f'P1 Q4_K_M {14e9 * 4.85 / 8 / 1e9:.1f} GB; Q8_0 {14e9 * 8.5 / 8 / 1e9:.1f} GB')

# P2. Final stats: eval_count 240, eval_duration 6,000,000,000 ns; prompt_eval_count 1,200, prompt_eval_duration 800,000,000 ns
print(f'P2 generation {240 / 6.0:.0f} tokens/s; prompt reading {1200 / 0.8:,.0f} tokens/s')

# P3. KV cache for an 8B model (32 layers, 8 KV heads, head size 128, 16-bit) at num_ctx 4,096 and 32,768
kv = 2 * 32 * 8 * 128 * 2
print(f'P3 {kv * 4096 / 1e9:.2f} GB at 4k; {kv * 32768 / 1e9:.2f} GB at 32k')

# P4. Loading takes 3 s; a request comes every 3 minutes for an hour (20 requests)
print(f'P4 keep_alive 5m: 1 load, 3 s waiting; keep_alive 1m: 20 loads, {20 * 3} s waiting')

# P5. num_ctx 4,096; a 300-token system prompt and 8 messages of 700 tokens; oldest messages are dropped first
kept = (4096 - 300) // 700
print(f'P5 {kept} messages kept, {8 - kept} oldest dropped')`;
const OLL_OUT_PRACTICE = String.raw`P1 Q4_K_M 8.5 GB; Q8_0 14.9 GB
P2 generation 40 tokens/s; prompt reading 1,500 tokens/s
P3 0.54 GB at 4k; 4.29 GB at 32k
P4 keep_alive 5m: 1 load, 3 s waiting; keep_alive 1m: 20 loads, 60 s waiting
P5 5 messages kept, 3 oldest dropped`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['GGUF sizes', PY_GGUF],
  ['REST API', PY_API],
  ['streaming', PY_STREAM],
  ['context length', PY_CTX],
  ['keep_alive', PY_KEEP],
  ['Modelfile', PY_MODELFILE],
  ['structured output', PY_JSON],
  ['tool calling', PY_TOOLS],
  ['embeddings', PY_EMBED],
  ['OpenAI compatibility', PY_OPENAI],
  ['practice: solutions', OLL_PY_PRACTICE],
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

const OLL_QA = [
  card('1. What is Ollama, and when would you use it?', 'A tool that downloads and runs open models on your own computer or server with one command (ollama run, ollama pull) and serves them over a local REST API on port 11434. It runs quantized GGUF models through llama.cpp on CPU, Apple silicon or GPU. Use it for local development, private data that must not leave the machine, offline demos and small internal tools. For many users at once on GPUs, a serving engine like vLLM gives far more throughput.'),
  card('2. What are GGUF and Q4_K_M?', 'GGUF is the single-file model format used by llama.cpp and Ollama; it holds the weights, the tokenizer and settings. Q4_K_M is a quantization level of about 4.85 bits per weight: an 8B model is about 4.8 GB instead of 16 GB in F16 (step 1). Q8_0 is closer to full quality; Q4_K_M is the usual balance. Lower levels lose more quality.'),
  card('3. How do you call Ollama from code?', 'POST /api/chat with model and messages (also tools, format, options, stream and keep_alive), or use the ollama Python or JavaScript client. With stream=False you get one JSON object; the default streams one JSON object per line, and the last has done true and the stats (step 2 and 3). /api/generate takes a plain prompt, /api/embed makes embeddings, /api/tags lists models and /api/ps shows what is loaded.'),
  card('4. How do you measure speed from Ollama’s response?', 'The final object has eval_count and eval_duration (nanoseconds) for generated tokens, prompt_eval_count and prompt_eval_duration for the prompt, load_duration and total_duration. Tokens per second is eval_count divided by eval_duration times 1e9 (step 2). A large load_duration means the model had to be loaded first.'),
  card('5. What is num_ctx, and what goes wrong if it is too small?', 'The context length the model is loaded with. Ollama sets the default from GPU memory: 4k below 24 GB of VRAM. A longer prompt is cut to fit without an error: in step 4 the message about delivering to Multan was dropped at 4,096, and the answer was wrong; at 8,192 it was kept. Raise it with options num_ctx, a Modelfile PARAMETER, or OLLAMA_CONTEXT_LENGTH, but more context needs more KV cache memory (0.47 GB at 4k and 3.76 GB at 32k for a 3B model).'),
  card('6. What does keep_alive do?', 'How long a model stays in memory after a request: 5 minutes by default. A call after the model is unloaded waits for it to load (0.40 s in our stand-in, many seconds for a big model on a real machine); later calls reuse it (step 5). keep_alive=0 unloads at once to free memory; a long value or -1 keeps it loaded for a service.'),
  card('7. What is a Modelfile?', 'A recipe for a custom model: FROM a base model, PARAMETER lines such as temperature and num_ctx, a SYSTEM prompt, and optionally a TEMPLATE or a LoRA ADAPTER. ollama create shop-helper -f Modelfile saves it under a new name, so every app gets the same settings and system prompt (step 6). It does not retrain the model.'),
  card('8. How do you get reliable JSON from a local model?', 'Pass a JSON schema as format, for example from a Pydantic model’s model_json_schema(), and set temperature to 0. Ollama limits the output to that schema; then validate it with the same Pydantic model, which caught a wrong label in step 7. Small local models make more mistakes than big hosted ones, so always validate and handle failures.'),
  card('9. How does tool calling work with Ollama?', 'Pass tools (Python functions or JSON definitions) to chat. If the model wants one, the reply has tool_calls with a name and arguments instead of text. Your code runs the function, appends the assistant message and a tool message with the result, and calls chat again for the final answer (step 8). Choose a model trained for tools, and check arguments before running anything with side effects.'),
  card('10. How do you move from Ollama on a laptop to a production server?', 'Ollama also serves an OpenAI-compatible API at /v1, so app code written with the openai client can point at Ollama locally and at vLLM or a hosted API in production by changing base_url and model in config (step 10). Test with the same quantization and context length you will run in production, because both change answers.'),
];

const OLL_PRACTICE_CARDS = [
  card('P1. File size', 'How big is a 14B model as a GGUF file at Q4_K_M (about 4.85 bits per weight) and at Q8_0 (about 8.5)?'),
  card('P2. Speed', 'The final stats show eval_count 240 and eval_duration 6,000,000,000 ns, and prompt_eval_count 1,200 with prompt_eval_duration 800,000,000 ns. How fast was generation, and prompt reading?'),
  card('P3. Context memory', 'An 8B model has 32 layers, 8 KV heads and a head size of 128, stored in 16 bits. How much KV cache does num_ctx 4,096 need, and 32,768?'),
  card('P4. keep_alive', 'Loading takes 3 seconds and a request comes every 3 minutes for an hour. How much time is spent loading with keep_alive 5m, and with 1m?'),
  card('P5. Truncation', 'num_ctx is 4,096. A chat has a 300-token system prompt and 8 messages of 700 tokens each. How many messages are kept if the oldest are dropped first?'),
  card('Say it out loud', 'In one minute: “Our client wants an AI assistant that never sends customer data outside the office. How would you build it with Ollama?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '12-ollama',
  code,
  factsTitle: 'Ollama',
  factsFoot: 'Ollama runs quantized GGUF models on your own machine behind a local REST API. Know the file sizes, read the speed stats, set num_ctx so prompts are not cut, use keep_alive and Modelfiles, get JSON with a schema, run tools in your own code, embed locally, and use its OpenAI-compatible API to move to a server later.',
  steps: [
  {
    label: 'GGUF sizes',
    title: 'GGUF and quantization: how big the model file is decides what your machine can run',
    kind: 'Concept',
    body: [
      '<strong>Ollama</strong> downloads and runs open models on your own computer with one command, such as ollama run llama3.2:3b, and serves them on <strong>localhost:11434</strong>. Under the hood it uses llama.cpp, which runs on CPU, Apple silicon or a GPU.',
      'Models come as <strong>GGUF</strong> files: one file with the weights, tokenizer and settings. Most are <strong>quantized</strong>. An 8B model is 16.0 GB in F16, 8.5 GB in Q8_0 and <strong>4.8 GB in Q4_K_M</strong>, the usual default.',
      'On a 16 GB laptop, with about 10 GB free for a model, an 8B Q4_K_M fits; 8B in F16 does not, and a 70B model (42.8 GB even at Q4_K_M) needs a big server.',
    ],
    example: { title: 'Common commands', steps: [
      'ollama pull llama3.2:3b: download',
      'ollama run llama3.2:3b: chat in the terminal',
      'ollama list: models on disk',
      'ollama ps: models loaded, CPU or GPU',
    ] },
    note: { title: 'In practice', text: 'The tag after the colon picks the size and often the quantization. If a model is too big for GPU memory, Ollama runs part of it on the CPU, which is much slower; ollama ps shows the split. 08 Model Quantization explains the quality cost.' },
    plain: [
      { term: 'Ollama', means: 'A tool that runs open models locally.', everyday: 'A media player for AI models.', ai: 'ollama serve.' },
      { term: 'GGUF', means: 'A single-file format for quantized models.', everyday: 'A zip file with everything inside.', ai: 'llama.cpp format.' },
      { term: 'Q4_K_M', means: 'About 4.85 bits per weight.', everyday: 'A good-quality compressed photo.', ai: 'Quantization level.' },
    ],
    lines: part(1),
    facts: [
      { label: '8B F16', value: '16.0 GB' },
      { label: '8B Q8_0', value: '8.5 GB' },
      { label: '8B Q4_K_M', value: '4.8 GB', hot: true },
      { label: '70B Q4_K_M', value: '42.8 GB' },
    ],
    view: () => row(
      table({ title: 'file size by level', cols: ['3B', '8B', '70B'],
        rows: [['6.4', '16.0', '141.2'], ['3.4', '8.5', '75.0'], ['2.3', '5.7', '50.3'], ['1.9', '4.8', '42.8']], lead: (i) => ['F16 GB', 'Q8_0 GB', 'Q5_K_M GB', 'Q4_K_M GB'][i], rowTone: (i) => (i === 3 ? 'keep' : '') }),
      col(codeBox(PY_GGUF, 'python', 'gguf_sizes.py'), output(OUT_GGUF, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'REST API',
    title: 'The REST API: list models, chat, and read the speed stats from the reply',
    kind: 'Step',
    body: [
      'Ollama’s server answers <strong>/api/tags</strong> (models on disk), <strong>/api/chat</strong>, /api/generate, <strong>/api/embed</strong> and /api/ps. The <strong>ollama</strong> Python client wraps them; we pointed it at our stand-in server.',
      'client.list() showed each model’s size and quantization. client.chat with <strong>stream=False</strong> returned one object with the message and stats.',
      'The stats give speed: <strong>eval_count / eval_duration</strong> (in nanoseconds) is tokens per second, here 40 (made up by the stand-in). <strong>load_duration</strong> (0.40 s) shows the model had to be loaded first.',
    ],
    example: { title: 'Stats in every final reply', steps: [
      'prompt_eval_count and prompt_eval_duration',
      'eval_count and eval_duration',
      'load_duration',
      'total_duration (all in nanoseconds)',
    ] },
    note: { title: 'In practice', text: 'Log these stats per request. Slow generation usually means the model is partly on the CPU; slow prompt reading means a very long prompt; a big load_duration means the model was unloaded.' },
    plain: [
      { term: 'REST API', means: 'HTTP routes that take and return JSON.', everyday: 'A waiter who takes written orders.', ai: '/api/chat.' },
      { term: 'eval_count', means: 'Tokens the model generated.', everyday: 'Words in the answer.', ai: 'Output tokens.' },
      { term: 'load_duration', means: 'Time spent loading the model.', everyday: 'Warming up the car.', ai: 'Cold start.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Server', value: 'localhost:11434' },
      { label: 'Speed', value: '40 tokens/s (stand-in)', hot: true },
      { label: 'Load', value: '0.40 s' },
      { label: 'New tokens', value: '13' },
    ],
    view: () => row(
      table({ title: 'Ollama routes', cols: ['does'],
        rows: [['models on disk'], ['chat with messages'], ['embeddings'], ['models loaded now']], lead: (i) => ['GET /api/tags', 'POST /api/chat', 'POST /api/embed', 'GET /api/ps'][i] }),
      col(codeBox(PY_API, 'python', 'rest_api.py'), output(OUT_API, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Streaming',
    title: 'Streaming: one JSON object per line, and the last one carries done and the stats',
    kind: 'Step',
    body: [
      'Ollama streams by default. Each line is a JSON object with a small piece of message.content and <strong>done: false</strong>. This format is called NDJSON (newline-delimited JSON), not the server-sent events that OpenAI-style APIs use.',
      'Our stream gave <strong>10 chunks</strong>; the first arrived after <strong>63 ms</strong> (the stand-in waits 60 ms to act like reading the prompt).',
      'The last object has <strong>done: true</strong>, a done_reason such as stop or length, and the same stats as a non-streamed reply. Join the pieces to get the full text.',
    ],
    example: { title: 'Reading a stream', steps: [
      'Loop over chunks',
      'Show each message.content piece',
      'Stop when done is true',
      'Log the stats from the last chunk',
    ] },
    note: { title: 'In practice', text: 'If done_reason is length, the answer was cut by num_predict (the token limit); raise it or ask for a shorter answer.' },
    plain: [
      { term: 'NDJSON', means: 'One JSON object per line.', everyday: 'A list written one item per line.', ai: 'application/x-ndjson.' },
      { term: 'done', means: 'True on the last object of a stream.', everyday: 'Over and out.', ai: 'Final chunk.' },
      { term: 'done_reason', means: 'Why generation stopped.', everyday: 'Finished, or out of time.', ai: 'stop or length.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Chunks', value: '10' },
      { label: 'First chunk', value: '63 ms', hot: true },
      { label: 'Last chunk', value: 'done=True' },
      { label: 'Format', value: 'NDJSON' },
    ],
    view: () => row(
      table({ title: 'stream lines', cols: ['done'],
        rows: [['false'], ['false'], ['false'], ['true, with stats']], lead: (i) => ['“Your”', '“ parcel”', '...', 'last'][i], rowTone: (i) => (i === 3 ? 'keep' : '') }),
      col(codeBox(PY_STREAM, 'python', 'streaming.py'), output(OUT_STREAM, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Context length',
    title: 'Context length: a prompt longer than num_ctx loses its oldest messages, with no error',
    kind: 'Step',
    body: [
      'Ollama loads a model with a fixed <strong>context length</strong>. The default depends on GPU memory: <strong>4k tokens</strong> below 24 GB of VRAM, more on bigger GPUs. A longer prompt is cut to fit, keeping the system prompt and dropping the oldest messages, and you get no error.',
      'Our chat said early on “deliver to Multan”, then had long small talk, 4,390 tokens in all. At <strong>num_ctx 4096</strong> that message was dropped and the answer was wrong. At <strong>8192</strong> it was kept: “I will send it to Multan.”',
      'Raise it with options num_ctx, a Modelfile PARAMETER, or <strong>OLLAMA_CONTEXT_LENGTH</strong>. More context needs more KV cache memory: 0.47 GB at 4k and 3.76 GB at 32k for a 3B model.',
    ],
    example: { title: 'Avoiding silent truncation', steps: [
      'Count prompt tokens before sending',
      'Compare prompt_eval_count with what you sent',
      'Set num_ctx for your longest prompt',
      'Summarise or trim old history yourself',
    ] },
    note: { title: 'In practice', text: 'Agents, RAG and coding tools need long prompts; Ollama’s own docs suggest a large context for them. Check ollama ps, which shows the context each loaded model got. 08 Context Windows explains KV memory.' },
    plain: [
      { term: 'num_ctx', means: 'The context length the model loads with.', everyday: 'The size of the whiteboard.', ai: 'options.num_ctx.' },
      { term: 'truncation', means: 'Cutting a prompt to fit.', everyday: 'Erasing the oldest notes to make room.', ai: 'Dropped messages.' },
      { term: 'VRAM', means: 'Memory on the graphics card.', everyday: 'Desk space next to the worker.', ai: 'GPU memory.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Prompt', value: '4,390 tokens' },
      { label: 'num_ctx 4096', value: 'Multan lost', hot: true },
      { label: 'num_ctx 8192', value: 'Multan kept' },
      { label: 'KV at 32k (3B)', value: '3.76 GB' },
    ],
    view: () => row(
      table({ title: 'Where will you send my order?', cols: ['tokens kept', 'answer'],
        rows: [['4,070', 'Lahore (wrong)'], ['4,390', 'Multan']], lead: (i) => ['num_ctx 4096', 'num_ctx 8192'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_CTX, 'python', 'context_length.py'), output(OUT_CTX, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'keep_alive',
    title: 'keep_alive: how long a model stays loaded, and why the first call is slow',
    kind: 'Step',
    body: [
      'Loading a model reads gigabytes from disk into memory. Ollama keeps it loaded for <strong>keep_alive</strong> after each request, <strong>5 minutes</strong> by default, then unloads it to free memory.',
      'We unloaded with <strong>keep_alive=0</strong>. The next call waited <strong>0.40 s</strong> to load (in our stand-in; a real 8B model can take several seconds), and the call after that waited nothing. ollama ps showed it would unload in 5 minutes.',
      'For a service, set a long keep_alive (or -1 to keep it forever) so users never wait for a load. On a laptop, a short one gives memory back to your other apps.',
    ],
    example: { title: 'Picking keep_alive', steps: [
      'Laptop, now and then: default 5m',
      'Always-on service: -1 or 24h',
      'Need memory back now: 0',
      'Set it per request or with OLLAMA_KEEP_ALIVE',
    ] },
    note: { title: 'In practice', text: 'Two models in turn on a small GPU can keep unloading each other. Check ollama ps, or use OLLAMA_MAX_LOADED_MODELS and OLLAMA_NUM_PARALLEL to control how many run at once.' },
    plain: [
      { term: 'keep_alive', means: 'How long a model stays in memory.', everyday: 'Leaving the oven on between batches.', ai: 'Default 5m.' },
      { term: 'cold start', means: 'The wait while a model loads.', everyday: 'Starting a cold engine.', ai: 'load_duration.' },
      { term: 'ollama ps', means: 'Shows loaded models and when they unload.', everyday: 'A list of what is on the stove.', ai: '/api/ps.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Default', value: '5 minutes' },
      { label: 'After unload', value: '0.40 s load', hot: true },
      { label: 'Next call', value: '0.00 s' },
      { label: 'Unload now', value: 'keep_alive=0' },
    ],
    view: () => row(
      table({ title: 'load time per call', cols: ['load'],
        rows: [['0.00 s'], ['0.40 s'], ['0.00 s']], lead: (i) => ['keep_alive=0 (then unloads)', 'next call', 'call after that'][i], rowTone: (i) => (i === 1 ? 'drop' : '') }),
      col(codeBox(PY_KEEP, 'python', 'keep_alive.py'), output(OUT_KEEP, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Modelfile',
    title: 'A Modelfile: a base model plus your settings and system prompt, under a new name',
    kind: 'Step',
    body: [
      'A <strong>Modelfile</strong> is a short recipe: <strong>FROM</strong> a base model, <strong>PARAMETER</strong> lines such as temperature and num_ctx, and a <strong>SYSTEM</strong> prompt. It can also set a TEMPLATE or add a LoRA ADAPTER.',
      'ollama create shop-helper -f Modelfile saves it as a new model. We read ours the same way: llama3.2:3b with temperature 0.3 and num_ctx 8192, and a system prompt asking for one sentence in Roman Urdu.',
      'With those settings, the stand-in answered “Aap ka parcel Thursday tak pohanch jayega.” Every app that uses shop-helper now gets the same behaviour without repeating the settings.',
    ],
    example: { title: 'Modelfile lines', steps: [
      'FROM: base model or a GGUF file',
      'PARAMETER: temperature, num_ctx, stop',
      'SYSTEM: the default system prompt',
      'ADAPTER: a LoRA adapter to apply',
    ] },
    note: { title: 'In practice', text: 'A Modelfile does not retrain anything; it packages settings. To change what the model knows or how it writes, fine-tune (08 Fine-Tuning) and load the result with FROM or ADAPTER.' },
    plain: [
      { term: 'Modelfile', means: 'A recipe for a custom local model.', everyday: 'A Dockerfile for models.', ai: 'ollama create.' },
      { term: 'FROM', means: 'The base model to start from.', everyday: 'The base image.', ai: 'Base weights.' },
      { term: 'SYSTEM', means: 'The default system prompt.', everyday: 'Standing instructions.', ai: 'System message.' },
    ],
    lines: part(6),
    facts: [
      { label: 'FROM', value: 'llama3.2:3b' },
      { label: 'temperature', value: '0.3' },
      { label: 'num_ctx', value: '8192' },
      { label: 'Answer', value: 'Roman Urdu, one sentence', hot: true },
    ],
    view: () => row(
      table({ title: 'shop-helper', cols: ['value'],
        rows: [['llama3.2:3b'], ['temperature 0.3'], ['num_ctx 8192'], ['Roman Urdu, one sentence']], lead: (i) => ['FROM', 'PARAMETER', 'PARAMETER', 'SYSTEM'][i] }),
      col(codeBox(PY_MODELFILE, 'python', 'modelfile.py'), output(OUT_MODELFILE, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Structured output',
    title: 'Structured output: pass a JSON schema as format, then validate the answer',
    kind: 'Step',
    body: [
      'Small local models often wrap JSON in chatter or invent fields. Pass a <strong>JSON schema</strong> as <strong>format</strong> and Ollama limits the output to it. A Pydantic model’s model_json_schema() gives you the schema.',
      'We asked for sentiment, topic and urgent for a complaint about a late parcel needed for a wedding. The answer came back as clean JSON and passed <strong>Pydantic validation</strong>: negative, delivery, urgent.',
      'Validate anyway. A label outside the allowed list, such as “angry”, was caught with a <strong>literal_error</strong>, so your code can retry or flag it instead of saving bad data.',
    ],
    example: { title: 'Reliable JSON locally', steps: [
      'Define a Pydantic model',
      'format = Model.model_json_schema()',
      'temperature 0',
      'Model.model_validate_json(answer)',
    ] },
    note: { title: 'In practice', text: 'format: json only asks for any valid JSON; a schema is stricter. Also say in the prompt what each field means, because the schema fixes the shape, not whether the values are right.' },
    plain: [
      { term: 'format', means: 'The output shape Ollama enforces.', everyday: 'A form with fixed boxes.', ai: 'json or a schema.' },
      { term: 'Pydantic', means: 'A Python library that checks data against a model.', everyday: 'A form checker.', ai: 'model_validate_json.' },
      { term: 'Literal', means: 'A field that allows only listed values.', everyday: 'A dropdown.', ai: 'Enum in the schema.' },
    ],
    lines: part(7),
    facts: [
      { label: 'sentiment', value: 'negative' },
      { label: 'topic', value: 'delivery' },
      { label: 'urgent', value: 'true' },
      { label: 'Bad label', value: 'caught', hot: true },
    ],
    view: () => row(
      table({ title: 'Ticket schema', cols: ['allowed'],
        rows: [['positive, negative'], ['delivery, size, quality, payment'], ['true or false']], lead: (i) => ['sentiment', 'topic', 'urgent'][i] }),
      col(codeBox(PY_JSON, 'python', 'structured_output.py'), output(OUT_JSON, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Tool calling',
    title: 'Tool calling: the model asks for a function, your code runs it, and the model answers with the result',
    kind: 'Step',
    body: [
      'Pass <strong>tools</strong> to chat: Python functions with type hints and docstrings, or JSON definitions. If the model needs one, the reply has <strong>tool_calls</strong> with a name and arguments instead of text.',
      'For “Where is my order 4417?” the model asked for <strong>get_order_status</strong> with order_id 4417. Our code ran it, added the assistant message and a <strong>tool</strong> message with the result, and called chat again.',
      'The final answer used the result: “Order 4417 is shipped and should arrive on Thursday.” The model never runs anything itself; your code decides.',
    ],
    example: { title: 'The tool loop', steps: [
      'chat with tools',
      'If tool_calls: run each function',
      'Append a tool message with the result',
      'chat again until there are no tool_calls',
    ] },
    note: { title: 'In practice', text: 'Pick a model whose page lists tool support, check arguments before running anything that changes data, and cap the number of loops. 11 Tool Calling covers the pattern in depth.' },
    plain: [
      { term: 'tool_calls', means: 'The model’s request to run a function.', everyday: 'Asking a colleague to look something up.', ai: 'Function call.' },
      { term: 'tool message', means: 'The result you send back.', everyday: 'The colleague’s reply.', ai: "role: 'tool'." },
      { term: 'docstring', means: 'The description the model reads.', everyday: 'A label on a button.', ai: 'Tool description.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Tool asked', value: 'get_order_status' },
      { label: 'Argument', value: 'order_id 4417' },
      { label: 'Result', value: 'shipped' },
      { label: 'Who runs it', value: 'your code', hot: true },
    ],
    view: () => row(
      table({ title: 'one tool round trip', cols: ['message'],
        rows: [['Where is my order 4417?'], ['tool_calls: get_order_status'], ['status shipped, courier TCS'], ['Order 4417 is shipped...']], lead: (i) => ['user', 'assistant', 'tool', 'assistant'][i] }),
      col(codeBox(PY_TOOLS, 'python', 'tool_calling.py'), output(OUT_TOOLS, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : 'keep') })),
    ),
  },
  {
    label: 'Embeddings',
    title: 'Embeddings: turn text into vectors locally for search and RAG',
    kind: 'Step',
    body: [
      '<strong>/api/embed</strong> takes one text or a list and returns one vector each, from an embedding model such as nomic-embed-text. Nothing leaves your machine, which matters for private documents.',
      'We embedded three shop FAQ answers and a question in <strong>one call</strong>. The stand-in uses hashed words in 256 numbers (a real model gives hundreds of numbers that capture meaning).',
      'Scoring by cosine similarity, “how many days for delivery” matched the delivery answer first (<strong>0.63</strong>), ahead of the exchange answer (0.41).',
    ],
    example: { title: 'Local RAG with Ollama', steps: [
      'Embed document chunks with an embedding model',
      'Store vectors in a local vector database',
      'Embed the question and find the closest chunks',
      'Chat with a local model using those chunks',
    ] },
    note: { title: 'In practice', text: 'Use the same embedding model for documents and questions, and send lists to save calls. 10 RAG Systems covers chunking, retrieval and evaluation.' },
    plain: [
      { term: 'embedding', means: 'A list of numbers for a text’s meaning.', everyday: 'GPS coordinates for ideas.', ai: '/api/embed.' },
      { term: 'cosine similarity', means: 'How closely two vectors point the same way.', everyday: 'How alike two directions are.', ai: 'Search score.' },
      { term: 'local RAG', means: 'Retrieval and answering all on your machine.', everyday: 'An in-house library and librarian.', ai: 'Private RAG.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Vectors per call', value: '4' },
      { label: 'Best match', value: 'delivery, 0.63', hot: true },
      { label: 'Next', value: 'exchange, 0.41' },
      { label: 'Data leaves machine', value: 'no' },
    ],
    view: () => row(
      table({ title: 'how many days for delivery', cols: ['score'],
        rows: [['0.63'], ['0.41'], ['0.32']], lead: (i) => ['delivery takes 3 to 5 days', 'exchange within 7 days', 'cash on delivery'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_EMBED, 'python', 'embeddings.py'), output(OUT_EMBED, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'OpenAI API',
    title: 'OpenAI compatibility: the same app code runs on Ollama locally and on vLLM or a hosted API later',
    kind: 'Step',
    body: [
      'Ollama also serves an <strong>OpenAI-compatible API</strong> under <strong>/v1</strong>. The official openai client, with base_url pointing there and any api_key, got the same answer from our stand-in.',
      'So build with the openai client, keep <strong>base_url</strong> and <strong>model</strong> in config, and use Ollama on your laptop and vLLM or a hosted API in production with no code change.',
      'Choose by the job: Ollama for development, privacy and one or a few users; vLLM for many users on GPUs; a hosted API when you need the strongest models without running hardware.',
    ],
    example: { title: 'Ollama or vLLM?', steps: [
      'Laptop, offline, private: Ollama',
      'Many users, GPUs, throughput: vLLM',
      'Quick start, best quality: hosted API',
      'Same openai client for all three',
    ] },
    note: { title: 'Interview tip', text: 'Tie it together: GGUF sizes and quantization, the REST API and its stats, NDJSON streaming, num_ctx and silent truncation, keep_alive and cold starts, Modelfiles, JSON schemas with validation, tool calling in your own code, local embeddings, and the /v1 API for moving to a server.' },
    plain: [
      { term: '/v1', means: 'Ollama’s OpenAI-style routes.', everyday: 'A second socket that fits the common plug.', ai: 'OpenAI compatibility.' },
      { term: 'base_url', means: 'Where the client sends requests.', everyday: 'The address on an envelope.', ai: 'Config value.' },
      { term: 'config', means: 'Settings kept outside the code.', everyday: 'A settings page.', ai: 'Environment variables.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Ollama', value: 'localhost:11434/v1' },
      { label: 'Production', value: 'your server’s /v1' },
      { label: 'Code change', value: 'none', hot: true },
      { label: 'Change', value: 'base_url and model' },
    ],
    view: () => row(
      col(
        table({ title: 'where to run a model', cols: ['best for'],
          rows: [['development, privacy, few users'], ['many users on GPUs'], ['strongest models, no hardware']], lead: (i) => ['Ollama', 'vLLM', 'hosted API'][i] }),
        callout('Pick a quantization that fits, read the speed stats, set num_ctx so nothing is cut, keep models loaded for services, package settings in a Modelfile, validate JSON, run tools in your own code, embed locally, and keep base_url in config so you can move to a server.', 'hot'),
      ),
      col(codeBox(PY_OPENAI, 'python', 'openai_compat.py'), output(OUT_OPENAI, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : 'keep') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Ollama',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 2, 5 and 8 come up most: when to use Ollama, GGUF and quantization levels, num_ctx and truncation, and getting reliable JSON. Be ready to say when you would pick Ollama and when vLLM.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe a private assistant you would build with Ollama: the model and quantization for the hardware, num_ctx and keep_alive, the Modelfile, how the app calls it, how you validate output, and how you would move it to a server.' },
    view: () => row(col(...OLL_QA.slice(0, 5)), col(...OLL_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercise 1 is file size; 2 is speed; 3 is context memory; 4 is keep_alive; 5 is truncation.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Install Ollama on your laptop and pull a small model such as llama3.2:3b and an embedding model. Build a script that answers questions about your own notes with local embeddings and chat, returns a JSON answer checked by Pydantic, and logs tokens per second. Then point the same script at the /v1 API with the openai client and compare.' },
    lines: part(11),
    view: () => row(
      col(...OLL_PRACTICE_CARDS),
      col(
        codeBox(OLL_PY_PRACTICE, 'python', 'practice.py'),
        output(OLL_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
