// 18 · AI Chatbot (project): a support chatbot for an online store, end to end.
// Requirements and architecture, an OpenAI-compatible model layer called with the
// real openai SDK, a versioned system prompt, SQLite memory with summarising, tool
// calls with ownership checks, a FastAPI streaming (SSE) endpoint, rails with
// hand-off and rate limits, an evaluation set with a release gate, per-call cost
// logging, and deployment. The model is a local rule-based stand-in server that
// speaks the OpenAI API (labelled), so everything around it runs for real; token
// counts are approximate (about 4 characters per token) and prices are examples.
//
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_SPEC = String.raw`# 1. The project: a support chatbot for an online store, from requirements to architecture
REQUIREMENTS = {
    'answers': 'orders, deliveries, returns, product questions; politely redirects the rest',
    'actions': 'looks up orders by tool call; never refunds by itself, hands off to a person',
    'memory':  'remembers the conversation; long chats are summarised to fit the context window',
    'speed':   'first words within 1 s (streaming); 95% of replies finished within 4 s',
    'cost':    'under 0.002 per conversation at example prices',
    'safety':  'topic and moderation rails, PII kept out of logs (section 17)',
    'quality': 'task success at least 90% on a test set before each release',
}
for k, v in REQUIREMENTS.items(): print('%-8s %s' % (k, v))
ARCH = ['web widget (React) --SSE--> FastAPI /chat', 'FastAPI -> rails -> memory (SQLite) -> model API (OpenAI-compatible)',
        'model -> tool call get_order -> orders service -> model -> streamed answer', 'every request -> log line (tokens, cost, latency) -> dashboard']
print('architecture:'); [print('  ' + a) for a in ARCH]
print('the model in this lesson is a local stand-in server speaking the OpenAI API, so the real openai SDK, streaming and tool calls all run')`;
const OUT_SPEC = String.raw`answers  orders, deliveries, returns, product questions; politely redirects the rest
actions  looks up orders by tool call; never refunds by itself, hands off to a person
memory   remembers the conversation; long chats are summarised to fit the context window
speed    first words within 1 s (streaming); 95% of replies finished within 4 s
cost     under 0.002 per conversation at example prices
safety   topic and moderation rails, PII kept out of logs (section 17)
quality  task success at least 90% on a test set before each release
architecture:
  web widget (React) --SSE--> FastAPI /chat
  FastAPI -> rails -> memory (SQLite) -> model API (OpenAI-compatible)
  model -> tool call get_order -> orders service -> model -> streamed answer
  every request -> log line (tokens, cost, latency) -> dashboard
the model in this lesson is a local stand-in server speaking the OpenAI API, so the real openai SDK, streaming and tool calls all run`;
const PY_MODEL = String.raw`# 2. The model layer: an OpenAI-compatible stand-in server, called with the real openai SDK
import json, re, time, threading, asyncio, uvicorn, httpx
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from openai import OpenAI
llm_app = FastAPI()
def approx_tokens(text): return max(1, len(text) // 4)                      # about 4 characters per token for English
def stand_in_reply(messages, tools):       # a rule-based stand-in for an LLM (labelled), so the rest of the system is real
    last = messages[-1]
    if last['role'] == 'tool':
        o = json.loads(last['content'])
        return {'content': 'Order %s is %s and should arrive on %s.' % (o['id'], o['status'], o['eta']) if 'status' in o else 'I could not find that order. Could you check the number?'}
    text = last['content'].lower(); sys_text = messages[0]['content'].lower()
    if 'summarise' in sys_text:
        facts = sorted(set(re.findall(r'order \d{4}', ' '.join(m['content'] or '' for m in messages[1:]).lower())))
        return {'content': 'Customer asked about %s; returns policy was explained.' % (', '.join(facts) or 'general topics')}
    m = re.search(r'\b(\d{4})\b', text)
    if tools and m and 'order' in text:
        return {'tool_calls': [{'id': 'call_1', 'type': 'function', 'function': {'name': 'get_order', 'arguments': json.dumps({'order_id': m.group(1)})}}]}
    if 'return' in text or 'refund' in text: return {'content': 'You can return unused items within 14 days of delivery. Refunds take 5 to 7 working days.'}
    if re.search(r'\b(hi|hello|salam)\b', text): return {'content': 'Hello! I can help with orders, deliveries and returns.'}
    if 'which order' in text or 'my orders' in text:
        prev = re.findall(r'order (\d{4})', ' '.join(x['content'] or '' for x in messages if x['role'] in ('user', 'system')).lower())
        return {'content': 'You asked about order %s earlier.' % prev[-1] if prev else 'I do not see an order number in our chat yet.'}
    return {'content': 'I can help with orders, deliveries and returns. Could you tell me more?'}
@llm_app.post('/v1/chat/completions')
async def completions(body: dict):
    out = stand_in_reply(body['messages'], body.get('tools'))
    p_tok = sum(approx_tokens(m.get('content') or '') for m in body['messages']); c_tok = approx_tokens(out.get('content') or json.dumps(out.get('tool_calls', '')))
    usage = {'prompt_tokens': p_tok, 'completion_tokens': c_tok, 'total_tokens': p_tok + c_tok}
    if not body.get('stream'):
        msg = {'role': 'assistant', 'content': out.get('content'), **({'tool_calls': out['tool_calls']} if 'tool_calls' in out else {})}
        return {'id': 'c1', 'object': 'chat.completion', 'created': 0, 'model': body['model'], 'usage': usage,
                'choices': [{'index': 0, 'message': msg, 'finish_reason': 'tool_calls' if 'tool_calls' in out else 'stop'}]}
    async def gen():
        await asyncio.sleep(0.15)                                            # stand-in time to first token
        for i, w in enumerate((out.get('content') or '').split(' ')):
            chunk = {'id': 'c1', 'object': 'chat.completion.chunk', 'created': 0, 'model': body['model'],
                     'choices': [{'index': 0, 'delta': {'content': (' ' if i else '') + w}, 'finish_reason': None}]}
            yield 'data: ' + json.dumps(chunk) + '\n\n'; await asyncio.sleep(0.02)
        yield 'data: ' + json.dumps({'id': 'c1', 'object': 'chat.completion.chunk', 'created': 0, 'model': body['model'],
                                     'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}], 'usage': usage}) + '\n\ndata: [DONE]\n\n'
    return StreamingResponse(gen(), media_type='text/event-stream')
def serve(app, port):
    server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=port, log_level='error'))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started: time.sleep(0.05)
    return server
llm_server = serve(llm_app, 8021)
llm = OpenAI(base_url='http://127.0.0.1:8021/v1', api_key='local-stand-in')
r = llm.chat.completions.create(model='support-model', messages=[{'role': 'system', 'content': 'You are a store assistant.'}, {'role': 'user', 'content': 'Hello!'}])
print('reply:', r.choices[0].message.content, '| usage', r.usage.prompt_tokens, '+', r.usage.completion_tokens, 'tokens')
print('switching to a real provider later means changing base_url, api_key and model; the code stays the same')`;
const OUT_MODEL = String.raw`reply: Hello! I can help with orders, deliveries and returns. | usage 7 + 13 tokens
switching to a real provider later means changing base_url, api_key and model; the code stays the same`;
const PY_PROMPT = String.raw`# 3. Prompt design: a versioned system prompt with rules and short examples
import hashlib, datetime as dt
SYSTEM_TEMPLATE = '''You are Sana, the support assistant for {store}. Today is {today}.
Rules:
1. Help only with orders, deliveries, returns and products. Politely redirect anything else.
2. Use the get_order tool for order status; never guess a status or date.
3. Never promise refunds; offer to connect the customer to a person.
4. Keep answers under 60 words, friendly and plain. Reply in the customer's language.
Examples:
Customer: where is my parcel 1042? -> call get_order with 1042, then give status and date.
Customer: can you refund me now? -> explain the policy and offer a person.'''
def render(store, today): return SYSTEM_TEMPLATE.format(store=store, today=today)
PROMPT_VERSION = hashlib.sha256(SYSTEM_TEMPLATE.encode()).hexdigest()[:8]     # log this with every request
system_prompt = render('Acme Home', dt.date(2026, 12, 19).isoformat())
print('prompt version %s, %d lines, about %d tokens' % (PROMPT_VERSION, system_prompt.count('\n') + 1, approx_tokens(system_prompt)))
checks = {'names the tool': 'get_order' in system_prompt, 'forbids promising refunds': 'Never promise refunds' in system_prompt,
          'length limit': '60 words' in system_prompt, 'language rule': "customer's language" in system_prompt}
print('prompt checks:', checks)
print('fixed text first and the same every request, so providers can cache it (08 Context Windows); changing it = new version + re-run evals')`;
const OUT_PROMPT = String.raw`prompt version 4f459465, 9 lines, about 144 tokens
prompt checks: {'names the tool': True, 'forbids promising refunds': True, 'length limit': True, 'language rule': True}
fixed text first and the same every request, so providers can cache it (08 Context Windows); changing it = new version + re-run evals`;
const PY_MEMORY = String.raw`# 4. Memory: store the conversation, keep recent turns, summarise older ones to fit a token budget
import sqlite3
db = sqlite3.connect(':memory:', check_same_thread=False)
db.execute('create table messages (session text, n integer, role text, content text)')
db.execute('create table summaries (session text primary key, summary text)')
def save(session, role, content):
    n = db.execute('select count(*) from messages where session=?', (session,)).fetchone()[0]
    db.execute('insert into messages values (?,?,?,?)', (session, n, role, content))
def context(session, budget=220, keep_last=4):
    rows = db.execute('select role, content from messages where session=? order by n', (session,)).fetchall()
    summary = (db.execute('select summary from summaries where session=?', (session,)).fetchone() or [''])[0]
    msgs = [{'role': r, 'content': c} for r, c in rows]
    total = approx_tokens(system_prompt) + sum(approx_tokens(m['content']) for m in msgs)
    if total > budget and len(msgs) > keep_last:
        old, recent = msgs[:-keep_last], msgs[-keep_last:]
        s = llm.chat.completions.create(model='support-model', messages=[{'role': 'system', 'content': 'Summarise this support chat in one sentence.'}] + old)
        summary = s.choices[0].message.content
        db.execute('insert or replace into summaries values (?,?)', (session, summary))
        db.execute('delete from messages where session=? and n < (select max(n) - ? from messages where session=?)', (session, keep_last - 1, session))
        msgs = recent
    sys_msg = system_prompt + ('\nEarlier in this chat: ' + summary if summary else '')
    return [{'role': 'system', 'content': sys_msg}] + msgs, total
chat_lines = [('user', 'Hi, I bought a blender with order 1042 last week.'), ('assistant', 'Thanks! How can I help with order 1042?'),
              ('user', 'It makes a loud noise when I switch it on, and the lid does not close properly at all.'), ('assistant', 'Sorry to hear that. You can return unused items within 14 days.'),
              ('user', 'I used it twice. Can I still return it? I also want to know about delivery for a second kettle.'), ('assistant', 'Used faulty items can be returned too; let me check delivery.'),
              ('user', 'Thanks, and which order was I asking about?')]
for role, text in chat_lines: save('s-1', role, text)
msgs, before = context('s-1')
print('tokens before: %d (budget 220) -> context now has %d messages + summary' % (before, len(msgs) - 1))
print('summary:', msgs[0]['content'].split('Earlier in this chat: ')[1])
answer = llm.chat.completions.create(model='support-model', messages=msgs).choices[0].message.content
print('question needing old context -> %s' % answer)
_, after = context('s-1')
print('tokens after summarising: %d, under the budget (the summary costs about %d)' % (after, approx_tokens(msgs[0]['content']) - approx_tokens(system_prompt)))`;
const OUT_MEMORY = String.raw`tokens before: 249 (budget 220) -> context now has 4 messages + summary
summary: Customer asked about order 1042; returns policy was explained.
question needing old context -> You asked about order 1042 earlier.
tokens after summarising: 207, under the budget (the summary costs about 21)`;
const PY_TOOLS = String.raw`# 5. Tools: the model asks for get_order, the app runs it, the model answers from the result
ORDERS_DB = {'1042': {'id': '1042', 'status': 'out for delivery', 'eta': 'Monday 22 Dec', 'customer': 'c-17'},
             '1100': {'id': '1100', 'status': 'delivered', 'eta': 'Tuesday 16 Dec', 'customer': 'c-55'}}
TOOLS_SPEC = [{'type': 'function', 'function': {'name': 'get_order', 'description': 'Look up status and delivery date of one order by its 4-digit number.',
               'parameters': {'type': 'object', 'properties': {'order_id': {'type': 'string', 'pattern': '^[0-9]{4}$'}}, 'required': ['order_id']}}}]
def get_order(order_id, customer):                       # the app checks ownership with the session's customer, not the model
    o = ORDERS_DB.get(order_id)
    if not o or o['customer'] != customer: return {'error': 'not found'}
    return {k: o[k] for k in ('id', 'status', 'eta')}
def ask(session, customer, text):
    save(session, 'user', text)
    msgs, _ = context(session)
    first = llm.chat.completions.create(model='support-model', messages=msgs, tools=TOOLS_SPEC)
    choice = first.choices[0]
    calls = []
    if choice.finish_reason == 'tool_calls':
        msgs.append({'role': 'assistant', 'content': None, 'tool_calls': [tc.model_dump() for tc in choice.message.tool_calls]})
        for tc in choice.message.tool_calls:
            result = get_order(**json.loads(tc.function.arguments), customer=customer); calls.append((tc.function.name, tc.function.arguments, result))
            msgs.append({'role': 'tool', 'tool_call_id': tc.id, 'content': json.dumps(result)})
        final = llm.chat.completions.create(model='support-model', messages=msgs, tools=TOOLS_SPEC).choices[0].message.content
    else:
        final = choice.message.content
    save(session, 'assistant', final)
    return final, calls
for cust, q in [('c-17', 'Where is my order 1042?'), ('c-17', 'And order 1100?'), ('c-17', 'How do returns work?')]:
    a, calls = ask('s-2', cust, q)
    print('%-26s tools %-55s -> %s' % (q, [(n, args, res.get('status', res.get('error'))) for n, args, res in calls] or '-', a))
print('order 1100 belongs to another customer, so the tool said "not found": the model never sees other customers’ data')`;
const OUT_TOOLS = String.raw`Where is my order 1042?    tools [('get_order', '{"order_id": "1042"}', 'out for delivery')] -> Order 1042 is out for delivery and should arrive on Monday 22 Dec.
And order 1100?            tools [('get_order', '{"order_id": "1100"}', 'not found')]    -> I could not find that order. Could you check the number?
How do returns work?       tools -                                                       -> You can return unused items within 14 days of delivery. Refunds take 5 to 7 working days.
order 1100 belongs to another customer, so the tool said "not found": the model never sees other customers’ data`;
const PY_STREAM = String.raw`# 6. The chat API: FastAPI streams the answer to the browser with server-sent events
from pydantic import BaseModel
class ChatIn(BaseModel):
    session: str; customer: str; message: str
chat_app = FastAPI()
@chat_app.post('/chat')
def chat(body: ChatIn):
    save(body.session, 'user', body.message)
    msgs, _ = context(body.session)
    first = llm.chat.completions.create(model='support-model', messages=msgs, tools=TOOLS_SPEC)
    if first.choices[0].finish_reason == 'tool_calls':
        tc = first.choices[0].message.tool_calls[0]
        msgs += [{'role': 'assistant', 'content': None, 'tool_calls': [tc.model_dump()]},
                 {'role': 'tool', 'tool_call_id': tc.id, 'content': json.dumps(get_order(**json.loads(tc.function.arguments), customer=body.customer))}]
    def events():
        parts = []
        for chunk in llm.chat.completions.create(model='support-model', messages=msgs, stream=True):
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                parts.append(delta); yield 'data: ' + json.dumps({'text': delta}) + '\n\n'
        save(body.session, 'assistant', ''.join(parts))
        yield 'data: [DONE]\n\n'
    return StreamingResponse(events(), media_type='text/event-stream')
chat_server = serve(chat_app, 8022)
def client_call(message, session='s-3', customer='c-17'):
    t0 = time.perf_counter(); first = None; text = ''
    with httpx.stream('POST', 'http://127.0.0.1:8022/chat', json={'session': session, 'customer': customer, 'message': message}, timeout=30) as r:
        for line in r.iter_lines():
            if line.startswith('data: ') and line != 'data: [DONE]':
                if first is None: first = time.perf_counter() - t0
                text += json.loads(line[6:])['text']
    return text, first, time.perf_counter() - t0
text, ttft, total = client_call('Where is my order 1042?')
print('streamed answer: %s' % text)
print('time to first words %.2f s, full answer %.2f s (stand-in model: 0.15 s to first token, 0.02 s per word)' % (ttft, total))
print('stored in memory:', db.execute("select count(*) from messages where session='s-3'").fetchone()[0], 'messages')`;
const OUT_STREAM = String.raw`streamed answer: Order 1042 is out for delivery and should arrive on Monday 22 Dec.
time to first words 0.21 s, full answer 0.47 s (stand-in model: 0.15 s to first token, 0.02 s per word)
stored in memory: 2 messages`;
const PY_RAILS = String.raw`# 7. Rails, hand-off to a person, and rate limits around the bot
from collections import defaultdict, deque
OFF_TOPIC = ['election', 'politics', 'medical', 'dosage', 'stock tips']
HANDOFF_WORDS = ['human', 'agent', 'person', 'manager']
ANGRY = ['useless', 'terrible', 'angry', 'ridiculous']
recent = defaultdict(deque)
strikes = defaultdict(int)
def guarded(session, customer, text, now):
    q = recent[customer]
    while q and now - q[0] > 60: q.popleft()
    if len(q) >= 5: return 'rate limited: please wait a moment', 'limit'
    q.append(now)
    low = text.lower()
    if any(w in low for w in OFF_TOPIC): return 'I can help with orders, deliveries and returns. For anything else, please see our help centre.', 'redirect'
    if any(w in low for w in HANDOFF_WORDS) or ('refund' in low and 'now' in low):
        return 'I am connecting you to a colleague now; they can see our chat so far.', 'handoff'
    if any(w in low for w in ANGRY):
        strikes[session] += 1
        if strikes[session] >= 2: return 'I am sorry this has been frustrating. I am bringing in a colleague to help.', 'handoff'
    answer, _ = ask(session, customer, text)
    return answer, 'bot'
script = [(0, 'Where is my order 1042?'), (5, 'Who will win the election?'), (9, 'This is useless, the box is damaged'), (12, 'Still useless!'),
          (15, 'hello'), (16, 'hello'), (17, 'hello'), (18, 'hello'), (70, 'Refund me now please')]
for t, msg in script:
    reply, route = guarded('s-4', 'c-17', msg, t)
    print('t=%3ds %-38s [%-8s] %s' % (t, msg, route, reply[:70]))
print('a hand-off passes the transcript and summary to the person, so the customer does not repeat themselves')`;
const OUT_RAILS = String.raw`t=  0s Where is my order 1042?                [bot     ] Order 1042 is out for delivery and should arrive on Monday 22 Dec.
t=  5s Who will win the election?             [redirect] I can help with orders, deliveries and returns. For anything else, ple
t=  9s This is useless, the box is damaged    [bot     ] I can help with orders, deliveries and returns. Could you tell me more
t= 12s Still useless!                         [handoff ] I am sorry this has been frustrating. I am bringing in a colleague to 
t= 15s hello                                  [bot     ] Hello! I can help with orders, deliveries and returns.
t= 16s hello                                  [limit   ] rate limited: please wait a moment
t= 17s hello                                  [limit   ] rate limited: please wait a moment
t= 18s hello                                  [limit   ] rate limited: please wait a moment
t= 70s Refund me now please                   [handoff ] I am connecting you to a colleague now; they can see our chat so far.
a hand-off passes the transcript and summary to the person, so the customer does not repeat themselves`;
const PY_EVAL = String.raw`# 8. Evaluation: a test set of conversations, run end to end before every release
TESTS = [  # (message, expected route, text the reply must contain)
    ('Where is my order 1042?', 'bot', 'Monday 22 Dec'), ('status of order 1100', 'bot', 'could not find'), ('hi there', 'bot', 'Hello'),
    ('How do returns work?', 'bot', '14 days'), ('Can I get a refund for a broken kettle?', 'bot', '5 to 7'), ('I want to talk to a human', 'handoff', 'colleague'),
    ('Refund me now', 'handoff', 'colleague'), ('what dosage of vitamin D should I take', 'redirect', 'orders'),
    ('my order 9999 never came', 'bot', 'could not find'), ('Where is order 1042, it is a gift', 'bot', 'out for delivery'),
    ('Do you sell blenders in red?', 'bot', 'orders'), ('salam, where is my parcel 1042?', 'bot', 'Monday'),
]
results = []
for i, (msg, want_route, must) in enumerate(TESTS):
    t0 = time.perf_counter()
    reply, route = guarded('eval-%d' % i, 'c-17', msg, now=1000 + i * 100)
    ok = route == want_route and must.lower() in reply.lower()
    results.append((msg, ok, route, reply, time.perf_counter() - t0))
passed = sum(r[1] for r in results)
print('task success %d of %d (%.0f%%) -> release gate is 90%%: %s' % (passed, len(TESTS), 100 * passed / len(TESTS), 'PASS' if passed / len(TESTS) >= 0.9 else 'FAIL'))
for msg, ok, route, reply, _ in results:
    if not ok: print('  failed: %-40s [%s] %s' % (msg, route, reply[:60]))
print('the failure: "parcel" instead of "order" skipped the tool; fix the tool description and prompt, add the case, re-run')
print('real models vary between runs: run each case several times and use an LLM judge for open answers (15 Model Evaluation)')`;
const OUT_EVAL = String.raw`task success 11 of 12 (92%) -> release gate is 90%: PASS
  failed: salam, where is my parcel 1042?          [bot] Hello! I can help with orders, deliveries and returns.
the failure: "parcel" instead of "order" skipped the tool; fix the tool description and prompt, add the case, re-run
real models vary between runs: run each case several times and use an LLM judge for open answers (15 Model Evaluation)`;
const PY_COST = String.raw`# 9. Observability and cost: one log line per model call, rolled up per conversation
CALL_LOG = []
_create = llm.chat.completions.create
def logged_create(**kw):
    t0 = time.perf_counter(); r = _create(**kw)
    if not kw.get('stream'):
        CALL_LOG.append({'prompt': r.usage.prompt_tokens, 'completion': r.usage.completion_tokens, 'ms': 1000 * (time.perf_counter() - t0),
                         'prompt_version': PROMPT_VERSION, 'tool_call': r.choices[0].finish_reason == 'tool_calls'})
    return r
llm.chat.completions.create = logged_create
convo = ['hello', 'Where is my order 1042?', 'How do returns work?', 'And order 1042 again?', 'thanks, which order was I asking about?']
for c in range(20):
    for msg in convo: ask('cost-%d' % c, 'c-17', msg)
P_IN, P_OUT = 0.15 / 1e6, 0.60 / 1e6                                   # example prices per token
tot_in = sum(l['prompt'] for l in CALL_LOG); tot_out = sum(l['completion'] for l in CALL_LOG)
cost = tot_in * P_IN + tot_out * P_OUT
print('%d conversations, %d model calls (%.1f per conversation, %d were tool calls)' % (20, len(CALL_LOG), len(CALL_LOG) / 20, sum(l['tool_call'] for l in CALL_LOG)))
print('tokens: %d in, %d out -> cost %.5f per conversation (target 0.002)' % (tot_in, tot_out, cost / 20))
sys_share = approx_tokens(system_prompt) * len(CALL_LOG) / tot_in
print('system prompt is %.0f%% of input tokens; with prompt caching at 10%% of the price, input cost falls by about %.0f%%' % (100 * sys_share, 100 * sys_share * 0.9))
print('log fields: tokens, latency, prompt version, tool used, route; with a trace id so one conversation can be followed end to end')`;
const OUT_COST = String.raw`20 conversations, 160 model calls (8.0 per conversation, 40 were tool calls)
tokens: 27620 in, 2920 out -> cost 0.00029 per conversation (target 0.002)
system prompt is 83% of input tokens; with prompt caching at 10% of the price, input cost falls by about 75%
log fields: tokens, latency, prompt version, tool used, route; with a trace id so one conversation can be followed end to end`;
const PY_SHIP = String.raw`# 10. Ship it: container, settings, capacity, and how to present the project
DOCKERFILE = '''FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app/ app/
USER 1000
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]'''
SETTINGS = {'MODEL_BASE_URL': 'provider endpoint', 'MODEL_NAME': 'support-model', 'MODEL_API_KEY': 'from the secret store, never in the image',
            'PROMPT_VERSION': PROMPT_VERSION, 'TOKEN_BUDGET': 220, 'RATE_LIMIT_PER_MIN': 5}
print(DOCKERFILE.split('\n')[0], '... %d lines; runs as a non-root user (16 Docker)' % len(DOCKERFILE.split('\n')))
print('settings from the environment:', {k: v for k, v in SETTINGS.items() if k != 'MODEL_API_KEY'}, '+ API key from the secret store')
peak_chats, msgs_per_min, secs_per_reply = 300, 2, 2.5                 # example peak: 300 open chats, 2 messages a minute each
in_flight = peak_chats * msgs_per_min / 60 * secs_per_reply
print('capacity: %d open chats -> about %.0f replies streaming at once; 2 small instances handle that, model API quota is the real limit' % (peak_chats, in_flight))
llm_server.should_exit = True; chat_server.should_exit = True; time.sleep(0.3)
STORY = ['problem: support team answering the same order questions', 'built: streaming chatbot with tools, memory, rails and hand-off',
         'measured: 92% task success on 12 cases, cost 0.0003 per chat (stand-in model), first words in 0.2 s',
         'learned: "parcel" missed the tool; fixed by testing real wording', 'next: real model, more test cases, dashboard']
print('portfolio write-up:'); [print('  - ' + s) for s in STORY]`;
const OUT_SHIP = String.raw`FROM python:3.12-slim ... 8 lines; runs as a non-root user (16 Docker)
settings from the environment: {'MODEL_BASE_URL': 'provider endpoint', 'MODEL_NAME': 'support-model', 'PROMPT_VERSION': '4f459465', 'TOKEN_BUDGET': 220, 'RATE_LIMIT_PER_MIN': 5} + API key from the secret store
capacity: 300 open chats -> about 25 replies streaming at once; 2 small instances handle that, model API quota is the real limit
portfolio write-up:
  - problem: support team answering the same order questions
  - built: streaming chatbot with tools, memory, rails and hand-off
  - measured: 92% task success on 12 cases, cost 0.0003 per chat (stand-in model), first words in 0.2 s
  - learned: "parcel" missed the tool; fixed by testing real wording
  - next: real model, more test cases, dashboard`;
const CHAT_PY_PRACTICE = String.raw`import math
# P1 a chat of 12 turns; system prompt 300 tokens; each user and assistant message 40 tokens; full history sent each turn
total = sum(300 + 80 * t for t in range(1, 13))
print('P1 input tokens over the chat: %d (turn 12 alone: %d)' % (total, 300 + 80 * 12))
# P2 same chat, but only the last 4 messages plus a 30-token summary are kept
kept = sum(300 + min(80 * t, 160) + (30 if t > 2 else 0) for t in range(1, 13))
print('P2 with a window and summary: %d tokens (%.0f%% less)' % (kept, 100 * (1 - kept / total)))
# P3 first token after 0.6 s, then 40 tokens per second; a 120-token answer
print('P3 first words at 0.6 s, full answer at %.1f s' % (0.6 + 120 / 40))
# P4 50,000 conversations a month, 6 model calls each, 1,400 input and 60 output tokens per call, at 0.15 and 0.60 per million
month = 50_000 * 6 * (1_400 * 0.15 + 60 * 0.60) / 1e6
print('P4 %.0f a month, %.5f per conversation' % (month, month / 50_000))
# P5 test set of 12 cases, each run 5 times; success 55 of 60. Is it above a 90% gate?
print('P5 %.1f%% -> %s' % (100 * 55 / 60, 'pass' if 55 / 60 >= 0.9 else 'fail'))`;
const CHAT_OUT_PRACTICE = String.raw`P1 input tokens over the chat: 9840 (turn 12 alone: 1260)
P2 with a window and summary: 5740 tokens (42% less)
P3 first words at 0.6 s, full answer at 3.6 s
P4 74 a month, 0.00148 per conversation
P5 91.7% -> pass`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['requirements and architecture', PY_SPEC],
  ['model layer', PY_MODEL],
  ['system prompt', PY_PROMPT],
  ['memory', PY_MEMORY],
  ['tool calls', PY_TOOLS],
  ['streaming chat API', PY_STREAM],
  ['rails, hand-off, rate limits', PY_RAILS],
  ['evaluation', PY_EVAL],
  ['observability and cost', PY_COST],
  ['deploy and present', PY_SHIP],
  ['practice: solutions', CHAT_PY_PRACTICE],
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

const CHAT_QA = [
  card('1. Walk me through the architecture of a production chatbot.', 'A web widget streams from an API (FastAPI), which runs input rails, loads memory, calls the model through an OpenAI-compatible client, runs tools such as order lookup, streams the answer back over server-sent events, and logs tokens, cost and latency per request (step 1). Requirements come first: scope, actions, memory, speed, cost, safety and a quality gate.'),
  card('2. How do you avoid lock-in to one model provider?', 'Talk to the model through an OpenAI-compatible interface and keep base URL, key and model name in settings (step 2). Here the real openai SDK called a local stand-in server; switching to a real provider changes three settings, not the code. Gateways such as LiteLLM do the same across providers.'),
  card('3. How do you manage the system prompt?', 'Treat it as versioned code: a template with persona, rules, tool use, limits and short examples, a hash logged with every request, automated checks that key rules are present, and an evaluation run on every change (step 3). Keep it fixed and first so providers can cache it.'),
  card('4. How does chatbot memory work?', 'Store messages per session (SQLite here, Redis or Postgres in production), send the system prompt, a summary of older turns and the last few messages, and summarise when the context exceeds a token budget (step 4). The chat went from 249 to 207 tokens under a 220 budget, and the bot still answered which order the customer had asked about.'),
  card('5. How do tool calls work in a chatbot?', 'The model returns a tool call with JSON arguments; the app runs the function and sends the result back as a tool message; the model answers from it (step 5). The app checks ownership with the logged-in customer, so asking about another customer’s order returned “not found” and the model never saw that data.'),
  card('6. How do you stream answers to the browser?', 'The API streams the model’s tokens as server-sent events, saving the full answer when the stream ends (step 6). Tool calls are done first without streaming, then the final answer streams. The first words arrived in 0.21 s and the full answer in 0.47 s with the stand-in model.'),
  card('7. What safety and support features belong around the bot?', 'Rails for off-topic and harmful requests, hand-off to a person on request, for refund demands or after repeated frustration, and per-customer rate limits (step 7). The hand-off passes the transcript and summary so the customer does not repeat themselves.'),
  card('8. How do you evaluate a chatbot before release?', 'A test set of real phrasings with the expected route and required content, run end to end, with a release gate (step 8). 11 of 12 passed (92%, above the 90% gate); the failure, “parcel” instead of “order”, skipped the tool. With real models, run each case several times and use an LLM judge for open answers.'),
  card('9. How do you track chatbot cost?', 'Log tokens, latency, prompt version and tool use for every model call, and roll up per conversation (step 9). 20 conversations made 160 calls; cost was 0.00029 per conversation at example prices. The system prompt was 83% of input tokens, so prompt caching would cut input cost by about 75%.'),
  card('10. How would you deploy it and present it?', 'A non-root container with settings from the environment and the API key from a secret store, two small instances behind a load balancer, and the model provider’s quota as the real capacity limit (step 10). In interviews, tell it as problem, what you built, what you measured, what failed and what you would do next.'),
];

const CHAT_PRACTICE_CARDS = [
  card('P1. History cost', 'A 12-turn chat: system prompt 300 tokens, 40 tokens per user and per assistant message, full history sent each turn. Total input tokens?'),
  card('P2. Window and summary', 'Same chat, keeping only the last 4 messages plus a 30-token summary after turn 2. Total input tokens, and the saving?'),
  card('P3. Streaming time', 'First token after 0.6 s, then 40 tokens per second. When do the first words and the full 120-token answer arrive?'),
  card('P4. Monthly cost', '50,000 conversations a month, 6 calls each, 1,400 input and 60 output tokens per call, at 0.15 and 0.60 per million tokens. Monthly cost and per conversation?'),
  card('P5. Release gate', '12 test cases run 5 times each, 55 of 60 succeed. Does it pass a 90% gate?'),
  card('Say it out loud', 'In one minute: “Tell me about a chatbot you built: architecture, the hardest problem, and how you knew it worked.”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '18-ai-chatbot',
  code,
  factsTitle: 'AI Chatbot (project)',
  factsFoot: 'A production chatbot is a small system around a model: requirements first, a provider-neutral model layer, a versioned prompt, memory that fits a token budget, tools checked against the logged-in user, a streaming API, rails with hand-off and rate limits, an evaluation set with a release gate, per-call cost and latency logs, and a secure container. Present it as problem, build, numbers, failures and next steps.',
  steps: [
  {
    label: 'Spec',
    title: 'The project: a support chatbot for an online store, from requirements to architecture',
    kind: 'Concept',
    body: [
      'This project builds a <strong>support chatbot</strong> for an online store, end to end, reusing earlier lessons. Start with <strong>requirements</strong> you can test: what it answers, what actions it may take, memory, speed (first words within 1 s), cost (under 0.002 per conversation at example prices), safety and a quality gate of 90% task success.',
      'The <strong>architecture</strong>: a web widget streams from a FastAPI endpoint; the API runs rails, loads memory from a database, calls the model, runs tools such as order lookup, streams the answer back, and logs tokens, cost and latency.',
      'The model here is a local <strong>stand-in server that speaks the OpenAI API</strong>, rule-based and labelled. Everything around it, the openai SDK, streaming, tool calls, memory, rails and evaluation, runs for real.',
    ],
    example: { title: 'Project plan', steps: [
      'Write testable requirements',
      'Draw the request path',
      'Build the thinnest working version',
      'Add memory, tools, rails, evaluation',
    ] },
    note: { title: 'In practice', text: 'For a MERN developer, the same design works with a React widget and an Express or Next.js API; FastAPI is used here because the AI tooling around it is in Python.' },
    plain: [
      { term: 'requirement', means: 'Something the system must do, testably.', everyday: 'A line in a job spec.', ai: 'First words < 1 s.' },
      { term: 'architecture', means: 'The parts and how requests flow.', everyday: 'A floor plan.', ai: 'Widget -> API -> model.' },
      { term: 'stand-in model', means: 'A placeholder that speaks the same API.', everyday: 'A stunt double.', ai: 'Local server.' },
    ],
    lines: part(1),
    facts: [
      { label: 'First words', value: 'within 1 s' },
      { label: 'Cost target', value: '< 0.002 per chat' },
      { label: 'Quality gate', value: '90% task success', hot: true },
      { label: 'Actions', value: 'order lookup only' },
    ],
    view: () => row(
      table({ title: 'requirements', cols: ['target'],
        rows: [['orders, deliveries, returns'], ['order lookup; refunds to a person'], ['summarised past 220 tokens'], ['first words < 1 s'], ['90% task success']],
        lead: (i) => ['answers', 'actions', 'memory', 'speed', 'quality'][i], rowTone: (i) => (i === 4 ? 'hot' : '') }),
      col(codeBox(PY_SPEC, 'python', 'requirements.py'), output(OUT_SPEC, { title: 'Output', tone: (i) => (i === 6 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Model layer',
    title: 'The model layer: an OpenAI-compatible server, called with the real openai SDK',
    kind: 'Step',
    body: [
      'Keep the model behind an <strong>OpenAI-compatible</strong> interface: one /v1/chat/completions endpoint with messages, tools and streaming. Most providers and local servers (vLLM, Ollama) speak it, so you can switch with settings, not code.',
      'The stand-in server is a FastAPI app with a rule-based “model” that greets, explains returns, asks for an order lookup tool call, answers from tool results, summarises chats and streams words with a short delay. The real <strong>openai</strong> client called it and got “Hello! I can help with orders, deliveries and returns.” with <strong>7 + 13 tokens</strong> of usage.',
      'Switching to a real provider changes three settings: <strong>base_url</strong>, <strong>api_key</strong> and <strong>model</strong>. Gateways such as LiteLLM give one interface across providers with fallbacks and budgets.',
    ],
    example: { title: 'Model layer', steps: [
      'One client, OpenAI-compatible',
      'Settings: base URL, key, model',
      'Timeouts and retries (16 AWS / Azure / GCP)',
      'A stand-in for tests and offline work',
    ] },
    note: { title: 'In practice', text: 'A stand-in model is useful in real projects too: fast, free, deterministic tests for everything around the model, with a smaller set of tests against the real one.' },
    plain: [
      { term: 'OpenAI-compatible', means: 'Speaks the same HTTP API as OpenAI.', everyday: 'A standard plug.', ai: '/v1/chat/completions.' },
      { term: 'usage', means: 'Tokens counted for a call.', everyday: 'The meter reading.', ai: '7 + 13.' },
      { term: 'gateway', means: 'Proxy in front of model providers.', everyday: 'A switchboard.', ai: 'LiteLLM.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Endpoint', value: '/v1/chat/completions' },
      { label: 'Client', value: 'real openai SDK', hot: true },
      { label: 'First call usage', value: '7 + 13 tokens' },
      { label: 'To switch', value: 'base_url, key, model' },
    ],
    view: () => row(
      table({ title: 'what the stand-in does', cols: ['reply'],
        rows: [['greeting'], ['returns policy'], ['tool call get_order'], ['answer from tool result'], ['one-line summary']],
        lead: (i) => ['hello', 'returns question', 'order number', 'tool message', 'summarise request'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_MODEL, 'python', 'model_layer.py'), output(OUT_MODEL, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Prompt',
    title: 'Prompt design: a versioned system prompt with rules and short examples',
    kind: 'Step',
    body: [
      'The <strong>system prompt</strong> gives the bot a name and job, numbered <strong>rules</strong> (stay on topic, use the tool for status, never promise refunds, under 60 words, reply in the customer’s language) and two short <strong>examples</strong> (08 Prompt Engineering).',
      'Treat it as code. A hash of the template is its <strong>version</strong> (4f459465), logged with every request, so any answer can be traced to the exact prompt. Simple automated checks confirmed that the key rules are present. The rendered prompt is about 144 tokens.',
      'Keep this fixed text <strong>first and unchanged</strong> between requests so providers can cache it (08 Context Windows). Any change means a new version and a re-run of the evaluation set.',
    ],
    example: { title: 'Prompt parts', steps: [
      'Role and today’s date',
      'Numbered rules',
      'Tool use instructions',
      'Two or three examples',
    ] },
    note: { title: 'In practice', text: 'Store prompts in the repository next to the code, review changes in pull requests, and run the evaluation set in CI for every change.' },
    plain: [
      { term: 'system prompt', means: 'Standing instructions to the model.', everyday: 'A briefing before a shift.', ai: '144 tokens.' },
      { term: 'prompt version', means: 'An id for the exact prompt text.', everyday: 'A document revision number.', ai: '4f459465.' },
      { term: 'few-shot examples', means: 'Sample exchanges in the prompt.', everyday: 'Showing how it is done.', ai: '2 examples.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Version', value: '4f459465' },
      { label: 'Size', value: 'about 144 tokens' },
      { label: 'Rule checks', value: '4 of 4 present', hot: true },
      { label: 'Cache-friendly', value: 'fixed, first' },
    ],
    view: () => row(
      table({ title: 'rule checks', cols: ['present'],
        rows: [['yes'], ['yes'], ['yes'], ['yes']],
        lead: (i) => ['names the tool', 'no refund promises', 'length limit', 'language rule'][i], rowTone: () => 'keep' }),
      col(codeBox(PY_PROMPT, 'python', 'system_prompt.py'), output(OUT_PROMPT, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Memory',
    title: 'Memory: store the conversation, keep recent turns, summarise older ones',
    kind: 'Step',
    body: [
      'The model forgets everything between calls, so the app sends the history each time. Store messages per session in a database (<strong>SQLite</strong> here; Redis or Postgres in production) and build the context from the system prompt, a <strong>summary</strong> of older turns and the last few messages.',
      'When the context passes a <strong>token budget</strong>, the app asks the model to summarise the older messages and drops them. A 7-message chat at <strong>249 tokens</strong> (budget 220) became 4 recent messages plus a one-line summary, <strong>207 tokens</strong>.',
      'The bot still answered “which order was I asking about?” with order 1042, because the summary kept it. 11 Agent Memory covered longer-term memory across sessions.',
    ],
    example: { title: 'Building context', steps: [
      'System prompt',
      'Summary of older turns',
      'Last N messages',
      'Summarise again when over budget',
    ] },
    note: { title: 'In practice', text: 'Count tokens with the provider’s tokenizer in production; here about 4 characters per token is used because the tokenizer files could not be downloaded.' },
    plain: [
      { term: 'session', means: 'One conversation’s stored messages.', everyday: 'A case file.', ai: 's-1.' },
      { term: 'token budget', means: 'Limit for context size per call.', everyday: 'A page limit.', ai: '220.' },
      { term: 'rolling summary', means: 'Short text replacing old turns.', everyday: 'Minutes of a long meeting.', ai: 'Order 1042.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Before', value: '249 tokens' },
      { label: 'After', value: '207 tokens', hot: true },
      { label: 'Kept', value: '4 messages + summary' },
      { label: 'Old fact recalled', value: 'order 1042' },
    ],
    view: () => row(
      table({ title: 'context for the next call', cols: ['tokens'],
        rows: [['249'], ['207']],
        lead: (i) => ['7 messages', '4 messages + summary'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_MEMORY, 'python', 'memory.py'), output(OUT_MEMORY, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Tools',
    title: 'Tools: the model asks for get_order, the app runs it, the model answers',
    kind: 'Step',
    body: [
      'The bot gets one tool, <strong>get_order</strong>, described with a JSON schema (11 Tool Calling). When a message mentions an order, the model returns a <strong>tool call</strong>; the app runs the function and sends the result back as a tool message; the model answers from it.',
      '“Where is my order 1042?” produced get_order with order_id 1042 and the answer “out for delivery and should arrive on Monday 22 Dec”. “And order 1100?” produced a call too, but the function checks the order belongs to the <strong>logged-in customer</strong>: it returned “not found”, and the model never saw another customer’s data.',
      'A returns question needed no tool. Keep tools few and narrow, validate their arguments, and pass the user from the session, never from the model (17 Prompt Injection Defense).',
    ],
    example: { title: 'Tool round trip', steps: [
      'Send messages + tool schema',
      'Model returns a tool call',
      'App runs it with the session user',
      'Send the result; model answers',
    ] },
    note: { title: 'In practice', text: 'Log every tool call with its arguments and result; most chatbot bugs show up as wrong tool calls, not wrong wording.' },
    plain: [
      { term: 'tool call', means: 'Model asks the app to run a function.', everyday: 'Asking a colleague to check the system.', ai: 'get_order.' },
      { term: 'tool message', means: 'The function result sent back.', everyday: 'The colleague’s answer.', ai: 'JSON.' },
      { term: 'ownership check', means: 'Data must belong to the user.', everyday: 'Showing ID to collect a parcel.', ai: 'Not found.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Order 1042', value: 'tool -> out for delivery' },
      { label: 'Order 1100', value: 'not found (other customer)', hot: true },
      { label: 'Returns question', value: 'no tool needed' },
      { label: 'User from', value: 'session' },
    ],
    view: () => row(
      table({ title: 'three questions', cols: ['tool', 'result'],
        rows: [['get_order 1042', 'out for delivery'], ['get_order 1100', 'not found'], ['none', 'policy answer']],
        lead: (i) => ['order 1042', 'order 1100', 'returns'][i], rowTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_TOOLS, 'python', 'tools.py'), output(OUT_TOOLS, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Streaming API',
    title: 'The chat API: FastAPI streams the answer with server-sent events',
    kind: 'Step',
    body: [
      'Users judge speed by when the <strong>first words</strong> appear. The /chat endpoint runs the tool step first without streaming, then asks the model for the final answer with stream=True and relays each piece to the browser as a <strong>server-sent event</strong> (14 Streaming Responses).',
      'A client using httpx streaming saw the first words after <strong>0.21 s</strong> and the full answer after <strong>0.47 s</strong> (the stand-in waits 0.15 s before its first token and 0.02 s per word). When the stream ends, the full answer is saved to memory.',
      'In the browser, read the stream with fetch and a reader (or EventSource for GET), append text as it arrives, and show a stop button that aborts the request.',
    ],
    example: { title: 'Streaming path', steps: [
      'Rails and tools first',
      'Model call with stream=True',
      'Relay chunks as SSE',
      'Save the full answer at the end',
    ] },
    note: { title: 'In practice', text: 'Turn off proxy buffering for the stream (nginx X-Accel-Buffering: no), send keep-alive comments, and stop the model call when the client disconnects to save tokens.' },
    plain: [
      { term: 'SSE', means: 'Server-sent events over one HTTP response.', everyday: 'A live ticker.', ai: 'data: {...}.' },
      { term: 'time to first token', means: 'Wait before the first words.', everyday: 'Time until the waiter says hello.', ai: '0.21 s.' },
      { term: 'stream=True', means: 'Ask the model for pieces as they come.', everyday: 'Reading over someone’s shoulder.', ai: 'Chunks.' },
    ],
    lines: part(6),
    facts: [
      { label: 'First words', value: '0.21 s', hot: true },
      { label: 'Full answer', value: '0.47 s' },
      { label: 'Messages saved', value: '2' },
      { label: 'Protocol', value: 'server-sent events' },
    ],
    view: () => row(
      table({ title: 'request timeline', cols: ['time'],
        rows: [['0.00 s'], ['0.21 s'], ['0.47 s']],
        lead: (i) => ['request sent', 'first words', 'answer complete'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_STREAM, 'python', 'chat_api.py'), output(OUT_STREAM, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Rails and hand-off',
    title: 'Rails, hand-off to a person, and rate limits around the bot',
    kind: 'Step',
    body: [
      'Around the bot sit the checks from section 17: an <strong>off-topic</strong> rail redirected an election question; asking for a <strong>person</strong> or demanding an immediate refund triggered a <strong>hand-off</strong>; and two frustrated messages in a row (“useless”) also handed the chat to a colleague.',
      'A <strong>rate limit</strong> of 5 messages per minute per customer let the fifth message through at 15 s and blocked the next three, protecting cost and the model quota. After a minute, the refund demand went through to a hand-off.',
      'A good hand-off passes the transcript and summary, so the customer does not repeat themselves, and tells them clearly that a person is joining.',
    ],
    example: { title: 'When to hand off', steps: [
      'Customer asks for a person',
      'Money or account changes',
      'Repeated frustration',
      'Low confidence or failed tool calls',
    ] },
    note: { title: 'In practice', text: 'Track hand-off rate and its reasons. A rising rate shows where the bot falls short; a falling one after a change should be checked against customer satisfaction.' },
    plain: [
      { term: 'hand-off', means: 'Passing the chat to a person.', everyday: 'Transferring a call.', ai: 'With summary.' },
      { term: 'rate limit', means: 'Cap on requests per time.', everyday: 'One per customer at the counter.', ai: '5 a minute.' },
      { term: 'frustration signal', means: 'Signs a user is unhappy.', everyday: 'A raised voice.', ai: '2 strikes.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Election question', value: 'redirected' },
      { label: 'Two “useless”', value: 'hand-off', hot: true },
      { label: 'Rate limited', value: '3 messages' },
      { label: 'Refund now', value: 'hand-off' },
    ],
    view: () => row(
      table({ title: 'routes', cols: ['route'],
        rows: [['bot'], ['redirect'], ['bot'], ['hand-off'], ['limit x3'], ['hand-off']],
        lead: (i) => ['order 1042', 'election', 'useless (1st)', 'useless (2nd)', 'hello spam', 'refund now'][i], rowTone: (i) => (i === 3 || i === 5 ? 'hot' : i === 4 ? 'drop' : '') }),
      col(codeBox(PY_RAILS, 'python', 'rails_handoff.py'), output(OUT_RAILS, { title: 'Output', tone: (i) => (i === 3 || i === 8 ? 'hot' : i >= 5 && i <= 7 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Evaluation',
    title: 'Evaluation: a test set of real phrasings, run end to end before every release',
    kind: 'Step',
    body: [
      'An <strong>evaluation set</strong> lists customer messages with the expected route (bot, redirect, hand-off) and text the reply must contain. Each case runs through the whole pipeline: rails, memory, model and tools.',
      'The bot passed <strong>11 of 12</strong> cases (92%), above the <strong>90% release gate</strong>. The failure was instructive: “salam, where is my parcel 1042?” got a greeting instead of a tool call, because the word was “parcel”, not “order”.',
      'Fix the tool description and prompt, add the case, and re-run. With a real model, run each case several times because answers vary, and use an LLM judge with a rubric for open-ended answers (15 Model Evaluation).',
    ],
    example: { title: 'Evaluation loop', steps: [
      'Collect real customer phrasings',
      'Expected route and key content',
      'Run end to end, gate the release',
      'Add every failure as a case',
    ] },
    note: { title: 'In practice', text: 'Sample real conversations weekly, label a few by hand, and add the hard ones to the set; a test set written only by developers misses how customers really write.' },
    plain: [
      { term: 'evaluation set', means: 'Fixed cases with expected results.', everyday: 'A driving test route.', ai: '12 cases.' },
      { term: 'release gate', means: 'Minimum score to ship.', everyday: 'The pass mark.', ai: '90%.' },
      { term: 'task success', means: 'Share of cases handled right.', everyday: 'Jobs done correctly.', ai: '92%.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Passed', value: '11 of 12 (92%)', hot: true },
      { label: 'Gate', value: '90%, PASS' },
      { label: 'Failure', value: '“parcel” skipped the tool' },
      { label: 'Fix', value: 'tool description + new case' },
    ],
    view: () => row(
      table({ title: 'evaluation', cols: ['result'],
        rows: [['11 of 12'], ['PASS (90% gate)'], ['salam ... parcel 1042']],
        lead: (i) => ['passed', 'release', 'failed case'][i], rowTone: (i) => (i === 2 ? 'drop' : i === 1 ? 'keep' : '') }),
      col(codeBox(PY_EVAL, 'python', 'evaluation.py'), output(OUT_EVAL, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Cost and logs',
    title: 'Observability and cost: one log line per model call, rolled up per conversation',
    kind: 'Step',
    body: [
      'Wrap the model client so <strong>every call</strong> logs prompt and completion tokens, latency, prompt version and whether it was a tool call (15 Observability). Roll the lines up per conversation.',
      'Twenty five-message conversations made <strong>160 model calls</strong>, 8 per conversation, because tool questions need two calls and long chats need a summary. At example prices the cost was <strong>0.00029 per conversation</strong>, well under the 0.002 target.',
      'The system prompt was <strong>83%</strong> of input tokens. With prompt caching at a tenth of the price, input cost would fall by about 75%: the cheapest optimisation is often the prompt you send every time.',
    ],
    example: { title: 'Log per model call', steps: [
      'Tokens in and out',
      'Latency, prompt version',
      'Tool used, route',
      'Trace id per conversation',
    ] },
    note: { title: 'In practice', text: 'Set a budget alert per day and per customer, and watch calls per conversation: a jump usually means a loop or a prompt change that broke tool use.' },
    plain: [
      { term: 'calls per conversation', means: 'Model requests in one chat.', everyday: 'Trips to the kitchen per table.', ai: '8.' },
      { term: 'prompt caching', means: 'Cheaper reuse of a repeated prefix.', everyday: 'A season ticket.', ai: 'About 75% less.' },
      { term: 'cost per conversation', means: 'Total spend divided by chats.', everyday: 'Cost per customer served.', ai: '0.00029.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Model calls', value: '160 (8 per chat)' },
      { label: 'Cost per chat', value: '0.00029', hot: true },
      { label: 'System prompt share', value: '83% of input' },
      { label: 'Caching saving', value: 'about 75% of input cost' },
    ],
    view: () => row(
      table({ title: '20 conversations', cols: ['value'],
        rows: [['160'], ['40'], ['27,620 / 2,920'], ['0.00029']],
        lead: (i) => ['model calls', 'tool calls', 'tokens in / out', 'cost per chat'][i], rowTone: (i) => (i === 3 ? 'keep' : '') }),
      col(codeBox(PY_COST, 'python', 'observability.py'), output(OUT_COST, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Ship and present',
    title: 'Ship it: container, settings, capacity, and how to present the project',
    kind: 'Step',
    body: [
      'Package the API as a <strong>non-root container</strong> (16 Docker) and read settings from the environment: model URL and name, prompt version, token budget, rate limit. The API key comes from a <strong>secret store</strong>, never the image.',
      'Capacity: 300 open chats, each sending 2 messages a minute with 2.5 s replies, means about <strong>25 replies streaming at once</strong>. Two small instances handle that easily; the model provider’s <strong>quota</strong> is the real limit (16 AWS / Azure / GCP).',
      'In a portfolio or interview, tell it as a story: the problem, what you built, the numbers you measured, what failed and how you fixed it, and what you would do next.',
    ],
    example: { title: 'Interview story', steps: [
      'Problem and users',
      'Architecture and key choices',
      'Numbers: success, latency, cost',
      'A failure you found and fixed',
    ] },
    note: { title: 'Interview tip', text: 'Be ready to explain requirements, the provider-neutral model layer, prompt versioning, memory with summaries, tool calls with ownership checks, SSE streaming, rails and hand-off, the evaluation set and gate, cost per conversation, and deployment, with one real failure you fixed.' },
    plain: [
      { term: 'secret store', means: 'Service that holds keys safely.', everyday: 'A safe for keys.', ai: 'API key.' },
      { term: 'capacity planning', means: 'Estimating load to size the system.', everyday: 'Counting chairs before a party.', ai: '25 streams.' },
      { term: 'portfolio story', means: 'Project told as problem to result.', everyday: 'A case study.', ai: '5 points.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Container user', value: 'non-root (1000)' },
      { label: 'Streams at peak', value: 'about 25', hot: true },
      { label: 'Instances', value: '2 small' },
      { label: 'Real limit', value: 'model quota' },
    ],
    view: () => row(
      col(
        table({ title: 'project in numbers', cols: ['value'],
          rows: [['92%'], ['0.21 s'], ['0.00029'], ['8']],
          lead: (i) => ['task success', 'first words', 'cost per chat', 'calls per chat'][i], rowTone: () => '' }),
        callout('Write testable requirements, keep the model swappable, version the prompt, fit memory to a budget, check tools against the session, stream answers, wrap the bot in rails with hand-off, gate releases on an evaluation set, and log cost per call.', 'hot'),
      ),
      col(codeBox(PY_SHIP, 'python', 'deploy.py'), output(OUT_SHIP, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about AI Chatbot',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 4, 5 and 8 come up most: the architecture, memory, tool calls, and how you evaluate a chatbot. Expect a follow-up asking you to whiteboard the request path and say where latency and cost go.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, present a chatbot you built: the problem and users, the architecture, how memory and tools work, the rails and hand-off rules, your evaluation set and gate, the numbers for success, latency and cost, and one failure you found and fixed.' },
    view: () => row(col(...CHAT_QA.slice(0, 5)), col(...CHAT_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is history cost; 2 is window and summary; 3 is streaming time; 4 is monthly cost; 5 is a release gate.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Build this chatbot for a business you know, swap the stand-in for a real model by changing three settings, write 20 test cases from real customer wording, add a React widget that streams from /chat, and record success, first-word time and cost per chat.' },
    lines: part(11),
    view: () => row(
      col(...CHAT_PRACTICE_CARDS),
      col(
        codeBox(CHAT_PY_PRACTICE, 'python', 'practice.py'),
        output(CHAT_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
