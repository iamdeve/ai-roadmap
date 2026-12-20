// 12 · LangGraph: building stateful agents and workflows as graphs.
// StateGraph with a typed state, reducers for parallel updates, conditional
// edges and loops with limits, checkpointers for memory, resuming after a
// crash and time travel, interrupt() for human approval, Send for fan-out,
// streaming modes, handoffs with Command and subgraphs, and retry and cache
// policies. 11 Agent Orchestration explains these ideas in plain Python;
// this lesson shows how LangGraph provides them.
//
// Every output below was printed by Python 3.13 with langgraph 1.3.5 (run,
// not typed). The LangGraph code is real; small Python functions stand in
// for model calls and outside services, and their failure rates and the
// shop data are made up (marked there). Timings come from one run and will
// differ on your machine. Snippets share a session.//
// Added in December 2026 after a gap check: a toolkit step (MessagesState,
// ToolNode, tools_condition) and practice 6 to 8, run with the same versions
// and a scripted fake chat model.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_GRAPH = String.raw`import operator, random, time
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
# 1. A graph: a typed state, nodes that update it, and edges between them
class Order(TypedDict):
    text: str
    item: str
    price: int
    reply: str
def read(s):  return {'item': s['text'].split(' for ')[0].replace('Order ', '')}
def price(s): return {'price': {'lawn suit': 4500, 'desi ghee': 2800}.get(s['item'], 0)}
def reply(s): return {'reply': f"{s['item']}: {s['price']} rupees"}
g = StateGraph(Order)
g.add_node('read', read); g.add_node('price', price); g.add_node('reply', reply)
g.add_edge(START, 'read'); g.add_edge('read', 'price'); g.add_edge('price', 'reply'); g.add_edge('reply', END)
app = g.compile()
print('nodes:', [n for n in app.get_graph().nodes])
print('result:', app.invoke({'text': 'Order lawn suit for Multan'}))
print('a node returns only what it changes:', price({'item': 'desi ghee'}))`;
const OUT_GRAPH = String.raw`nodes: ['__start__', 'read', 'price', 'reply', '__end__']
result: {'text': 'Order lawn suit for Multan', 'item': 'lawn suit', 'price': 4500, 'reply': 'lawn suit: 4500 rupees'}
a node returns only what it changes: {'price': 2800}`;
const PY_REDUCE = String.raw`# 2. Reducers: how updates to the same key combine, above all when branches run in parallel
from langgraph.errors import InvalidUpdateError
def build(state_type):
    b = StateGraph(state_type)
    b.add_node('stock',    lambda s: {'notes': ['in stock: 12']})
    b.add_node('delivery', lambda s: {'notes': ['Multan: 3 days']})
    b.add_node('reviews',  lambda s: {'notes': ['rating 4.6']})
    for n in ('stock', 'delivery', 'reviews'): b.add_edge(START, n); b.add_edge(n, END)
    return b.compile()
class Plain(TypedDict):
    notes: list
class Merged(TypedDict):
    notes: Annotated[list, operator.add]          # the reducer: add the lists together
try: build(Plain).invoke({'notes': []})
except InvalidUpdateError as e: print('no reducer ->', str(e).split('.')[0])
print('with operator.add ->', build(Merged).invoke({'notes': []})['notes'])
from langgraph.graph.message import add_messages             # the reducer MessagesState uses for chat history
from langchain_core.messages import HumanMessage, AIMessage
chat = add_messages([HumanMessage('Hi', id='m1')], [AIMessage('Hello!', id='m2')])
print('add_messages appends:', [m.content for m in chat])
print('same id replaces:', [m.content for m in add_messages(chat, [AIMessage('Hello! How can I help?', id='m2')])])`;
const OUT_REDUCE = String.raw`no reducer -> At key 'notes': Can receive only one value per step
with operator.add -> ['Multan: 3 days', 'rating 4.6', 'in stock: 12']
add_messages appends: ['Hi', 'Hello!']
same id replaces: ['Hi', 'Hello! How can I help?']`;
const PY_LOOP = String.raw`# 3. Conditional edges and loops: a function picks the next node, and a recursion limit stops runaway loops
from langgraph.errors import GraphRecursionError
class Draft(TypedDict):
    text: str
    tries: int
rng = random.Random(3)
def write(s):  return {'text': f"draft {s['tries'] + 1}", 'tries': s['tries'] + 1}
def check(s):  return 'done' if rng.random() < 0.4 else 'rewrite'      # a stand-in reviewer that passes 40% of drafts (made up)
d = StateGraph(Draft)
d.add_node('write', write)
d.add_edge(START, 'write')
d.add_conditional_edges('write', check, {'done': END, 'rewrite': 'write'})
loop = d.compile()
print('one run:', loop.invoke({'text': '', 'tries': 0}))
tries = [loop.invoke({'text': '', 'tries': 0})['tries'] for _ in range(1000)]
print(f'1,000 runs: average {sum(tries) / 1000:.1f} tries, most {max(tries)}')
never = StateGraph(Draft); never.add_node('write', write); never.add_edge(START, 'write')
never.add_conditional_edges('write', lambda s: 'rewrite', {'done': END, 'rewrite': 'write'})
try: never.compile().invoke({'text': '', 'tries': 0}, {'recursion_limit': 10})
except GraphRecursionError as e: print('reviewer never passes ->', type(e).__name__, '| limit 10 steps')
def check_with_cap(s): return 'done' if s['tries'] >= 4 or rng.random() < 0.4 else 'rewrite'
c = StateGraph(Draft); c.add_node('write', write); c.add_edge(START, 'write')
c.add_conditional_edges('write', check_with_cap, {'done': END, 'rewrite': 'write'})
capped = [c.compile().invoke({'text': '', 'tries': 0})['tries'] for _ in range(1000)]
print(f'with a cap of 4 tries in the state: most {max(capped)}, {sum(t == 4 for t in capped) / 10:.1f}% stopped at the cap')`;
const OUT_LOOP = String.raw`one run: {'text': 'draft 1', 'tries': 1}
1,000 runs: average 2.4 tries, most 17
reviewer never passes -> GraphRecursionError | limit 10 steps
with a cap of 4 tries in the state: most 4, 20.7% stopped at the cap`;
const PY_MEMORY = String.raw`# 4. Checkpointers: save the state after every step, per thread, so a conversation remembers
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import MessagesState
def bot(s):                                     # a stand-in chat node: it answers from the messages it can see
    names = [m.content.split('I am ')[1] for m in s['messages'] if m.type == 'human' and 'I am ' in m.content]
    last = s['messages'][-1].content
    return {'messages': [AIMessage(f"Nice to meet you, {names[-1]}." if 'I am ' in last else f"You are {names[-1]}." if names else "I don't know yet.")]}
cb = StateGraph(MessagesState); cb.add_node('bot', bot); cb.add_edge(START, 'bot'); cb.add_edge('bot', END)
saver = InMemorySaver()
chat_app = cb.compile(checkpointer=saver)
thread1 = {'configurable': {'thread_id': 'customer-1'}}
thread2 = {'configurable': {'thread_id': 'customer-2'}}
print('turn 1:', chat_app.invoke({'messages': [HumanMessage('Hi, I am Ayesha')]}, thread1)['messages'][-1].content)
print('turn 2:', chat_app.invoke({'messages': [HumanMessage('Who am I?')]}, thread1)['messages'][-1].content)
print('other thread:', chat_app.invoke({'messages': [HumanMessage('Who am I?')]}, thread2)['messages'][-1].content)
print('messages saved in thread 1:', len(chat_app.get_state(thread1).values['messages']), '| checkpoints:', len(list(chat_app.get_state_history(thread1))))
no_memory = cb.compile()
no_memory.invoke({'messages': [HumanMessage('Hi, I am Ayesha')]})
print('without a checkpointer:', no_memory.invoke({'messages': [HumanMessage('Who am I?')]})['messages'][-1].content)`;
const OUT_MEMORY = String.raw`turn 1: Nice to meet you, Ayesha.
turn 2: You are Ayesha.
other thread: I don't know yet.
messages saved in thread 1: 4 | checkpoints: 6
without a checkpointer: I don't know yet.`;
const PY_RESUME = String.raw`# 5. Resume after a crash, and go back in time to an earlier checkpoint
calls = {'fetch': 0, 'pay': 0}
class Job(TypedDict):
    order: str
    amount: int
    status: str
def fetch(s): calls['fetch'] += 1; time.sleep(0.01); return {'amount': 4500}
def pay(s):
    calls['pay'] += 1
    if calls['pay'] == 1: raise ConnectionError('payment service down')   # the first payment attempt fails (made up)
    return {'status': f"paid {s['amount']} rupees"}
j = StateGraph(Job)
j.add_node('fetch', fetch); j.add_node('pay', pay)
j.add_edge(START, 'fetch'); j.add_edge('fetch', 'pay'); j.add_edge('pay', END)
job = j.compile(checkpointer=InMemorySaver())
cfg = {'configurable': {'thread_id': 'order-A17'}}
try: job.invoke({'order': 'A17', 'amount': 0, 'status': ''}, cfg)
except ConnectionError as e: print('run 1 crashed:', e, '| next step saved:', job.get_state(cfg).next)
print('resume with None:', job.invoke(None, cfg)['status'], '| fetch ran', calls['fetch'], 'time, pay ran', calls['pay'], 'times')
history = list(job.get_state_history(cfg))
print('checkpoints, newest first:', [(h.next or ('END',))[0] for h in history])
before_pay = next(h for h in history if h.next == ('pay',))
fixed = job.update_state(before_pay.config, {'amount': 4000})            # change the past: a discount before paying
print('replay from before pay with amount 4000:', job.invoke(None, fixed)['status'])`;
const OUT_RESUME = String.raw`run 1 crashed: payment service down | next step saved: ('pay',)
resume with None: paid 4500 rupees | fetch ran 1 time, pay ran 2 times
checkpoints, newest first: ['END', 'pay', 'fetch', '__start__']
replay from before pay with amount 4000: paid 4000 rupees`;
const PY_HITL = String.raw`# 6. interrupt(): pause inside a node for a person, then resume with their answer
from langgraph.types import interrupt, Command
class Refund(TypedDict):
    order: str
    amount: int
    result: str
def approve(s):
    answer = interrupt({'question': 'Approve this refund?', 'order': s['order'], 'amount': s['amount']})
    if answer['type'] == 'edit': return {'amount': answer['amount']}
    if answer['type'] == 'reject': return {'result': 'refund rejected'}
    return {}
def refund_node(s): return {'result': s['result'] or f"refunded {s['amount']} rupees for {s['order']}"}
r = StateGraph(Refund)
r.add_node('approve', approve); r.add_node('refund', refund_node)
r.add_edge(START, 'approve'); r.add_edge('approve', 'refund'); r.add_edge('refund', END)
desk = r.compile(checkpointer=InMemorySaver())
for i, decision in enumerate([{'type': 'approve'}, {'type': 'edit', 'amount': 3000}, {'type': 'reject'}]):
    cfg = {'configurable': {'thread_id': f'refund-{i}'}}
    paused = desk.invoke({'order': 'B22', 'amount': 4500, 'result': ''}, cfg)
    if i == 0: print('paused:', paused['__interrupt__'][0].value, '| waiting at:', desk.get_state(cfg).next)
    print(f"{decision['type']:8}->", desk.invoke(Command(resume=decision), cfg)['result'])`;
const OUT_HITL = String.raw`paused: {'question': 'Approve this refund?', 'order': 'B22', 'amount': 4500} | waiting at: ('approve',)
approve -> refunded 4500 rupees for B22
edit    -> refunded 3000 rupees for B22
reject  -> refund rejected`;
const PY_SEND = String.raw`# 7. Send: fan out to as many workers as the data needs, then combine their results
from langgraph.types import Send
class Reviews(TypedDict):
    reviews: list
    scores: Annotated[list, operator.add]
    summary: str
class One(TypedDict):
    review: str
def fan_out(s): return [Send('score', {'review': r}) for r in s['reviews']]   # one worker per review, decided at run time
def score(s):                                                                  # a stand-in scorer: counts good and bad words
    w = s['review'].lower()
    return {'scores': [sum(x in w for x in ('good', 'great', 'fast')) - sum(x in w for x in ('late', 'bad', 'torn'))]}
def combine(s): return {'summary': f"{len(s['scores'])} reviews, {sum(v > 0 for v in s['scores'])} positive, {sum(v < 0 for v in s['scores'])} negative"}
m = StateGraph(Reviews)
m.add_node('score', score); m.add_node('combine', combine)
m.add_conditional_edges(START, fan_out, ['score']); m.add_edge('score', 'combine'); m.add_edge('combine', END)
reviews = ['Great fabric, fast delivery', 'Parcel came late', 'Good stitching', 'Torn on arrival, bad packing', 'Great value', 'Okay']
out = m.compile().invoke({'reviews': reviews, 'scores': [], 'summary': ''})
print('scores:', out['scores'])
print('summary:', out['summary'])
many = m.compile().invoke({'reviews': reviews * 50, 'scores': [], 'summary': ''}, {'max_concurrency': 8})
print('300 reviews, at most 8 at once:', many['summary'])`;
const OUT_SEND = String.raw`scores: [2, -1, 1, -2, 1, 0]
summary: 6 reviews, 3 positive, 2 negative
300 reviews, at most 8 at once: 300 reviews, 150 positive, 100 negative`;
const PY_STREAM = String.raw`# 8. Streaming: see each step as it finishes, or send your own progress messages
from langgraph.config import get_stream_writer
def slow_price(s):
    writer = get_stream_writer()
    for shop in ('Lahore', 'Multan', 'Karachi'): writer(f'checked {shop}')     # custom progress events for the UI
    return {'price': 4500}
sg = StateGraph(Order)
sg.add_node('read', read); sg.add_node('price', slow_price); sg.add_node('reply', reply)
sg.add_edge(START, 'read'); sg.add_edge('read', 'price'); sg.add_edge('price', 'reply'); sg.add_edge('reply', END)
streamer = sg.compile()
start = {'text': 'Order lawn suit for Multan'}
print('updates:', [list(u) for u in streamer.stream(start, stream_mode='updates')])
print('values: ', [len(v) for v in streamer.stream(start, stream_mode='values')], 'keys in the full state after each step')
print('custom: ', list(streamer.stream(start, stream_mode='custom')))
both = list(streamer.stream(start, stream_mode=['updates', 'custom']))
print('two modes at once:', [mode for mode, _ in both])`;
const OUT_STREAM = String.raw`updates: [['read'], ['price'], ['reply']]
values:  [1, 2, 3, 4] keys in the full state after each step
custom:  ['checked Lahore', 'checked Multan', 'checked Karachi']
two modes at once: ['updates', 'custom', 'custom', 'custom', 'updates', 'updates']`;
const PY_HAND = String.raw`# 9. Handoffs and subgraphs: a node can choose the next node with Command, and a compiled graph can be a node
from typing import Literal
class Desk(TypedDict):
    question: str
    answer: str
    path: Annotated[list, operator.add]
def front(s) -> Command[Literal['sales', 'support']]:          # a stand-in router; a model would decide in a real app
    goto = 'support' if any(w in s['question'].lower() for w in ('refund', 'late', 'broken')) else 'sales'
    return Command(goto=goto, update={'path': ['front']})
def sales(s): return {'answer': 'Here is our price list.', 'path': ['sales']}
class Sub(TypedDict):
    question: str
    answer: str
    path: Annotated[list, operator.add]
sub = StateGraph(Sub)                                        # support is a small graph of its own
sub.add_node('lookup', lambda s: {'path': ['support.lookup']})
sub.add_node('respond', lambda s: {'answer': 'Sorry about that, your refund is on its way.', 'path': ['support.respond']})
sub.add_edge(START, 'lookup'); sub.add_edge('lookup', 'respond'); sub.add_edge('respond', END)
h = StateGraph(Desk)
support_graph = sub.compile()
def support(s):                                              # call the subgraph inside a node, passing only what it needs
    o = support_graph.invoke({'question': s['question'], 'answer': '', 'path': []})
    return {'answer': o['answer'], 'path': o['path']}
h.add_node('front', front); h.add_node('sales', sales); h.add_node('support', support)
h.add_edge(START, 'front'); h.add_edge('sales', END); h.add_edge('support', END)
desk_app = h.compile()
for q in ('How much is the lawn suit?', 'My parcel is late, I want a refund'):
    o = desk_app.invoke({'question': q, 'answer': '', 'path': []})
    print(f'{q!r:38} -> {o["path"]} | {o["answer"]}')`;
const OUT_HAND = String.raw`'How much is the lawn suit?'           -> ['front', 'sales'] | Here is our price list.
'My parcel is late, I want a refund'   -> ['front', 'support.lookup', 'support.respond'] | Sorry about that, your refund is on its way.`;
const PY_PROD = String.raw`# 10. Production settings: retry a flaky node, cache a slow one, and test the paths
from langgraph.types import RetryPolicy, CachePolicy
from langgraph.cache.memory import InMemoryCache
rng10 = random.Random(10)
attempts = []
def courier(s):
    attempts.append(1)
    if rng10.random() < 0.5: raise TimeoutError('courier API timed out')    # a stand-in API that fails half the time (made up)
    return {'status': 'booked'}
class Ship(TypedDict):
    city: str
    status: str
    days: int
def eta(s): time.sleep(0.2); return {'days': {'Multan': 3, 'Karachi': 5}.get(s['city'], 6)}   # a slow lookup
def build_ship(retry):
    b = StateGraph(Ship)
    b.add_node('courier', courier, retry_policy=RetryPolicy(max_attempts=4, initial_interval=0.01, jitter=False, retry_on=TimeoutError) if retry else None)
    b.add_node('eta', eta, cache_policy=CachePolicy(ttl=600))
    b.add_edge(START, 'courier'); b.add_edge('courier', 'eta'); b.add_edge('eta', END)
    return b.compile(cache=InMemoryCache())
for retry in (False, True):
    ok, attempts[:] = 0, []
    graph = build_ship(retry)
    for i in range(200):
        try: graph.invoke({'city': 'Multan', 'status': '', 'days': 0}); ok += 1
        except TimeoutError: pass
    print(f"{'retry up to 4 tries' if retry else 'no retry':20}: booked {ok / 2:.1f}% of 200, {len(attempts)} API calls")
e = StateGraph(Ship); e.add_node('eta', eta, cache_policy=CachePolicy(ttl=600)); e.add_edge(START, 'eta'); e.add_edge('eta', END)
eta_app = e.compile(cache=InMemoryCache())
t = time.perf_counter(); eta_app.invoke({'city': 'Karachi', 'status': '', 'days': 0}); first = time.perf_counter() - t
t = time.perf_counter(); eta_app.invoke({'city': 'Karachi', 'status': '', 'days': 0}); second = time.perf_counter() - t
print(f'eta for Karachi: first {first:.2f} s, cached {second:.3f} s')
cases = [('How much is the lawn suit?', ['front', 'sales']), ('Refund please, it arrived broken', ['front', 'support.lookup', 'support.respond'])]
print('path tests:', ['pass' if desk_app.invoke({'question': q, 'answer': '', 'path': []})['path'] == want else 'fail' for q, want in cases])`;
const OUT_PROD = String.raw`no retry            : booked 49.5% of 200, 200 API calls
retry up to 4 tries : booked 92.0% of 200, 370 API calls
eta for Karachi: first 0.20 s, cached 0.001 s
path tests: ['pass', 'pass']`;
const LGR_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. The state starts with notes ['start']. Three parallel nodes each return one note; notes uses operator.add.
notes = ['start'] + ['a'] + ['b'] + ['c']
print(f'P1 notes after the step: {len(notes)} items; without a reducer: an error (one value per step)')

# P2. A reviewer passes a draft 40% of the time. Average tries, and the chance of needing more than 4
p = 0.4
print(f'P2 average tries {1 / p:.1f}; more than 4 tries {(1 - p) ** 4:.1%}')

# P3. A straight graph of 3 nodes saves the input, the start and one checkpoint per node. 5 turns on one thread
per_turn = 1 + 1 + 3
print(f'P3 checkpoints: {per_turn} per turn, {5 * per_turn} after 5 turns')

# P4. Send fans out 300 reviews, 2 s each, at most 8 at once
print(f'P4 at most 8 at once {-(-300 // 8) * 2} s; one at a time {300 * 2} s')

# P5. An API fails 50% of the time; the node retries up to 4 tries
print(f'P5 success {1 - 0.5 ** 4:.2%}; average API calls per job {sum(0.5 ** k for k in range(4)):.3f}')

# P6. a question needs 3 tool rounds; each model call takes 1.5 s and each round's tools run in parallel in 0.4 s. Total time?
print("P6 %.1f s (%d model calls, %d tool rounds)" % (4 * 1.5 + 3 * 0.4, 4, 3))

# P7. recursion_limit is 10 and each agent round is 2 steps (agent, tools). How many tool rounds fit before the limit, with a final answer step?
print("P7", (10 - 1) // 2, "tool rounds")

# P8. messages after 2 tool rounds with 2 calls each: 1 question + rounds x (1 AI + 2 tool) + 1 final answer
print("P8", 1 + 2 * (1 + 2) + 1, "messages")`;
const LGR_OUT_PRACTICE = String.raw`P1 notes after the step: 4 items; without a reducer: an error (one value per step)
P2 average tries 2.5; more than 4 tries 13.0%
P3 checkpoints: 5 per turn, 25 after 5 turns
P4 at most 8 at once 76 s; one at a time 600 s
P5 success 93.75%; average API calls per job 1.875
P6 7.2 s (4 model calls, 3 tool rounds)
P7 4 tool rounds
P8 8 messages`;

// ---------------------------------------------------------------- code panel
// toolkit additions, December 2026 (see the header)
const PY_PREBUILT = String.raw`from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition
@tool
def stock(item: str) -> int:
    """How many of an item are in stock."""
    return {'lawn suit': 3, 'desi ghee': 0}.get(item, 0)
@tool
def delivery_days(city: str) -> int:
    """Delivery time in days to a city."""
    return {'Multan': 2, 'Lahore': 1}.get(city, 5)
model = GenericFakeChatModel(messages=iter([                       # scripted: a real model would choose these calls
    AIMessage(content='', tool_calls=[{'name': 'stock', 'args': {'item': 'lawn suit'}, 'id': 'c1'},
                                      {'name': 'delivery_days', 'args': {'city': 'Multan'}, 'id': 'c2'}]),
    AIMessage(content='Yes: 3 lawn suits in stock, delivery to Multan in 2 days.')]))
def agent(state: MessagesState):
    return {'messages': [model.invoke(state['messages'])]}
g = StateGraph(MessagesState)
g.add_node('agent', agent)
g.add_node('tools', ToolNode([stock, delivery_days]))        # runs every tool call in the last AI message
g.add_edge(START, 'agent')
g.add_conditional_edges('agent', tools_condition)             # tool calls -> 'tools', otherwise -> END
g.add_edge('tools', 'agent')
app = g.compile()
out = app.invoke({'messages': [HumanMessage('Is the lawn suit in stock, and how fast to Multan?')]})
for m in out['messages']:
    print('%-5s %s' % (m.type, m.content if m.content else [(c['name'], c['args']) for c in m.tool_calls]))
print('nodes:', [n for n in app.get_graph().nodes])`;
const OUT_PREBUILT = String.raw`human Is the lawn suit in stock, and how fast to Multan?
ai    [('stock', {'item': 'lawn suit'}), ('delivery_days', {'city': 'Multan'})]
tool  3
tool  2
ai    Yes: 3 lawn suits in stock, delivery to Multan in 2 days.
nodes: ['__start__', 'agent', 'tools', '__end__']`;

const PARTS = [
  ['a graph', PY_GRAPH],
  ['reducers', PY_REDUCE],
  ['routing and loops', PY_LOOP],
  ['checkpointers', PY_MEMORY],
  ['resume and time travel', PY_RESUME],
  ['human in the loop', PY_HITL],
  ['Send and fan-out', PY_SEND],
  ['streaming', PY_STREAM],
  ['handoffs and subgraphs', PY_HAND],
  ['retry, cache and path tests', PY_PROD],
  ['the prebuilt tool loop', PY_PREBUILT],
  ['practice: solutions', LGR_PY_PRACTICE],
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

const LGR_QA = [
  card('1. What is LangGraph, and how is it different from LangChain?', 'LangGraph is a library for building stateful agents and workflows as graphs: nodes are functions, edges say what runs next, and a typed state is passed between them. LangChain gives the building blocks (models, prompts, tools, retrievers); LangGraph gives the control flow, persistence, pauses and streaming. LangChain’s create_agent is itself built on LangGraph. Use LangGraph when you need custom control over the steps.'),
  card('2. What is the state, and what are reducers?', 'The state is a typed dictionary (TypedDict, dataclass or Pydantic) that every node reads; a node returns only the keys it changes. A reducer decides how an update combines with the old value. Without one, three parallel nodes writing the same key raised InvalidUpdateError; with operator.add their notes were joined (step 2). MessagesState uses add_messages, which appends and replaces a message with the same id.'),
  card('3. How do you route and loop, and how do you stop runaway loops?', 'add_conditional_edges calls a function on the state that returns the next node, which may be an earlier node, making a loop. LangGraph stops a run that passes its recursion limit with GraphRecursionError, but the default is very high in recent versions (10,007 steps in langgraph 1.3; older tutorials say 25), so set your own in the config. Better still: keep a counter in the state and route to the end at a cap. With a reviewer that passed 40% of drafts, runs averaged 2.4 tries but one took 17; a cap of 4 kept the most at 4 (step 3).'),
  card('4. What is a checkpointer, and what does it give you?', 'It saves the state after every step under a thread id. That gives memory between turns (the bot remembered the name in thread 1 but not in thread 2), resuming after a crash, pausing for people and time travel (steps 4 and 5). InMemorySaver is for tests; use a database checkpointer such as Postgres, SQLite or Redis in production.'),
  card('5. A run crashed halfway. What happens with LangGraph?', 'With a checkpointer the last good state is saved, and get_state shows the next node. Invoking again with None and the same thread id resumes from there: in step 5 fetch ran once and only pay ran again. Make side effects such as payments idempotent, because a node that crashed after paying will run again.'),
  card('6. What is time travel?', 'get_state_history lists every checkpoint of a thread. You can resume from an earlier one, or change its state with update_state and run forward from there. In step 5 we went back to just before payment, changed the amount to 4000 and replayed. It is useful for debugging, trying a different decision, and fixing a bad step without starting over.'),
  card('7. How do you add a human approval step?', 'Call interrupt() inside a node with what the person should see. The run stops, its state is saved, and the caller gets the interrupt value. Resume with Command(resume=answer) and the same thread id; interrupt() returns the answer. Step 6 handled approve, edit (3000 instead of 4500) and reject. The node restarts from its beginning on resume, so put side effects after the interrupt or in a later node.'),
  card('8. What is Send, and when do you use it?', 'Send creates one task per item at run time, so you can fan out over a list whose length you only know when the run starts (map-reduce). Each task gets its own small input, and a reducer collects the results. Step 7 scored 6 reviews in parallel and combined them; max_concurrency caps how many run at once.'),
  card('9. How do you build multi-agent systems with LangGraph?', 'Each agent can be a node or a subgraph. A node can return Command(goto=..., update=...) to hand off to another node, and a compiled graph can be called inside a node, passing only the keys it needs. In step 9 a front desk sent price questions to sales and refund questions to a support subgraph. Keep the shared state small and clear.'),
  card('10. What do you set before running a graph in production?', 'A database checkpointer; a retry policy on flaky nodes (step 10: 49.5% booked without retries, 92.0% with up to 4 tries, at the cost of more API calls); a cache policy on slow, repeatable nodes (0.20 s, then 0.001 s); recursion limits; streaming for the UI (updates, values, messages or custom events, step 8); tracing; and path tests with stand-in nodes or models.'),
  card('11. How do you build a tool-calling agent in LangGraph by hand?', 'A MessagesState graph with an agent node that calls the model, a ToolNode that runs the requested tools, tools_condition to route to tools or END, and an edge from tools back to the agent. It is what create_agent builds; write it yourself to add approval or checking nodes (step 11).'),
  card('12. How do you stop an agent looping on tools?', 'Set recursion_limit on the run, cap tool calls with middleware or a counter in state, give tools clear descriptions, and return useful error text from tools so the model can recover instead of retrying blindly (step 11, practice 7).'),
];

const LGR_PRACTICE_CARDS = [
  card('P1. Reducers', 'The state starts with notes = [start]. Three parallel nodes each return one note, and notes uses operator.add. How many notes are there after the step, and what happens without a reducer?'),
  card('P2. Loops', 'A reviewer passes a draft 40% of the time, independently. What is the average number of tries, and the chance of needing more than 4?'),
  card('P3. Checkpoints', 'A straight graph of 3 nodes saves one checkpoint for the input, one for the start and one per node. How many checkpoints does a thread have after 5 turns?'),
  card('P4. Send', 'Send fans out 300 reviews that take 2 s each. How long with at most 8 at once, and one at a time?'),
  card('P5. Retries', 'An API fails 50% of the time, independently. The node retries up to 4 tries in all. What is the chance of success, and the average number of API calls per job?'),
  card('P6. Agent latency', 'A question needs 3 tool rounds. Each model call takes 1.5 s and each round’s tools run in parallel in 0.4 s. How long does the answer take?'),
  card('P7. Recursion limit', 'recursion_limit is 10 and each round uses 2 steps (agent, tools), plus 1 final agent step. How many tool rounds fit?'),
  card('P8. Count messages', 'Two tool rounds with 2 tool calls each. How many messages does the state hold at the end?'),
  card('Say it out loud', 'In one minute: “Our chatbot forgets things, crashes halfway through orders and needs a manager to approve refunds. How would you build it with LangGraph?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '12-langgraph',
  code,
  factsTitle: 'LangGraph',
  factsFoot: 'LangGraph runs a typed state through a graph of nodes. Reducers merge parallel updates, conditional edges route and loop, a checkpointer saves every step for memory, resuming and time travel, interrupt() pauses for people, Send fans out, streaming shows progress, Command hands off between agents, and retry and cache policies make nodes production-ready.',
  steps: [
  {
    label: 'StateGraph',
    title: 'A graph: a typed state, nodes that update it, and edges between them',
    kind: 'Concept',
    body: [
      '<strong>LangGraph</strong> builds agents and workflows as graphs. You declare a <strong>state</strong> type (here a TypedDict with text, item, price and reply), add <strong>nodes</strong> (plain functions that take the state) and <strong>edges</strong> from START to END, then <strong>compile</strong>.',
      'A node returns <strong>only the keys it changes</strong>: the price node returned just the price. LangGraph merges that into the state and runs the next node. Our order “lawn suit for Multan” went through read, price and reply and came out as “lawn suit: 4500 rupees”.',
      'The compiled graph is a LangChain <strong>Runnable</strong>, so it has invoke, batch and stream. LangChain’s create_agent is built on it; use LangGraph directly when you need your own control flow.',
    ],
    example: { title: 'Building a graph', steps: [
      'StateGraph(Order)',
      'add_node for each step',
      'add_edge from START, between nodes, to END',
      'compile(), then invoke',
    ] },
    note: { title: 'In practice', text: 'The state can be a TypedDict, a dataclass or a Pydantic model. Keep it small and serialisable, because a checkpointer saves it after every step.' },
    plain: [
      { term: 'state', means: 'The data a run carries between nodes.', everyday: 'A file passed desk to desk.', ai: 'TypedDict.' },
      { term: 'node', means: 'A function that reads the state and returns updates.', everyday: 'One desk in an office.', ai: 'add_node.' },
      { term: 'compile', means: 'Check the graph and make it runnable.', everyday: 'Signing off a floor plan.', ai: 'StateGraph.compile().' },
    ],
    lines: part(1),
    facts: [
      { label: 'Nodes', value: '3 + START, END' },
      { label: 'Item', value: 'lawn suit' },
      { label: 'Price', value: '4500 rupees' },
      { label: 'Node returns', value: 'only changes', hot: true },
    ],
    view: () => row(
      table({ title: 'what each node added', cols: ['update'],
        rows: [['item: lawn suit'], ['price: 4500'], ['reply: lawn suit: 4500 rupees']], lead: (i) => ['read', 'price', 'reply'][i] }),
      col(codeBox(PY_GRAPH, 'python', 'graph.py'), output(OUT_GRAPH, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Reducers',
    title: 'Reducers: how updates to the same key combine, above all when branches run in parallel',
    kind: 'Step',
    body: [
      'Edges from START to three nodes make them run in parallel in one step. All three wrote to <strong>notes</strong>. With a plain list, LangGraph refused: <strong>InvalidUpdateError</strong>, “Can receive only one value per step”.',
      'A <strong>reducer</strong> says how to combine updates. Declaring notes as <strong>Annotated[list, operator.add]</strong> joined all three: stock, delivery and rating notes.',
      'For chat, <strong>MessagesState</strong> uses the <strong>add_messages</strong> reducer. It appends new messages, and a message with an id already in the list <strong>replaces</strong> it, which is how you edit or update a message.',
    ],
    example: { title: 'Choosing a reducer', steps: [
      'No reducer: the new value replaces the old',
      'operator.add: lists are joined',
      'add_messages: append, or replace by id',
      'Your own function: any rule you need',
    ] },
    note: { title: 'In practice', text: 'Decide a reducer for every key that parallel branches write. Order inside a joined list is not guaranteed between parallel branches, so do not rely on it.' },
    plain: [
      { term: 'reducer', means: 'A rule for combining two values of a key.', everyday: 'Adding two shopping lists together.', ai: 'Annotated[list, operator.add].' },
      { term: 'super-step', means: 'One round in which ready nodes run together.', everyday: 'One shift at a factory.', ai: 'Parallel branch step.' },
      { term: 'MessagesState', means: 'A ready state with a messages list.', everyday: 'A chat thread.', ai: 'add_messages.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Parallel nodes', value: '3' },
      { label: 'No reducer', value: 'InvalidUpdateError', hot: true },
      { label: 'operator.add', value: '3 notes kept' },
      { label: 'Same message id', value: 'replaced' },
    ],
    view: () => row(
      table({ title: 'three branches write notes', cols: ['result'],
        rows: [['error: one value per step'], ['all 3 notes'], ['append, or replace by id']], lead: (i) => ['plain list', 'operator.add', 'add_messages'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_REDUCE, 'python', 'reducers.py'), output(OUT_REDUCE, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Routing and loops',
    title: 'Conditional edges and loops: a function picks the next node, and limits stop runaway loops',
    kind: 'Step',
    body: [
      '<strong>add_conditional_edges</strong> calls a function on the state and goes to the node it names. Pointing back to an earlier node makes a <strong>loop</strong>. Our writer looped until a stand-in reviewer, which passed 40% of drafts, said done.',
      'Over 1,000 runs that averaged <strong>2.4 tries</strong>, but one run took <strong>17</strong>. A reviewer that never passes would run for ever. LangGraph stops a run past its <strong>recursion limit</strong> with GraphRecursionError; we set 10 steps.',
      'The default limit is very high in recent versions (10,007 steps in langgraph 1.3), so set your own. Better still, count tries in the state and route to the end at a cap: with a cap of 4, no run went past 4 tries, and <strong>20.7%</strong> stopped at the cap.',
    ],
    example: { title: 'A safe loop', steps: [
      'Keep a tries counter in the state',
      'Route to the end when it reaches the cap',
      'Set recursion_limit in the config as a backstop',
      'Send capped runs to a person',
    ] },
    note: { title: 'In practice', text: 'Older tutorials say the default recursion limit is 25; check the version you use. A run that hits the cap is a signal: log it and look at why the check keeps failing.' },
    plain: [
      { term: 'conditional edge', means: 'A rule choosing the next node.', everyday: 'A junction with signs.', ai: 'add_conditional_edges.' },
      { term: 'loop', means: 'An edge back to an earlier node.', everyday: 'Sending a draft back for changes.', ai: 'Cycle.' },
      { term: 'recursion limit', means: 'The most steps a run may take.', everyday: 'A maximum number of tries.', ai: 'GraphRecursionError.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Average tries', value: '2.4' },
      { label: 'Longest run', value: '17 tries', hot: true },
      { label: 'Never passes', value: 'GraphRecursionError' },
      { label: 'Cap of 4', value: '20.7% capped' },
    ],
    view: () => row(
      table({ title: '1,000 runs, reviewer passes 40%', cols: ['most tries'],
        rows: [['17'], ['stopped at 10 steps'], ['4']], lead: (i) => ['no cap', 'recursion limit', 'cap of 4 in the state'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_LOOP, 'python', 'routing.py'), output(OUT_LOOP, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 2 ? 'drop' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Checkpointers',
    title: 'Checkpointers: save the state after every step, per thread, so a conversation remembers',
    kind: 'Step',
    body: [
      'Compile with a <strong>checkpointer</strong> and LangGraph saves the state after every step. Each conversation gets a <strong>thread_id</strong> in the config, and its saved state is loaded at the start of the next call.',
      'In thread 1 the user said “Hi, I am Ayesha”, and on the next turn the bot answered “You are Ayesha.” In thread 2 the same question got “I don’t know yet.” Thread 1 held <strong>4 messages</strong> and <strong>6 checkpoints</strong> after two turns.',
      'Without a checkpointer, each invoke starts empty, so the bot forgot at once. This is <strong>short-term memory</strong>; a <strong>store</strong> keeps long-term memory across threads (11 Agent Memory).',
    ],
    example: { title: 'Adding memory', steps: [
      'checkpointer = a saver (Postgres in production)',
      'compile(checkpointer=checkpointer)',
      'config: thread_id per conversation',
      'get_state(config) shows what is saved',
    ] },
    note: { title: 'In practice', text: 'InMemorySaver is for tests and loses everything on restart. Use PostgresSaver, SqliteSaver or a Redis saver, and trim or summarise long histories so each turn does not send everything to the model.' },
    plain: [
      { term: 'checkpointer', means: 'Saves the state after each step.', everyday: 'Autosave in a game.', ai: 'InMemorySaver, PostgresSaver.' },
      { term: 'thread', means: 'One conversation’s saved history.', everyday: 'One WhatsApp chat.', ai: 'thread_id.' },
      { term: 'checkpoint', means: 'One saved copy of the state.', everyday: 'One save slot.', ai: 'StateSnapshot.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Thread 1, turn 2', value: 'You are Ayesha', hot: true },
      { label: 'Thread 2', value: 'I don’t know yet' },
      { label: 'Messages saved', value: '4' },
      { label: 'Checkpoints', value: '6' },
    ],
    view: () => row(
      table({ title: '“Who am I?” after “Hi, I am Ayesha”', cols: ['answer'],
        rows: [['You are Ayesha.'], ['I don’t know yet.'], ['I don’t know yet.']], lead: (i) => ['same thread', 'another thread', 'no checkpointer'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_MEMORY, 'python', 'checkpointer.py'), output(OUT_MEMORY, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 || i === 4 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Resume and time travel',
    title: 'Resume after a crash, and go back in time to an earlier checkpoint',
    kind: 'Step',
    body: [
      'Our job fetched an order, then the payment service failed. Because fetch’s result was saved, <strong>get_state</strong> showed the next step as <strong>pay</strong>. Invoking again with <strong>None</strong> and the same thread id resumed there: fetch ran <strong>once</strong>, and only pay ran again.',
      '<strong>get_state_history</strong> lists every checkpoint, newest first: END, pay, fetch, start. That is the run’s full record, useful for debugging.',
      '<strong>Time travel</strong>: take the checkpoint before pay, change the amount to 4000 with <strong>update_state</strong>, and run forward from there. The replay paid 4000 rupees without fetching again.',
    ],
    example: { title: 'After a crash', steps: [
      'get_state(config).next shows where it stopped',
      'invoke(None, config) resumes',
      'Finished steps are not run again',
      'Make the failed step safe to repeat',
    ] },
    note: { title: 'In practice', text: 'A node that crashed after its side effect (say, after paying) runs again on resume, so use idempotency keys (11 Agent Orchestration). Time travel is also how you test “what if the model had chosen differently here”.' },
    plain: [
      { term: 'resume', means: 'Continue a run from its last checkpoint.', everyday: 'Loading a save after a crash.', ai: 'invoke(None, config).' },
      { term: 'time travel', means: 'Running again from an earlier checkpoint.', everyday: 'Loading an older save.', ai: 'get_state_history.' },
      { term: 'update_state', means: 'Changing a saved state.', everyday: 'Correcting a form before resubmitting.', ai: 'Fork a run.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Run 1', value: 'crashed at pay' },
      { label: 'fetch ran', value: '1 time', hot: true },
      { label: 'Checkpoints', value: '4' },
      { label: 'Replay with 4000', value: 'paid 4000' },
    ],
    view: () => row(
      table({ title: 'checkpoints, newest first', cols: ['next step'],
        rows: [['none, finished'], ['pay'], ['fetch'], ['start']], lead: (i) => ['after pay', 'after fetch', 'after start', 'input'][i], rowTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_RESUME, 'python', 'resume.py'), output(OUT_RESUME, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Human in the loop',
    title: 'interrupt(): pause inside a node for a person, then resume with their answer',
    kind: 'Step',
    body: [
      'Calling <strong>interrupt()</strong> inside a node stops the run and saves it. The caller gets the value you passed, here the question, the order B22 and the amount 4500, and get_state shows the run waiting at <strong>approve</strong>.',
      'Resume with <strong>Command(resume=answer)</strong> and the same thread id. interrupt() then returns the answer. We tried three: <strong>approve</strong> refunded 4500, <strong>edit</strong> refunded 3000, and <strong>reject</strong> refunded nothing.',
      'On resume the node runs again <strong>from its start</strong>, so anything before interrupt() runs twice. Put side effects after the interrupt or in the next node.',
    ],
    example: { title: 'An approval flow', steps: [
      'Node calls interrupt with what to review',
      'Your app shows it to a manager',
      'Manager approves, edits or rejects',
      'invoke(Command(resume=...)) continues',
    ] },
    note: { title: 'In practice', text: 'A paused run waits in the checkpointer, so with a database it can resume hours later from another server. LangChain’s HumanInTheLoopMiddleware is built on this.' },
    plain: [
      { term: 'interrupt', means: 'Pause a run to wait for a person.', everyday: 'Waiting for a manager to sign.', ai: 'interrupt().' },
      { term: 'Command', means: 'A message to the graph: resume, go to, update.', everyday: 'An instruction slip.', ai: 'Command(resume=...).' },
      { term: 'human in the loop', means: 'A person approves or edits a step.', everyday: 'A second signature.', ai: 'HITL.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Waiting at', value: 'approve' },
      { label: 'approve', value: 'refunded 4500' },
      { label: 'edit', value: 'refunded 3000', hot: true },
      { label: 'reject', value: 'nothing paid' },
    ],
    view: () => row(
      table({ title: 'refund of 4500 for B22', cols: ['result'],
        rows: [['refunded 4500'], ['refunded 3000'], ['refund rejected']], lead: (i) => ['approve', 'edit to 3000', 'reject'][i], rowTone: (i) => (i === 2 ? 'drop' : i === 1 ? 'hot' : 'keep') }),
      col(codeBox(PY_HITL, 'python', 'interrupt.py'), output(OUT_HITL, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 3 ? 'drop' : 'keep') })),
    ),
  },
  {
    label: 'Send',
    title: 'Send: fan out to as many workers as the data needs, then combine their results',
    kind: 'Step',
    body: [
      'Plain edges are fixed when you build the graph. When you only know the number of items at run time, return a list of <strong>Send</strong> objects from a conditional edge: one task per item, each with its own small input.',
      'We sent each of 6 reviews to a score node in parallel. A reducer collected the scores, and combine summarised them: <strong>3 positive, 2 negative</strong>. This is <strong>map-reduce</strong>.',
      'The same graph handled <strong>300 reviews</strong> with <strong>max_concurrency</strong> set to 8, so no more than 8 ran at once. Cap concurrency to stay under rate limits.',
    ],
    example: { title: 'Map-reduce', steps: [
      'Conditional edge returns Send per item',
      'Workers run in parallel',
      'A reducer collects results',
      'A final node combines them',
    ] },
    note: { title: 'In practice', text: 'Common uses: summarising many documents, checking many products, or running sub-agents on parts of a task (11 Multi-Agent Systems). Keep each worker’s input small; it does not need the whole state.' },
    plain: [
      { term: 'Send', means: 'Start one task with its own input.', everyday: 'Handing each worker one parcel.', ai: 'Dynamic fan-out.' },
      { term: 'map-reduce', means: 'Split work, do it in parallel, combine.', everyday: 'Many cooks, one plate.', ai: 'Send + reducer.' },
      { term: 'max_concurrency', means: 'The most tasks running at once.', everyday: 'Number of open counters.', ai: 'Config setting.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Reviews', value: '6' },
      { label: 'Positive', value: '3' },
      { label: 'Negative', value: '2' },
      { label: 'At most at once', value: '8', hot: true },
    ],
    view: () => row(
      table({ title: 'one score task per review', cols: ['score'],
        rows: [['2'], ['-1'], ['1'], ['-2'], ['1'], ['0']], lead: (i) => ['Great fabric, fast delivery', 'Parcel came late', 'Good stitching', 'Torn on arrival, bad packing', 'Great value', 'Okay'][i], rowTone: (i) => ([1, 3].includes(i) ? 'drop' : i === 5 ? '' : 'keep') }),
      col(codeBox(PY_SEND, 'python', 'send.py'), output(OUT_SEND, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Streaming',
    title: 'Streaming: see each step as it finishes, or send your own progress messages',
    kind: 'Step',
    body: [
      '<strong>stream</strong> runs the graph and yields as it goes. <strong>updates</strong> yields what each node changed: read, then price, then reply. <strong>values</strong> yields the full state after each step; ours grew from 1 to 4 keys.',
      '<strong>custom</strong> yields your own events. Inside a node, <strong>get_stream_writer()</strong> sent “checked Lahore”, “checked Multan” and “checked Karachi” while the price was being found, ready for a progress bar.',
      'You can ask for several modes at once and get (mode, data) pairs. <strong>messages</strong> mode streams the model’s tokens from inside nodes, which is what a chat UI shows as typing.',
    ],
    example: { title: 'Which mode', steps: [
      'updates: which step just finished',
      'values: the whole state, for debugging',
      'messages: model tokens for chat',
      'custom: your own progress events',
    ] },
    note: { title: 'In practice', text: 'Long agent runs feel broken without progress. Stream updates or custom events to the browser over server-sent events or a WebSocket; your Express or Next.js backend can relay them.' },
    plain: [
      { term: 'stream', means: 'Get results piece by piece.', everyday: 'A live score instead of the final result.', ai: 'graph.stream().' },
      { term: 'stream mode', means: 'What each piece contains.', everyday: 'Highlights or the full match.', ai: 'updates, values, messages, custom.' },
      { term: 'stream writer', means: 'Sends your own events from a node.', everyday: 'A courier’s tracking updates.', ai: 'get_stream_writer().' },
    ],
    lines: part(8),
    facts: [
      { label: 'updates', value: '3 events' },
      { label: 'values', value: '4 snapshots' },
      { label: 'custom', value: '3 progress events', hot: true },
      { label: 'Two modes', value: '6 events' },
    ],
    view: () => row(
      table({ title: 'one run, four ways to watch it', cols: ['events'],
        rows: [['3: read, price, reply'], ['4 full states'], ['3 progress messages'], ['6 pairs']], lead: (i) => ['updates', 'values', 'custom', 'updates and custom'][i], rowTone: (i) => (i === 2 ? 'hot' : '') }),
      col(codeBox(PY_STREAM, 'python', 'streaming.py'), output(OUT_STREAM, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Handoffs and subgraphs',
    title: 'Handoffs and subgraphs: a node can choose the next node with Command, and a graph can run inside a node',
    kind: 'Step',
    body: [
      'A node can return <strong>Command(goto=..., update=...)</strong> to change the state and pick the next node in one go. Our front desk, a stand-in for a model, sent price questions to <strong>sales</strong> and refund or late-parcel questions to <strong>support</strong>.',
      'Support is a <strong>subgraph</strong>: a small graph of its own with lookup and respond. We call it inside a node and pass only the question, so its working data stays separate. The refund question’s path was front, support.lookup, support.respond.',
      'This is how multi-agent systems are built in LangGraph: each agent is a node or subgraph, and handoffs are Commands. A compiled graph can also be added directly as a node when it shares keys with the parent.',
    ],
    example: { title: 'The desk', steps: [
      'front: reads the question',
      'Command(goto=sales) for prices',
      'Command(goto=support) for problems',
      'support subgraph: lookup, then respond',
    ] },
    note: { title: 'In practice', text: 'Shared keys with a reducer get both the parent’s and the subgraph’s values, which can duplicate entries. Passing only what the subgraph needs, as here, avoids that and keeps each agent’s state small.' },
    plain: [
      { term: 'handoff', means: 'One agent passing the task to another.', everyday: 'Reception sending you to billing.', ai: 'Command(goto=...).' },
      { term: 'subgraph', means: 'A graph used as one step of another.', everyday: 'A department inside a company.', ai: 'Compiled graph in a node.' },
      { term: 'router', means: 'The step that picks where to go.', everyday: 'A receptionist.', ai: 'Supervisor agent.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Price question', value: 'sales' },
      { label: 'Refund question', value: 'support', hot: true },
      { label: 'Subgraph steps', value: 'lookup, respond' },
      { label: 'Handoff', value: 'Command(goto)' },
    ],
    view: () => row(
      table({ title: 'where each question went', cols: ['path'],
        rows: [['front, sales'], ['front, support.lookup, support.respond']], lead: (i) => ['How much is the lawn suit?', 'My parcel is late, I want a refund'][i], rowTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_HAND, 'python', 'handoffs.py'), output(OUT_HAND, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : 'keep') })),
    ),
  },
  {
    label: 'Production settings',
    title: 'Production settings: retry a flaky node, cache a slow one, and test the paths',
    kind: 'Step',
    body: [
      'A <strong>RetryPolicy</strong> on a node retries it on the errors you name. With a stand-in courier API failing half the time, 200 orders without retries booked <strong>49.5%</strong>; with up to 4 tries, <strong>92.0%</strong>, using 370 API calls instead of 200.',
      'A <strong>CachePolicy</strong> saves a node’s result by its input for a time. The slow delivery-time lookup took <strong>0.20 s</strong> for Karachi the first time and <strong>0.001 s</strong> the second.',
      'Finally, <strong>test the paths</strong>: with stand-in nodes or a scripted model, check that each kind of input takes the route you expect. Both routing tests passed. Run them on every change to the graph.',
    ],
    example: { title: 'Before going live', steps: [
      'A database checkpointer',
      'Retry policies on flaky nodes, cache on slow ones',
      'Recursion limits and caps in the state',
      'Tracing, streaming and path tests',
    ] },
    note: { title: 'Interview tip', text: 'Tie it together: typed state with reducers, conditional edges with caps, a checkpointer for memory, resuming and time travel, interrupt() for approval, Send for fan-out, streaming, Command for handoffs, and retry and cache policies. RetryPolicy adds up to a second of random wait by default (jitter); set it to suit your service.' },
    plain: [
      { term: 'retry policy', means: 'Rules for trying a node again.', everyday: 'Redial up to three times.', ai: 'RetryPolicy.' },
      { term: 'cache policy', means: 'Reuse a node’s result for the same input.', everyday: 'Writing down an answer you looked up.', ai: 'CachePolicy(ttl).' },
      { term: 'path test', means: 'Checking which nodes a run went through.', everyday: 'Checking a parcel’s route.', ai: 'Trajectory test.' },
    ],
    lines: part(10),
    facts: [
      { label: 'No retry', value: '49.5% booked' },
      { label: 'Up to 4 tries', value: '92.0% booked', hot: true },
      { label: 'Cached lookup', value: '0.20 s to 0.001 s' },
      { label: 'Path tests', value: '2 of 2 pass' },
    ],
    view: () => row(
      col(
        table({ title: '200 orders, API fails half the time', cols: ['booked', 'API calls'],
          rows: [['49.5%', '200'], ['92.0%', '370']], lead: (i) => ['no retry', 'up to 4 tries'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
        callout('Type the state and add reducers, route with conditional edges and caps, save every step with a database checkpointer, pause with interrupt(), fan out with Send, stream progress, hand off with Command, and add retry and cache policies and path tests.', 'hot'),
      ),
      col(codeBox(PY_PROD, 'python', 'production.py'), output(OUT_PROD, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : i === 2 ? 'hot' : 'keep') })),
    ),
  },
  {
    label: 'Prebuilt tools',
    title: 'The prebuilt agent loop: MessagesState, ToolNode and tools_condition',
    kind: 'Toolkit',
    body: [
      'Most agent graphs share one shape, so LangGraph ships the parts. <code>MessagesState</code> is a state with a messages list that appends; <code>ToolNode([stock, delivery_days])</code> runs every tool call in the last AI message, in parallel, and returns one tool message per call; <code>tools_condition</code> routes to the tools node if the AI asked for tools and to END if it answered.',
      'Wired as agent → tools → agent, the run went: the question, an AI message asking for stock(lawn suit) and delivery_days(Multan), two tool results (3 and 2), and the final answer. The graph has 4 nodes including start and end. The model here is scripted; a real chat model with bind_tools chooses the calls.',
      'This is the loop that LangChain’s <code>create_agent</code> builds for you (12 LangChain). Build it yourself when you need extra nodes, such as an approval step before refunds (interrupt, step 6) or a check on tool results before the model sees them.',
    ],
    example: { title: 'One agent round', steps: [
      'agent: the model reads the messages, asks for tools.',
      'tools_condition: tool calls present → go to tools.',
      'tools: ToolNode runs each call, adds tool messages.',
      'Back to agent; no tool calls → END.',
    ] },
    note: { title: 'Watch out', text: 'Set a recursion_limit (practice 7) so a model that keeps calling tools cannot loop forever, and give tools clear docstrings and argument types, because the model chooses calls from them (11 Tool Calling).' },
    plain: [
      { term: 'MessagesState', means: 'A ready-made state holding a growing list of messages.', everyday: 'A chat transcript that only gets longer.', ai: 'Chat agents.' },
      { term: 'ToolNode', means: 'A node that executes the tool calls in the last AI message.', everyday: 'An assistant who runs every errand on the list.', ai: 'Parallel tools.' },
      { term: 'tools_condition', means: 'A router: tools if the AI asked for them, otherwise end.', everyday: 'A receptionist sending you on or home.', ai: 'The agent loop.' },
    ],
    lines: part(11),
    facts: [
      { label: 'Tool calls in one message', value: '2' },
      { label: 'Tool results', value: '3 and 2' },
      { label: 'Messages', value: '5', hot: true },
      { label: 'Nodes', value: 'agent, tools (+ start, end)' },
    ],
    view: () => row(
      table({ title: 'messages in order', cols: ['content'], lead: (i) => ['human', 'ai', 'tool', 'tool', 'ai'][i],
        rows: [['the question'], ['call stock, delivery_days'], ['3'], ['2'], ['final answer']], rowTone: (i) => (i === 1 ? 'hot' : i === 4 ? 'keep' : '') }),
      col(codeBox(PY_PREBUILT, 'python', 'tool_loop.py'), output(OUT_PREBUILT, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Twelve questions interviewers ask about LangGraph',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 4, 5 and 7 come up most: reducers, checkpointers, resuming after a crash and interrupt() for approval. Be ready to say when you would use LangGraph directly instead of create_agent.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe one agent you would build with it: the state and its reducers, the nodes and routes, which checkpointer, where people approve, how you fan out, what you stream to the UI, and the retry, cache and test settings.' },
    view: () => row(col(...LGR_QA.slice(0, 6)), col(...LGR_QA.slice(6))),
  },
  {
    label: 'Practice',
    title: 'Eight exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 12 of the code panel), which need no imports.',
      'Exercise 1 is reducers; 2 is loops; 3 is checkpoints; 4 is Send; 5 is retries; 6 is agent latency; 7 is the recursion limit; 8 is counting messages.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P8 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Build your WhatsApp order agent as a LangGraph graph: a typed state with messages and the order, nodes to read the order, check stock and confirm, a Postgres or MongoDB checkpointer per customer thread, interrupt() before refunds, Send to check several products at once, streaming progress to your dashboard, and path tests for each kind of message.' },
    lines: part(12),
    view: () => row(
      col(...LGR_PRACTICE_CARDS),
      col(
        codeBox(LGR_PY_PRACTICE, 'python', 'practice.py'),
        output(LGR_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
