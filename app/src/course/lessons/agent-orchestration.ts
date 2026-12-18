// 11 · Agent Orchestration: running agents reliably in production.
// Agents as graphs of steps, shared state and merge rules, loops with
// limits, checkpoints and resuming, idempotent side effects, pausing for a
// person's approval, retries and time limits, fanning out with a
// concurrency limit, tracing, and testing the flow. 11 Agent Architecture
// covers the agent loop; 11 Multi-Agent Systems covers teams of agents.
//
// Every output below was printed by Python 3.13 with NumPy 2.5 (run, not
// typed). The small graph runner, merge rules, checkpoints, pause and
// resume, and the tests are real code written for this lesson, not a
// framework. Crash, failure, timing and cost rates are made up in code
// (marked there). Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_GRAPH = String.raw`import copy, json, random, time
import numpy as np
# 1. An agent as a graph: nodes do work, edges decide what runs next
class Graph:
    def __init__(self): self.nodes, self.edges = {}, {}
    def node(self, name, f): self.nodes[name] = f
    def edge(self, a, to): self.edges[a] = to                          # a node name, or a function of the state
    def run(self, state, start, max_steps=25, trace=None):
        at = start
        for _ in range(max_steps):
            if at == 'END': return state
            if trace is not None: trace.append(at)
            state = self.nodes[at](state)
            nxt = self.edges[at]; at = nxt(state) if callable(nxt) else nxt
        raise RuntimeError('step limit reached')
refund = Graph()
refund.node('read_request', lambda s: {**s, 'amount': s['request']['amount']})
refund.node('check_order', lambda s: {**s, 'order_ok': s['request']['order'] in s['orders']})
refund.node('pay_refund', lambda s: {**s, 'paid': s['amount']})
refund.node('reply', lambda s: {**s, 'reply': f'refunded {s["paid"]}' if s.get('paid') else ('refund not approved' if s['order_ok'] else 'no matching order')})
refund.edge('read_request', 'check_order')
refund.edge('check_order', lambda s: 'pay_refund' if s['order_ok'] else 'reply')
refund.edge('pay_refund', 'reply'); refund.edge('reply', 'END')
for req in ({'order': 'A17', 'amount': 40}, {'order': 'Z99', 'amount': 900}):
    path = []; out = refund.run({'request': req, 'orders': {'A17', 'B22'}}, 'read_request', trace=path)
    print(f'order {req["order"]}: path', ' -> '.join(path), '|', out['reply'])
def free_agent(r):                                                   # stand-in: an agent choosing its own next step (made up)
    steps = ['read_request'] + ([] if r.random() < 0.08 else ['check_order']) + ['pay_refund', 'reply']
    return 'check_order' in steps
r = random.Random(1); print(f'free agent checked the order before paying in {np.mean([free_agent(r) for _ in range(5000)]):.1%} of 5,000 runs; the graph in 100%')`;
const OUT_GRAPH = String.raw`order A17: path read_request -> check_order -> pay_refund -> reply | refunded 40
order Z99: path read_request -> check_order -> reply | no matching order
free agent checked the order before paying in 91.7% of 5,000 runs; the graph in 100%`;
const PY_STATE = String.raw`# 2. State: one object passed between nodes; parallel branches need merge rules
def merge(states, rules):
    out = {}
    for s in states:
        for k, v in s.items():
            out[k] = rules.get(k, lambda old, new: new)(out[k], v) if k in out else v
    return out
branches = [{'sources': ['pricing page'], 'notes': 'plan A 10 dollars'}, {'sources': ['reviews site'], 'notes': 'users like plan B'},
            {'sources': ['docs'], 'notes': 'plan B has an API'}]
print('overwrite (last write wins):', merge(branches, {}))
print('with merge rules (append lists, join notes):', merge(branches, {'sources': lambda a, b: a + b, 'notes': lambda a, b: a + '; ' + b}))`;
const OUT_STATE = String.raw`overwrite (last write wins): {'sources': ['docs'], 'notes': 'plan B has an API'}
with merge rules (append lists, join notes): {'sources': ['pricing page', 'reviews site', 'docs'], 'notes': 'plan A 10 dollars; users like plan B; plan B has an API'}`;
const PY_LOOP = String.raw`# 3. Loops need a limit: retry a step until a check passes, but not for ever
def draft_loop(fix_rate, limit, r):
    g = Graph(); g.node('draft', lambda s: {**s, 'tries': s['tries'] + 1, 'ok': r.random() < fix_rate})
    g.edge('draft', lambda s: 'END' if s['ok'] else ('draft' if s['tries'] < limit else 'give_up'))
    g.node('give_up', lambda s: {**s, 'handed_to_person': True}); g.edge('give_up', 'END')
    return g.run({'tries': 0}, 'draft', max_steps=1000)
r = random.Random(3)
for fix, limit in ((0.6, 1000), (0.05, 1000), (0.05, 4)):
    runs = [draft_loop(fix, limit, r) for _ in range(3000)]
    print(f'check passes {fix:.0%} per try, limit {limit:4}: tries on average {np.mean([x["tries"] for x in runs]):5.1f}   most {max(x["tries"] for x in runs):3}'
          f'   handed to a person {np.mean([x.get("handed_to_person", False) for x in runs]):5.1%}')`;
const OUT_LOOP = String.raw`check passes 60% per try, limit 1000: tries on average   1.6   most  11   handed to a person  0.0%
check passes 5% per try, limit 1000: tries on average  20.2   most 171   handed to a person  0.0%
check passes 5% per try, limit    4: tries on average   3.7   most   4   handed to a person 82.0%`;
const PY_CKPT = String.raw`# 4. Checkpoints: save the state after each step, so a crash resumes instead of starting over
STEPS = ['search', 'read', 'extract', 'compare', 'draft', 'review']
COST = {'search': 0.02, 'read': 0.10, 'extract': 0.06, 'compare': 0.04, 'draft': 0.08, 'review': 0.03}   # dollars per step (made up)
def run_job(resume, r, crash=0.05):
    done, spent, saved = 0, 0.0, 0                         # saved: steps stored in the last checkpoint
    while done < len(STEPS):
        spent += COST[STEPS[done]]
        if r.random() < crash:                             # the worker dies during this step
            done = saved if resume else 0; continue
        done += 1; saved = done
    return spent
r = random.Random(4); base = sum(COST.values())
for resume in (False, True):
    s = [run_job(resume, r) for _ in range(5000)]
    print(f'{"resume from checkpoint" if resume else "start over":22}: dollars per job {np.mean(s):.3f} (no crashes {base:.3f})   worst {max(s):.2f}')
cp = {'run_id': 'job-42', 'step': 3, 'state': {'facts': ['plan A 10 dollars'], 'next': 'compare'}}
print('a checkpoint is just saved data:', json.dumps(cp))`;
const OUT_CKPT = String.raw`start over            : dollars per job 0.397 (no crashes 0.330)   worst 1.63
resume from checkpoint: dollars per job 0.347 (no crashes 0.330)   worst 0.69
a checkpoint is just saved data: {"run_id": "job-42", "step": 3, "state": {"facts": ["plan A 10 dollars"], "next": "compare"}}`;
const PY_IDEM = String.raw`# 5. Retries repeat side effects: make them idempotent with a key
def pay_with_retries(use_key, r, ledger, seen):
    key = f'refund-{r.random():.12f}'
    for attempt in range(4):
        if not use_key or key not in seen:                 # a payment service that remembers keys skips repeats
            ledger.append(40); seen.add(key)
        if r.random() < 0.85: return                       # the reply arrives
        # timeout: we cannot tell whether the payment went through, so we retry
r = random.Random(5)
for use_key in (False, True):
    totals = []
    for _ in range(5000):
        ledger = []; pay_with_retries(use_key, r, ledger, set()); totals.append(len(ledger))
    print(f'{"with an idempotency key" if use_key else "plain retry":23}: refunds paid more than once {np.mean([t > 1 for t in totals]):5.1%}   extra money paid out per 1,000 refunds {40 * (sum(totals) - len(totals)) / len(totals) * 1000:7,.0f} dollars')`;
const OUT_IDEM = String.raw`plain retry            : refunds paid more than once 15.5%   extra money paid out per 1,000 refunds   7,424 dollars
with an idempotency key: refunds paid more than once  0.0%   extra money paid out per 1,000 refunds       0 dollars`;
const PY_HITL = String.raw`# 6. Human in the loop: pause before a risky step, save the state, resume with the person's answer
class Interrupt(Exception):
    def __init__(self, state, at): self.state, self.at = state, at
def run_until_pause(g, state, at, approve_before):
    while at != 'END':
        if at in approve_before and not state.get('approved'): raise Interrupt(state, at)
        state = g.nodes[at](state); nxt = g.edges[at]; at = nxt(state) if callable(nxt) else nxt
    return state
s0 = refund.nodes['read_request']({'request': {'order': 'A17', 'amount': 40}, 'orders': ['A17']}); s0['order_ok'] = True
try: run_until_pause(refund, s0, 'check_order', approve_before={'pay_refund'})
except Interrupt as p: saved = json.dumps({'at': p.at, 'state': p.state}); print('paused before', p.at, '| saved', len(saved), 'characters of state')
for answer in ('approve', 'edit amount to 30', 'reject'):
    st = json.loads(saved); state, at = st['state'], st['at']
    if answer == 'reject': state, at = {**state, 'paid': None}, 'reply'
    else: state = {**state, 'approved': True, **({'amount': 30} if 'edit' in answer else {})}
    print(f'{answer:18} -> {run_until_pause(refund, state, at, {"pay_refund"})["reply"]}')
r = random.Random(6); runs = [r.random() < 0.15 for _ in range(10_000)]   # 15% of runs reach a risky step (made up)
print(f'ask on every run: {len(runs):,} approvals; ask only before risky steps: {sum(runs):,}')`;
const OUT_HITL = String.raw`paused before pay_refund | saved 125 characters of state
approve            -> refunded 40
edit amount to 30  -> refunded 30
reject             -> refund not approved
ask on every run: 10,000 approvals; ask only before risky steps: 1,535`;
const PY_RETRY = String.raw`# 7. Flaky tools: time limits and retries with backoff
def call_tool(r):                                       # stand-in tool: fails 20% of the time, hangs 5% of the time (made up)
    if r.random() < 0.05: return False, 45.0
    return r.random() > 0.2, r.expovariate(1 / 1.5)
def with_retries(r, tries, timeout):
    waited = 0.0
    for a in range(tries):
        ok, t = call_tool(r)
        if t > timeout: waited += timeout; ok = False
        else: waited += t
        if ok: return True, waited
        if a < tries - 1: waited += (2 ** a) * 0.5 * (1 + r.random())       # back off: about 0.5, 1, 2 s with jitter
    return False, waited
r = random.Random(7)
for tries, timeout in ((1, 60), (3, 60), (3, 5)):
    res = [with_retries(r, tries, timeout) for _ in range(5000)]; w = [x[1] for x in res]
    print(f'{tries} {"tries" if tries > 1 else "try  "}, time limit {timeout:2} s: worked {np.mean([x[0] for x in res]):6.1%}   average {np.mean(w):4.1f} s   slowest 1% over {np.percentile(w, 99):4.1f} s')`;
const OUT_RETRY = String.raw`1 try  , time limit 60 s: worked  76.1%   average  3.8 s   slowest 1% over 45.0 s
3 tries, time limit 60 s: worked  98.5%   average  5.2 s   slowest 1% over 51.2 s
3 tries, time limit  5 s: worked  98.2%   average  2.4 s   slowest 1% over 12.6 s`;
const PY_FAN = String.raw`# 8. Fan out over many items, with a limit on how many run at once
def fan_out(items, limit, r, rate_limit=8):
    times = [r.uniform(2, 6) for _ in range(items)]; slots = [0.0] * limit
    for t in times:
        i = slots.index(min(slots)); slots[i] += t
    errors = sum(r.random() < 0.3 for _ in range(items)) if limit > rate_limit else 0   # over the API's limit, some calls are refused
    return max(slots), errors
r = random.Random(8)
for limit in (1, 4, 8, 32):
    res = [fan_out(40, limit, r) for _ in range(500)]
    print(f'40 documents, at most {limit:2} at once: time {np.mean([x[0] for x in res]):5.1f} s   refused by the API {np.mean([x[1] for x in res]):4.1f}')`;
const OUT_FAN = String.raw`40 documents, at most  1 at once: time 159.6 s   refused by the API  0.0
40 documents, at most  4 at once: time  41.6 s   refused by the API  0.0
40 documents, at most  8 at once: time  22.3 s   refused by the API  0.0
40 documents, at most 32 at once: time   8.2 s   refused by the API 12.1`;
const PY_TRACE = String.raw`# 9. Tracing: record a span for every step, then find what is slow and what is expensive
r = random.Random(9); spans = []
for run in range(500):
    for name, sec, tok in (('plan', 1.2, 900), ('search', 2.0, 300), ('read', 3.0, 6000), ('draft', 4.0, 2500), ('review', 1.5, 1800)):
        slow = 6 if name == 'search' and r.random() < 0.05 else 1                 # search sometimes hangs (made up)
        spans.append({'run': run, 'step': name, 'seconds': r.uniform(0.6, 1.4) * sec * slow, 'tokens': int(tok * r.uniform(0.8, 1.2))})
print('one span:', json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in spans[1].items()}))
for name in ('plan', 'search', 'read', 'draft', 'review'):
    s = [x for x in spans if x['step'] == name]; sec = [x['seconds'] for x in s]
    print(f'{name:6}: median {np.median(sec):4.1f} s   95th percentile {np.percentile(sec, 95):5.1f} s   tokens {np.mean([x["tokens"] for x in s]):6,.0f}')`;
const OUT_TRACE = String.raw`one span: {"run": 0, "step": "search", "seconds": 2.59, "tokens": 240}
plan  : median  1.2 s   95th percentile   1.6 s   tokens    896
search: median  2.1 s   95th percentile  10.4 s   tokens    298
read  : median  3.0 s   95th percentile   4.1 s   tokens  6,000
draft : median  4.0 s   95th percentile   5.4 s   tokens  2,502
review: median  1.5 s   95th percentile   2.0 s   tokens  1,797`;
const PY_TEST = String.raw`# 10. Test the flow with a scripted model: same inputs, same path, every time
CASES = [({'order': 'A17', 'amount': 40}, ['read_request', 'check_order', 'pay_refund', 'reply']),
         ({'order': 'Z99', 'amount': 40}, ['read_request', 'check_order', 'reply']),
         ({'order': 'B22', 'amount': 900}, ['read_request', 'check_order', 'pay_refund', 'reply'])]
def test(g):
    bad = []
    for req, want in CASES:
        path = []; g.run({'request': req, 'orders': {'A17', 'B22'}}, 'read_request', trace=path)
        if path != want: bad.append((req['order'], path))
    return bad
print('current graph:', 'all', len(CASES), 'cases pass' if not test(refund) else test(refund))
changed = copy.deepcopy(refund); changed.edge('read_request', 'pay_refund')           # someone "speeds it up" by skipping the check
print('changed graph:', len(test(changed)), 'of', len(CASES), 'cases fail, e.g.', test(changed)[1])`;
const OUT_TEST = String.raw`current graph: all 3 cases pass
changed graph: 3 of 3 cases fail, e.g. ('Z99', ['read_request', 'pay_refund', 'reply'])`;
const ORC_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. A 5-step job, 0.10 dollars per step, crashes once during step 4
cost = 0.10
start_over = 3 * cost + cost + 5 * cost          # steps 1-3, the lost step 4, then all 5 again
resume = 3 * cost + cost + 2 * cost              # steps 1-3, the lost step 4, then steps 4-5
print(f'P1 start over {start_over:.2f} dollars; resume from checkpoint {resume:.2f} dollars')

# P2. A tool works 80% of the time: chance at least one of 3 tries works
print(f'P2 one try 80%; three tries {1 - 0.2 ** 3:.1%}')

# P3. Backoff starting at 0.5 s and doubling, 4 tries: waits between tries
waits = [0.5 * 2 ** a for a in range(3)]
print(f'P3 waits {waits}, total {sum(waits)} s')

# P4. 40 items of 4 s each, at most 8 at once vs one at a time
print(f'P4 at most 8 at once {-(-40 // 8) * 4} s; one at a time {40 * 4} s')

# P5. 1,000 refunds of 40 dollars; 15% time out after the payment went through and are retried once without a key
print(f'P5 extra paid out: {int(1000 * 0.15) * 40:,} dollars')`;
const ORC_OUT_PRACTICE = String.raw`P1 start over 0.90 dollars; resume from checkpoint 0.60 dollars
P2 one try 80%; three tries 99.2%
P3 waits [0.5, 1.0, 2.0], total 3.5 s
P4 at most 8 at once 20 s; one at a time 160 s
P5 extra paid out: 6,000 dollars`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['agents as graphs', PY_GRAPH],
  ['state and merge rules', PY_STATE],
  ['loops and limits', PY_LOOP],
  ['checkpoints', PY_CKPT],
  ['idempotency', PY_IDEM],
  ['human in the loop', PY_HITL],
  ['retries and time limits', PY_RETRY],
  ['fan-out', PY_FAN],
  ['tracing', PY_TRACE],
  ['testing the flow', PY_TEST],
  ['practice: solutions', ORC_PY_PRACTICE],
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

const ORC_QA = [
  card('1. What is agent orchestration?', 'The code around the model that decides which step runs next, keeps the state, saves progress, handles failures, pauses for people and records what happened. Writing the flow as a graph of nodes and edges makes the order explicit: in our refund flow the graph checked the order before paying in 100% of runs, while a stand-in agent choosing its own steps did so in 91.7% (step 1). Use the model for the judgement inside a step and code for the order of steps where the order is known.'),
  card('2. How do nodes share data?', 'Through one state object that each node reads and returns. When branches run in parallel and write the same key, you need a merge rule: with last-write-wins, two of three research branches lost their sources; with append and join rules, all three were kept (step 2). LangGraph calls these reducers.'),
  card('3. How do you stop a loop running for ever?', 'Give every loop a limit and a way out. When a check passed only 5% of the time, an unlimited retry loop averaged 20.2 tries and once ran 171; a limit of 4 tries handed 82.0% of cases to a person instead (step 3). Also set a step limit for the whole graph.'),
  card('4. What is checkpointing, and why does it matter?', 'Saving the state after each step, keyed by a run id, so a crashed or paused run continues from the last saved step. With a 5% crash chance per step, starting over cost 0.397 dollars per job on average and up to 1.63; resuming cost 0.347 and at most 0.69 (step 4). Checkpoints also make pausing for a person, debugging and replay possible.'),
  card('5. What is durable execution?', 'Running a workflow so that it survives crashes, restarts and long waits, by recording each step and replaying from the record. Systems such as Temporal, Restate and AWS Step Functions do this, and agent frameworks add their own checkpointing. The catch is that steps may run more than once, so they must be safe to repeat.'),
  card('6. What is idempotency, and why do agents need it?', 'A step is idempotent if running it twice has the same effect as once. When a payment call times out, you cannot tell whether it went through, so you retry. Without an idempotency key, 15.5% of refunds were paid more than once, about 7,424 dollars extra per 1,000 refunds; with a key the payment service ignored repeats (step 5). Use keys for every call that changes something.'),
  card('7. How do you add a human in the loop?', 'Pause before a risky step, save the state, and resume when the person answers: approve, edit or reject. Our refund flow paused before paying, saved 125 characters of state, and resumed to pay 40, pay an edited 30, or decline (step 6). Ask only before risky steps: here 1,535 approvals instead of 10,000.'),
  card('8. How do you handle flaky tools?', 'Time limits, retries with exponential backoff and jitter, and a fallback. A tool that failed 20% of the time and hung 5% of the time worked 76.1% with one try; three tries worked 98.5% but the slowest runs waited over 51 seconds; adding a 5-second time limit kept 98.2% and cut the slowest 1% to 12.6 seconds (step 7).'),
  card('9. How do you run many steps in parallel safely?', 'Fan out over items with a concurrency limit, then gather the results. 40 documents took 159.6 seconds one at a time and 22.3 seconds with 8 at once; 32 at once took 8.2 seconds but went over the API’s rate limit and 12 calls were refused (step 8). Set the limit from the API’s rate limit, and retry refused calls.'),
  card('10. How do you observe and test an orchestrated agent?', 'Trace every step as a span with its run, duration and tokens, then look at medians and tails per step: here search had a median of 2.1 seconds but a 95th percentile of 10.4, and read used the most tokens (step 9). Test the flow with a scripted model and fixed inputs, so a change that skips a step fails the tests at once (step 10).'),
];

const ORC_PRACTICE_CARDS = [
  card('P1. Checkpoints', 'A job has 5 steps at 0.10 dollars each and crashes once during step 4. What does it cost if it starts over, and if it resumes from the last checkpoint?'),
  card('P2. Retries', 'A tool works 80% of the time, independently each try. What is the chance that at least one of 3 tries works?'),
  card('P3. Backoff', 'You retry up to 4 times, waiting 0.5 s and doubling each time. What are the waits, and the total?'),
  card('P4. Concurrency', '40 items take 4 s each. How long with at most 8 at once, and one at a time?'),
  card('P5. Idempotency', '1,000 refunds of 40 dollars. 15% time out after the payment went through and are retried once without a key. How much extra is paid out?'),
  card('Say it out loud', 'In one minute: “Our agent sometimes crashes halfway, pays refunds twice and loops. How would you make it production-ready?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '11-agent-orchestration',
  code,
  factsTitle: 'Agent Orchestration',
  factsFoot: 'Orchestration is the code around the model: a graph that fixes the order of known steps, shared state with merge rules, limits on loops, checkpoints to resume, idempotency keys for side effects, pauses for a person before risky steps, time limits and retries, a cap on parallel calls, traces for every step, and tests with a scripted model.',
  steps: [
  {
    label: 'Agents as graphs',
    title: 'Write the flow as a graph: nodes do work, edges choose what runs next',
    kind: 'Concept',
    body: [
      '<strong>Orchestration</strong> is the code around the model: what runs next, what is remembered, what happens on failure, and when a person is asked. A common way to write it is a <strong>graph</strong> (a state machine): each <strong>node</strong> is a step, and each <strong>edge</strong> says which node runs next, sometimes depending on the state.',
      'Our refund graph reads the request, checks the order, pays only if the order exists, and replies. Order A17 went through all four nodes; order Z99 skipped payment. A stand-in agent choosing its own steps checked the order before paying in <strong>91.7%</strong> of runs; the graph in <strong>100%</strong>.',
      'Use the model for judgement inside a step (reading the request, writing the reply) and code for the order of steps when you know it. Keep the free agent loop for open-ended work.',
    ],
    example: { title: 'The refund graph', steps: [
      'read_request → check_order',
      'check_order → pay_refund if the order exists, else reply',
      'pay_refund → reply',
      'reply → END',
    ] },
    note: { title: 'In AI', text: 'LangGraph, the OpenAI Agents SDK, CrewAI flows, Google’s ADK and Microsoft’s Agent Framework all let you write agents as graphs or workflows; many teams also write the same thing in plain code.' },
    plain: [
      { term: 'orchestration', means: 'Code that runs the steps of an agent.', everyday: 'A conductor for an orchestra.', ai: 'Workflow layer.' },
      { term: 'node', means: 'One step in the flow.', everyday: 'One station on a line.', ai: 'Function on state.' },
      { term: 'conditional edge', means: 'A rule choosing the next step from the state.', everyday: 'A junction with signs.', ai: 'Router.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Order A17', value: 'refunded 40' },
      { label: 'Order Z99', value: 'no payment' },
      { label: 'Free agent checked', value: '91.7%' },
      { label: 'Graph checked', value: '100%', hot: true },
    ],
    view: () => row(
      table({ title: 'checked the order before paying', cols: ['runs'],
        rows: [['91.7%'], ['100%']], lead: (i) => ['agent picks its own steps', 'graph fixes the order'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_GRAPH, 'python', 'agent_graph.py'), output(OUT_GRAPH, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'State',
    title: 'Nodes share one state object; parallel branches need merge rules',
    kind: 'Step',
    body: [
      'Each node takes the <strong>state</strong> (a dictionary or typed object), does its work and returns the updated state. Keeping everything there makes runs easy to save, inspect and resume.',
      'When branches run in parallel and write the same key, something must decide how to combine them. Three research branches each returned sources and notes. With <strong>last write wins</strong>, only the docs branch survived. With <strong>merge rules</strong> (append the source lists, join the notes), all three were kept.',
      'Decide a merge rule for every key that parallel branches write: append, sum, keep the latest, or keep the first.',
    ],
    example: { title: 'A state for a research agent', steps: [
      'question: overwrite',
      'sources: append',
      'notes: append',
      'tokens_used: add up',
    ] },
    note: { title: 'In AI', text: 'LangGraph calls merge rules reducers and declares them on the state type. Keeping the state small and serialisable (plain JSON) makes checkpoints cheap.' },
    plain: [
      { term: 'state', means: 'All the data a run carries between steps.', everyday: 'A folder passed desk to desk.', ai: 'Graph state.' },
      { term: 'reducer', means: 'A rule for combining two values of a key.', everyday: 'Adding two shopping lists together.', ai: 'Merge rule.' },
      { term: 'serialisable', means: 'Can be saved as plain text.', everyday: 'Can be written down.', ai: 'JSON state.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Branches', value: '3' },
      { label: 'Last write wins', value: '1 source kept' },
      { label: 'Merge rules', value: '3 sources kept', hot: true },
      { label: 'Notes', value: 'joined' },
    ],
    view: () => row(
      table({ title: 'three parallel branches', cols: ['sources kept'],
        rows: [['1 (docs)'], ['3']], lead: (i) => ['last write wins', 'merge rules'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_STATE, 'python', 'state_merge.py'), output(OUT_STATE, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : 'keep') })),
    ),
  },
  {
    label: 'Loops and limits',
    title: 'Loops need a limit and a way out',
    kind: 'Step',
    body: [
      'Graphs can loop: draft, check, and draft again if the check fails. That is useful, but a check that rarely passes can keep a run going for ever, burning money.',
      'When the check passed 60% of the time, the loop took 1.6 tries on average. At 5%, an unlimited loop averaged <strong>20.2</strong> tries and once ran <strong>171</strong>. With a limit of 4 tries, the loop stopped and handed <strong>82.0%</strong> of runs to a person instead.',
      'Put a limit on every loop and a step limit on the whole run, and decide what happens at the limit: hand to a person, return the best attempt, or fail clearly.',
    ],
    example: { title: 'At the limit', steps: [
      'Hand to a person with the state so far.',
      'Return the best attempt, marked as unchecked.',
      'Fail with a clear message.',
      'Never: keep going silently.',
    ] },
    note: { title: 'Interview tip', text: 'LangGraph has a recursion limit for the whole graph; mention both that and a per-loop limit, and that hitting a limit should be logged and counted.' },
    plain: [
      { term: 'loop', means: 'An edge that goes back to an earlier step.', everyday: 'Redoing homework until it is right.', ai: 'Cycle in the graph.' },
      { term: 'step limit', means: 'The most steps a run may take.', everyday: 'A timer on an oven.', ai: 'Recursion limit.' },
      { term: 'escalation', means: 'Passing a case to a person.', everyday: 'Calling the manager.', ai: 'Fallback.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Check 60%', value: '1.6 tries' },
      { label: 'Check 5%, no limit', value: '20.2 tries, most 171' },
      { label: 'Limit 4', value: 'most 4 tries', hot: true },
      { label: 'Handed to a person', value: '82.0%' },
    ],
    view: () => row(
      table({ title: '3,000 runs each', cols: ['average tries', 'most', 'to a person'],
        rows: [['1.6', '11', '0.0%'], ['20.2', '171', '0.0%'], ['3.7', '4', '82.0%']], lead: (i) => ['check 60%, no limit', 'check 5%, no limit', 'check 5%, limit 4'][i], rowTone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_LOOP, 'python', 'loop_limits.py'), output(OUT_LOOP, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Checkpoints',
    title: 'Save the state after every step, so a crash resumes instead of starting over',
    kind: 'Step',
    body: [
      'Agent runs are long: many model calls, tool calls and waits. Machines restart, deployments happen and calls fail. A <strong>checkpoint</strong> saves the state after each step, keyed by a run id, so the run can continue from the last saved step.',
      'Our 6-step job cost 0.330 dollars without crashes. With a 5% chance of crashing during each step, starting over cost <strong>0.397</strong> dollars per job on average and up to 1.63. Resuming from the last checkpoint cost <strong>0.347</strong> and at most 0.69.',
      'Checkpoints also make pausing for a person, debugging (load any step and look) and replaying a run possible. Store them in a database such as Postgres or Redis, not in memory.',
    ],
    example: { title: 'What a checkpoint holds', steps: [
      'Run id and step number.',
      'The full state at that point.',
      'Which node runs next.',
      'Time, and the code version that wrote it.',
    ] },
    note: { title: 'In AI', text: 'LangGraph saves a checkpoint after every step through a checkpointer (memory, SQLite, Postgres); the same idea appears as “sessions” or “threads” in other agent frameworks.' },
    plain: [
      { term: 'checkpoint', means: 'Saved state after a step.', everyday: 'A save point in a game.', ai: 'Persisted state.' },
      { term: 'run id', means: 'A name for one run of the flow.', everyday: 'An order number.', ai: 'Thread id.' },
      { term: 'resume', means: 'Continue from the saved point.', everyday: 'Loading a saved game.', ai: 'Recovery.' },
    ],
    lines: part(4),
    facts: [
      { label: 'No crashes', value: '0.330 dollars' },
      { label: 'Start over', value: '0.397, worst 1.63' },
      { label: 'Resume', value: '0.347, worst 0.69', hot: true },
      { label: 'Crash chance', value: '5% per step' },
    ],
    view: () => row(
      table({ title: '5,000 jobs of 6 steps', cols: ['dollars per job', 'worst'],
        rows: [['0.397', '1.63'], ['0.347', '0.69']], lead: (i) => ['start over', 'resume from checkpoint'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_CKPT, 'python', 'checkpoints.py'), output(OUT_CKPT, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Idempotency',
    title: 'Retries repeat side effects: make them safe with a key',
    kind: 'Step',
    body: [
      'If a payment call times out, you cannot tell whether the payment went through. Retrying is right, but it can pay twice. Resuming from a checkpoint has the same problem if the crash came after the payment and before the save.',
      'We refunded 40 dollars with up to 4 tries, where 15% of replies were lost. A plain retry paid <strong>15.5%</strong> of refunds more than once, about <strong>7,424 dollars</strong> extra per 1,000 refunds. Sending the same <strong>idempotency key</strong> with each try let the payment service ignore repeats: no double payments.',
      'A step is <strong>idempotent</strong> when running it twice has the same effect as once. Give every call that changes something a key made from the run and step, and use services that honour it.',
    ],
    example: { title: 'Making steps safe to repeat', steps: [
      'Send an idempotency key with payments and orders.',
      'Use “create if not exists” for records.',
      'Check before sending an email twice.',
      'Store the result of a side effect in the state.',
    ] },
    note: { title: 'In AI', text: 'Stripe and many payment APIs accept an idempotency key header. Durable execution systems such as Temporal, Restate and AWS Step Functions replay steps after failures, so they also require side effects to be safe to repeat.' },
    plain: [
      { term: 'side effect', means: 'A change outside the program.', everyday: 'Money leaving an account.', ai: 'Tool call that writes.' },
      { term: 'idempotent', means: 'Same result whether run once or twice.', everyday: 'Pressing a lift button twice.', ai: 'Safe to retry.' },
      { term: 'idempotency key', means: 'An id the service uses to spot repeats.', everyday: 'A receipt number.', ai: 'Dedup key.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Plain retry', value: '15.5% paid twice', hot: true },
      { label: 'Extra per 1,000', value: '7,424 dollars' },
      { label: 'With a key', value: '0.0%' },
      { label: 'Lost replies', value: '15%' },
    ],
    view: () => row(
      table({ title: '5,000 refunds of 40 dollars', cols: ['paid more than once', 'extra per 1,000'],
        rows: [['15.5%', '7,424 dollars'], ['0.0%', '0 dollars']], lead: (i) => ['plain retry', 'idempotency key'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_IDEM, 'python', 'idempotency.py'), output(OUT_IDEM, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : 'keep') })),
    ),
  },
  {
    label: 'Human in the loop',
    title: 'Pause before a risky step, save the state, resume with the answer',
    kind: 'Step',
    body: [
      'Some steps should wait for a person: paying, sending, deleting. The flow runs until it reaches such a step, <strong>interrupts</strong>, saves the state, and stops. Hours later, the person’s answer resumes the run from the saved state.',
      'Our refund flow paused before <code>pay_refund</code> and saved 125 characters of state. Resumed with <strong>approve</strong> it refunded 40; with an <strong>edit</strong> it refunded 30; with <strong>reject</strong> it replied that the refund was not approved.',
      'Ask only where it matters. If 15% of runs reach a risky step, asking before every run meant 10,000 approvals; asking before risky steps only, <strong>1,535</strong>. Too many approvals train people to click yes without reading.',
    ],
    example: { title: 'Answers a person can give', steps: [
      'Approve: continue as planned.',
      'Edit: change the state, then continue.',
      'Reject: take another path.',
      'Respond: answer a question the agent asked.',
    ] },
    note: { title: 'In AI', text: 'LangGraph has interrupt and resume built on its checkpointer; the OpenAI Agents SDK and others offer tool approval. Because the run is saved, the person can answer in a web page, an email or a chat days later.' },
    plain: [
      { term: 'human in the loop', means: 'A person approves or corrects a step.', everyday: 'A manager signing off a refund.', ai: 'HITL.' },
      { term: 'interrupt', means: 'Stop the run and wait.', everyday: 'Putting a call on hold.', ai: 'Pause point.' },
      { term: 'approval fatigue', means: 'Too many requests, so people stop reading.', everyday: 'Clicking OK on every pop-up.', ai: 'Over-asking.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Approve', value: 'refunded 40' },
      { label: 'Edit', value: 'refunded 30' },
      { label: 'Reject', value: 'not approved' },
      { label: 'Approvals, risky only', value: '1,535 of 10,000', hot: true },
    ],
    view: () => row(
      table({ title: 'resumed from the saved state', cols: ['result'],
        rows: [['refunded 40'], ['refunded 30'], ['refund not approved']], lead: (i) => ['approve', 'edit amount to 30', 'reject'][i], rowTone: (i) => (i === 2 ? 'a' : 'keep') }),
      col(codeBox(PY_HITL, 'python', 'human_in_the_loop.py'), output(OUT_HITL, { title: 'Output', tone: (i) => (i === 0 ? 'a' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Retries and time limits',
    title: 'Flaky tools need retries with backoff and a time limit',
    kind: 'Step',
    body: [
      'Tools fail and sometimes hang. Our stand-in tool failed 20% of the time and hung for 45 seconds 5% of the time. With one try, it worked <strong>76.1%</strong> of the time.',
      'Three tries with <strong>exponential backoff</strong> (wait about 0.5, then 1, then 2 seconds, with random <strong>jitter</strong>) worked 98.5% of the time, but the slowest 1% of runs waited over 51 seconds because hung calls were left to run. A <strong>5-second time limit</strong> per try kept 98.2% and cut the slowest 1% to <strong>12.6</strong> seconds.',
      'Retry only errors that may pass (time-outs, rate limits, server errors), not bad requests, and only steps that are safe to repeat.',
    ],
    example: { title: 'A retry policy', steps: [
      'Time limit per call: a few seconds.',
      'Up to 3 tries, backoff doubling, plus jitter.',
      'Retry time-outs, 429 and 5xx; not 400.',
      'After that: a fallback or a clear failure.',
    ] },
    note: { title: 'Interview tip', text: 'Jitter matters: without it, many clients that failed together retry together and overload the service again. Mention a circuit breaker that stops calling a service that keeps failing.' },
    plain: [
      { term: 'backoff', means: 'Waiting longer between each retry.', everyday: 'Waiting a bit more before calling again.', ai: 'Exponential backoff.' },
      { term: 'jitter', means: 'A random extra wait.', everyday: 'Not everyone leaving at 5:00 exactly.', ai: 'Spreads retries.' },
      { term: 'time limit', means: 'How long to wait before giving up on a call.', everyday: 'Hanging up after too many rings.', ai: 'Timeout.' },
    ],
    lines: part(7),
    facts: [
      { label: '1 try', value: '76.1%' },
      { label: '3 tries', value: '98.5%, slowest 51.2 s' },
      { label: '3 tries + 5 s limit', value: '98.2%, slowest 12.6 s', hot: true },
      { label: 'Hangs', value: '5% of calls' },
    ],
    view: () => row(
      table({ title: '5,000 calls each', cols: ['worked', 'average', 'slowest 1%'],
        rows: [['76.1%', '3.8 s', '45.0 s'], ['98.5%', '5.2 s', '51.2 s'], ['98.2%', '2.4 s', '12.6 s']], lead: (i) => ['1 try', '3 tries', '3 tries, 5 s limit'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_RETRY, 'python', 'retries.py'), output(OUT_RETRY, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Fan-out',
    title: 'Run many items in parallel, with a limit on how many at once',
    kind: 'Step',
    body: [
      'Many agent jobs process a list: 40 documents to summarise, 200 leads to score. The graph can <strong>fan out</strong>, running one branch per item, then <strong>fan in</strong> to combine the results (map-reduce).',
      'Each document took 2 to 6 seconds. One at a time took <strong>159.6</strong> seconds; 8 at once <strong>22.3</strong>. 32 at once took only 8.2 seconds but went over the API’s rate limit, and about 12 calls were refused and needed retrying.',
      'Set a <strong>concurrency limit</strong> from the API’s rate limit and your budget, and make the fan-in step handle items that failed.',
    ],
    example: { title: 'A fan-out step', steps: [
      'Split: one task per document.',
      'Run with at most N at once.',
      'Retry refused or failed items.',
      'Gather: combine results, list the failures.',
    ] },
    note: { title: 'In AI', text: 'LangGraph’s Send API, asyncio with a semaphore, and batch APIs (cheaper, but results come within hours) are common ways to fan out. Batch APIs suit work nobody is waiting for.' },
    plain: [
      { term: 'fan-out', means: 'Start one branch per item.', everyday: 'Handing each worker one box.', ai: 'Map step.' },
      { term: 'concurrency limit', means: 'The most tasks running at once.', everyday: 'Checkout lanes open.', ai: 'Semaphore.' },
      { term: 'rate limit', means: 'The most calls an API allows per period.', everyday: 'A daily withdrawal limit.', ai: '429 errors.' },
    ],
    lines: part(8),
    facts: [
      { label: 'One at a time', value: '159.6 s' },
      { label: '8 at once', value: '22.3 s', hot: true },
      { label: '32 at once', value: '8.2 s, 12 refused' },
      { label: 'Documents', value: '40' },
    ],
    view: () => row(
      table({ title: '40 documents, 500 runs', cols: ['time', 'refused'],
        rows: [['159.6 s', '0'], ['41.6 s', '0'], ['22.3 s', '0'], ['8.2 s', '12.1']], lead: (i) => ['1 at once', '4 at once', '8 at once', '32 at once'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 3 ? 'drop' : '') }),
      col(codeBox(PY_FAN, 'python', 'fan_out.py'), output(OUT_FAN, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Tracing',
    title: 'Trace every step, then look at medians and tails',
    kind: 'Step',
    body: [
      'A <strong>trace</strong> records one run; each step in it is a <strong>span</strong> with the run id, step name, start, duration, tokens and inputs and outputs. Without traces you cannot tell why one run took a minute or cost ten times more.',
      'From 500 traced runs, the median shows the usual case and the 95th percentile the bad case. <strong>search</strong> had a median of 2.1 seconds but a 95th percentile of <strong>10.4</strong>, because it sometimes hung. <strong>read</strong> used the most tokens, about 6,000 per run.',
      'So the fix for slowness is a time limit on search (step 7), and the fix for cost is in read, perhaps by sending less text. Averages alone would hide the search problem.',
    ],
    example: { title: 'What to record in a span', steps: [
      'Run id, step name, parent span.',
      'Start time and duration.',
      'Model, tokens in and out, cost.',
      'Inputs, outputs and errors (with private data masked).',
    ] },
    note: { title: 'In AI', text: 'LangSmith, Langfuse, Arize Phoenix, Braintrust and OpenTelemetry’s GenAI conventions all record agent traces. Most agent SDKs can send traces to them with a few lines.' },
    plain: [
      { term: 'trace', means: 'A record of one run.', everyday: 'A parcel’s tracking history.', ai: 'Run log.' },
      { term: 'span', means: 'One timed step in a trace.', everyday: 'One leg of a journey.', ai: 'Step record.' },
      { term: 'percentile', means: 'The value below which that share of cases fall.', everyday: '95% of buses come within 10 minutes.', ai: 'p95 latency.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Runs traced', value: '500' },
      { label: 'search median', value: '2.1 s' },
      { label: 'search 95th percentile', value: '10.4 s', hot: true },
      { label: 'Most tokens', value: 'read, about 6,000' },
    ],
    view: () => row(
      table({ title: 'per step, 500 runs', cols: ['median', '95th percentile', 'tokens'],
        rows: [['1.2 s', '1.6 s', '896'], ['2.1 s', '10.4 s', '298'], ['3.0 s', '4.1 s', '6,000'], ['4.0 s', '5.4 s', '2,502'], ['1.5 s', '2.0 s', '1,797']], lead: (i) => ['plan', 'search', 'read', 'draft', 'review'][i], rowTone: (i) => (i === 1 ? 'drop' : i === 2 ? 'hot' : '') }),
      col(codeBox(PY_TRACE, 'python', 'tracing.py'), output(OUT_TRACE, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Testing the flow',
    title: 'Test the flow with a scripted model: same inputs, same path',
    kind: 'Step',
    body: [
      'Model outputs vary, but the orchestration should not. Replace the model with a <strong>scripted</strong> one that returns fixed answers, and test that each input takes the expected path through the graph.',
      'Our 3 cases (a valid order, a missing order and a large refund) all passed. Then someone “sped up” the graph by going straight from reading the request to paying. All <strong>3 of 3</strong> cases failed at once, including the missing order Z99, which now got paid.',
      'Keep these tests next to the graph, run them on every change, and add a case for every bug you fix. Evaluate the model’s judgement separately, with real calls and a test set.',
    ],
    example: { title: 'A test plan', steps: [
      'Scripted model: fixed answers per input.',
      'Assert the path and the final state.',
      'Test limits, pauses and resumes too.',
      'Separately: evaluate real model calls.',
    ] },
    note: { title: 'Interview tip', text: 'Tie it together: graph for the known order, checkpoints for resuming and pausing, idempotent side effects, approval before risky steps, retries with limits, traces, and tests with a scripted model.' },
    plain: [
      { term: 'scripted model', means: 'A fake model returning fixed answers.', everyday: 'An actor reading a script.', ai: 'Mock LLM.' },
      { term: 'regression', means: 'Something that used to work breaking.', everyday: 'A fixed leak dripping again.', ai: 'Caught by tests.' },
      { term: 'path test', means: 'Checking which steps a run took.', everyday: 'Checking the route a delivery took.', ai: 'Trajectory test.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Cases', value: '3' },
      { label: 'Current graph', value: 'all pass' },
      { label: 'Changed graph', value: '3 of 3 fail', hot: true },
      { label: 'Missing order Z99', value: 'got paid' },
    ],
    view: () => row(
      col(
        table({ title: 'path tests', cols: ['result'],
          rows: [['3 of 3 pass'], ['3 of 3 fail']], lead: (i) => ['current graph', 'graph that skips the check'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
        callout('Use a graph for the known order of steps, keep state with merge rules, limit loops, checkpoint every step, make side effects idempotent, pause before risky steps, retry with limits, cap parallel calls, trace everything, and test with a scripted model.', 'hot'),
      ),
      col(codeBox(PY_TEST, 'python', 'test_flow.py'), output(OUT_TEST, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : 'drop') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about agent orchestration',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 4, 6 and 7 come up most: graphs against free agents, checkpointing, idempotency and human approval. Be ready to walk through what happens when a run crashes halfway through a payment.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe how you would run one agent in production: its graph, where state and checkpoints live, which steps need approval, retry and time-limit settings, how many calls run at once, what you trace and how you test the flow.' },
    view: () => row(col(...ORC_QA.slice(0, 5)), col(...ORC_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercise 1 is checkpoints; 2 is retries; 3 is backoff; 4 is concurrency; 5 is idempotency.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Take a flow from your own work, such as handling a WhatsApp order: write it as a graph in plain TypeScript or with LangGraph, save a checkpoint after each step in MongoDB, pause for approval before confirming payment, add idempotency keys and retries, trace each step, and write path tests with a scripted model.' },
    lines: part(11),
    view: () => row(
      col(...ORC_PRACTICE_CARDS),
      col(
        codeBox(ORC_PY_PRACTICE, 'python', 'practice.py'),
        output(ORC_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
