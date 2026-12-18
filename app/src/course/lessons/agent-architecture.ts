// 11 · Agent Architecture: what an agent is and how to build one that works,
// measured on a toy shop. The agent loop, workflow or agent, how errors
// compound over steps, checking tool results, stop conditions, token growth,
// retries and idempotency keys, human approval, the evaluator-optimizer
// pattern, and evaluating agents with pass@k and pass^k. Tool Calling,
// Function Calling, Agent Memory and the other 11 lessons go deeper.
//
// Every output below was printed by Python 3.13 with NumPy 2.5 (run, not
// typed). The shop (100 customers, 300 orders, five tools) is made up in
// code. The model that picks each step is a stand-in written in code with
// a set slip rate, and so are the outages, lost replies, reviewers and the
// reply writer and checker; all are marked in the code. A real agent calls
// an LLM. Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_LOOP = String.raw`import json, random
import numpy as np
# A toy shop: 100 customers with 3 orders each, four tools, and a stand-in LLM that picks the next step.
r0 = random.Random(0)
STOCK = {'lamp': 3, 'kettle': 0, 'chair': 5, 'blender': 1, 'fan': 0}
ORDERS = {1000 + i: {'customer': f'c{i // 3}', 'item': r0.choice(list(STOCK)), 'amount': r0.choice([20, 35, 50, 80, 120]),
                     'status': r0.choice(['processing', 'shipped', 'delivered', 'delivered']), 'days_ago': r0.randint(1, 60)} for i in range(300)}
LOG = []                                                  # side effects in the real world
def lookup_order(order_id):
    o = ORDERS.get(order_id); return {'error': f'no order {order_id}'} if o is None else dict(o, order_id=order_id)
def find_orders(customer): return {'orders': [dict(o, order_id=k) for k, o in ORDERS.items() if o['customer'] == customer]}
def check_stock(item): return {'item': item, 'in_stock': STOCK[item]}
def issue_refund(order_id, amount): LOG.append(('refund', order_id, amount)); return {'ok': 'refund'}
def ship_replacement(order_id, item): LOG.append(('ship', order_id, item)); return {'ok': 'ship'}
TOOLS = {f.__name__: f for f in (lookup_order, find_orders, check_stock, issue_refund, ship_replacement)}

def llm(task, obs, r, slip=0.0, verify=False):           # stand-in for the model: reads the task and results, returns one action
    done = [x['ok'] for x in obs if 'ok' in x]
    if done: return ('final', {'refund': 'refunded', 'ship': 'replacement sent'}[done[-1]])
    if 'order_id' not in task:                            # vague task: only the customer and the item are known
        found = next((x['orders'] for x in obs if 'orders' in x), None)
        if found is None: return ('call', 'find_orders', {'customer': task['customer']})
        task = dict(task, order_id=next(o['order_id'] for o in found if o['item'] == task['item']))
    oid = task['order_id']
    orders = [x for x in obs if 'status' in x and (not verify or x['order_id'] == oid)]
    if not orders: return ('call', 'lookup_order', {'order_id': oid if r.random() >= slip else oid + 1})   # slip: misreads the number
    o = orders[-1]
    if task['kind'] == 'status': return ('final', o['status'])
    ok = o['status'] == 'delivered' and o['days_ago'] <= 30
    if r.random() < slip: ok = not ok                     # slip: misjudges the 30-day policy
    if not ok: return ('final', 'not eligible')
    if task['kind'] == 'replace':
        stock = next((x for x in obs if 'in_stock' in x), None)
        if stock is None: return ('call', 'check_stock', {'item': o['item']})
        if stock['in_stock'] > 0: return ('call', 'ship_replacement', {'order_id': o['order_id'], 'item': o['item']})
    return ('call', 'issue_refund', {'order_id': o['order_id'], 'amount': o['amount']})

def run_agent(task, slip=0.0, verify=False, max_steps=10, seed=0):    # the agent loop
    r, obs, trace, start = random.Random(seed), [], [], len(LOG)
    for step in range(max_steps):
        act = llm(task, obs, r, slip, verify)
        if act[0] == 'final': return act[1], LOG[start:], trace
        out = TOOLS[act[1]](**act[2]); obs.append(out); trace.append((act[1], act[2], out))
    return 'gave up', LOG[start:], trace

tr = random.Random(1)
def make_task(kind, vague=False):
    while True:
        oid = tr.randrange(1000, 1300); o = ORDERS[oid]; mine = [x['item'] for x in ORDERS.values() if x['customer'] == o['customer']]
        if not vague: return {'kind': kind, 'order_id': oid}
        if mine.count(o['item']) == 1: return {'kind': kind, 'customer': o['customer'], 'item': o['item'], 'truth': oid}
TASKS = [make_task(k, v) for k in ('status', 'refund', 'replace') for v in (False, True) for _ in range(100)]
def expected(t):                                          # the right outcome, from the rules
    o = ORDERS[t.get('order_id', t.get('truth'))]; oid = t.get('order_id', t.get('truth'))
    if t['kind'] == 'status': return o['status'], []
    if not (o['status'] == 'delivered' and o['days_ago'] <= 30): return 'not eligible', []
    if t['kind'] == 'replace' and STOCK[o['item']] > 0: return 'replacement sent', [('ship', oid, o['item'])]
    return 'refunded', [('refund', oid, o['amount'])]
def success(t, ans, effects): return (ans, effects) == expected(t)

demo = next(t for t in TASKS if t['kind'] == 'replace' and 'customer' in t and expected(t)[0] == 'refunded')
ans, effects, trace = run_agent(demo)
print('task:', json.dumps({k: v for k, v in demo.items() if k != 'truth'}))
for i, (name, args, out) in enumerate(trace, 1):
    print(f'step {i}: {name}({json.dumps(args)}) -> {json.dumps(out)[:90]}')
print(f'final answer: {ans!r}   side effects: {effects}   right: {success(demo, ans, effects)}')
print(f'{len(TASKS)} tasks, all right with no slips: {np.mean([success(t, *run_agent(t)[:2]) for t in TASKS]):.0%}')`;
const OUT_LOOP = String.raw`task: {"kind": "replace", "customer": "c42", "item": "fan"}
step 1: find_orders({"customer": "c42"}) -> {"orders": [{"customer": "c42", "item": "fan", "amount": 120, "status": "delivered", "days
step 2: lookup_order({"order_id": 1126}) -> {"customer": "c42", "item": "fan", "amount": 120, "status": "delivered", "days_ago": 22, "
step 3: check_stock({"item": "fan"}) -> {"item": "fan", "in_stock": 0}
step 4: issue_refund({"order_id": 1126, "amount": 120}) -> {"ok": "refund"}
final answer: 'refunded'   side effects: [('refund', 1126, 120)]   right: True
600 tasks, all right with no slips: 100%`;
const PY_FLOW = String.raw`# 2. Workflow or agent? A workflow is code that fixes the steps; an agent lets the model pick them.
def run_workflow(task, slip=0.05, seed=0):               # fixed path per task kind; the model only judges the policy
    r, start = random.Random(seed), len(LOG)
    if 'order_id' not in task: return 'cannot parse order number', [], (0, 0)
    o = lookup_order(task['order_id'])
    if task['kind'] == 'status': return o['status'], [], (0, 1)
    ok = o['status'] == 'delivered' and o['days_ago'] <= 30
    if r.random() < slip: ok = not ok                    # one model call, same slip rate
    if not ok: return 'not eligible', [], (1, 1)
    if task['kind'] == 'replace' and check_stock(o['item'])['in_stock'] > 0:
        ship_replacement(o['order_id'], o['item']); return 'replacement sent', LOG[start:], (1, 3)
    issue_refund(o['order_id'], o['amount']); return 'refunded', LOG[start:], (1, 3 if task['kind'] == 'replace' else 2)
for name in ('workflow', 'agent'):
    for vague in (False, True):
        rows = []
        for i, t in enumerate(x for x in TASKS if ('customer' in x) == vague):
            if name == 'workflow': ans, eff, (llm_calls, tool_calls) = run_workflow(t, seed=i)
            else: ans, eff, trace = run_agent(t, slip=0.05, seed=i); tool_calls = len(trace); llm_calls = tool_calls + 1
            rows.append((success(t, ans, eff), llm_calls, tool_calls))
        s, l, c = np.mean(rows, axis=0)
        print(f'{name:8} {"vague tasks" if vague else "order number given":18}  right {s:6.1%}   model calls {l:4.2f}   tool calls {c:4.2f}')`;
const OUT_FLOW = String.raw`workflow order number given  right  96.0%   model calls 0.67   tool calls 1.34
workflow vague tasks         right   0.0%   model calls 0.00   tool calls 0.00
agent    order number given  right  95.7%   model calls 2.29   tool calls 1.29
agent    vague tasks         right  97.0%   model calls 3.20   tool calls 2.20`;
const PY_COMPOUND = String.raw`# 3. Errors compound: a task of n steps succeeds only if every step does
cr = np.random.default_rng(3)
print('per-step success   1 step   5 steps   10 steps   20 steps   50 steps')
for p in (0.99, 0.95, 0.90):
    sim = [np.mean((cr.random((20000, n)) < p).all(axis=1)) for n in (1, 5, 10, 20, 50)]
    print(f'{p:16.0%}   ' + '   '.join(f'{s:6.1%}' for s in sim) + f'    (formula for 20: {p ** 20:.1%})')
steps_needed = [len(run_agent(t)[2]) + 1 for t in TASKS]   # model calls on the error-free path
for slip in (0.02, 0.05, 0.10):                          # the same effect in our shop, 10 runs per task
    ok = {}
    for i, t in enumerate(TASKS):
        ok.setdefault(steps_needed[i], []).extend(success(t, *run_agent(t, slip=slip, seed=10 * i + j)[:2]) for j in range(10))
    print(f'shop, slip {slip:4.0%}: ' + '   '.join(f'{n} model calls {np.mean(v):6.1%}' for n, v in sorted(ok.items())))`;
const OUT_COMPOUND = String.raw`per-step success   1 step   5 steps   10 steps   20 steps   50 steps
             99%    99.0%    95.3%    90.4%    81.4%    60.7%    (formula for 20: 81.8%)
             95%    95.0%    77.9%    59.4%    36.0%     7.4%    (formula for 20: 35.8%)
             90%    89.7%    59.1%    35.6%    12.3%     0.5%    (formula for 20: 12.2%)
shop, slip   2%: 2 model calls  98.7%   3 model calls  98.3%   4 model calls  95.6%   5 model calls  95.0%
shop, slip   5%: 2 model calls  96.9%   3 model calls  95.4%   4 model calls  88.1%   5 model calls  86.4%
shop, slip  10%: 2 model calls  93.4%   3 model calls  91.0%   4 model calls  77.1%   5 model calls  76.4%`;
const PY_CHECK = String.raw`# 4. Observe before acting: check each tool result against what was asked
def truth_id(t): return t.get('order_id', t.get('truth'))
for slip in (0.05, 0.10):
    for verify in (False, True):
        right, wrong_order, calls = [], [], []
        for i, t in enumerate(TASKS):
            for j in range(5):
                ans, eff, trace = run_agent(t, slip=slip, verify=verify, seed=10 * i + j)
                right.append(success(t, ans, eff)); calls.append(len(trace))
                wrong_order.append(any(e[1] != truth_id(t) for e in eff))   # refunded or shipped someone else's order
        print(f'slip {slip:4.0%}  {"checks results" if verify else "trusts results":15}  right {np.mean(right):6.1%}   acted on the wrong order {np.mean(wrong_order):5.1%}   tool calls {np.mean(calls):4.2f}')`;
const OUT_CHECK = String.raw`slip   5%  trusts results   right  95.2%   acted on the wrong order  1.0%   tool calls 1.77
slip   5%  checks results   right  97.9%   acted on the wrong order  0.0%   tool calls 1.83
slip  10%  trusts results   right  90.2%   acted on the wrong order  1.9%   tool calls 1.78
slip  10%  checks results   right  95.1%   acted on the wrong order  0.0%   tool calls 1.90`;
const PY_STOP = String.raw`# 5. Stop conditions: a step limit and a repeat check keep a stuck agent from running forever
def run_guarded(task, fail, max_steps=100, max_repeats=None, seed=0):
    r, obs, start, last, repeats = random.Random(seed), [], len(LOG), None, 0
    for step in range(1, max_steps + 1):
        act = llm(task, obs, r)
        if act[0] == 'final': return act[1], LOG[start:], step
        call = (act[1], json.dumps(act[2]))
        repeats = repeats + 1 if call == last else 1; last = call
        if max_repeats and repeats > max_repeats: return 'handed to a human', LOG[start:], step
        flaky = act[1] == 'lookup_order' and r.random() < fail        # the order service times out
        obs.append({'error': 'timeout'} if flaky else TOOLS[act[1]](**act[2]))
    return 'handed to a human', LOG[start:], max_steps
for label, fail in (('normal day, 10% timeouts', 0.10), ('outage, 95% timeouts', 0.95)):
    for max_steps, max_repeats in ((100, None), (10, None), (10, 3)):
        runs = [(t, *run_guarded(t, fail, max_steps, max_repeats, seed=i)) for i, t in enumerate(TASKS)]
        steps = [s for *_, s in runs]
        print(f'{label:25} limit {max_steps:3}, repeats {str(max_repeats):4}  right {np.mean([success(t, a, e) for t, a, e, _ in runs]):6.1%}   '
              f'handed over {np.mean([a == "handed to a human" for _, a, _, _ in runs]):6.1%}   model calls mean {np.mean(steps):5.1f}, worst {max(steps):3}')`;
const OUT_STOP = String.raw`normal day, 10% timeouts  limit 100, repeats None  right 100.0%   handed over   0.0%   model calls mean   2.9, worst   6
normal day, 10% timeouts  limit  10, repeats None  right 100.0%   handed over   0.0%   model calls mean   2.9, worst   6
normal day, 10% timeouts  limit  10, repeats 3     right 100.0%   handed over   0.0%   model calls mean   2.9, worst   6
outage, 95% timeouts      limit 100, repeats None  right  99.8%   handed over   0.2%   model calls mean  21.0, worst 100
outage, 95% timeouts      limit  10, repeats None  right  36.8%   handed over  63.2%   model calls mean   8.6, worst  10
outage, 95% timeouts      limit  10, repeats 3     right  14.7%   handed over  85.3%   model calls mean   4.4, worst   6`;
const PY_TOKENS = String.raw`# 6. Every model call re-reads the whole history, so input tokens grow fast with steps
SCHEMAS = [{'name': n, 'description': f.__name__.replace('_', ' '), 'parameters': {'type': 'object', 'properties': {a: {'type': 'string'} for a in f.__code__.co_varnames[:f.__code__.co_argcount]}}}
           for n, f in TOOLS.items()]
def tokens(x): return len(json.dumps(x)) // 4            # rough: about 4 characters per token
system = 300 + tokens(SCHEMAS)                           # instructions plus tool definitions, sent on every call
ans, eff, trace = run_agent(demo)                         # the 4-step task from part 1
history, total = tokens(demo), 0
for name, args, out in trace:
    total += system + history; history += tokens({'call': name, 'args': args}) + tokens(out)
total += system + history
print(f'tool definitions {tokens(SCHEMAS)} tokens; the 4-step shop task read {total} input tokens over {len(trace) + 1} calls')
print('steps   full history: total, last call    keep last 3 results: total, last call')
for n in (5, 10, 20, 40):                                # a longer task: each step adds a 150-token tool result
    full = sum(system + 50 + 150 * i for i in range(n))
    trimmed = sum(system + 50 + 150 * min(i, 3) + 15 * max(0, i - 3) for i in range(n))   # older results shrink to a 15-token note
    print(f'{n:5}   {full:12,} {system + 50 + 150 * (n - 1):10,}    {trimmed:20,} {system + 50 + 150 * 3 + 15 * max(0, n - 4):10,}')`;
const OUT_TOKENS = String.raw`tool definitions 188 tokens; the 4-step shop task read 3088 input tokens over 5 calls
steps   full history: total, last call    keep last 3 results: total, last call
    5          4,190      1,138                   4,055      1,003
   10         12,130      1,888                   9,295      1,078
   20         39,260      3,388                  20,900      1,228
   40        138,520      6,388                  48,610      1,528`;
const PY_RETRY = String.raw`# 7. Retries and side effects: a lost reply can turn one refund into two
def flaky_refund(order_id, amount, key, seen, r):
    if key is not None and key in seen: return {'ok': 'refund'}          # same key: already done, do nothing
    LOG.append(('refund', order_id, amount)); seen.add(key)
    return {'error': 'timeout'} if r.random() < 0.2 else {'ok': 'refund'}  # the refund happened, but the reply was lost
refunds = [t for t in TASKS if t['kind'] == 'refund' and expected(t)[0] == 'refunded']
for mode in ('retry blindly', 'retry with a key', 'never retry'):
    extra, money, unsure, seen, r = 0, 0, 0, set(), random.Random(7)
    for i, t in enumerate(refunds):
        start, o = len(LOG), ORDERS[truth_id(t)]
        for attempt in range(3 if mode != 'never retry' else 1):           # up to 3 tries on a timeout
            out = flaky_refund(truth_id(t), o['amount'], 
                               key=f'task-{i}' if mode == 'retry with a key' else None, seen=seen, r=r)
            if 'ok' in out: break
        unsure += 'error' in out
        n = len(LOG[start:]); extra += n - 1; money += (n - 1) * o['amount']
    print(f'{mode:17} {len(refunds)} refunds: duplicate refunds {extra:3}  ({money:5} dollars paid out again)   ended unsure {unsure:3}')`;
const OUT_RETRY = String.raw`retry blindly     53 refunds: duplicate refunds  16  (  850 dollars paid out again)   ended unsure   0
retry with a key  53 refunds: duplicate refunds   0  (    0 dollars paid out again)   ended unsure   0
never retry       53 refunds: duplicate refunds   0  (    0 dollars paid out again)   ended unsure  14`;
const PY_HUMAN = String.raw`# 8. Human approval for risky actions: refunds over a limit wait for a person
real_refund = TOOLS['issue_refund']
def run_with_gate(task, limit, seed):
    asked = []
    def gated(order_id, amount):                         # a person checks the order against the policy before money moves
        if amount <= limit: return real_refund(order_id, amount)
        asked.append(1); o = ORDERS[order_id]
        if o['status'] == 'delivered' and o['days_ago'] <= 30 and order_id == truth_id(task): return real_refund(order_id, amount)
        return {'error': 'refund rejected by reviewer'}
    TOOLS['issue_refund'] = gated
    try: ans, eff, trace = run_agent(task, slip=0.10, seed=seed)
    finally: TOOLS['issue_refund'] = real_refund
    return ans, eff, len(asked)
money_tasks = [t for t in TASKS if t['kind'] in ('refund', 'replace')]
for label, limit in (('no approval', 10 ** 9), ('approve over 50', 50), ('approve every refund', 0)):
    bad, asks = 0, 0
    for i, t in enumerate(money_tasks):
        for j in range(5):
            ans, eff, n = run_with_gate(t, limit, seed=10 * i + j); asks += n
            bad += sum(e[2] for e in eff if e[0] == 'refund' and e not in expected(t)[1])   # money paid that should not have been
    runs = 5 * len(money_tasks)
    print(f'{label:21} wrong refunds {bad / runs * 100:6.0f} dollars per 100 tasks   people asked {asks / runs * 100:5.1f} times per 100 tasks')`;
const OUT_HUMAN = String.raw`no approval           wrong refunds    277 dollars per 100 tasks   people asked   0.0 times per 100 tasks
approve over 50       wrong refunds    105 dollars per 100 tasks   people asked   8.6 times per 100 tasks
approve every refund  wrong refunds      0 dollars per 100 tasks   people asked  27.1 times per 100 tasks`;
const PY_PATTERN = String.raw`# 9. Evaluator and optimizer: one call drafts the customer reply, another checks it, then revise
CHECKS = ['names the order number', 'states the outcome', 'under 60 words', 'promises no dates']
er = random.Random(9)
def draft(): return {c for c in CHECKS if er.random() < 0.25}                     # stand-in writer: misses each rule 25% of the time
def revise(missed, found):                                # fixes 80% of what was flagged, rarely breaks something else
    return {c for c in CHECKS if (c in found and er.random() < 0.2) or c in missed - found or (c not in missed and er.random() < 0.05)}
def checker(missed): return {c for c in missed if er.random() < 0.9}              # stand-in checker: catches 90% of problems
for rounds in (0, 1, 2, 3):
    passed, calls = [], []
    for _ in range(2000):
        missed, n = draft(), 1
        for _ in range(rounds):
            found = checker(missed); n += 1
            if not found: break                          # the checker is happy: stop early
            missed = revise(missed, found); n += 1
        passed.append(not missed); calls.append(n)
    print(f'up to {rounds} review rounds: reply meets all 4 rules {np.mean(passed):6.1%}   model calls {np.mean(calls):4.2f}')`;
const OUT_PATTERN = String.raw`up to 0 review rounds: reply meets all 4 rules  29.7%   model calls 1.00
up to 1 review rounds: reply meets all 4 rules  70.7%   model calls 2.62
up to 2 review rounds: reply meets all 4 rules  84.9%   model calls 3.52
up to 3 review rounds: reply meets all 4 rules  90.5%   model calls 3.84`;
const PY_EVAL = String.raw`# 10. Evaluating an agent: run each task several times, score outcomes and the path taken
from math import comb
N = 8
results, calls, extra = [], [], []
for i, t in enumerate(TASKS):
    wins = 0
    for j in range(N):
        ans, eff, trace = run_agent(t, slip=0.05, verify=True, seed=100 * i + j)
        wins += success(t, ans, eff); calls.append(len(trace) + 1)
        extra.append(len(trace) - len(run_agent(t)[2]))   # tool calls beyond the error-free path
    results.append(wins)
c = np.array(results)
print(f'{len(TASKS)} tasks x {N} runs   model calls per run {np.mean(calls):4.2f}   extra tool calls per run {np.mean(extra):4.2f}')
for k in (1, 2, 4, 8):
    at_least_one = np.mean([1 - comb(N - x, k) / comb(N, k) for x in c])   # pass@k: any of k tries works
    all_k = np.mean([comb(x, k) / comb(N, k) for x in c])                    # pass^k: all k tries work
    print(f'k {k}: pass@k {at_least_one:6.1%}   pass^k {all_k:6.1%}')
print(f'tasks that failed at least once: {np.mean(c < N):.1%}, every time: {np.mean(c == 0):.1%}')`;
const OUT_EVAL = String.raw`600 tasks x 8 runs   model calls per run 2.83   extra tool calls per run 0.07
k 1: pass@k  97.4%   pass^k  97.4%
k 2: pass@k  99.9%   pass^k  95.0%
k 4: pass@k 100.0%   pass^k  90.5%
k 8: pass@k 100.0%   pass^k  83.3%
tasks that failed at least once: 16.7%, every time: 0.0%`;
const AGT_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. Errors compound
p, n = 0.97, 8
print(f'P1 {p} per step over {n} steps: {p ** n:.1%}; for 90% over 10 steps each step needs {0.9 ** (1 / 10):.2%}')

# P2. Input tokens when every call re-reads the history
system, per_step, calls = 500, 200, 6
total = sum(system + per_step * i for i in range(calls))
print(f'P2 call sizes {[system + per_step * i for i in range(calls)]}; total {total} input tokens')

# P3. pass@k and pass^k from 10 runs with 7 successes
def comb(n, k):
    out = 1
    for i in range(k): out = out * (n - i) // (i + 1)
    return out
n, c, k = 10, 7, 3
print(f'P3 pass@1 {c / n:.0%}, pass@{k} {1 - comb(n - c, k) / comb(n, k):.1%}, pass^{k} {comb(c, k) / comb(n, k):.1%}')

# P4. Blind retries on a payment tool: 200 refunds, 5% of replies lost, up to 3 tries
refunds, lost = 200, 0.05
extra = refunds * (lost + lost ** 2)             # a second try after one lost reply, a third after two
print(f'P4 about {extra:.1f} duplicate refunds expected; an idempotency key makes it 0')

# P5. Approval over 50 dollars: which refunds wait for a person, and what wrong money still goes out?
refunds = [(20, False), (120, True), (35, True), (80, False), (50, True), (200, False)]   # (amount, wrong?)
asked = [a for a, w in refunds if a > 50]
slipped = sum(a for a, w in refunds if w and a <= 50)
print(f'P5 people check {len(asked)} refunds {asked}; wrong money that still goes out: {slipped} dollars')`;
const AGT_OUT_PRACTICE = String.raw`P1 0.97 per step over 8 steps: 78.4%; for 90% over 10 steps each step needs 98.95%
P2 call sizes [500, 700, 900, 1100, 1300, 1500]; total 6000 input tokens
P3 pass@1 70%, pass@3 99.2%, pass^3 29.2%
P4 about 10.5 duplicate refunds expected; an idempotency key makes it 0
P5 people check 3 refunds [120, 80, 200]; wrong money that still goes out: 85 dollars`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['the agent loop', PY_LOOP],
  ['workflow or agent', PY_FLOW],
  ['errors compound', PY_COMPOUND],
  ['checking tool results', PY_CHECK],
  ['stop conditions', PY_STOP],
  ['token growth', PY_TOKENS],
  ['safe retries', PY_RETRY],
  ['human approval', PY_HUMAN],
  ['evaluator and optimizer', PY_PATTERN],
  ['evaluating agents', PY_EVAL],
  ['practice: solutions', AGT_PY_PRACTICE],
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

const AGT_QA = [
  card('1. What is an AI agent?', 'A system where a model decides what to do next in a loop: it reads the goal and what has happened so far, picks an action (usually a tool call), sees the result, and repeats until it gives a final answer or hits a stop condition. The parts are the model, tools, the loop, memory (at least the history) and stop rules. Here one task took four steps: find the customer’s orders, look one up, check stock, refund (step 1).'),
  card('2. When would you use a workflow instead of an agent?', 'When the steps are known in advance. A workflow is code that fixes the path and uses the model only where judgement is needed, so it is cheaper, faster and easier to test. Here the workflow matched the agent on tasks with an order number (96.0% vs 95.7%) with 0.67 model calls instead of 2.29, but failed every vague task (0.0%) that the agent handled at 97.0% (step 2). Start with a workflow; use an agent when the path really varies.'),
  card('3. Why do long agent tasks fail more often?', 'Errors compound: if each step succeeds with probability p, n steps all succeed with roughly p to the power n. At 95% per step, 10 steps succeed 59.4% and 20 steps 36.0%. In the shop, at a 5% slip rate, 2-call tasks were right 96.9% and 5-call tasks 86.4% (step 3). So shorten paths, make each step more reliable, and add checks.'),
  card('4. How do you make an agent more reliable?', 'Check each tool result against what you asked before acting on it, validate arguments, re-read the policy before an irreversible step, and keep the toolset small and well described. Checking that the looked-up order matched the request raised accuracy from 90.2% to 95.1% at a 10% slip rate and cut actions on the wrong order from 1.9% to 0, for about 0.1 extra tool calls (step 4).'),
  card('5. How do you stop an agent that is stuck?', 'Give it stop conditions: a maximum number of steps, a time or token budget, and detection of the same call repeated. Then hand over to a person or return a clear failure. During a simulated outage, no limit gave a mean of 21 model calls and up to 100; a limit of 10 capped it at 10; adding a 3-repeat check cut the mean to 4.4 (step 5). Trade-off: stopping sooner gives up some tasks that persistence would have finished.'),
  card('6. Why does agent cost grow faster than the number of steps?', 'Each model call re-sends the system prompt, tool definitions and the whole history, so input tokens grow roughly with the square of the steps. With 150-token tool results, 10 steps read 12,130 input tokens and 40 steps 138,520; keeping only the last 3 results in full cut 40 steps to 48,610 (step 6). Prompt caching, trimming or summarising old results, and smaller tool outputs all help.'),
  card('7. What can go wrong when an agent retries a tool call?', 'If the action already happened and only the reply was lost, a blind retry repeats it: 53 refunds with 20% lost replies led to 16 duplicate refunds (850 dollars). Never retrying left 14 refunds in an unknown state. An idempotency key lets the tool recognise a repeat and do nothing, so retries are safe: 0 duplicates (step 7). Reads can be retried freely; writes need keys.'),
  card('8. Where should a human be in the loop?', 'Before actions that are costly, irreversible or high-risk: payments, deletions, messages sent to customers. With a 10% slip rate, no approval let 277 dollars of wrong refunds through per 100 tasks; approving refunds over 50 cut it to 105 with 8.6 approvals per 100 tasks; approving every refund cut it to 0 with 27.1 (step 8). Set the limit by what a mistake costs and how much reviewing costs.'),
  card('9. Name some common agent patterns.', 'Prompt chaining (fixed steps), routing (classify, then a specialised path), parallelisation (several calls at once, then combine), orchestrator and workers (one model splits the work), and evaluator and optimizer (one call drafts, another checks, then revise). The last raised replies meeting all 4 rules from 29.7% to 84.9% with 2 review rounds, for 3.5 model calls instead of 1 (step 9). Full agents are the most flexible and the hardest to control.'),
  card('10. How do you evaluate an agent?', 'Run each task several times and measure the outcome (did the right thing happen, including side effects), the path (steps, tool errors, extra calls) and cost and latency. Report pass^k, the chance that all k tries succeed, as well as pass@1: here pass@1 was 97.4% but pass^8 only 83.3%, and 16.7% of tasks failed at least once in 8 runs (step 10). Customers see every run, so consistency matters.'),
];

const AGT_PRACTICE_CARDS = [
  card('P1. Compounding', 'A step succeeds 97% of the time. How often does an 8-step task succeed? How reliable must each step be for a 10-step task to succeed 90% of the time?'),
  card('P2. Token growth', 'The system prompt and tools are 500 tokens and each step adds 200 tokens of history. How many input tokens do 6 model calls read in total?'),
  card('P3. pass@k and pass^k', 'An agent solved a task in 7 of 10 runs. Estimate pass@1, pass@3 and pass^3.'),
  card('P4. Retrying payments', '200 refunds; 5% of the time the reply is lost after the refund went through. The agent retries blindly up to 3 times. About how many duplicate refunds will there be?'),
  card('P5. Approval limit', 'Refunds of 20 (fine), 120 (wrong), 35 (wrong), 80 (fine), 50 (wrong) and 200 (fine) dollars. With approval for refunds over 50, which do people check, and how much wrong money still goes out?'),
  card('Say it out loud', 'In one minute: “Design an agent that handles refund requests for an online shop. What would you build, and how would you keep it safe and measure it?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '11-agent-architecture',
  code,
  factsTitle: 'Agent Architecture',
  factsFoot: 'An agent is a model choosing actions in a loop: read the goal and history, call a tool, observe, repeat, stop. Prefer a workflow when the steps are known. Keep paths short, check every result, set stop conditions, watch token growth, make writes idempotent, put people in front of risky actions, and measure consistency with pass^k.',
  steps: [
  {
    label: 'The loop',
    title: 'An agent is a model choosing actions in a loop',
    kind: 'Concept',
    body: [
      'A chatbot answers once. An <strong>agent</strong> works toward a goal in a <strong>loop</strong>: the model reads the goal and everything so far, chooses one action (usually a <strong>tool call</strong>), your code runs the tool, the result is added to the history, and the model chooses again. It stops when it gives a <strong>final answer</strong> or hits a limit.',
      'Our toy shop has 100 customers, 300 orders and five tools: find_orders, lookup_order, check_stock, issue_refund and ship_replacement. The task “customer c42 wants a replacement fan” took four steps: find their orders, look up the fan order, see that fans are out of stock, and refund 120 dollars instead.',
      'The parts of every agent are the same: a <strong>model</strong> that decides, <strong>tools</strong> that read or change the world, the <strong>loop</strong> that runs them, <strong>memory</strong> (at least the history), and <strong>stop rules</strong>. With no mistakes our agent got all 600 test tasks right; the rest of the lesson adds mistakes and shows what keeps an agent reliable.',
    ],
    example: { title: 'One turn of the loop', steps: [
      'Model reads goal + history.',
      'Model returns a tool call.',
      'Your code runs the tool.',
      'Result goes into the history; repeat.',
    ] },
    note: { title: 'In AI', text: 'This is the ReAct pattern (reason, act, observe) behind the OpenAI Agents SDK, Claude’s tool use, LangGraph agents and coding agents. The model never runs anything itself: it only says which tool to call with which arguments.' },
    plain: [
      { term: 'agent', means: 'A model that picks its own next step in a loop.', everyday: 'An assistant you give a goal, not a script.', ai: 'Model + tools + loop.' },
      { term: 'tool', means: 'A function the model can ask your code to run.', everyday: 'A phone the assistant can use.', ai: 'Function or API.' },
      { term: 'observation', means: 'The result of a tool call, fed back to the model.', everyday: 'What the assistant heard back.', ai: 'Tool result.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Tools', value: '5' },
      { label: 'Demo task', value: '4 tool calls' },
      { label: 'Outcome', value: 'refund 120 dollars', hot: true },
      { label: 'No slips', value: '600 of 600 right' },
    ],
    view: () => row(
      table({ title: 'replacement fan for customer c42', cols: ['tool', 'learns'],
        rows: [['find_orders', 'fan order 1126'], ['lookup_order', 'delivered 22 days ago'], ['check_stock', '0 fans'], ['issue_refund', '120 dollars']], lead: (i) => ['step 1', 'step 2', 'step 3', 'step 4'][i], rowTone: (i) => (i === 3 ? 'hot' : '') }),
      col(codeBox(PY_LOOP, 'python', 'agent_loop.py'), output(OUT_LOOP, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Workflow or agent',
    title: 'Use a workflow when you know the steps',
    kind: 'Step',
    body: [
      'A <strong>workflow</strong> is code that fixes the steps and calls the model only where judgement is needed. An <strong>agent</strong> lets the model choose the steps. Both use LLMs; the difference is who decides the path.',
      'On tasks that gave an order number, a workflow was as accurate as the agent (<strong>96.0%</strong> against 95.7%) with 0.67 model calls per task instead of 2.29, so it was cheaper and faster. On vague tasks (“refund my lamp”) the workflow had no path and got <strong>0%</strong>, while the agent searched the customer’s orders and got 97.0%.',
      'The usual advice is to start with the simplest thing that works: one model call, then a workflow, and an agent only where the path really varies from task to task. Many production “agents” are workflows with an agent inside one step.',
    ],
    example: { title: 'Choose', steps: [
      'Steps known in advance: workflow.',
      'Steps depend on what you find: agent.',
      'Need tight cost and testing: workflow.',
      'Mix: workflow with an agent step.',
    ] },
    note: { title: 'Interview tip', text: 'If asked to design an agent, first ask whether it needs to be one. Saying “I would start with a workflow, measure where it fails, and add agent steps only there” is a strong, practical answer.' },
    plain: [
      { term: 'workflow', means: 'Code-defined steps with model calls inside.', everyday: 'A checklist.', ai: 'Prompt chain, pipeline.' },
      { term: 'autonomy', means: 'How much the model decides by itself.', everyday: 'How much you let a new hire decide.', ai: 'Workflow to agent.' },
      { term: 'path', means: 'The sequence of steps a task takes.', everyday: 'The route.', ai: 'Trajectory.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Workflow, order number', value: '96.0%, 0.67 calls' },
      { label: 'Agent, order number', value: '95.7%, 2.29 calls' },
      { label: 'Workflow, vague', value: '0.0%', hot: true },
      { label: 'Agent, vague', value: '97.0%' },
    ],
    view: () => row(
      table({ title: 'right, and model calls per task', cols: ['order number', 'vague', 'model calls'],
        rows: [['96.0%', '0.0%', '0.67'], ['95.7%', '97.0%', '2.29 / 3.20']], lead: (i) => ['workflow', 'agent'][i], rowTone: (i) => (i === 0 ? 'a' : 'b') }),
      col(codeBox(PY_FLOW, 'python', 'workflow_vs_agent.py'), output(OUT_FLOW, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Errors compound',
    title: 'Every extra step is another chance to fail',
    kind: 'Step',
    body: [
      'An agent succeeds only if every step does. If each step works with probability p, n steps all work with about <strong>p to the power n</strong>. At 99% per step, 20 steps succeed 81.4% of the time. At 95%, 10 steps succeed only <strong>59.4%</strong>, and 50 steps 7.4%.',
      'The shop shows the same thing. With the model slipping 5% of the time (misreading an order number or misjudging the 30-day policy), tasks that needed 2 model calls were right 96.9% of the time and tasks that needed 5 were right <strong>86.4%</strong>. At a 10% slip rate, 5-call tasks fell to 76.4%.',
      'So long autonomous runs need very reliable steps. Shorten paths (better tools that do more per call), make each step more reliable (clear prompts, validation), and add checkpoints where errors are caught before they spread.',
    ],
    example: { title: 'Quick estimate', steps: [
      'p = 0.95, n = 10.',
      '0.95¹⁰ ≈ 0.60.',
      'For 90% at n = 10, p ≈ 0.99.',
      'Each nine of reliability matters.',
    ] },
    note: { title: 'In AI', text: 'Benchmarks of long tasks (such as METR’s task-length studies and SWE-bench) show success falling as tasks need more steps, which is why agent products add checkpoints, tests and human review on long work.' },
    plain: [
      { term: 'compounding', means: 'Small per-step errors multiplying over many steps.', everyday: 'A 1% error each day adds up.', ai: 'p to the power n.' },
      { term: 'slip', means: 'One wrong step: a wrong argument or judgement.', everyday: 'A typo in a form.', ai: 'Step error.' },
      { term: 'checkpoint', means: 'A place where work is checked before going on.', everyday: 'Proofreading a page before printing the book.', ai: 'Validation step.' },
    ],
    lines: part(3),
    facts: [
      { label: '95% x 10 steps', value: '59.4%', hot: true },
      { label: '99% x 20 steps', value: '81.4%' },
      { label: 'Shop 2 calls, 5%', value: '96.9%' },
      { label: 'Shop 5 calls, 5%', value: '86.4%' },
    ],
    view: () => row(
      table({ title: 'task success by steps', cols: ['5 steps', '10 steps', '20 steps'],
        rows: [['95.3%', '90.4%', '81.4%'], ['77.9%', '59.4%', '36.0%'], ['59.1%', '35.6%', '12.3%']], lead: (i) => ['99% per step', '95% per step', '90% per step'][i], rowTone: (i) => (i === 2 ? 'drop' : '') }),
      col(codeBox(PY_COMPOUND, 'python', 'compounding.py'), output(OUT_COMPOUND, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : i === 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Check results',
    title: 'Observe before acting: check each tool result',
    kind: 'Step',
    body: [
      'Tools return what they were asked for, not what you meant. When the model misread an order number, lookup_order happily returned <strong>someone else’s order</strong>, and an agent that trusted it went on to refund or ship the wrong one.',
      'We made the agent check that the order it got back is the one in the task, and look it up again if not. At a 10% slip rate, accuracy rose from 90.2% to <strong>95.1%</strong>, actions on the wrong order fell from 1.9% to <strong>0</strong>, and it cost about 0.1 extra tool calls per task.',
      'In a real agent, checks live in two places: in your code (validate arguments, compare IDs, refuse impossible actions) and in the prompt (tell the model to confirm key facts before irreversible steps). Code checks are cheaper and do not slip.',
    ],
    example: { title: 'Before a write', steps: [
      'Does the result match the request?',
      'Are the arguments valid?',
      'Does the policy allow it?',
      'Only then change anything.',
    ] },
    note: { title: 'Interview tip', text: 'Say where you would put validation: tools should check their own inputs and return clear errors the model can act on, such as “order 1043 belongs to another customer”, instead of failing silently.' },
    plain: [
      { term: 'verification', means: 'Checking a result before relying on it.', everyday: 'Reading back an order over the phone.', ai: 'Self-check.' },
      { term: 'side effect', means: 'A change in the world, like a refund.', everyday: 'Money actually leaving.', ai: 'Write action.' },
      { term: 'validation', means: 'Code that rejects bad inputs.', everyday: 'A form that will not take a wrong date.', ai: 'Guard in the tool.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Trusts, 10% slips', value: '90.2%' },
      { label: 'Checks, 10% slips', value: '95.1%', hot: true },
      { label: 'Wrong order acted on', value: '1.9% → 0%' },
      { label: 'Extra tool calls', value: '+0.12' },
    ],
    view: () => row(
      table({ title: 'agent with slips', cols: ['5% slips', '10% slips', 'wrong order'],
        rows: [['95.2%', '90.2%', '1.9%'], ['97.9%', '95.1%', '0.0%']], lead: (i) => ['trusts results', 'checks results'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_CHECK, 'python', 'check_results.py'), output(OUT_CHECK, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Stop conditions',
    title: 'Step limits and repeat checks keep a stuck agent from running forever',
    kind: 'Step',
    body: [
      'An agent can get stuck: a tool keeps failing, the model keeps trying the same call, or it never decides it is done. Without limits that means unbounded cost and a user waiting forever. Every agent needs <strong>stop conditions</strong>: a maximum number of steps, a time or token budget, and a check for the same call repeated.',
      'On a normal day with 10% timeouts, limits changed nothing: every task finished within 6 calls. During an outage with 95% timeouts, no limit meant a mean of <strong>21 model calls</strong> and up to 100. A limit of 10 capped it; adding a rule that hands over after 3 identical calls cut the mean to <strong>4.4</strong>.',
      'There is a trade-off: stopping sooner hands more tasks to people (85.3% here) that persistence would have finished. Choose limits from what a stuck run costs, and always end with a clear handover, not silence.',
    ],
    example: { title: 'Stop when', steps: [
      'The model gives a final answer.',
      'Steps, tokens or time run out.',
      'The same call repeats N times.',
      'Then hand over with what is known.',
    ] },
    note: { title: 'In AI', text: 'Agent frameworks expose these limits: max_turns in the OpenAI Agents SDK, recursion_limit in LangGraph, max_iterations in LangChain agents. Production systems also set timeouts per tool and per run.' },
    plain: [
      { term: 'stop condition', means: 'A rule that ends the loop.', everyday: 'A time limit on a meeting.', ai: 'Max steps, budget.' },
      { term: 'loop detection', means: 'Noticing the same action repeating.', everyday: 'Redialling a dead number.', ai: 'Repeat check.' },
      { term: 'handover', means: 'Passing the task to a person with context.', everyday: 'Escalating to a manager.', ai: 'Fallback.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Outage, no limit', value: 'mean 21, worst 100', hot: true },
      { label: 'Limit 10', value: 'mean 8.6' },
      { label: '+ repeat check', value: 'mean 4.4' },
      { label: 'Normal day', value: 'no change' },
    ],
    view: () => row(
      table({ title: 'outage, 95% timeouts', cols: ['right', 'handed over', 'calls mean / worst'],
        rows: [['99.8%', '0.2%', '21.0 / 100'], ['36.8%', '63.2%', '8.6 / 10'], ['14.7%', '85.3%', '4.4 / 6']], lead: (i) => ['no limit', 'limit 10', '+ 3 repeats'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_STOP, 'python', 'stop_conditions.py'), output(OUT_STOP, { title: 'Output', tone: (i) => (i === 3 ? 'drop' : i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Token growth',
    title: 'Every call re-reads the history, so cost grows faster than steps',
    kind: 'Step',
    body: [
      'The model keeps nothing between calls. Each call re-sends the instructions, the <strong>tool definitions</strong> and the <strong>whole history</strong>. Our 4-step task read 3,088 input tokens over 5 calls, even though the tools and results were small.',
      'With 150-token tool results, input tokens grow roughly with the <strong>square</strong> of the steps: 10 steps read 12,130 tokens, 40 steps <strong>138,520</strong>, and the last call alone was 6,388. Keeping only the last 3 results in full and replacing older ones with a short note cut 40 steps to 48,610.',
      'Ways to control it: return small, focused tool results; trim or summarise old results; use prompt caching for the fixed prefix (instructions and tools); and split long tasks into sub-tasks with fresh context. Agent Memory goes deeper.',
    ],
    example: { title: 'Total input tokens', steps: [
      'Call i reads base + i × step tokens.',
      'Sum over n calls ≈ n·base + step·n²/2.',
      'Double the steps: about 4x the tokens.',
      'Trim history to keep it near linear.',
    ] },
    note: { title: 'Interview tip', text: 'When estimating agent cost, count input tokens per call including the history, not just the final answer. Mention prompt caching: providers bill cached prefix tokens at a fraction of the normal price.' },
    plain: [
      { term: 'context', means: 'Everything the model reads on one call.', everyday: 'The whole email thread.', ai: 'Prompt + history.' },
      { term: 'prompt caching', means: 'Reusing an unchanged prompt prefix cheaply.', everyday: 'Not re-reading the manual every time.', ai: 'Cheaper input.' },
      { term: 'summarisation', means: 'Replacing old history with a short note.', everyday: 'Minutes instead of a recording.', ai: 'Context management.' },
    ],
    lines: part(6),
    facts: [
      { label: '4-step task', value: '3,088 tokens' },
      { label: '10 steps', value: '12,130' },
      { label: '40 steps', value: '138,520', hot: true },
      { label: '40, trimmed', value: '48,610' },
    ],
    view: () => row(
      table({ title: 'total input tokens', cols: ['full history', 'keep last 3'],
        rows: [['4,190', '4,055'], ['12,130', '9,295'], ['39,260', '20,900'], ['138,520', '48,610']], lead: (i) => ['5 steps', '10 steps', '20 steps', '40 steps'][i], rowTone: (i) => (i === 3 ? 'hot' : '') }),
      col(codeBox(PY_TOKENS, 'python', 'token_growth.py'), output(OUT_TOKENS, { title: 'Output', tone: (i) => (i === 5 ? 'hot' : i === 0 ? 'a' : '') })),
    ),
  },
  {
    label: 'Safe retries',
    title: 'Retries and side effects: use idempotency keys',
    kind: 'Step',
    body: [
      'Tools fail: timeouts, rate limits, dropped connections. Retrying a <strong>read</strong> is harmless. Retrying a <strong>write</strong> is dangerous, because the action may have happened and only the reply was lost.',
      'We gave the refund tool a 20% chance of losing its reply after paying. Retrying blindly on 53 refunds paid <strong>16 refunds twice</strong> (850 dollars). Never retrying avoided that but left 14 refunds in an unknown state. Sending an <strong>idempotency key</strong> (one key per intended refund) let the tool spot repeats and do nothing: <strong>0</strong> duplicates and nothing unknown.',
      'Design write tools for agents this way: accept a key, return the existing result on a repeat, and make the tool’s answer say clearly what happened. Payment APIs such as Stripe work exactly like this.',
    ],
    example: { title: 'Idempotent write', steps: [
      'Agent sends key task-17.',
      'Tool pays and stores the key.',
      'Reply lost; agent retries with task-17.',
      'Tool sees the key and returns “done”.',
    ] },
    note: { title: 'In AI', text: 'Durable agent runtimes (Temporal, LangGraph checkpoints, workflow engines) replay steps after a crash, which is only safe when the tools they call are idempotent.' },
    plain: [
      { term: 'idempotent', means: 'Doing it twice has the same effect as once.', everyday: 'Pressing a lift button again.', ai: 'Safe to retry.' },
      { term: 'idempotency key', means: 'A unique ID sent with a request to spot repeats.', everyday: 'A receipt number.', ai: 'Dedup key.' },
      { term: 'retry', means: 'Trying a failed call again.', everyday: 'Calling back.', ai: 'With backoff.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Blind retries', value: '16 duplicates', hot: true },
      { label: 'Paid out again', value: '850 dollars' },
      { label: 'With a key', value: '0 duplicates' },
      { label: 'Never retry', value: '14 unknown' },
    ],
    view: () => row(
      table({ title: '53 refunds, 20% lost replies', cols: ['duplicates', 'dollars', 'unknown'],
        rows: [['16', '850', '0'], ['0', '0', '0'], ['0', '0', '14']], lead: (i) => ['retry blindly', 'retry with a key', 'never retry'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') }),
      col(codeBox(PY_RETRY, 'python', 'safe_retries.py'), output(OUT_RETRY, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Human approval',
    title: 'Put a person in front of costly actions',
    kind: 'Step',
    body: [
      'Some actions are too costly to leave entirely to a model: payments, deleting data, emailing customers. A common design is <strong>human in the loop</strong>: the agent prepares the action and a person approves it, either for every such action or above a limit.',
      'With the model slipping 10% of the time, refunds that should not have been paid came to <strong>277 dollars per 100 tasks</strong>. Requiring approval for refunds over 50 dollars cut that to 105, with people asked 8.6 times per 100 tasks. Approving every refund cut it to <strong>0</strong>, at 27.1 approvals per 100 tasks.',
      'Pick the limit from two costs: what a mistake costs and what a review costs. Make approvals easy to give (show the order, the policy and the proposed action) and log every decision, so you can later raise the limit where the agent proves reliable.',
    ],
    example: { title: 'Approval flow', steps: [
      'Agent proposes: refund 120 dollars.',
      'Shows order, policy, reason.',
      'Person approves or rejects.',
      'Agent continues with the answer.',
    ] },
    note: { title: 'Interview tip', text: 'Relate permissions to risk: read tools run freely, reversible writes run with logging, irreversible or costly writes need approval. Also give the agent only the tools and scopes the task needs (least privilege).' },
    plain: [
      { term: 'human in the loop', means: 'A person approves some actions.', everyday: 'A manager signs off big expenses.', ai: 'Approval step.' },
      { term: 'least privilege', means: 'Only the access a task needs.', everyday: 'A visitor badge, not a master key.', ai: 'Scoped tools.' },
      { term: 'guardrail', means: 'A rule that blocks unsafe actions.', everyday: 'A spending limit on a card.', ai: 'Policy check.' },
    ],
    lines: part(8),
    facts: [
      { label: 'No approval', value: '277 dollars wrong', hot: true },
      { label: 'Approve over 50', value: '105, 8.6 asks' },
      { label: 'Approve all', value: '0, 27.1 asks' },
      { label: 'Per', value: '100 tasks' },
    ],
    view: () => row(
      table({ title: 'per 100 money tasks, 10% slips', cols: ['wrong refunds', 'approvals'],
        rows: [['277 dollars', '0'], ['105 dollars', '8.6'], ['0 dollars', '27.1']], lead: (i) => ['no approval', 'over 50', 'every refund'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_HUMAN, 'python', 'human_approval.py'), output(OUT_HUMAN, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Patterns',
    title: 'Evaluator and optimizer: draft, check, revise',
    kind: 'Step',
    body: [
      'Between a single call and a full agent sit a few common <strong>patterns</strong>: prompt chaining (fixed steps), routing (classify, then send to a specialised prompt), parallelisation (several calls at once, then combine), orchestrator and workers (one model splits the work), and <strong>evaluator and optimizer</strong> (one call drafts, another checks, then revise).',
      'We tried the last one on the customer reply, which must follow 4 rules (name the order, state the outcome, stay under 60 words, promise no dates). A single draft met all four only <strong>29.7%</strong> of the time. One review round raised it to 70.7%, two to <strong>84.9%</strong>, three to 90.5%.',
      'Each round costs model calls: 3.5 calls on average for two rounds instead of 1, and gains shrink each round. Use checks in code where you can (word counts, required fields), and stop as soon as the checker is satisfied.',
    ],
    example: { title: 'Common patterns', steps: [
      'Chain: A, then B, then C.',
      'Route: classify, then specialist.',
      'Parallel: several calls, combine.',
      'Evaluate and optimise: draft, check, fix.',
    ] },
    note: { title: 'In AI', text: 'Anthropic’s “Building effective agents” describes these patterns; most production systems combine them, for example a router in front of workflows, with an agent used only for open-ended requests.' },
    plain: [
      { term: 'routing', means: 'Sending each request to the right handler.', everyday: 'A receptionist directing calls.', ai: 'Classifier first.' },
      { term: 'orchestrator', means: 'A model that splits work for workers.', everyday: 'A project lead.', ai: 'Planner.' },
      { term: 'evaluator', means: 'A step that checks another step’s output.', everyday: 'An editor.', ai: 'Critic, judge.' },
    ],
    lines: part(9),
    facts: [
      { label: 'One draft', value: '29.7%' },
      { label: '1 round', value: '70.7%' },
      { label: '2 rounds', value: '84.9%, 3.5 calls', hot: true },
      { label: '3 rounds', value: '90.5%' },
    ],
    view: () => row(
      table({ title: 'reply meets all 4 rules', cols: ['meets rules', 'model calls'],
        rows: [['29.7%', '1.00'], ['70.7%', '2.62'], ['84.9%', '3.52'], ['90.5%', '3.84']], lead: (i) => ['0 rounds', '1 round', '2 rounds', '3 rounds'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_PATTERN, 'python', 'evaluator_optimizer.py'), output(OUT_PATTERN, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Evaluating agents',
    title: 'Run each task many times: pass@k and pass^k',
    kind: 'Step',
    body: [
      'Agents are not deterministic, so one run per task tells you little. Run each task several times and score the <strong>outcome</strong> (right answer and right side effects), the <strong>path</strong> (steps, tool errors, extra calls) and the <strong>cost</strong> (tokens, time).',
      'We ran all 600 tasks 8 times with a 5% slip rate and result checking. pass@1, the average success, was <strong>97.4%</strong>. pass@k (at least one of k tries works) rose to 100%, which suits tasks where you can retry and pick a winner. <strong>pass^k</strong> (all k tries work) fell to <strong>83.3%</strong> for k = 8: 16.7% of tasks failed at least once.',
      'For a customer-facing agent, pass^k is the honest number, because every customer gets one run. Keep a set of test tasks, as in RAG Evaluation, check side effects in a sandbox, and compare versions on the same tasks.',
    ],
    example: { title: 'From c successes in n runs', steps: [
      'pass@1 = c / n.',
      'pass@k = 1 − C(n−c, k) / C(n, k).',
      'pass^k = C(c, k) / C(n, k).',
      'Average over tasks.',
    ] },
    note: { title: 'In AI', text: 'τ-bench (tau-bench) introduced pass^k for customer-service agents; SWE-bench, GAIA and WebArena measure task success in realistic environments, and tracing tools record each run’s path for review.' },
    plain: [
      { term: 'pass@k', means: 'Chance at least one of k tries works.', everyday: 'Best of k attempts.', ai: 'With a picker.' },
      { term: 'pass^k', means: 'Chance all k tries work.', everyday: 'Getting it right every time.', ai: 'Consistency.' },
      { term: 'sandbox', means: 'A safe copy of the world to test in.', everyday: 'A practice kitchen.', ai: 'Test environment.' },
    ],
    lines: part(10),
    facts: [
      { label: 'pass@1', value: '97.4%' },
      { label: 'pass^8', value: '83.3%', hot: true },
      { label: 'Failed at least once', value: '16.7%' },
      { label: 'Model calls per run', value: '2.83' },
    ],
    view: () => row(
      col(
        table({ title: '600 tasks x 8 runs', cols: ['pass@k', 'pass^k'],
          rows: [['97.4%', '97.4%'], ['99.9%', '95.0%'], ['100%', '90.5%'], ['100%', '83.3%']], lead: (i) => ['k 1', 'k 2', 'k 4', 'k 8'][i], rowTone: (i) => (i === 3 ? 'hot' : '') }),
        callout('Use a workflow when you can, keep paths short, check every result, set stop limits, watch tokens, make writes idempotent, gate risky actions on people, and measure consistency with pass^k.', 'hot'),
      ),
      col(codeBox(PY_EVAL, 'python', 'evaluate_agent.py'), output(OUT_EVAL, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about agent architecture',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 2, 3 and 7 come up most: what an agent is, workflow or agent, why long tasks fail, and how to retry safely. Be ready to draw the loop on a whiteboard and estimate success with p to the power n.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, walk through one agent you would build end to end: its tools and their permissions, the loop and stop limits, checks before writes, idempotency keys, where people approve, how you trace runs, and how you measure pass^k and cost.' },
    view: () => row(col(...AGT_QA.slice(0, 5)), col(...AGT_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercise 1 is compounding; 2 is token growth; 3 is pass@k and pass^k; 4 is retries; 5 is an approval limit.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Build a small agent with plain API calls (no framework) over a fake API you write: three read tools and one write tool. Add result checks, a step limit, a repeat check, an idempotency key on the write and an approval step. Write 30 test tasks, run each 5 times, and report pass@1, pass^5, model calls and input tokens per task.' },
    lines: part(11),
    view: () => row(
      col(...AGT_PRACTICE_CARDS),
      col(
        codeBox(AGT_PY_PRACTICE, 'python', 'practice.py'),
        output(AGT_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
