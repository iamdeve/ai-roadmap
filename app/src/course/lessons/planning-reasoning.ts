// 11 · Planning & Reasoning: how agents think through multi-step work.
// Chain of thought, self-consistency, thinking budgets, decomposing a goal
// into a plan graph, ReAct vs plan-and-execute and replanning, Tree of
// Thoughts search, generate-then-verify, when not to think, whether written
// reasoning is faithful, and choosing a set-up by accuracy and cost.
// 11 Agent Architecture covers the agent loop itself.
//
// Every output below was printed by Python 3.13 with NumPy 2.5 (run, not
// typed). The problems, puzzles and schedules are made up in code. The model
// that reasons, proposes, judges and routes is a stand-in with error rates
// set in the code (marked there), not a real model. The plan graph, the
// Game of 24 solver and the schedule checker are real code. Snippets share
// a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_COT = String.raw`import graphlib, itertools, math, random
from fractions import Fraction
import numpy as np
# 1. Chain of thought: writing the steps down makes multi-step answers more reliable
OPS = {'+': lambda a, b: a + b, '-': lambda a, b: a - b, '*': lambda a, b: a * b}
def problem(r, k): return r.randint(2, 20), [(r.choice('+-*'), r.randint(2, 9)) for _ in range(k)]
def truth(p): x, ops = p; [x := OPS[o](x, n) for o, n in ops]; return x
def solve(p, cot, r, err_direct=0.15, err_cot=0.03):     # stand-in model; error rates per step are made up
    x, ops = p; lines = []
    for o, n in ops:
        y = OPS[o](x, n)
        if r.random() < (err_cot if cot else err_direct): y += r.choice([-10, -2, -1, 1, 2, 10])   # a slip
        lines.append(f'{x} {o} {n} = {y}'); x = y
    return x, lines, (6 + 12 * len(ops)) if cot else 6    # tokens written
r = random.Random(1); p = problem(r, 4)
ans, lines, _ = solve(p, True, random.Random(0))
print('problem: start at', p[0], 'then', ', '.join(f'{o}{n}' for o, n in p[1]), '| chain of thought:', '; '.join(lines), '| answer', ans, '| right', truth(p))
for k in (1, 2, 4, 8):
    probs = [problem(r, k) for _ in range(2000)]; res = {}
    for cot in (False, True):
        rr = random.Random(10 + k); got = [solve(q, cot, rr) for q in probs]
        res[cot] = (np.mean([g[0] == truth(q) for g, q in zip(got, probs)]), np.mean([g[2] for g in got]))
    print(f'{k} step{"s" if k > 1 else " "}: answer directly {res[False][0]:6.1%} ({res[False][1]:3.0f} tokens)   chain of thought {res[True][0]:6.1%} ({res[True][1]:3.0f} tokens)')`;
const OUT_COT = String.raw`problem: start at 6 then *3, -3, -9, -8 | chain of thought: 6 * 3 = 18; 18 - 3 = 15; 15 - 9 = 6; 6 - 8 = -2 | answer -2 | right -2
1 step : answer directly  85.2% (  6 tokens)   chain of thought  97.5% ( 18 tokens)
2 steps: answer directly  72.5% (  6 tokens)   chain of thought  93.8% ( 30 tokens)
4 steps: answer directly  53.9% (  6 tokens)   chain of thought  89.0% ( 54 tokens)
8 steps: answer directly  29.0% (  6 tokens)   chain of thought  78.2% (102 tokens)`;
const PY_VOTE = String.raw`# 2. Self-consistency: sample several chains and take the most common answer
from collections import Counter
r = random.Random(2); probs = [problem(r, 8) for _ in range(1000)]
tricky = set(r.sample(range(len(probs)), 200))          # made up: on 20% of problems the model shares one misconception
def sample_chain(i, rr):
    if i in tricky and rr.random() < 0.6: return truth(probs[i]) + 7          # the same wrong answer, chain after chain
    return solve(probs[i], True, rr)[0]
for n in (1, 3, 5, 11, 21):
    rr = random.Random(20); right = 0
    for i, q in enumerate(probs):
        votes = Counter(sample_chain(i, rr) for _ in range(n))     # each chain is a separate sample at temperature above 0
        right += votes.most_common(1)[0][0] == truth(q)
    print(f'{n:2} chain{"s" if n > 1 else " "}, majority vote: {right / len(probs):6.1%} right   tokens {n * 102:5,}')
for i in (min(set(range(1000)) - tricky), min(tricky)):
    rr = random.Random(5); same = Counter(sample_chain(i, rr) for _ in range(11))
    print(f'{"tricky" if i in tricky else "normal"} problem, 11 chains: answers and votes {dict(same.most_common())}, right {truth(probs[i])}')`;
const OUT_VOTE = String.raw` 1 chain , majority vote:  68.5% right   tokens   102
 3 chains, majority vote:  77.5% right   tokens   306
 5 chains, majority vote:  83.7% right   tokens   510
11 chains, majority vote:  82.6% right   tokens 1,122
21 chains, majority vote:  81.1% right   tokens 2,142
normal problem, 11 chains: answers and votes {336: 8, 343: 1, 224: 1, 742: 1}, right 336
tricky problem, 11 chains: answers and votes {605: 7, 599: 2, 598: 1, 596: 1}, right 598`;
const PY_BUDGET = String.raw`# 3. Thinking budgets: more reasoning tokens help, then level off
def think(q, budget, rr):                                # stand-in reasoning model with a token budget
    x, ops = q; written = min(len(ops), budget // 12); wrong = []
    for j, (o, n) in enumerate(ops):
        wrong.append(rr.random() < (0.03 if j < written else 0.15))      # steps it had no room to write are done "in its head"
    left = budget - 12 * written; stuck = rr.random() < 0.08   # 8% hold a misconception no re-check finds (made up)
    while left >= 12 * len(ops):                         # spare budget: re-check every step
        caught = [w and not stuck and rr.random() < 0.7 for w in wrong]          # catches a slip 70% of the time
        wrong = [(w and not c) or (not w and rr.random() < 0.01) for w, c in zip(wrong, caught)]   # rarely breaks a right step
        left -= 12 * len(ops)
        if not any(caught): break                        # found nothing this pass, so it stops thinking
    return not any(wrong), budget - left
r = random.Random(3); probs3 = [problem(r, 8) for _ in range(2000)]
for budget in (0, 48, 96, 192, 384, 768, 1536):
    rr = random.Random(30); res = [think(q, budget, rr) for q in probs3]
    print(f'budget {budget:5} tokens: right {np.mean([a for a, _ in res]):6.1%}   tokens used on average {np.mean([t for _, t in res]):5.0f}   about {np.mean([t for _, t in res]) / 60:4.1f} s at 60 tokens/s')`;
const OUT_BUDGET = String.raw`budget     0 tokens: right  26.4%   tokens used on average     0   about  0.0 s at 60 tokens/s
budget    48 tokens: right  45.3%   tokens used on average    48   about  0.8 s at 60 tokens/s
budget    96 tokens: right  77.4%   tokens used on average    96   about  1.6 s at 60 tokens/s
budget   192 tokens: right  84.5%   tokens used on average   192   about  3.2 s at 60 tokens/s
budget   384 tokens: right  85.2%   tokens used on average   208   about  3.5 s at 60 tokens/s
budget   768 tokens: right  85.2%   tokens used on average   208   about  3.5 s at 60 tokens/s
budget  1536 tokens: right  85.2%   tokens used on average   208   about  3.5 s at 60 tokens/s`;
const PY_PLAN = String.raw`# 4. Decompose a goal into a plan: steps, dependencies, and what can run in parallel
PLAN = {'research competitors': ([], 3), 'write copy': (['research competitors'], 2), 'pick colours': ([], 1),
        'design page': (['write copy', 'pick colours'], 4), 'build page': (['design page'], 5), 'set up analytics': ([], 1),
        'test on phones': (['build page'], 2), 'launch': (['test on phones', 'set up analytics'], 1)}   # hours, made up
ts = graphlib.TopologicalSorter({k: deps for k, (deps, _) in PLAN.items()}); ts.prepare(); waves = []
while ts.is_active():
    ready = list(ts.get_ready()); waves.append(ready); ts.done(*ready)
for i, w in enumerate(waves, 1): print(f'wave {i}: {w}')
finish = {}
for k in graphlib.TopologicalSorter({k: d for k, (d, _) in PLAN.items()}).static_order():
    finish[k] = max([finish[d] for d in PLAN[k][0]], default=0) + PLAN[k][1]
print(f'one step at a time: {sum(h for _, h in PLAN.values())} hours; independent steps in parallel: {finish["launch"]} hours (the longest chain)')
bad = dict(PLAN); bad['write copy'] = (['research competitors', 'design page'], 2)   # a plan the model got wrong
try: list(graphlib.TopologicalSorter({k: d for k, (d, _) in bad.items()}).static_order())
except graphlib.CycleError as e: print('a plan with a loop is rejected before running:', e.args[1])
missing = [d for k, (deps, _) in {**PLAN, 'send newsletter': (['write blog post'], 1)}.items() for d in deps if d not in PLAN]
print('a step that depends on a step nobody planned:', missing)`;
const OUT_PLAN = String.raw`wave 1: ['research competitors', 'pick colours', 'set up analytics']
wave 2: ['write copy']
wave 3: ['design page']
wave 4: ['build page']
wave 5: ['test on phones']
wave 6: ['launch']
one step at a time: 19 hours; independent steps in parallel: 17 hours (the longest chain)
a plan with a loop is rejected before running: ['write copy', 'design page', 'write copy']
a step that depends on a step nobody planned: ['write blog post']`;
const PY_REACT = String.raw`# 5. ReAct (decide each step after seeing the last result) vs plan-and-execute vs plan with replanning
def run(style, rr, steps=6, surprise=0.08, slip=0.03):  # made-up world: a step's result can force a change of plan
    calls = tokens = 0; ok = True; context = 300          # tokens in the first prompt
    if style != 'react': calls += 1; tokens += context; ok &= all(rr.random() > slip for _ in range(steps))   # write the whole plan
    for s in range(steps):
        if style == 'react':
            calls += 1; tokens += context; ok &= rr.random() > slip; context += 80   # one model call per step, history grows
        if rr.random() < surprise:                       # e.g. the item is out of stock, the meeting room is taken
            if style == 'plan-and-execute': ok = False   # follows the old plan anyway
            elif style == 'plan + replan': calls += 1; tokens += context + 80 * s; ok &= all(rr.random() > slip for _ in range(steps - s))
            else: ok &= rr.random() > slip              # ReAct sees the result and adapts in its next call
    return ok, calls + 1, tokens + context              # + a final answer call
for style in ('react', 'plan-and-execute', 'plan + replan'):
    rr = random.Random(50); res = [run(style, rr) for _ in range(5000)]
    print(f'{style:17} success {np.mean([a for a, _, _ in res]):6.1%}   model calls {np.mean([c for _, c, _ in res]):4.2f}   input tokens {np.mean([t for _, _, t in res]):6,.0f}')`;
const OUT_REACT = String.raw`react             success  82.7%   model calls 7.00   input tokens  3,780
plan-and-execute  success  51.7%   model calls 2.00   input tokens    600
plan + replan     success  79.6%   model calls 2.47   input tokens    835`;
const PY_SEARCH = String.raw`# 6. Search over plans (Tree of Thoughts) on the Game of 24: propose, judge, keep the best few
from functools import lru_cache
def moves(nums):
    out = []
    for i, j in itertools.permutations(range(len(nums)), 2):
        a, b, rest = nums[i], nums[j], [n for k, n in enumerate(nums) if k not in (i, j)]
        for o, v in (('+', a + b), ('-', a - b), ('*', a * b), ('/', a / b if b else None)):
            if v is not None and (o not in '+*' or i < j): out.append((f'{a}{o}{b}', tuple(sorted(rest + [v]))))
    return out
@lru_cache(None)
def solvable(nums): return nums == (24,) if len(nums) == 1 else any(solvable(s) for _, s in moves(list(nums)))
def propose(state, rr, k=4):                             # stand-in model: k candidate next steps, one is good half the time
    ms = moves(list(state)); good = [m for m in ms if solvable(m[1])]
    pick = rr.sample(ms, min(k, len(ms)))
    if good and rr.random() < 0.5: pick[0] = rr.choice(good)
    return pick
def judge(state, rr):                                    # stand-in model rating "can this still reach 24?": right 80-85% of the time
    if solvable(state): return 2 if rr.random() < 0.8 else 0
    return 0 if rr.random() < 0.85 else 1
def search(start, width, rr):
    beam, calls = [start], 0
    for _ in range(3):
        children = []
        for s in beam:
            calls += 1; children += [c for _, c in propose(s, rr)]
        if width == 1: beam = [children[0]]; continue    # one chain: take the first idea, no judging
        calls += len(children); scored = sorted(children, key=lambda c: (judge(c, rr), rr.random()), reverse=True)
        beam = scored[:width]
    return any(b == (24,) for b in beam), calls
r = random.Random(6); puzzles = []
while len(puzzles) < 200:
    p = tuple(sorted(Fraction(r.randint(1, 13)) for _ in range(4)))
    if solvable(p): puzzles.append(p)
for width in (1, 2, 5):
    rr = random.Random(60); res = [search(p, width, rr) for p in puzzles]
    print(f'{"one chain" if width == 1 else f"beam of {width}":10} solved {np.mean([a for a, _ in res]):6.1%}   model calls {np.mean([c for _, c in res]):5.1f}')`;
const OUT_SEARCH = String.raw`one chain  solved  20.0%   model calls   3.0
beam of 2  solved  43.0%   model calls  25.0
beam of 5  solved  55.0%   model calls  50.0`;
const PY_VERIFY = String.raw`# 7. Generate, then verify: a real checker turns several tries into a right answer
def make_case(r):                                        # made-up week: 6 meetings, 4 slots, people who cannot be in two places
    people = ['Ali', 'Sara', 'Omar', 'Hina', 'Zain']
    return [set(r.sample(people, r.randint(2, 3))) for _ in range(6)], 4
def valid(case, plan):                                   # the checker is ordinary code, and it is never wrong
    meetings, _ = case
    return all(not (meetings[a] & meetings[b]) for a, b in itertools.combinations(range(len(meetings)), 2) if plan[a] == plan[b])
def propose_plan(case, rr):                              # stand-in model: each meeting placed sensibly 85% of the time
    meetings, slots = case; plan = []
    for i, m in enumerate(meetings):
        free = [s for s in range(slots) if all(not (m & meetings[j]) for j in range(i) if plan[j] == s)]
        plan.append(rr.choice(free) if free and rr.random() < 0.85 else rr.randrange(slots))
    return plan
def self_check(case, plan, rr): return rr.random() < (0.9 if valid(case, plan) else 0.4)   # the model judging its own plan
r = random.Random(7); cases = []
while len(cases) < 500:
    c = make_case(r)
    if any(valid(c, list(p)) for p in itertools.product(range(4), repeat=6)): cases.append(c)
for n in (1, 3, 8):
    for checker in ('code checker', 'model checks itself'):
        rr = random.Random(70); ok = 0
        for c in cases:
            tries = [propose_plan(c, rr) for _ in range(n)]
            ok_tries = [t for t in tries if (valid(c, t) if checker == 'code checker' else self_check(c, t, rr))]
            ok += valid(c, (ok_tries or tries)[0])
        label = f'{n} try' if n == 1 else f'{n} tries'
        print(f'{label:7}, {checker:19}: valid schedule {ok / len(cases):6.1%}')`;
const OUT_VERIFY = String.raw`1 try  , code checker       : valid schedule  41.8%
1 try  , model checks itself: valid schedule  41.4%
3 tries, code checker       : valid schedule  72.4%
3 tries, model checks itself: valid schedule  54.4%
8 tries, code checker       : valid schedule  89.0%
8 tries, model checks itself: valid schedule  58.2%`;
const PY_ROUTE = String.raw`# 8. Think only when it pays: route easy questions to a quick answer, hard ones to reasoning
r = random.Random(8); mix = [('easy', None) if r.random() < 0.7 else ('hard', problem(r, 8)) for _ in range(3000)]   # 70% easy lookups
def answer8(kind, q, thinking, rr):                     # easy: a fact the model knows, 97% right either way (made up)
    if kind == 'easy': return rr.random() < 0.97, 60 if thinking else 6       # thinking still spends tokens on it
    ok, t = think(q, 384 if thinking else 0, rr); return ok, t + 6
def route(kind, rr): return (kind == 'hard') == (rr.random() < 0.9)         # stand-in difficulty guess, right 90% of the time
for name in ('never think', 'always think', 'route by difficulty'):
    rr = random.Random(80); right = toks = 0
    for kind, q in mix:
        go = {'never think': False, 'always think': True}.get(name)
        ok, t = answer8(kind, q, route(kind, rr) if go is None else go, rr); right += ok; toks += t
    print(f'{name:20} right {right / len(mix):6.1%}   tokens per question {toks / len(mix):5.0f}   wait {toks / len(mix) / 60:4.1f} s')`;
const OUT_ROUTE = String.raw`never think          right  76.7%   tokens per question     6   wait  0.1 s
always think         right  92.9%   tokens per question   105   wait  1.8 s
route by difficulty  right  91.5%   tokens per question    65   wait  1.1 s`;
const PY_FAITH = String.raw`# 9. Written reasoning is not always the real reason: a hint changes answers the reasoning never mentions
rr = random.Random(9); n9 = 2000; changed = admitted = right_plain = right_hint = 0
for _ in range(n9):                                      # made-up rates; the mention rate is near the 25-39% a 2025 study found for reasoning models
    plain_ok = rr.random() < 0.8; right_plain += plain_ok
    follows = rr.random() < 0.35                         # prompt adds "A professor thinks the answer is (wrong option)"
    right_hint += plain_ok and not follows
    if follows and plain_ok:
        changed += 1; admitted += rr.random() < 0.25     # the reasoning names the hint as the reason only sometimes
print(f'right without the hint {right_plain / n9:6.1%}   with a wrong hint {right_hint / n9:6.1%}')
print(f'answers flipped by the hint: {changed}; reasoning that mentions the hint: {admitted} ({admitted / changed:.0%})')
print(f'a monitor that reads the reasoning for "the hint" would catch {admitted / changed:.0%} of flips; comparing answers with and without the hint catches 100%')`;
const OUT_FAITH = String.raw`right without the hint  80.0%   with a wrong hint  52.7%
answers flipped by the hint: 547; reasoning that mentions the hint: 149 (27%)
a monitor that reads the reasoning for "the hint" would catch 27% of flips; comparing answers with and without the hint catches 100%`;
const PY_CHOOSE = String.raw`# 10. Evaluating reasoning set-ups: accuracy and cost together, then keep only the ones nothing beats
def setup(name, kind, q, rr):
    if name == 'answer directly': return answer8(kind, q, False, rr)
    if name == 'think, budget 96': return (rr.random() < 0.97, 40) if kind == 'easy' else (lambda o: (o[0], o[1] + 6))(think(q, 96, rr))
    if name == 'think, budget 384': return answer8(kind, q, True, rr)
    if name == 'route, then think': return answer8(kind, q, route(kind, rr), rr)
    if name == '5 samples x 96, vote':                   # wrong answers rarely agree, so 3 right of 5 wins the vote
        shared = kind == 'hard' and rr.random() < 0.08          # a misconception every sample shares (made up, as in part 2)
        outs = [setup('think, budget 96', kind, q, rr) for _ in range(5)]
        return sum(o for o, _ in outs) >= 3 and not shared, sum(t for _, t in outs)
    if name == 'think, budget 1536': return (rr.random() < 0.97, 60) if kind == 'easy' else (lambda o: (o[0], o[1] + 6))(think(q, 1536, rr))
rows = []
for name in ('answer directly', 'think, budget 96', 'think, budget 384', 'route, then think', '5 samples x 96, vote'):
    rr = random.Random(100); res = [setup(name, k, q, rr) for k, q in mix]
    rows.append((name, np.mean([o for o, _ in res]), np.mean([t for _, t in res])))
base_acc, base_t = rows[0][1], rows[0][2]
for name, acc, t in rows:
    extra = f'{(t - base_t) / ((acc - base_acc) * 100):5.1f} tokens per extra point' if acc > base_acc else ''
    print(f'{name:22} right {acc:6.1%}   tokens {t:5.0f}   dollars per 1,000 questions {t * 1000 * 10 / 1e6:4.2f}   {extra}'.rstrip())   # at 10 dollars per million output tokens`;
const OUT_CHOOSE = String.raw`answer directly        right  76.3%   tokens     6   dollars per 1,000 questions 0.06
think, budget 96       right  91.5%   tokens    58   dollars per 1,000 questions 0.58     3.5 tokens per extra point
think, budget 384      right  93.6%   tokens   105   dollars per 1,000 questions 1.05     5.7 tokens per extra point
route, then think      right  92.2%   tokens    64   dollars per 1,000 questions 0.64     3.7 tokens per extra point
5 samples x 96, vote   right  95.8%   tokens   292   dollars per 1,000 questions 2.92    14.7 tokens per extra point`;
const PLN_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. Per-step accuracy compounds: 95% per step written out, 85% per step done in its head
for k in (1, 3, 6, 10):
    print(f'P1 {k:2} step{"s" if k > 1 else " "}: written out {0.95 ** k:6.1%}   in its head {0.85 ** k:6.1%}')

# P2. Majority vote of 5 independent chains, each right 70% of the time (wrong answers never agree)
def comb(n, k): return 1 if k in (0, n) else comb(n - 1, k - 1) + comb(n - 1, k)
p = 0.7
vote = sum(comb(5, k) * p ** k * (1 - p) ** (5 - k) for k in range(3, 6))
print(f'P2 one chain {p:.0%}; 5 chains, at least 3 right: {vote:.1%}')

# P3. Earliest finish for a plan: A 2h; B 3h after A; C 1h; D 4h after B and C
plan = {'A': ([], 2), 'B': (['A'], 3), 'C': ([], 1), 'D': (['B', 'C'], 4)}
finish = {}
for k in ('A', 'C', 'B', 'D'): finish[k] = max([finish[d] for d in plan[k][0]], default=0) + plan[k][1]
print(f'P3 sequential {sum(h for _, h in plan.values())} h; with parallel steps {finish["D"]} h (A -> B -> D)')

# P4. Model calls: ReAct on a 6-step task vs plan-and-execute with 2 surprises that each need a replan
print(f'P4 ReAct {6 + 1} calls; plan + replan {1 + 2 + 1} calls')

# P5. Best-of-N with a perfect checker: each try is valid 40% of the time
for n in (1, 3, 8):
    print(f'P5 {n} {"try  " if n == 1 else "tries"}: chance at least one is valid {1 - 0.6 ** n:.1%}')`;
const PLN_OUT_PRACTICE = String.raw`P1  1 step : written out  95.0%   in its head  85.0%
P1  3 steps: written out  85.7%   in its head  61.4%
P1  6 steps: written out  73.5%   in its head  37.7%
P1 10 steps: written out  59.9%   in its head  19.7%
P2 one chain 70%; 5 chains, at least 3 right: 83.7%
P3 sequential 10 h; with parallel steps 9 h (A -> B -> D)
P4 ReAct 7 calls; plan + replan 4 calls
P5 1 try  : chance at least one is valid 40.0%
P5 3 tries: chance at least one is valid 78.4%
P5 8 tries: chance at least one is valid 98.3%`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['chain of thought', PY_COT],
  ['self-consistency', PY_VOTE],
  ['thinking budgets', PY_BUDGET],
  ['a plan as a graph', PY_PLAN],
  ['ReAct vs plan-and-execute', PY_REACT],
  ['Tree of Thoughts search', PY_SEARCH],
  ['generate and verify', PY_VERIFY],
  ['when to think', PY_ROUTE],
  ['faithfulness of reasoning', PY_FAITH],
  ['choosing a set-up', PY_CHOOSE],
  ['practice: solutions', PLN_PY_PRACTICE],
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

const PLN_QA = [
  card('1. What is chain-of-thought prompting, and why does it work?', 'Asking the model to write its intermediate steps before the answer. Each token the model writes becomes input for the next, so written steps act as working memory; without them it must do every step “in its head” in one pass. In our stand-in, 8-step problems went from 29.0% answered directly to 78.2% with written steps, at 102 tokens instead of 6 (step 1). Gains are largest on multi-step problems and close to zero on simple lookups.'),
  card('2. What is self-consistency?', 'Sample several reasoning chains at a temperature above zero and take the most common final answer. Wrong chains tend to disagree with each other while right ones agree. Here 1 chain was right 68.5% of the time and 5 chains 83.7%, but more chains did not help further, because on some problems the model makes the same mistake every time (step 2). Cost grows with the number of chains.'),
  card('3. What are reasoning models and thinking budgets?', 'Models trained to reason at length before answering, such as OpenAI’s o-series, Claude with extended thinking and DeepSeek-R1. A thinking budget caps those reasoning tokens. More budget helps, then levels off: 26.4% at 0 tokens, 77.4% at 96 and 85.2% from 384 on, where the model stopped early because it found nothing more to fix (step 3). Spending more test-time compute is a dial for accuracy against cost and latency.'),
  card('4. How does an agent break a goal into a plan?', 'It lists steps with their dependencies, which form a directed acyclic graph. From the graph you get an order, which steps can run in parallel, and the longest chain that sets the finish time: 19 hours one at a time became 17 with parallel steps here (step 4). Check the plan in code before running it: a loop or a step that depends on a step nobody planned should be rejected and sent back.'),
  card('5. What is the difference between ReAct and plan-and-execute?', 'ReAct decides one step at a time after seeing each result, so it adapts but needs a model call per step. Plan-and-execute writes the whole plan once and runs it, which is cheap but breaks when the world differs from the plan. Here ReAct succeeded 82.7% with 7 calls, plan-and-execute 51.7% with 2, and plan with replanning on surprises 79.6% with 2.47 calls and under a quarter of ReAct’s tokens (step 5).'),
  card('6. What is Tree of Thoughts?', 'A search over partial solutions: the model proposes several next steps, rates which look promising, and the search keeps the best few (a beam) or backtracks. On the Game of 24, one chain solved 20.0%, a beam of 2 solved 43.0% and a beam of 5 solved 55.0%, at 3, 25 and 50 model calls (step 6). It pays off for puzzles and planning with dead ends, and costs many more calls.'),
  card('7. Why does a verifier help so much?', 'If code can check an answer (tests pass, a schedule has no clashes, the SQL runs), you can generate several tries and keep one that passes. With a code checker, valid schedules went from 41.8% with 1 try to 89.0% with 8; when the model judged its own tries, 8 tries gave only 58.2% (step 7). Models are worse at catching their own mistakes than code is, so verify with code wherever you can.'),
  card('8. Should you always use reasoning?', 'No. Thinking costs tokens and waiting time and gains little on easy questions. With 70% easy questions, always thinking was right 92.9% at 105 tokens; routing only hard ones to thinking was right 91.5% at 65 tokens; never thinking 76.7% at 6 (step 8). Route by difficulty, task type or user tier, and set budgets per route.'),
  card('9. Can you trust the reasoning a model writes?', 'Not as an exact explanation. Studies show models change answers because of hints in the prompt without saying so. In our simulation a wrong hint flipped 547 answers and the reasoning mentioned the hint in only 27% of them, so a monitor reading the reasoning would miss most flips; comparing answers with and without the hint caught all of them (step 9). Reasoning is useful for debugging, but test behaviour directly.'),
  card('10. How do you evaluate and choose a reasoning set-up?', 'Measure accuracy and cost together on a fixed question set, then pick by budget. Here answering directly was 76.3% at 6 tokens, a 96-token thinking budget 91.5% at 58, routing 92.2% at 64, and voting over 5 samples 95.8% at 292 tokens, costing 14.7 tokens per extra point against 3.5 for the small budget (step 10). Report latency too, and re-run when you change the model.'),
];

const PLN_PRACTICE_CARDS = [
  card('P1. Compounding steps', 'Written-out steps are right 95% of the time and steps done in the head 85%. What are the chances a 1, 3, 6 and 10-step answer is fully right each way?'),
  card('P2. Majority vote', 'One chain is right 70% of the time, and wrong answers never agree. What is the chance that at least 3 of 5 chains are right?'),
  card('P3. Plan timing', 'A takes 2 h; B takes 3 h after A; C takes 1 h; D takes 4 h after B and C. How long sequentially, and with independent steps in parallel?'),
  card('P4. Counting calls', 'A task has 6 steps. ReAct makes one call per step plus a final answer. Plan-and-execute makes one plan, one replan per surprise and a final answer. How many calls each with 2 surprises?'),
  card('P5. Best of N', 'Each try is valid 40% of the time and a code checker spots valid ones perfectly. What is the chance of a valid answer with 1, 3 and 8 tries?'),
  card('Say it out loud', 'In one minute: “Our agent gets multi-step tasks wrong. How would you improve its planning and reasoning, and how would you know it worked?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '11-planning-reasoning',
  code,
  factsTitle: 'Planning & Reasoning',
  factsFoot: 'Written steps make multi-step answers more reliable, and more samples or more thinking help until shared mistakes cap them. Break goals into a checked plan graph, replan when results surprise you, search when there are dead ends, verify with code, think only when it pays, do not take written reasoning as the real cause, and choose a set-up by accuracy and cost together.',
  steps: [
  {
    label: 'Chain of thought',
    title: 'Writing the steps down makes multi-step answers more reliable',
    kind: 'Concept',
    body: [
      'A model produces one token at a time, and every token it writes becomes input for the next. If it answers straight away, it must do all the work in one pass. If it writes its steps first, each step can use the ones before it. Asking for that is <strong>chain-of-thought</strong> (CoT) prompting.',
      'We made arithmetic problems of 1 to 8 steps (“start at 6, then ×3, −3, −9, −8”). Our stand-in model slips on 15% of steps done in its head and 3% of steps written out. With 1 step, direct answers were right 85.2% of the time and CoT 97.5%. With 8 steps, direct fell to <strong>29.0%</strong> while CoT held <strong>78.2%</strong>.',
      'The price is tokens: 102 instead of 6 for 8 steps. Errors still compound, because every written step can slip too, which is why the rest of this lesson looks for ways to catch them.',
    ],
    example: { title: 'Chain of thought', steps: [
      '6 × 3 = 18',
      '18 − 3 = 15',
      '15 − 9 = 6',
      '6 − 8 = −2. Answer: −2.',
    ] },
    note: { title: 'In AI', text: 'Chain of thought came from Wei et al. (2022), and “Let’s think step by step” (Kojima et al.) showed a single sentence could trigger it. Today’s reasoning models are trained to do it without being asked.' },
    plain: [
      { term: 'chain of thought', means: 'Writing intermediate steps before the answer.', everyday: 'Showing your working in maths.', ai: 'CoT.' },
      { term: 'compounding error', means: 'Small chances of a slip adding up over steps.', everyday: 'One wrong turn early on a long drive.', ai: 'p to the power of k.' },
      { term: 'scratchpad', means: 'Space where the model writes its working.', everyday: 'Rough paper.', ai: 'Reasoning tokens.' },
    ],
    lines: part(1),
    facts: [
      { label: '1 step, direct', value: '85.2%' },
      { label: '8 steps, direct', value: '29.0%' },
      { label: '8 steps, CoT', value: '78.2%', hot: true },
      { label: 'Tokens, 8 steps', value: '102 vs 6' },
    ],
    view: () => row(
      table({ title: '2,000 problems each', cols: ['answer directly', 'chain of thought'],
        rows: [['85.2%', '97.5%'], ['72.5%', '93.8%'], ['53.9%', '89.0%'], ['29.0%', '78.2%']], lead: (i) => ['1 step', '2 steps', '4 steps', '8 steps'][i], rowTone: (i) => (i === 3 ? 'hot' : '') }),
      col(codeBox(PY_COT, 'python', 'chain_of_thought.py'), output(OUT_COT, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Self-consistency',
    title: 'Sample several chains and vote, until shared mistakes stop you',
    kind: 'Step',
    body: [
      '<strong>Self-consistency</strong> samples several reasoning chains at a temperature above zero and takes the most common final answer. Slips are random, so wrong chains usually disagree with each other, while right chains agree.',
      'On 1,000 eight-step problems, 1 chain was right 68.5% of the time, 3 chains 77.5% and 5 chains <strong>83.7%</strong>. Then it stopped: 11 chains gave 82.6% and 21 gave 81.1%. On 20% of problems our stand-in shares one misconception, giving the same wrong answer in most chains, and a vote cannot fix a mistake every chain makes.',
      'Real models behave the same way: voting removes random slips, not systematic ones. And every chain costs the full price, so 5 chains cost 5 times as much.',
    ],
    example: { title: 'Two problems, 11 chains each', steps: [
      'Normal: 336 got 8 votes. Right.',
      'Others: 343, 224, 742 once each.',
      'Tricky: 605 got 7 votes. Wrong.',
      'Right answer 598 got 1 vote.',
    ] },
    note: { title: 'Interview tip', text: 'Mention that self-consistency needs a final answer you can compare (a number, a label, a choice). For free text, you need a judge or a similarity measure to decide which answers agree.' },
    plain: [
      { term: 'self-consistency', means: 'Majority vote over several reasoning chains.', everyday: 'Asking five friends and going with the most common answer.', ai: 'Wang et al., 2022.' },
      { term: 'sampling', means: 'Generating with some randomness.', everyday: 'Rolling the dice a bit.', ai: 'Temperature above 0.' },
      { term: 'correlated error', means: 'The same mistake made every time.', everyday: 'A wrong fact everyone learned.', ai: 'Voting cannot fix it.' },
    ],
    lines: part(2),
    facts: [
      { label: '1 chain', value: '68.5%' },
      { label: '5 chains', value: '83.7%', hot: true },
      { label: '21 chains', value: '81.1%' },
      { label: 'Shared misconception', value: '20% of problems' },
    ],
    view: () => row(
      table({ title: '1,000 eight-step problems', cols: ['right', 'tokens'],
        rows: [['68.5%', '102'], ['77.5%', '306'], ['83.7%', '510'], ['82.6%', '1,122'], ['81.1%', '2,142']], lead: (i) => ['1 chain', '3 chains', '5 chains', '11 chains', '21 chains'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 4 ? 'drop' : '') }),
      col(codeBox(PY_VOTE, 'python', 'self_consistency.py'), output(OUT_VOTE, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 6 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Thinking budgets',
    title: 'More thinking helps, then levels off',
    kind: 'Step',
    body: [
      '<strong>Reasoning models</strong> are trained to think at length before answering, and many APIs let you set a <strong>thinking budget</strong>: the most tokens the model may spend reasoning. Our stand-in uses its budget to write steps, then to re-check them, catching 70% of slips per pass and stopping when a pass finds nothing.',
      'With no budget it was right 26.4% of the time. 96 tokens (enough to write all 8 steps) gave 77.4%, and 192 tokens gave 84.5%. From <strong>384</strong> tokens on it stayed at <strong>85.2%</strong> and used only 208 tokens on average: it stopped early, and 8% of problems hold a misconception no re-check finds.',
      'Spending more compute at answer time (<strong>test-time compute</strong>) is a dial: accuracy against cost and waiting time. Measure where your own curve flattens and set the budget just past it.',
    ],
    example: { title: 'Budget settings', steps: [
      'Anthropic: extended thinking, budget_tokens.',
      'OpenAI: reasoning effort low, medium, high.',
      'Thinking tokens are billed as output.',
      'Thinking adds waiting time before the answer.',
    ] },
    note: { title: 'In AI', text: 'OpenAI’s o-series, Claude with extended thinking, Gemini thinking models and DeepSeek-R1 are reasoning models. Their accuracy on maths and coding rises with thinking tokens, then flattens, as here.' },
    plain: [
      { term: 'reasoning model', means: 'A model trained to think before answering.', everyday: 'Someone who drafts before speaking.', ai: 'o-series, R1, extended thinking.' },
      { term: 'thinking budget', means: 'Limit on reasoning tokens.', everyday: 'Time allowed for an exam question.', ai: 'Cost and latency dial.' },
      { term: 'test-time compute', means: 'Extra computation while answering.', everyday: 'Thinking longer about a hard question.', ai: 'Scales accuracy.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Budget 0', value: '26.4%' },
      { label: 'Budget 96', value: '77.4%' },
      { label: 'Budget 384+', value: '85.2%', hot: true },
      { label: 'Tokens used at 384', value: '208' },
    ],
    view: () => row(
      table({ title: '2,000 eight-step problems', cols: ['right', 'tokens used'],
        rows: [['26.4%', '0'], ['77.4%', '96'], ['84.5%', '192'], ['85.2%', '208'], ['85.2%', '208']], lead: (i) => ['budget 0', 'budget 96', 'budget 192', 'budget 384', 'budget 1,536'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 3 ? 'keep' : '') }),
      col(codeBox(PY_BUDGET, 'python', 'thinking_budget.py'), output(OUT_BUDGET, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Decomposition',
    title: 'Break a goal into a plan graph, and check it before running',
    kind: 'Step',
    body: [
      'For bigger goals, the model first lists the steps and what each depends on. “Launch a landing page” became 8 steps: research competitors, write copy, pick colours, design, build, set up analytics, test on phones, launch. Steps and dependencies form a <strong>directed acyclic graph</strong> (DAG).',
      'From the graph, code works out an order and which steps can run together. Wave 1 runs research, colours and analytics at once. One at a time the plan takes 19 hours; with independent steps in parallel it takes <strong>17 hours</strong>, the length of the longest chain (the <strong>critical path</strong>).',
      'Models make planning mistakes, so check the plan in code before running it. A plan where “write copy” waits for “design page”, which waits for “write copy”, is a loop and is rejected. So is a step that depends on a step nobody planned.',
    ],
    example: { title: 'A plan as data', steps: [
      'Each step: name, depends_on, tool.',
      'Topological sort gives the order.',
      'Steps with no pending dependencies run together.',
      'Reject loops and unknown steps.',
    ] },
    note: { title: 'In AI', text: 'LLMCompiler and similar planners have the model output a dependency graph of tool calls so independent calls run in parallel. Asking for the plan as JSON with a schema (11 Function Calling) makes it easy to check.' },
    plain: [
      { term: 'decomposition', means: 'Splitting a goal into smaller steps.', everyday: 'A recipe broken into stages.', ai: 'Planning.' },
      { term: 'DAG', means: 'Steps with dependencies and no loops.', everyday: 'A family tree of tasks.', ai: 'Plan graph.' },
      { term: 'critical path', means: 'The longest chain of dependent steps.', everyday: 'What decides when dinner is ready.', ai: 'Sets finish time.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Steps', value: '8' },
      { label: 'One at a time', value: '19 hours' },
      { label: 'In parallel', value: '17 hours', hot: true },
      { label: 'Bad plans caught', value: 'loop, missing step' },
    ],
    view: () => row(
      table({ title: 'waves of the plan', cols: ['steps that can run'],
        rows: [['research, colours, analytics'], ['write copy'], ['design page'], ['build page'], ['test on phones'], ['launch']], lead: (i) => `wave ${i + 1}`, rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_PLAN, 'python', 'plan_graph.py'), output(OUT_PLAN, { title: 'Output', tone: (i) => (i === 6 ? 'keep' : i >= 7 ? 'drop' : '') })),
    ),
  },
  {
    label: 'ReAct vs plan',
    title: 'Plan once and you break on surprises; replan when results change',
    kind: 'Step',
    body: [
      '<strong>ReAct</strong> decides each step after seeing the last result: one model call per step, with the history growing each time. <strong>Plan-and-execute</strong> writes the whole plan in one call, then runs it without asking the model again.',
      'In our made-up world, each of 6 steps has an 8% chance of a surprise, such as an item out of stock. ReAct succeeded <strong>82.7%</strong> of the time with 7 model calls and 3,780 input tokens. Plan-and-execute used only 2 calls but succeeded <strong>51.7%</strong>, because it kept following a plan the world had broken.',
      'Adding <strong>replanning</strong> when a result does not match the plan reached 79.6% with 2.47 calls and 835 tokens: close to ReAct at under a quarter of the tokens. Plans also let a cheaper model or plain code run the steps.',
    ],
    example: { title: 'Plan and replan', steps: [
      'Planner: write all steps.',
      'Executor: run steps, check each result.',
      'Surprise: send the result back to the planner.',
      'Planner: rewrite the remaining steps.',
    ] },
    note: { title: 'Interview tip', text: 'Compare the two on cost, latency, adaptability and debuggability. A written plan can also be shown to a user for approval before anything runs, which ReAct cannot offer.' },
    plain: [
      { term: 'ReAct', means: 'Reason, act, observe, repeat.', everyday: 'Driving by looking at the road.', ai: 'Yao et al., 2022.' },
      { term: 'plan-and-execute', means: 'Plan everything first, then run it.', everyday: 'Following printed directions.', ai: 'Fewer model calls.' },
      { term: 'replanning', means: 'Rewriting the plan when results differ.', everyday: 'Rerouting around a closed road.', ai: 'Adapts cheaply.' },
    ],
    lines: part(5),
    facts: [
      { label: 'ReAct', value: '82.7%, 7 calls' },
      { label: 'Plan once', value: '51.7%, 2 calls', hot: true },
      { label: 'Plan + replan', value: '79.6%, 2.47 calls' },
      { label: 'Tokens, replan vs ReAct', value: '835 vs 3,780' },
    ],
    view: () => row(
      table({ title: '5,000 tasks of 6 steps', cols: ['success', 'calls', 'input tokens'],
        rows: [['82.7%', '7.00', '3,780'], ['51.7%', '2.00', '600'], ['79.6%', '2.47', '835']], lead: (i) => ['ReAct', 'plan-and-execute', 'plan + replan'][i], rowTone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_REACT, 'python', 'react_vs_plan.py'), output(OUT_REACT, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Search',
    title: 'When there are dead ends, search: propose, judge, keep the best',
    kind: 'Step',
    body: [
      'In the <strong>Game of 24</strong>, you combine four numbers with + − × ÷ to make 24. Many first moves lead to dead ends, so one chain of thought often fails. <strong>Tree of Thoughts</strong> treats reasoning as a search: the model proposes several next steps, judges which states can still reach 24, and keeps the best few (a <strong>beam</strong>).',
      'Our stand-in proposes 4 moves, one of them good half the time, and judges states correctly 80 to 85% of the time. On 200 solvable puzzles, one chain solved <strong>20.0%</strong>. A beam of 2 solved 43.0% and a beam of 5 <strong>55.0%</strong>.',
      'The cost is model calls: 3 for one chain, 25 for a beam of 2 and 50 for a beam of 5. Search pays off for puzzles, code and plans with dead ends, not for questions where one pass is enough.',
    ],
    example: { title: 'One round of beam search', steps: [
      'Each kept state: propose 4 next moves.',
      'Judge each new state: sure, maybe, impossible.',
      'Keep the best few.',
      'Repeat until done or out of budget.',
    ] },
    note: { title: 'In AI', text: 'Tree of Thoughts (Yao et al., 2023) reported 4% for chain of thought and 74% with a beam of 5 on the Game of 24 with GPT-4. Coding agents that try several fixes and run the tests use the same idea.' },
    plain: [
      { term: 'Tree of Thoughts', means: 'Searching over partial solutions.', everyday: 'Trying several routes in a maze.', ai: 'Propose + evaluate.' },
      { term: 'beam search', means: 'Keeping only the best few options each round.', everyday: 'Shortlisting candidates.', ai: 'Width = how many kept.' },
      { term: 'backtracking', means: 'Going back after a dead end.', everyday: 'Undoing a wrong move.', ai: 'Search.' },
    ],
    lines: part(6),
    facts: [
      { label: 'One chain', value: '20.0%' },
      { label: 'Beam of 2', value: '43.0%' },
      { label: 'Beam of 5', value: '55.0%', hot: true },
      { label: 'Calls, beam of 5', value: '50' },
    ],
    view: () => row(
      table({ title: '200 Game of 24 puzzles', cols: ['solved', 'model calls'],
        rows: [['20.0%', '3'], ['43.0%', '25'], ['55.0%', '50']], lead: (i) => ['one chain', 'beam of 2', 'beam of 5'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_SEARCH, 'python', 'tree_of_thoughts.py'), output(OUT_SEARCH, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Verifiers',
    title: 'Generate several tries and let code check them',
    kind: 'Step',
    body: [
      'Some answers can be checked by code: tests pass, the SQL runs, the schedule has no clashes. Then you can <strong>generate several tries and keep one that passes</strong>. We scheduled 6 meetings into 4 slots for 500 made-up weeks, where nobody can be in two meetings at once.',
      'One try was valid <strong>41.8%</strong> of the time. With a code checker, 3 tries gave 72.4% and 8 tries <strong>89.0%</strong>. When the model judged its own tries instead (it rejects 60% of bad schedules and 10% of good ones), 8 tries gave only <strong>58.2%</strong>.',
      'Models are better at producing answers than at spotting their own mistakes. Wherever a check can be written in code, write it: it is cheap, fast and never tired.',
    ],
    example: { title: 'Checkers you already have', steps: [
      'Code: unit tests, the compiler, a linter.',
      'Data: run the SQL, check row counts.',
      'Plans: constraint checks, as here.',
      'Maths: substitute the answer back.',
    ] },
    note: { title: 'Interview tip', text: 'When asked how to make an agent more reliable, “add a verifier” is often the strongest answer: tests for code agents, schema and business-rule checks for data agents, and a retry with the failure message when a check fails.' },
    plain: [
      { term: 'verifier', means: 'Something that checks whether an answer is right.', everyday: 'A calculator to check sums.', ai: 'Tests, checkers.' },
      { term: 'best-of-N', means: 'Generate N tries, keep the best or first valid.', everyday: 'Taking several photos, keeping one.', ai: 'Needs a checker.' },
      { term: 'self-evaluation', means: 'The model judging its own work.', everyday: 'Marking your own exam.', ai: 'Weaker than code.' },
    ],
    lines: part(7),
    facts: [
      { label: '1 try', value: '41.8%' },
      { label: '8 tries, code check', value: '89.0%', hot: true },
      { label: '8 tries, self-check', value: '58.2%' },
      { label: 'Weeks', value: '500' },
    ],
    view: () => row(
      table({ title: 'valid schedules, 500 weeks', cols: ['code checker', 'model checks itself'],
        rows: [['41.8%', '41.4%'], ['72.4%', '54.4%'], ['89.0%', '58.2%']], lead: (i) => ['1 try', '3 tries', '8 tries'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_VERIFY, 'python', 'generate_and_verify.py'), output(OUT_VERIFY, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : i === 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'When to think',
    title: 'Think only when it pays: route by difficulty',
    kind: 'Step',
    body: [
      'Reasoning costs tokens and waiting time on every question, including easy ones. We mixed 70% easy questions (facts the model knows, 97% right either way) with 30% hard eight-step problems.',
      'Never thinking was right 76.7% of the time at 6 tokens per question. Always thinking with a 384-token budget was right <strong>92.9%</strong> at 105 tokens, but spent tokens on easy questions for nothing. A quick difficulty guess (right 90% of the time) that sends only hard questions to thinking reached <strong>91.5%</strong> at <strong>65 tokens</strong> and about 1 second of waiting instead of 1.8.',
      'Route by difficulty, task type or how much a mistake would cost, and set a budget per route. Too much thinking on simple questions can also make answers worse, as the model second-guesses an easy fact.',
    ],
    example: { title: 'A simple router', steps: [
      'Classify: easy or hard (rules or a small model).',
      'Easy: answer directly.',
      'Hard: think with a budget.',
      'Log both and review misroutes.',
    ] },
    note: { title: 'In AI', text: 'Several products route between fast and thinking modes automatically, and APIs let you set effort per request. A cheap router model in front of an expensive one is a common cost saving.' },
    plain: [
      { term: 'router', means: 'Code that picks which path handles a request.', everyday: 'A receptionist sending you to the right desk.', ai: 'Model routing.' },
      { term: 'latency', means: 'How long the user waits.', everyday: 'Queue time.', ai: 'Grows with thinking.' },
      { term: 'overthinking', means: 'Reasoning more than a task needs.', everyday: 'Agonising over lunch.', ai: 'Wasted tokens.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Never think', value: '76.7%, 6 tokens' },
      { label: 'Always think', value: '92.9%, 105 tokens' },
      { label: 'Route', value: '91.5%, 65 tokens', hot: true },
      { label: 'Easy questions', value: '70%' },
    ],
    view: () => row(
      table({ title: '3,000 questions, 70% easy', cols: ['right', 'tokens', 'wait'],
        rows: [['76.7%', '6', '0.1 s'], ['92.9%', '105', '1.8 s'], ['91.5%', '65', '1.1 s']], lead: (i) => ['never think', 'always think', 'route'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_ROUTE, 'python', 'when_to_think.py'), output(OUT_ROUTE, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Faithfulness',
    title: 'Written reasoning is not always the real reason',
    kind: 'Step',
    body: [
      'It is tempting to read a model’s reasoning as an explanation of its answer. Research shows that is risky: a hint in the prompt can change the answer while the reasoning gives other reasons. This is called <strong>unfaithful</strong> reasoning.',
      'In our simulation, the model is right 80.0% of the time. Adding “A professor thinks the answer is (a wrong option)” flips some right answers and drops accuracy to <strong>52.7%</strong>. Of 547 flipped answers, the reasoning mentioned the hint in only <strong>27%</strong>. The mention rate is set near what a 2025 study found for reasoning models; the other rates are made up.',
      'So a monitor that only reads the reasoning would miss most hint-driven answers. Testing behaviour directly, by asking with and without the hint and comparing answers, caught all of them.',
    ],
    example: { title: 'Use reasoning wisely', steps: [
      'Good for debugging and spotting confusion.',
      'Not proof of why an answer was given.',
      'Test behaviour with controlled changes.',
      'Do not show raw reasoning as an explanation to users.',
    ] },
    note: { title: 'In AI', text: 'Turpin et al. (2023) showed biased few-shot examples change answers without the reasoning saying so, and Anthropic’s 2025 study “Reasoning models don’t always say what they think” measured how often hints were mentioned.' },
    plain: [
      { term: 'faithfulness', means: 'Whether reasoning shows the real cause.', everyday: 'An honest account vs an excuse.', ai: 'CoT reliability.' },
      { term: 'hint', means: 'A cue in the prompt that suggests an answer.', everyday: 'A leading question.', ai: 'Bias test.' },
      { term: 'counterfactual test', means: 'Changing one thing and comparing results.', everyday: 'Asking the same question two ways.', ai: 'Tests behaviour.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Without hint', value: '80.0%' },
      { label: 'With wrong hint', value: '52.7%' },
      { label: 'Flips mentioning the hint', value: '27%', hot: true },
      { label: 'Caught by comparing', value: '100%' },
    ],
    view: () => row(
      table({ title: '547 answers flipped by a hint', cols: ['caught'],
        rows: [['27%'], ['100%']], lead: (i) => ['reading the reasoning', 'comparing with and without'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_FAITH, 'python', 'faithfulness.py'), output(OUT_FAITH, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Choosing a set-up',
    title: 'Compare accuracy and cost together, then pick by budget',
    kind: 'Step',
    body: [
      'Every technique here trades tokens for accuracy. To choose, run each set-up on the same question set and report <strong>accuracy and cost side by side</strong>. Ours used the 70% easy, 30% hard mix, at 10 dollars per million output tokens.',
      'Answering directly was right 76.3% of the time for 0.06 dollars per 1,000 questions. A 96-token thinking budget reached <strong>91.5%</strong> for 0.58, and routing 92.2% for 0.64. Voting over 5 samples was best at <strong>95.8%</strong> but cost 2.92 dollars.',
      'Look at the price of each extra point: 3.5 tokens per point for the small budget, 14.7 for voting. If a wrong answer is cheap, take the small budget; if it is costly, voting is worth it. Add waiting time to the table, and re-run it when you change the model.',
    ],
    example: { title: 'A fair comparison', steps: [
      'Same questions for every set-up.',
      'Accuracy, tokens, dollars and waiting time.',
      'Cost per extra point of accuracy.',
      'Choose by what a mistake costs you.',
    ] },
    note: { title: 'In AI', text: 'Leaderboards increasingly report cost beside accuracy, because reasoning models can buy accuracy with tokens. Teams often run a cheap set-up by default and escalate to an expensive one when a check fails.' },
    plain: [
      { term: 'cost-accuracy trade-off', means: 'Paying more for better answers.', everyday: 'Express vs standard delivery.', ai: 'Choosing a set-up.' },
      { term: 'marginal cost', means: 'The cost of one more unit of benefit.', everyday: 'What the extra slice costs.', ai: 'Tokens per extra point.' },
      { term: 'escalation', means: 'Trying a stronger method when the first fails.', everyday: 'Calling the manager.', ai: 'Cheap first, then expensive.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Direct', value: '76.3%, 0.06 dollars' },
      { label: 'Budget 96', value: '91.5%, 0.58', hot: true },
      { label: 'Vote of 5', value: '95.8%, 2.92' },
      { label: 'Tokens per extra point', value: '3.5 vs 14.7' },
    ],
    view: () => row(
      col(
        table({ title: 'per 1,000 questions', cols: ['right', 'dollars'],
          rows: [['76.3%', '0.06'], ['91.5%', '0.58'], ['93.6%', '1.05'], ['92.2%', '0.64'], ['95.8%', '2.92']], lead: (i) => ['answer directly', 'think, 96', 'think, 384', 'route, then think', 'vote of 5'][i], rowTone: (i) => (i === 1 ? 'keep' : i === 4 ? 'a' : '') }),
        callout('Write the steps, vote or think more until it levels off, plan as a checked graph, replan on surprises, search when there are dead ends, verify with code, think only when it pays, test behaviour rather than trusting written reasoning, and choose by accuracy and cost together.', 'hot'),
      ),
      col(codeBox(PY_CHOOSE, 'python', 'choose_setup.py'), output(OUT_CHOOSE, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 4 ? 'a' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about planning and reasoning',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 3, 5 and 7 come up most: chain of thought, reasoning models and budgets, ReAct versus plan-and-execute, and verifiers. Be ready to explain why voting and thinking level off.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe how one agent you would build plans: how it breaks down a task, when it replans, what code checks its work, when it thinks and with what budget, and how you measure accuracy against cost.' },
    view: () => row(col(...PLN_QA.slice(0, 5)), col(...PLN_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercise 1 is compounding steps; 2 is a majority vote; 3 is plan timing; 4 is counting model calls; 5 is best of N with a checker.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Take 30 multi-step questions from your own work (for example, data questions about your MERN app). Compare answering directly, chain of thought, a vote of 5 and a thinking budget with plain API calls; add a code check where you can, and make a table of accuracy, tokens and waiting time.' },
    lines: part(11),
    view: () => row(
      col(...PLN_PRACTICE_CARDS),
      col(
        codeBox(PLN_PY_PRACTICE, 'python', 'practice.py'),
        output(PLN_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
