// 11 · Multi-Agent Systems: several agents working on one job.
// Why split work across context windows, orchestrator-workers and parallel
// time, writing a worker's brief, scaling effort to the task, handoffs,
// keeping parallel decisions consistent, stop rules, checking between
// agents, who talks to whom, and when one agent is the better choice.
// 11 Agent Architecture covers a single agent's loop; 11 Agent
// Orchestration covers graphs, durable state and human approval.
//
// Every output below was printed by Python 3.13 with NumPy 2.5 (run, not
// typed). The documents, tasks, timings and conversations are made up in
// code. The agents that read, guess, review and hand off are stand-ins with
// rates set in the code (marked there), not real models. The coverage,
// timing and token arithmetic is real. Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_SPLIT = String.raw`import itertools, math, random
import numpy as np
# 1. Why split the work: one context window fills up, workers each get a fresh one
DOC, LIMIT = 2000, 200_000                    # tokens per document; context window of the stand-in model
def recall(ctx): return 0.98 - 0.35 * min(ctx, LIMIT) / LIMIT     # stand-in: finds a fact less often as context fills (made up)
def single(n, need, r):
    ctx = n * DOC + 500; seen = LIMIT // DOC                       # documents past the limit are cut off
    found = all(d < seen and r.random() < recall(ctx) for d in need)
    return found, min(ctx, LIMIT)
def workers(n, need, r, per=10):
    k = math.ceil(n / per); found = all(r.random() < recall(per * DOC + 1000) and r.random() < 0.99 for d in need)  # read, then merge
    return found, n * DOC + k * (1000 + 300) + k * 300 + 1000     # documents + briefs and summaries + the lead agent
for n in (5, 20, 80, 160):
    r = random.Random(n); tasks = [r.sample(range(n), 3) for _ in range(2000)]    # 3 facts needed, in random documents
    a = [single(n, t, r) for t in tasks]; b = [workers(n, t, r) for t in tasks]
    print(f'{n:3} documents: one agent {np.mean([x[0] for x in a]):6.1%} ({np.mean([x[1] for x in a]):8,.0f} tokens)'
          f'   lead + {math.ceil(n / 10):2} workers {np.mean([x[0] for x in b]):6.1%} ({np.mean([x[1] for x in b]):8,.0f} tokens)')`;
const OUT_SPLIT = String.raw`  5 documents: one agent  89.2% (  10,500 tokens)   lead +  1 workers  81.5% (  12,600 tokens)
 20 documents: one agent  76.5% (  40,500 tokens)   lead +  2 workers  80.3% (  44,200 tokens)
 80 documents: one agent  33.1% ( 160,500 tokens)   lead +  8 workers  81.8% ( 173,800 tokens)
160 documents: one agent   7.4% ( 200,000 tokens)   lead + 16 workers  82.3% ( 346,600 tokens)`;
const PY_TEAM = String.raw`# 2. Orchestrator-workers: independent subtasks run at the same time
def times(k, r): return [r.lognormvariate(math.log(18), 0.5) for _ in range(k)]   # seconds per subtask (made up)
PLAN, SYNTH = 8, 12                                                                  # lead agent: plan, then combine
for k in (3, 6, 12):
    r = random.Random(20 + k); runs = [times(k, r) for _ in range(1000)]
    one = [sum(t) for t in runs]; par = [PLAN + max(t) + SYNTH for t in runs]
    print(f'{k:2} subtasks: one agent {np.mean(one):5.0f} s   in parallel {np.mean(par):4.0f} s (95th percentile {np.percentile(par, 95):3.0f} s)'
          f'   {np.mean(one) / np.mean(par):.1f}x faster')`;
const OUT_TEAM = String.raw` 3 subtasks: one agent    61 s   in parallel   49 s (95th percentile  72 s)   1.2x faster
 6 subtasks: one agent   124 s   in parallel   56 s (95th percentile  82 s)   2.2x faster
12 subtasks: one agent   242 s   in parallel   62 s (95th percentile  85 s)   3.9x faster`;
const PY_BRIEF = String.raw`# 3. The brief: vague instructions make workers repeat each other and miss parts
TOPICS = [f't{i}' for i in range(12)]; POP = [1 / (i + 1) for i in range(12)]      # some subtopics are far more obvious
def vague(nw, r): return [set(r.choices(TOPICS, POP, k=3)) for _ in range(nw)]     # each worker picks on its own
def clear(nw, r): s = r.sample(TOPICS, 12); return [set(s[3 * i:3 * i + 3]) for i in range(nw)]   # lead splits them up
for name, how, nw in (('vague brief', vague, 4), ('vague brief', vague, 8), ('clear brief', clear, 4)):
    r = random.Random(3); cov, dup = [], []
    for _ in range(2000):
        picks = how(nw, r); allp = [t for p in picks for t in p]
        cov.append(len(set(allp)) / 12); dup.append(1 - len(set(allp)) / len(allp))
    print(f'{name}, {nw} workers: subtopics covered {np.mean(cov):6.1%}   work repeated {np.mean(dup):6.1%}')`;
const OUT_BRIEF = String.raw`vague brief, 4 workers: subtopics covered  53.0%   work repeated  37.7%
vague brief, 8 workers: subtopics covered  72.9%   work repeated  57.1%
clear brief, 4 workers: subtopics covered 100.0%   work repeated   0.0%`;
const PY_SCALE = String.raw`# 4. Scale effort to the task: how many workers a query gets
KINDS = {'simple fact': (1, 0.50), 'comparison': (4, 0.35), 'broad research': (12, 0.15)}   # subtopics needed, share of queries
def run(n, need, r):
    covered = min(3 * n, need) / need                  # each worker covers 3 subtopics, split by the lead
    ok = r.random() < 0.95 * covered * 0.995 ** n      # each extra worker adds a little merging risk (made up)
    return ok, 5000 + n * 15000                        # lead agent + about 15k tokens per worker
def policy(name, need): return {'always 1 worker': 1, 'always 10 workers': 10}.get(name) or {1: 1, 4: 2, 12: 4}[need]
r = random.Random(4); qs = r.choices(list(KINDS), [v[1] for v in KINDS.values()], k=4000)
for name in ('always 1 worker', 'always 10 workers', 'scale to the query'):
    res = [run(policy(name, KINDS[q][0]), KINDS[q][0], r) for q in qs]
    print(f'{name:18}: right {np.mean([x[0] for x in res]):6.1%}   tokens per query {np.mean([x[1] for x in res]):7,.0f}')`;
const OUT_SCALE = String.raw`always 1 worker   : right  74.7%   tokens per query  20,000
always 10 workers : right  90.0%   tokens per query 155,000
scale to the query: right  94.1%   tokens per query  32,015`;
const PY_HANDOFF = String.raw`# 5. Handoffs: what the next agent receives decides whether it can help
def handoff(mode, r):
    facts = 3; known = {'nothing': 0.0, 'summary': 0.90, 'full history': 0.99}[mode]   # chance each fact arrives (made up)
    got = sum(r.random() < known for _ in range(facts)); asks = facts - got   # missing facts are asked again
    tokens = {'nothing': 300, 'summary': 300 + 250, 'full history': 300 + 3200}[mode]
    return asks == 0, asks, tokens
r = random.Random(5)
for mode in ('nothing', 'summary', 'full history'):
    res = [handoff(mode, r) for _ in range(3000)]
    print(f'pass {mode:12}: no repeat questions {np.mean([x[0] for x in res]):6.1%}   questions asked again {np.mean([x[1] for x in res]):.2f}'
          f'   tokens to the next agent {np.mean([x[2] for x in res]):5,.0f}')
def hops(cap, r):                                       # an unclear case: billing and refunds each think it is the other's
    h = 0
    while r.random() < 0.6:                             # each agent passes it on 60% of the time (made up)
        h += 1
        if cap and h >= cap: return h, True             # stop and send to a person
    return h, False
for cap in (None, 3):
    res = [hops(cap, r) for _ in range(3000)]
    print(f'hand-off limit {str(cap):4}: more than 3 hops {np.mean([x[0] > 3 for x in res]):5.1%}   longest {max(x[0] for x in res):2}'
          f'   sent to a person {np.mean([x[1] for x in res]):5.1%}')`;
const OUT_HANDOFF = String.raw`pass nothing     : no repeat questions   0.0%   questions asked again 3.00   tokens to the next agent   300
pass summary     : no repeat questions  72.4%   questions asked again 0.31   tokens to the next agent   550
pass full history: no repeat questions  97.1%   questions asked again 0.03   tokens to the next agent 3,500
hand-off limit None: more than 3 hops 12.5%   longest 13   sent to a person  0.0%
hand-off limit 3   : more than 3 hops  0.0%   longest  3   sent to a person 21.5%`;
const PY_SHARED = String.raw`# 6. Parallel workers make choices that clash; share decisions to keep them consistent
CHOICES = [('casual', 'formal', 'playful'), ('blue', 'green', 'orange'), ('cards', 'list', 'table'), ('short', 'medium', 'long')]
TOUCH = {'copy': {0, 3}, 'design': {0, 1, 2}, 'code': {1, 2}}             # which choices each worker's part depends on
def guess(i, r): return r.choices(CHOICES[i], [0.7, 0.2, 0.1])[0]       # stand-in worker guesses a choice nobody made
def build(mode, r):
    log = {}
    if mode == 'decisions in the brief': log = {i: guess(i, r) for i in (0, 1)}   # the lead thought of tone and colour only
    work = []
    for w, needs in TOUCH.items():
        mine = {}
        for i in needs:
            if i in log: mine[i] = log[i]
            else:
                mine[i] = guess(i, r)
                if mode == 'shared decision log' and r.random() > 0.1: log[i] = mine[i]   # 10% decided at the same moment
        work.append(mine)
    return all(len({m[i] for m in work if i in m}) == 1 for i in range(4))
r = random.Random(6)
for mode in ('parallel, nothing shared', 'decisions in the brief', 'shared decision log'):
    print(f'{mode:24}: parts that fit together {np.mean([build(mode, r) for _ in range(3000)]):6.1%}')`;
const OUT_SHARED = String.raw`parallel, nothing shared: parts that fit together  15.3%
decisions in the brief  : parts that fit together  53.4%
shared decision log     : parts that fit together  86.4%`;
const PY_STOP = String.raw`# 7. Agents that talk to each other need a rule for when to stop
def loop(rule, r):
    q, rounds, tokens = 0.55, 0, 0                         # quality of the draft, 0 to 1
    picky = r.random() < 0.1                               # some reviewers always find something (made up)
    while True:
        rounds += 1; tokens += 1800                        # one draft and one review
        q += (0.95 - q) * 0.35                              # each revision closes 35% of the gap
        approve = not picky and r.random() < 0.3 * q        # a vague reviewer approves rarely
        if rule == 'checklist': approve = q >= 0.85          # a clear done test
        if approve or (rule == 'at most 3 rounds' and rounds == 3) or rounds == 50: return rounds, tokens, q
r = random.Random(7)
for rule in ('until approved', 'at most 3 rounds', 'checklist'):
    res = [loop(rule, r) for _ in range(3000)]
    print(f'{rule:16}: rounds {np.mean([x[0] for x in res]):4.1f} (most {max(x[0] for x in res):2})   tokens {np.mean([x[1] for x in res]):6,.0f}'
          f'   quality {np.mean([x[2] for x in res]):.2f}')`;
const OUT_STOP = String.raw`until approved  : rounds  8.5 (most 50)   tokens 15,274   quality 0.84
at most 3 rounds: rounds  2.5 (most  3)   tokens  4,414   quality 0.80
checklist       : rounds  4.0 (most  4)   tokens  7,200   quality 0.88`;
const PY_CHECK = String.raw`# 8. Errors pass down a chain of agents; check before you hand on
STAGES = ['research', 'outline', 'draft', 'edit']
def pipeline(check, r):
    errors, calls = 0, 0
    for s in STAGES:
        calls += 1; errors += r.random() < 0.06                 # each stage adds a mistake 6% of the time (made up)
        if check == 'each hand-off' or (check == 'at the end' and s == 'edit'):
            calls += 1
            for _ in range(errors):
                if r.random() < 0.8: errors -= 1; calls += 1     # a checker with the sources catches 80% and sends it back
    return errors == 0, calls
r = random.Random(8)
for check in ('no check', 'at the end', 'each hand-off'):
    res = [pipeline(check, r) for _ in range(5000)]
    print(f'{check:13}: final result right {np.mean([x[0] for x in res]):6.1%}   model calls {np.mean([x[1] for x in res]):.2f}')`;
const OUT_CHECK = String.raw`no check     : final result right  77.9%   model calls 4.00
at the end   : final result right  95.3%   model calls 5.19
each hand-off: final result right  98.2%   model calls 8.23`;
const PY_TALK = String.raw`# 9. Who talks to whom: a group chat grows much faster than a lead with workers
MSG = 200                                                   # tokens per message
def group_chat(n, rounds): return sum(n * (n * t) * MSG for t in range(1, rounds + 1))   # everyone reads every message so far
def hub(n, rounds): return sum(n * 2 * MSG + n * MSG * t for t in range(1, rounds + 1))   # workers read their brief; lead reads replies
for n in (3, 5, 10):
    g, h = group_chat(n, 5), hub(n, 5)
    print(f'{n:2} agents, 5 rounds: group chat {g:9,} tokens read   lead with workers {h:7,}   {g / h:4.1f}x')`;
const OUT_TALK = String.raw` 3 agents, 5 rounds: group chat    27,000 tokens read   lead with workers  15,000    1.8x
 5 agents, 5 rounds: group chat    75,000 tokens read   lead with workers  25,000    3.0x
10 agents, 5 rounds: group chat   300,000 tokens read   lead with workers  50,000    6.0x`;
const PY_CHOOSE = String.raw`# 10. Choosing: one agent, a team, or route by task
PRICE = 3 / 1_000_000                                        # dollars per input token (made up)
def one(kind, r): n = 5 if kind == 'quick' else 160; ok, t = single(n, r.sample(range(n), 3), r); return ok, t, sum(times(1 if kind == 'quick' else 12, r))
def team(kind, r):
    n = 5 if kind == 'quick' else 160; ok, t = workers(n, r.sample(range(n), 3), r)
    return ok, t * 1.3, PLAN + max(times(1 if kind == 'quick' else 12, r)) + SYNTH   # coordination adds about 30% (made up)
def route(kind, r): return (one if kind == 'quick' else team)(kind, r)
r = random.Random(10); mix = r.choices(['quick', 'research'], [0.7, 0.3], k=3000)
for name, f in (('one agent', one), ('always a team', team), ('route by task', route)):
    res = [f(k, r) for k in mix]
    print(f'{name:13}: right {np.mean([x[0] for x in res]):6.1%}   tokens {np.mean([x[1] for x in res]):7,.0f}   time {np.mean([x[2] for x in res]):4.0f} s'
          f'   dollars per 1,000 tasks {1000 * np.mean([x[1] for x in res]) * PRICE:6.2f}')`;
const OUT_CHOOSE = String.raw`one agent    : right  64.8%   tokens  66,529   time   87 s   dollars per 1,000 tasks 199.59
always a team: right  80.4%   tokens 144,758   time   47 s   dollars per 1,000 tasks 434.28
route by task: right  87.3%   tokens 140,617   time   32 s   dollars per 1,000 tasks 421.85`;
const MAS_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. One context window vs workers: 60 documents of 2,000 tokens, a 100,000-token window, workers read 10 each
docs, size, window = 60, 2000, 100_000
fit = window // size
print(f'P1 one agent fits {fit} documents and loses {docs - fit}; workers needed: {-(-docs // 10)}')

# P2. Wall time: subtasks of 20, 35, 15 and 30 s; the lead plans for 5 s and combines for 10 s
sub = [20, 35, 15, 30]
print(f'P2 one agent {sum(sub)} s; lead + parallel workers {5 + max(sub) + 10} s')

# P3. Tokens read: 4 agents, 3 rounds, 100-token messages
n, rounds, msg = 4, 3, 100
group = sum(n * n * t * msg for t in range(1, rounds + 1))
hub = sum(n * 2 * msg + n * msg * t for t in range(1, rounds + 1))
print(f'P3 group chat {group:,} tokens; lead with workers {hub:,} tokens')

# P4. A chain of 5 agents, each right 95% of the time; a checker at the end catches 80% of each mistake
plain = 0.95 ** 5
checked = (1 - 0.05 * 0.2) ** 5
print(f'P4 no check {plain:.1%}; with a checker at the end {checked:.1%}')

# P5. Each agent passes an unclear case on half the time: chance it is passed on more than 2 times
print(f'P5 more than 2 hand-offs: {0.5 ** 3:.1%}')`;
const MAS_OUT_PRACTICE = String.raw`P1 one agent fits 50 documents and loses 10; workers needed: 6
P2 one agent 100 s; lead + parallel workers 50 s
P3 group chat 9,600 tokens; lead with workers 4,800 tokens
P4 no check 77.4%; with a checker at the end 95.1%
P5 more than 2 hand-offs: 12.5%`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['why split the work', PY_SPLIT],
  ['orchestrator-workers', PY_TEAM],
  ['the worker brief', PY_BRIEF],
  ['scaling effort', PY_SCALE],
  ['handoffs', PY_HANDOFF],
  ['shared decisions', PY_SHARED],
  ['stop rules', PY_STOP],
  ['checking between agents', PY_CHECK],
  ['who talks to whom', PY_TALK],
  ['one agent or a team', PY_CHOOSE],
  ['practice: solutions', MAS_PY_PRACTICE],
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

const MAS_QA = [
  card('1. What is a multi-agent system, and why use one?', 'Several model instances, each with its own instructions, tools and context window, working on one job: usually a lead agent that plans and combines, and workers that each do a part. It helps when the work is too big for one context window, splits into independent parts that can run at once, or needs different tools and instructions. In our stand-in, one agent reading 80 documents found the needed facts 33.1% of the time; a lead with 8 workers found them 81.8% of the time (step 1). With 5 documents one agent did better (89.2% against 81.5%), so a team is not always better.'),
  card('2. Describe the orchestrator-workers pattern.', 'A lead agent breaks the task into subtasks, writes a brief for each, starts workers (often in parallel), collects their short results and writes the answer. Workers do not see each other’s context, only their brief. Because independent subtasks run at once, the wait is set by the slowest worker: 12 subtasks took 242 seconds one after another and 62 in parallel (step 2). Anthropic’s research system works this way, with a lead model starting 3 to 5 subagents for most queries.'),
  card('3. What should a worker’s brief contain?', 'The objective, what to return and in what format, which tools and sources to use, and clear boundaries, including what other workers are covering. Vague briefs make workers repeat each other and leave gaps: 4 workers with a vague brief covered 53.0% of the subtopics and repeated 37.7% of the work; a clear split covered 100% with no repeats (step 3). Adding workers to a vague brief raises repeats faster than coverage.'),
  card('4. How many agents should a task get?', 'Scale effort to the task: one agent for a simple fact, a few workers for a comparison, more for broad research. Always using one worker was right 74.7% of the time; always using 10 was right 90.0% at 155,000 tokens per query; scaling to the query was right 94.1% at about 32,000 (step 4). Put the scaling rules in the lead agent’s instructions, because early systems started dozens of subagents for simple queries.'),
  card('5. What is a handoff, and what can go wrong?', 'One agent passes the conversation to another, for example triage to a refunds specialist, which then talks to the user. The risk is losing context: passing nothing meant re-asking all 3 facts, a summary avoided repeat questions 72.4% of the time at 550 tokens, and the full history 97.1% at 3,500 tokens (step 5). Unclear cases can bounce between agents, so cap the hops and send the case to a person: without a cap 12.5% of cases bounced more than 3 times.'),
  card('6. Why can parallel agents produce parts that do not fit together?', 'Each worker makes small decisions its brief did not cover, such as tone, colour or layout, and different workers decide differently. With nothing shared, the parts fitted together 15.3% of the time; putting the decisions the lead foresaw into the briefs gave 53.4%; a shared log where each decision is written once and read by everyone gave 86.4% (step 6). This is the main argument for keeping tightly coupled work, such as code, in one agent.'),
  card('7. How do you stop agents looping?', 'Give every loop a clear stop rule. A writer and a reviewer told to continue until approved took 8.5 rounds on average and sometimes hit the 50-round limit; a cap of 3 rounds cut tokens but left quality at 0.80; a written checklist that defines done stopped at 4 rounds with the best quality, 0.88 (step 7). In a study of over 1,600 traces, repeating steps and not knowing when to stop were two of the most common failures.'),
  card('8. Why add a checker between agents?', 'Mistakes pass down a chain: an agent later in the chain cannot see the sources, so it builds on what it was given. Four agents that each add a mistake 6% of the time gave a right result 77.9% of the time; a checker at the end with access to the sources raised that to 95.3% for about 1.2 extra calls, and a check at each hand-off to 98.2% for about 4 (step 8). Missing or weak verification is one of the three failure groups in that study, and adding a final check gave one of its largest gains.'),
  card('9. Group chat or lead with workers?', 'In a group chat every agent reads every message, so tokens read grow with the square of the number of agents; with a lead, workers read only their brief and the lead reads the replies. Over 5 rounds, 10 agents in a group chat read 300,000 tokens against 50,000 with a lead (step 9). Group chats suit debate among a few agents; most production systems use a lead with workers. Protocols such as Google’s A2A let agents from different systems call each other.'),
  card('10. When should you not use multiple agents?', 'When the task is small, tightly coupled or cheap to get slightly wrong. Teams cost more tokens (Anthropic reports about 15 times a chat for its research system) and add coordination failures. Here one agent was cheapest at about 200 dollars per 1,000 tasks but right only 64.8% of the time; always using a team was right 80.4%; routing quick tasks to one agent and research to a team was right 87.3% and fastest, at about 422 dollars (step 10). Start with one agent and add workers where you measure a gain.'),
];

const MAS_PRACTICE_CARDS = [
  card('P1. Context limits', 'A model has a 100,000-token window and each document is 2,000 tokens. How many of 60 documents does one agent lose, and how many workers reading 10 each do you need?'),
  card('P2. Wall time', 'Subtasks take 20, 35, 15 and 30 s. The lead plans for 5 s and combines for 10 s. How long for one agent, and for a lead with parallel workers?'),
  card('P3. Tokens read', '4 agents, 3 rounds, 100-token messages. In a group chat everyone reads all messages so far; with a lead, workers read a 2-message brief and the lead reads the replies so far. How many tokens each way?'),
  card('P4. Chains and checks', 'A chain of 5 agents, each right 95% of the time. A checker at the end catches 80% of each mistake. What is the chance of a right result each way?'),
  card('P5. Bouncing hand-offs', 'Each agent passes an unclear case on half the time. What is the chance it is passed on more than 2 times?'),
  card('Say it out loud', 'In one minute: “Should we turn our support assistant into a team of agents? How would you design it and how would you know it helped?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '11-multi-agent-systems',
  code,
  factsTitle: 'Multi-Agent Systems',
  factsFoot: 'Split work when one context window or one agent’s time is the limit. Use a lead with workers, write clear briefs, scale the number of workers to the task, pass enough context at a handoff, share decisions, give every loop a stop rule, check before handing on, avoid group chats at scale, and measure whether the team beats one agent.',
  steps: [
  {
    label: 'Why split the work',
    title: 'One context window fills up; each worker gets a fresh one',
    kind: 'Concept',
    body: [
      'A <strong>multi-agent system</strong> is several model instances, each with its own instructions, tools and <strong>context window</strong>, working on one job. Usually a <strong>lead agent</strong> plans and combines, and <strong>workers</strong> (subagents) each do one part.',
      'The main reason is context. Our stand-in finds facts less often as its context fills and loses documents beyond a 200,000-token window. Reading 80 documents itself, one agent found all 3 needed facts <strong>33.1%</strong> of the time. A lead with 8 workers, each reading 10 documents and returning a short summary, found them <strong>81.8%</strong> of the time, for a few more tokens.',
      'For small jobs it goes the other way: with 5 documents one agent was right 89.2% of the time and a lead with a worker 81.5%, because every hand-over can lose something. Split work only when one agent is the limit.',
    ],
    example: { title: 'Good reasons for several agents', steps: [
      'Too much to read for one context window.',
      'Independent parts that can run at once.',
      'Parts needing different tools or instructions.',
      'Not good: small or tightly connected work.',
    ] },
    note: { title: 'In AI', text: 'Anthropic’s research feature uses a lead model that starts subagents to search in parallel; it reported a 90.2% better score than a single agent on its internal research test, while using about 15 times the tokens of a chat.' },
    plain: [
      { term: 'multi-agent system', means: 'Several agents working on one job.', everyday: 'A team instead of one person.', ai: 'Lead + workers.' },
      { term: 'subagent', means: 'An agent started by another agent for a part of the job.', everyday: 'A colleague given one task.', ai: 'Worker.' },
      { term: 'context window', means: 'How much text a model can take in at once.', everyday: 'What fits on your desk.', ai: 'Tokens.' },
    ],
    lines: part(1),
    facts: [
      { label: '5 documents', value: '89.2% vs 81.5%' },
      { label: '80 documents, one agent', value: '33.1%' },
      { label: '80 documents, 8 workers', value: '81.8%', hot: true },
      { label: 'Window', value: '200,000 tokens' },
    ],
    view: () => row(
      table({ title: '2,000 questions, 3 facts each', cols: ['one agent', 'lead + workers'],
        rows: [['89.2%', '81.5%'], ['76.5%', '80.3%'], ['33.1%', '81.8%'], ['7.4%', '82.3%']], lead: (i) => ['5 documents', '20 documents', '80 documents', '160 documents'][i], rowTone: (i) => (i === 0 ? 'a' : i >= 2 ? 'keep' : '') }),
      col(codeBox(PY_SPLIT, 'python', 'why_split.py'), output(OUT_SPLIT, { title: 'Output', tone: (i) => (i === 0 ? 'a' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Orchestrator-workers',
    title: 'A lead plans, workers run at the same time, the lead combines',
    kind: 'Step',
    body: [
      'In the <strong>orchestrator-workers</strong> pattern, the lead agent breaks the task into subtasks, starts a worker for each, waits for their short results and writes the answer. Workers do not see each other, only their own brief.',
      'Because the subtasks are independent, they can run at once. Each of our subtasks took about 20 seconds on average. 12 subtasks took <strong>242 seconds</strong> one after another and <strong>62 seconds</strong> in parallel, 3.9 times faster, even with 20 seconds of planning and combining.',
      'With 3 subtasks the gain was only 1.2 times, because planning and combining take the same time whatever the number. The slowest worker sets the wait, so put a time limit on each worker.',
    ],
    example: { title: 'The loop', steps: [
      'Lead: plan the subtasks.',
      'Lead: start a worker for each, in parallel.',
      'Workers: search, read, return a short result.',
      'Lead: combine, or start more workers if gaps remain.',
    ] },
    note: { title: 'Interview tip', text: 'Say how workers return results: short, structured summaries rather than everything they read. The lead’s context stays small, which is the whole point of splitting.' },
    plain: [
      { term: 'orchestrator', means: 'The agent that plans and combines.', everyday: 'A project manager.', ai: 'Lead agent.' },
      { term: 'parallel', means: 'Running at the same time.', everyday: 'Cooking rice while the curry simmers.', ai: 'Concurrent workers.' },
      { term: 'wall time', means: 'How long the user waits from start to end.', everyday: 'Clock time.', ai: 'Latency.' },
    ],
    lines: part(2),
    facts: [
      { label: '3 subtasks', value: '1.2x faster' },
      { label: '12 subtasks, one agent', value: '242 s' },
      { label: '12 subtasks, parallel', value: '62 s', hot: true },
      { label: 'Planning + combining', value: '20 s' },
    ],
    view: () => row(
      table({ title: '1,000 runs each', cols: ['one agent', 'in parallel', 'faster'],
        rows: [['61 s', '49 s', '1.2x'], ['124 s', '56 s', '2.2x'], ['242 s', '62 s', '3.9x']], lead: (i) => ['3 subtasks', '6 subtasks', '12 subtasks'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_TEAM, 'python', 'orchestrator_workers.py'), output(OUT_TEAM, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Writing the brief',
    title: 'Vague briefs make workers repeat each other and leave gaps',
    kind: 'Step',
    body: [
      'A worker knows only its <strong>brief</strong>, the instructions the lead writes for it. A good brief gives the objective, what to return and in what format, which tools and sources to use, and the boundaries: what this worker covers and what others cover.',
      'We gave a research question 12 subtopics, some much more obvious than others. With a vague brief, 4 workers each picked their own 3 and covered only <strong>53.0%</strong> of the subtopics, with 37.7% of the work repeated. Doubling to 8 workers reached 72.9% coverage but 57.1% repeated work.',
      'When the lead split the subtopics and wrote them into each brief, 4 workers covered <strong>100%</strong> with nothing repeated. More workers do not fix a vague brief.',
    ],
    example: { title: 'A worker brief', steps: [
      'Objective: prices of the 3 named competitors in 2026.',
      'Return: a table of plan, price, source link.',
      'Use: web search and their pricing pages.',
      'Not yours: features and reviews (other workers).',
    ] },
    note: { title: 'In AI', text: 'Anthropic described early versions where vague briefs led two subagents to research the same thing while a third part went unread, and fixed it by teaching the lead to write detailed briefs with clear task boundaries.' },
    plain: [
      { term: 'brief', means: 'The instructions a worker starts with.', everyday: 'A job description for one task.', ai: 'Subagent prompt.' },
      { term: 'coverage', means: 'How much of the job got done.', everyday: 'Rooms cleaned out of all rooms.', ai: 'Subtopics covered.' },
      { term: 'duplicate work', means: 'Two workers doing the same part.', everyday: 'Two people buying the same groceries.', ai: 'Wasted tokens.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Vague, 4 workers', value: '53.0% covered' },
      { label: 'Vague, 8 workers', value: '72.9% covered' },
      { label: 'Clear, 4 workers', value: '100% covered', hot: true },
      { label: 'Repeated, vague 8', value: '57.1%' },
    ],
    view: () => row(
      table({ title: '12 subtopics, 2,000 runs', cols: ['covered', 'repeated'],
        rows: [['53.0%', '37.7%'], ['72.9%', '57.1%'], ['100.0%', '0.0%']], lead: (i) => ['vague brief, 4 workers', 'vague brief, 8 workers', 'clear brief, 4 workers'][i], rowTone: (i) => (i === 2 ? 'keep' : 'drop') }),
      col(codeBox(PY_BRIEF, 'python', 'worker_brief.py'), output(OUT_BRIEF, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : 'drop') })),
    ),
  },
  {
    label: 'Scaling effort',
    title: 'Give each query as many workers as it needs, no more',
    kind: 'Step',
    body: [
      'Queries differ in size. A simple fact needs one agent, a comparison of four products a few workers, broad research many. In our mix, half were simple facts, 35% comparisons and 15% broad research, and each worker covers 3 subtopics.',
      'Always using 1 worker was cheap but right only <strong>74.7%</strong> of the time. Always using 10 was right 90.0% but spent 155,000 tokens per query and lost a little each time results were merged. Choosing 1, 2 or 4 workers by query type was right <strong>94.1%</strong> at about <strong>32,000</strong> tokens.',
      'Put the scaling rule in the lead agent’s instructions, with examples of each size. Without it, leads tend to overdo it.',
    ],
    example: { title: 'Rules a lead can follow', steps: [
      'Simple fact: 1 agent, 3 to 10 tool calls.',
      'Comparison: 2 to 4 workers.',
      'Broad research: more workers, clearly divided.',
      'Stop starting workers when the question is answered.',
    ] },
    note: { title: 'In AI', text: 'These rules are close to the ones Anthropic published for its research system, after early versions started 50 subagents for simple queries.' },
    plain: [
      { term: 'effort scaling', means: 'Matching resources to how hard the task is.', everyday: 'One person for a small move, a crew for a house.', ai: 'Workers per query.' },
      { term: 'overhead', means: 'Cost that comes with each extra worker.', everyday: 'Meetings that grow with team size.', ai: 'Briefs, merging.' },
      { term: 'query type', means: 'What kind of question it is.', everyday: 'Quick question or project.', ai: 'Routing input.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Always 1', value: '74.7%' },
      { label: 'Always 10', value: '90.0%, 155k tokens' },
      { label: 'Scaled', value: '94.1%, 32k tokens', hot: true },
      { label: 'Simple queries', value: '50%' },
    ],
    view: () => row(
      table({ title: '4,000 queries', cols: ['right', 'tokens per query'],
        rows: [['74.7%', '20,000'], ['90.0%', '155,000'], ['94.1%', '32,015']], lead: (i) => ['always 1 worker', 'always 10 workers', 'scale to the query'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 1 ? 'drop' : '') }),
      col(codeBox(PY_SCALE, 'python', 'scale_effort.py'), output(OUT_SCALE, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Handoffs',
    title: 'At a handoff, pass enough context, and cap the hops',
    kind: 'Step',
    body: [
      'In a <strong>handoff</strong>, one agent passes the conversation to another that takes over, for example a triage agent handing a customer to a refunds agent. Unlike a worker, the new agent talks to the user directly, so it needs what was already said.',
      'The refunds agent needed 3 facts from earlier. Passing nothing meant asking the customer all 3 again. A summary avoided repeat questions <strong>72.4%</strong> of the time for 550 tokens; the full history <strong>97.1%</strong> for 3,500. A summary plus the key facts as fields is a common middle way.',
      'Unclear cases can bounce. When billing and refunds each passed an unclear case on 60% of the time, <strong>12.5%</strong> of cases were passed more than 3 times, once 13 times. A cap of 3 hops, then a person, stopped that.',
    ],
    example: { title: 'A handoff', steps: [
      'Triage: “This is a refund; handing you to refunds.”',
      'Passed: summary, order number, reason, amount.',
      'Refunds: continues without asking again.',
      'Unclear after 3 hops: send to a person.',
    ] },
    note: { title: 'In AI', text: 'The OpenAI Agents SDK has handoffs as a built-in, where a handoff is a tool the agent can call. LangGraph and others offer the same pattern as a supervisor or swarm.' },
    plain: [
      { term: 'handoff', means: 'Passing the conversation to another agent.', everyday: 'Being transferred on a phone call.', ai: 'Agent-to-agent transfer.' },
      { term: 'triage', means: 'Deciding where a request should go.', everyday: 'Reception at a hospital.', ai: 'Routing agent.' },
      { term: 'ping-pong', means: 'A case bouncing between two agents.', everyday: 'Being transferred back and forth.', ai: 'Handoff loop.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Pass nothing', value: '3 facts asked again' },
      { label: 'Summary', value: '72.4%, 550 tokens' },
      { label: 'Full history', value: '97.1%, 3,500 tokens', hot: true },
      { label: 'Bounced over 3 times', value: '12.5% without a cap' },
    ],
    view: () => row(
      table({ title: '3,000 handoffs', cols: ['no repeat questions', 'tokens passed'],
        rows: [['0.0%', '300'], ['72.4%', '550'], ['97.1%', '3,500']], lead: (i) => ['pass nothing', 'pass a summary', 'pass the full history'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_HANDOFF, 'python', 'handoffs.py'), output(OUT_HANDOFF, { title: 'Output', tone: (i) => (i === 0 || i === 3 ? 'drop' : i === 2 || i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Shared decisions',
    title: 'Parallel workers make choices that clash; share them',
    kind: 'Step',
    body: [
      'Workers make many small decisions their brief does not mention. Building a landing page with copy, design and code workers, each guessed the tone, colour, layout and length it needed. When they guessed differently, the parts did not fit.',
      'With nothing shared, the parts fitted together <strong>15.3%</strong> of the time. Writing the two decisions the lead thought of (tone and colour) into every brief raised that to 53.4%. A <strong>shared decision log</strong>, where the first worker to decide something writes it down and others read it, reached <strong>86.4%</strong>; the rest were decisions made at the same moment.',
      'This is the main argument against splitting tightly connected work. Code, a design or a single document often goes better with one agent, or with workers that run one after another and read what came before.',
    ],
    example: { title: 'Keeping workers consistent', steps: [
      'Put every decision you can foresee in the brief.',
      'Keep a shared log of decisions workers make.',
      'Run tightly connected parts one after another.',
      'Have the lead check the parts fit before combining.',
    ] },
    note: { title: 'In AI', text: 'Cognition’s 2025 post “Don’t build multi-agents” makes this point: parallel subagents without shared context make conflicting assumptions, so they keep coding work in one agent with full context.' },
    plain: [
      { term: 'implicit decision', means: 'A choice nobody stated but someone had to make.', everyday: 'Which plates to use for guests.', ai: 'Unspecified detail.' },
      { term: 'shared state', means: 'Information every agent can read and write.', everyday: 'A shared shopping list.', ai: 'Blackboard, log.' },
      { term: 'race', means: 'Two agents acting at the same moment.', everyday: 'Two people grabbing the last seat.', ai: 'Concurrent writes.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Nothing shared', value: '15.3%' },
      { label: 'Decisions in the brief', value: '53.4%' },
      { label: 'Shared decision log', value: '86.4%', hot: true },
      { label: 'Workers', value: 'copy, design, code' },
    ],
    view: () => row(
      table({ title: 'parts that fit, 3,000 builds', cols: ['fit together'],
        rows: [['15.3%'], ['53.4%'], ['86.4%']], lead: (i) => ['parallel, nothing shared', 'decisions in the brief', 'shared decision log'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_SHARED, 'python', 'shared_decisions.py'), output(OUT_SHARED, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Stop rules',
    title: 'Agents that talk to each other need a rule for when to stop',
    kind: 'Step',
    body: [
      'Two agents in a loop, such as a writer and a reviewer, can go on for ever if “done” is not defined. Our reviewer approved rarely and 10% of the time always found something to change.',
      '“Continue until approved” took <strong>8.5 rounds</strong> on average and sometimes ran to the 50-round safety limit, at 15,274 tokens. A cap of 3 rounds cut tokens to 4,414 but stopped at quality 0.80. A written <strong>checklist</strong> that defines done stopped after 4 rounds with the best quality, <strong>0.88</strong>.',
      'Always have both: a clear done test, and a hard limit on rounds, tokens or time as a safety net.',
    ],
    example: { title: 'A done test', steps: [
      'Answers every part of the question.',
      'Every claim has a source.',
      'Under 300 words.',
      'And: at most 5 rounds whatever happens.',
    ] },
    note: { title: 'In AI', text: 'A 2025 study of over 1,600 multi-agent traces (“Why Do Multi-Agent LLM Systems Fail?”) found repeating steps and not knowing when to stop among the most common failures.' },
    plain: [
      { term: 'stop rule', means: 'When the loop ends.', everyday: '“Bake until golden, at most 40 minutes.”', ai: 'Termination condition.' },
      { term: 'reviewer agent', means: 'An agent that critiques another’s work.', everyday: 'An editor.', ai: 'Critic.' },
      { term: 'safety limit', means: 'A hard cap whatever else happens.', everyday: 'A fuse.', ai: 'Max rounds, tokens.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Until approved', value: '8.5 rounds, 15,274 tokens' },
      { label: 'At most 3', value: 'quality 0.80' },
      { label: 'Checklist', value: '4 rounds, quality 0.88', hot: true },
      { label: 'Never approve', value: '10% of reviewers' },
    ],
    view: () => row(
      table({ title: '3,000 writer and reviewer loops', cols: ['rounds', 'tokens', 'quality'],
        rows: [['8.5', '15,274', '0.84'], ['2.5', '4,414', '0.80'], ['4.0', '7,200', '0.88']], lead: (i) => ['until approved', 'at most 3 rounds', 'checklist'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_STOP, 'python', 'stop_rules.py'), output(OUT_STOP, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Checking',
    title: 'Mistakes pass down a chain of agents; check before handing on',
    kind: 'Step',
    body: [
      'In a chain of agents (research, outline, draft, edit), each agent builds on the last one’s output and cannot see the original sources. A mistake made early is carried to the end.',
      'Each of our 4 agents added a mistake 6% of the time, so the result was right only <strong>77.9%</strong> of the time. A checker agent at the end, with access to the sources, caught 80% of mistakes and sent them back: <strong>95.3%</strong> right for about 1.2 extra calls. Checking at every hand-off reached 98.2% for about 4 extra calls.',
      'The checker must be able to see the sources or run tests; an agent re-reading the same text tends to approve it.',
    ],
    example: { title: 'What a checker can test', steps: [
      'Every claim against the source it cites.',
      'Code: run the tests.',
      'Data: totals and counts add up.',
      'The original question: is it answered?',
    ] },
    note: { title: 'In AI', text: 'In the same 2025 study, missing or weak verification was one of the three main failure groups, and adding a final check of the task’s goal gave one of the largest improvements.' },
    plain: [
      { term: 'pipeline', means: 'Agents in a fixed order, each feeding the next.', everyday: 'An assembly line.', ai: 'Sequential agents.' },
      { term: 'error propagation', means: 'An early mistake carried forward.', everyday: 'A wrong measurement used for every cut.', ai: 'Compounding.' },
      { term: 'checker', means: 'An agent or code that tests the output.', everyday: 'Quality control.', ai: 'Verifier.' },
    ],
    lines: part(8),
    facts: [
      { label: 'No check', value: '77.9%' },
      { label: 'Check at the end', value: '95.3%', hot: true },
      { label: 'Check each hand-off', value: '98.2%' },
      { label: 'Extra calls, end check', value: 'about 1.2' },
    ],
    view: () => row(
      table({ title: '5,000 runs of 4 agents', cols: ['right', 'model calls'],
        rows: [['77.9%', '4.00'], ['95.3%', '5.19'], ['98.2%', '8.23']], lead: (i) => ['no check', 'check at the end', 'check each hand-off'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') }),
      col(codeBox(PY_CHECK, 'python', 'check_between_agents.py'), output(OUT_CHECK, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Who talks to whom',
    title: 'A group chat grows much faster than a lead with workers',
    kind: 'Step',
    body: [
      'How agents are connected is the <strong>topology</strong>. In a <strong>group chat</strong>, every agent reads every message so far. In a <strong>lead with workers</strong> (hub and spoke), workers read only their brief and the lead reads their replies.',
      'Over 5 rounds of 200-token messages, 3 agents in a group chat read 27,000 tokens against 15,000 with a lead. With 10 agents it was <strong>300,000</strong> against <strong>50,000</strong>, 6 times more, because group-chat reading grows with the square of the number of agents.',
      'Group chats suit a short debate between 2 or 3 agents. For more, use a lead with workers, or a shared store that agents read only when they need it.',
    ],
    example: { title: 'Common topologies', steps: [
      'Lead with workers: most production systems.',
      'Pipeline: fixed order, each feeds the next.',
      'Handoff: one agent at a time talks to the user.',
      'Group chat or debate: a few agents, short runs.',
    ] },
    note: { title: 'In AI', text: 'Frameworks such as AutoGen, CrewAI, LangGraph and the OpenAI Agents SDK support these patterns. Google’s Agent2Agent (A2A) protocol lets agents built by different teams find and call each other; MCP, the next lesson, connects agents to tools.' },
    plain: [
      { term: 'topology', means: 'Who sends messages to whom.', everyday: 'An org chart.', ai: 'Agent graph.' },
      { term: 'hub and spoke', means: 'Everyone talks through one centre.', everyday: 'Airline routes through a hub.', ai: 'Lead with workers.' },
      { term: 'A2A', means: 'A protocol for agents to call agents.', everyday: 'A shared phone system.', ai: 'Agent2Agent.' },
    ],
    lines: part(9),
    facts: [
      { label: '3 agents', value: '27k vs 15k tokens' },
      { label: '10 agents, group chat', value: '300,000 tokens' },
      { label: '10 agents, lead', value: '50,000 tokens', hot: true },
      { label: 'Grows with', value: 'agents squared' },
    ],
    view: () => row(
      table({ title: 'tokens read in 5 rounds', cols: ['group chat', 'lead with workers', 'ratio'],
        rows: [['27,000', '15,000', '1.8x'], ['75,000', '25,000', '3.0x'], ['300,000', '50,000', '6.0x']], lead: (i) => ['3 agents', '5 agents', '10 agents'][i], rowTone: (i) => (i === 2 ? 'hot' : '') }),
      col(codeBox(PY_TALK, 'python', 'who_talks.py'), output(OUT_TALK, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'One agent or a team',
    title: 'Measure the team against one agent, and route by task',
    kind: 'Step',
    body: [
      'A team costs more tokens and adds new ways to fail, so it has to earn its place. We ran a mix of 70% quick tasks (5 documents) and 30% research tasks (160 documents) three ways, at a made-up price of 3 dollars per million input tokens.',
      'One agent was cheapest, at about 200 dollars per 1,000 tasks, but right only <strong>64.8%</strong> of the time, because it failed the research tasks. Always using a team was right 80.4% at 434 dollars, and slower on quick tasks. <strong>Routing</strong> quick tasks to one agent and research to a team was right <strong>87.3%</strong>, fastest at 32 seconds, at 422 dollars.',
      'Start with one agent. Add a team for the kinds of task where you measure a clear gain, and report accuracy, tokens, time and cost side by side.',
    ],
    example: { title: 'Before adding agents, ask', steps: [
      'Does one agent run out of context or time?',
      'Are the parts independent?',
      'Is the task worth several times the tokens?',
      'Can I measure the gain on my own tasks?',
    ] },
    note: { title: 'In AI', text: 'Anthropic found token usage alone explained 80% of the difference in scores on a browsing test, which is why teams help on broad research. The same cost makes them a poor fit for simple tasks.' },
    plain: [
      { term: 'routing', means: 'Sending each task to the right set-up.', everyday: 'Express lane vs full checkout.', ai: 'Task router.' },
      { term: 'coordination cost', means: 'Extra work to keep a team in step.', everyday: 'Meetings and emails.', ai: 'Briefs, merging.' },
      { term: 'baseline', means: 'The simple option you compare against.', everyday: 'The usual way.', ai: 'Single agent.' },
    ],
    lines: part(10),
    facts: [
      { label: 'One agent', value: '64.8%, 200 dollars' },
      { label: 'Always a team', value: '80.4%, 434 dollars' },
      { label: 'Route by task', value: '87.3%, 32 s', hot: true },
      { label: 'Research tasks', value: '30%' },
    ],
    view: () => row(
      col(
        table({ title: '3,000 tasks, 70% quick', cols: ['right', 'time', 'dollars per 1,000'],
          rows: [['64.8%', '87 s', '199.59'], ['80.4%', '47 s', '434.28'], ['87.3%', '32 s', '421.85']], lead: (i) => ['one agent', 'always a team', 'route by task'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
        callout('Split work only when one agent is the limit; use a lead with workers and clear briefs, scale workers to the task, pass context at handoffs, share decisions, give every loop a stop rule, check before handing on, and route by task.', 'hot'),
      ),
      col(codeBox(PY_CHOOSE, 'python', 'one_or_team.py'), output(OUT_CHOOSE, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about multi-agent systems',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 2, 6 and 10 come up most: why use several agents, how orchestrator-workers works, why parallel workers clash, and when one agent is better. Have the token cost argument ready.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, sketch one system you would build with a lead and workers: what each worker’s brief says, how results come back, how decisions are shared, what stops loops, what checks the result, and how you would show it beats one agent.' },
    view: () => row(col(...MAS_QA.slice(0, 5)), col(...MAS_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercise 1 is context limits; 2 is wall time; 3 is tokens read; 4 is a chain with a checker; 5 is bouncing hand-offs.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Take a research-style task from your own work, such as comparing 4 libraries for your MERN app. Build it once as one agent and once as a lead with 4 workers using plain API calls, with clear briefs and a final checker; compare accuracy, tokens and time on 10 questions.' },
    lines: part(11),
    view: () => row(
      col(...MAS_PRACTICE_CARDS),
      col(
        codeBox(MAS_PY_PRACTICE, 'python', 'practice.py'),
        output(MAS_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
