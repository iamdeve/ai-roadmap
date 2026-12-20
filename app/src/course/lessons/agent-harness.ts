// 11 · Agent Harnesses: the code around the model that turns it into an agent.
// A small coding-agent harness from scratch on a real folder with a real test:
// the loop, stop conditions and budgets, tool errors and huge outputs, context
// engineering (what fills the window, prompt caching, loading files just in
// time), compaction and notes for long tasks, and hooks. Permissions,
// sandboxing and agent evals are in the next lesson.
//
// Every output below was printed by Python 3.13 with pytest (run, not typed).
// The repository and its test are real files in a temporary folder and the
// tests really run. The models that choose each step are stand-ins written as
// rules, marked STAND-IN in the code, so the demo runs offline; a real harness
// calls an LLM API at that point. Token counts use about 4 characters per
// token, an estimate. Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_LOOP = String.raw`# A harness is the code around the model: it sends the conversation, runs the
# tools the model asks for, feeds the results back, and decides when to stop.
# Here: a tiny coding-agent harness working on a real folder with a real test.
import json, os, re, shutil, subprocess, sys, tempfile, textwrap
repo = tempfile.mkdtemp(prefix='repo_')
def write(path, body):
    full = os.path.join(repo, path); os.makedirs(os.path.dirname(full), exist_ok=True)
    open(full, 'w').write(textwrap.dedent(body).lstrip())
write('shop/pricing.py', '''
    def discount(price, percent):
        """Price after a percent discount, e.g. discount(200, 10) == 180."""
        return price * percent / 100
''')
write('tests/test_pricing.py', '''
    from shop.pricing import discount
    def test_discount():
        assert discount(200, 10) == 180
''')

# The tools the model may call. Each returns text, the way real harnesses do.
def run_tests():
    p = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider'], cwd=repo, capture_output=True, text=True, timeout=60)
    lines = p.stdout.strip().splitlines()
    return '\n'.join([l for l in lines if l.startswith(('E ', 'FAILED'))][:3] + lines[-1:])
def read_file(path): return open(os.path.join(repo, path)).read()
def edit_file(path, old, new):
    body = read_file(path)
    if body.count(old) != 1: return f'error: old text found {body.count(old)} times in {path}'
    open(os.path.join(repo, path), 'w').write(body.replace(old, new)); return f'edited {path}'
TOOLS = {'run_tests': run_tests, 'read_file': read_file, 'edit_file': edit_file}

def stand_in_model(messages):
    # STAND-IN for an LLM call, written as rules so the demo runs offline. A real
    # harness sends the messages plus the tool definitions to a model API here.
    results = [m['content'] for m in messages if m['role'] == 'tool']
    if not results: return {'tool': 'run_tests', 'args': {}}
    last = results[-1]
    if 'passed' in last and len(results) > 1: return {'text': 'Fixed: discount() now subtracts the percent. All tests pass.'}
    if 'failed' in last and not any('def discount' in r for r in results): return {'tool': 'read_file', 'args': {'path': 'shop/pricing.py'}}
    if 'def discount' in last:
        return {'tool': 'edit_file', 'args': {'path': 'shop/pricing.py', 'old': 'return price * percent / 100', 'new': 'return price * (1 - percent / 100)'}}
    return {'tool': 'run_tests', 'args': {}}

def harness(task, model, max_turns=10):
    messages = [{'role': 'user', 'content': task}]
    for turn in range(1, max_turns + 1):
        reply = model(messages)                                   # 1. ask the model
        if 'text' in reply:                                       # 2. no tool call: the model is done
            messages.append({'role': 'assistant', 'content': reply['text']}); return messages, 'done'
        messages.append({'role': 'assistant', 'tool_call': reply})
        try: result = TOOLS[reply['tool']](**reply['args'])       # 3. run the tool it asked for
        except Exception as e: result = f'error: {type(e).__name__}: {e}'
        messages.append({'role': 'tool', 'content': result})      # 4. feed the result back, repeat
    return messages, 'stopped: max turns'

messages, why = harness('The discount test fails. Fix the bug.', stand_in_model)
for m in messages:
    if m['role'] == 'tool': print('  tool ->', m['content'].replace('\n', ' | ')[:92])
    elif 'tool_call' in m: print('model  :', m['tool_call']['tool'], json.dumps(m['tool_call']['args'])[:70])
    else: print('user   :' if m['role'] == 'user' else 'model  :', m['content'])
print(f'ended: {why}, {sum(1 for m in messages if "tool_call" in m)} tool calls')`;
const OUT_LOOP = String.raw`user   : The discount test fails. Fix the bug.
model  : run_tests {}
  tool -> E       assert 20.0 == 180 | E        +  where 20.0 = discount(200, 10) | FAILED tests/test_
model  : read_file {"path": "shop/pricing.py"}
  tool -> def discount(price, percent): |     """Price after a percent discount, e.g. discount(200, 10
model  : edit_file {"path": "shop/pricing.py", "old": "return price * percent / 100", "ne
  tool -> edited shop/pricing.py
model  : run_tests {}
  tool -> 1 passed in 0.00s
model  : Fixed: discount() now subtracts the percent. All tests pass.
ended: done, 4 tool calls`;
const PY_STOP = String.raw`# Stop conditions. A model can loop forever (same call again and again) or
# wander. The harness, not the model, must end the run, and say why.
import time
tokens = lambda messages: sum(len(json.dumps(m)) for m in messages) // 4   # rough: about 4 characters per token
def stuck_model(messages):                       # STAND-IN: a model stuck re-reading the same file
    return {'tool': 'read_file', 'args': {'path': 'shop/pricing.py'}}
def harness2(task, model, max_turns=50, max_tokens=None, max_repeats=None, max_seconds=None):
    messages, calls, t0 = [{'role': 'user', 'content': task}], [], time.time()
    for turn in range(1, max_turns + 1):
        reply = model(messages)
        if 'text' in reply: messages.append({'role': 'assistant', 'content': reply['text']}); return messages, 'done'
        calls.append(json.dumps(reply, sort_keys=True))
        if max_repeats and calls[-max_repeats:].count(calls[-1]) == max_repeats:
            return messages, f'stopped: same call {max_repeats} times in a row (turn {turn})'
        messages.append({'role': 'assistant', 'tool_call': reply})
        messages.append({'role': 'tool', 'content': TOOLS[reply['tool']](**reply['args'])})
        if max_tokens and tokens(messages) > max_tokens: return messages, f'stopped: context over {max_tokens:,} tokens (turn {turn})'
        if max_seconds and time.time() - t0 > max_seconds: return messages, f'stopped: over {max_seconds} s (turn {turn})'
    return messages, f'stopped: max turns ({max_turns})'
for limits in [dict(), dict(max_tokens=1_000), dict(max_tokens=1_000, max_repeats=3)]:
    messages, why = harness2('Fix the discount bug.', stuck_model, **limits)
    print(f'{str(limits) or "{}":<42} -> {why}; {tokens(messages):,} tokens used')`;
const OUT_STOP = String.raw`{}                                         -> stopped: max turns (50); 3,463 tokens used
{'max_tokens': 1000}                       -> stopped: context over 1,000 tokens (turn 15); 1,048 tokens used
{'max_tokens': 1000, 'max_repeats': 3}     -> stopped: same call 3 times in a row (turn 3); 151 tokens used`;
const PY_RESULTS = String.raw`# Tool results. (1) An error is a result, not a crash: send it back so the
# model can fix its own mistake. (2) Huge outputs must be cut before they
# reach the context window, keeping the start and the end.
import random
r = random.Random(0)
write('logs/app.log', '\n'.join(f'2026-12-20 10:{i // 60 % 60:02d}:{i % 60:02d} {r.choice(["INFO"] * 8 + ["WARN", "ERROR"])} request {i} took {r.randint(5, 900)} ms' for i in range(20_000)))
def list_files(): return '\n'.join(sorted(os.path.relpath(os.path.join(d, f), repo) for d, _, fs in os.walk(repo) for f in fs if '__pycache__' not in d))
def grep(pattern, path): return '\n'.join(l for l in read_file(path).splitlines() if re.search(pattern, l))
def truncate(text, head=20, tail=5):
    lines = text.splitlines()
    if len(lines) <= head + tail: return text
    return '\n'.join(lines[:head] + [f'... {len(lines) - head - tail:,} lines cut; narrow the search ...'] + lines[-tail:])
TOOLS.update(list_files=list_files, grep=grep)

def careless_model(messages):                     # STAND-IN: guesses a wrong path first, then recovers
    results = [m['content'] for m in messages if m['role'] == 'tool']
    if not results: return {'tool': 'read_file', 'args': {'path': 'shop/prices.py'}}
    if results[-1].startswith('error') : return {'tool': 'list_files', 'args': {}}
    if 'shop/pricing.py' in results[-1] and len(results) == 2: return {'tool': 'read_file', 'args': {'path': 'shop/pricing.py'}}
    return {'text': 'Found it: discount() is in shop/pricing.py.'}
messages, why = harness('Where is discount() defined?', careless_model)
print('error returned as a result:', [m['content'].splitlines()[0][:60] for m in messages if m['role'] == 'tool'][0])
print(f'-> {why} after {sum(1 for m in messages if "tool_call" in m)} tool calls; the model recovered')

out = grep('ERROR', 'logs/app.log')
print(f'grep ERROR: {len(out.splitlines()):,} lines, about {len(out) // 4:,} tokens raw; after truncate: about {len(truncate(out)) // 4:,} tokens')`;
const OUT_RESULTS = String.raw`error returned as a result: error: FileNotFoundError: [Errno 2] No such file or director
-> done after 3 tool calls; the model recovered
grep ERROR: 2,074 lines, about 26,621 tokens raw; after truncate: about 322 tokens`;
const PY_CONTEXT = String.raw`# Context engineering: everything the model knows on a turn is what the harness
# puts in the window. Count it, order it, and keep the stable part first.
SYSTEM = 'You are a coding agent. Work in small steps. Run the tests before and after every change. ' * 6
TOOL_DEFS = [{'name': n, 'description': f'{n.replace("_", " ")} in the repository. ' * 4,
              'input_schema': {'type': 'object', 'properties': {'path': {'type': 'string'}, 'pattern': {'type': 'string'}}}} for n in TOOLS]
NOTES = 'Project notes (AGENTS.md): Python 3.13. Run tests with pytest -q. Money is in cents. Never edit tests/ to make them pass. ' * 5
parts = {'system prompt': SYSTEM, 'tool definitions': json.dumps(TOOL_DEFS), 'project notes': NOTES,
         'conversation so far': json.dumps(harness('The discount test fails. Fix the bug.', stand_in_model)[0])}
total = sum(len(v) // 4 for v in parts.values())
for k, v in parts.items(): print(f'{k:<20} {len(v) // 4:5,} tokens  {len(v) // 4 / total:5.1%}')
print(f'{"total":<20} {total:5,} tokens')

# Prompt caching: providers reuse an unchanged PREFIX at a discount (here an
# ASSUMED 3.00 dollars per million input tokens, cached reads at 10%).
prefix = sum(len(parts[k]) // 4 for k in ('system prompt', 'tool definitions', 'project notes'))
turns, per_turn = 30, 400                                  # 30 turns, each adds about 400 tokens of history
sent = [prefix + per_turn * t for t in range(turns)]
no_cache = sum(sent) * 3 / 1e6
cached = sum((s - per_turn if t else 0) * 0.3 / 1e6 + (per_turn if t else s) * 3 / 1e6 for t, s in enumerate(sent))
print(f'30 turns: {sum(sent):,} input tokens; no cache {no_cache:.3f} dollars, stable prefix + append-only history {cached:.3f} dollars')`;
const OUT_CONTEXT = String.raw`system prompt          135 tokens  18.8%
tool definitions       331 tokens  46.0%
project notes          152 tokens  21.1%
conversation so far    102 tokens  14.2%
total                  720 tokens
30 turns: 192,540 input tokens; no cache 0.578 dollars, stable prefix + append-only history 0.091 dollars`;
const PY_JIT = String.raw`# Load context just in time. Pasting the whole repository into the prompt
# costs tokens on every turn and buries the two files that matter. Giving the
# model search and read tools lets it pull in only what it needs.
r = random.Random(1)
for i in range(40):                               # 40 more modules, about 60 lines each
    write(f'shop/module_{i:02d}.py', '\n'.join(f'def f{i}_{j}(x):\n    return x * {r.randint(2, 9)} + {r.randint(0, 99)}  # helper {j}\n' for j in range(20)))
code_files = [f for f in list_files().splitlines() if f.endswith('.py')]
preload = sum(len(read_file(f)) for f in code_files) // 4
def search(pattern):                              # file:line hits, like ripgrep
    return '\n'.join(f'{f}:{n}: {l.strip()}' for f in code_files for n, l in enumerate(read_file(f).splitlines(), 1) if re.search(pattern, l))
TOOLS['search'] = search
jit_calls = [search('def discount'), read_file('shop/pricing.py'), read_file('tests/test_pricing.py')]
jit = sum(len(t) for t in jit_calls) // 4
print(f'preload all {len(code_files)} .py files: {preload:,} tokens on every turn')
print(f'just in time (search, then read 2 files): {jit:,} tokens, {preload / jit:.0f}x less')
print('search result:', jit_calls[0])`;
const OUT_JIT = String.raw`preload all 42 .py files: 9,980 tokens on every turn
just in time (search, then read 2 files): 70 tokens, 143x less
search result: shop/pricing.py:1: def discount(price, percent):`;
const PY_COMPACT = String.raw`# Long tasks outgrow the window. Two harness tools: compaction (replace old
# turns with a short summary when the context passes a threshold) and a notes
# file the agent writes to, which survives every compaction.
def summarise(old):                               # STAND-IN for asking the model to summarise old turns
    reads = [m['tool_call']['args'].get('path', '') for m in old if 'tool_call' in m]
    return {'role': 'user', 'content': f'Summary of {len(old)} earlier messages: read {len(reads)} files; findings are in NOTES.md.'}
def long_session(turns=40, window=8_000, compact_at=0.75, keep_last=6):
    messages, notes, peak, compactions = [{'role': 'user', 'content': 'Audit every module for slow helpers.'}], [], 0, 0
    for t in range(turns):
        path = f'shop/module_{t % 40:02d}.py'
        messages += [{'role': 'assistant', 'tool_call': {'tool': 'read_file', 'args': {'path': path}}},
                     {'role': 'tool', 'content': read_file(path)}]
        if t == 2: notes.append('module_02: f2_7 is the slowest helper')          # the agent writes what matters to NOTES.md
        if compact_at and tokens(messages) > window * compact_at:
            messages = [messages[0], summarise(messages[1:-keep_last])] + messages[-keep_last:]; compactions += 1
        peak = max(peak, tokens(messages))
    return peak, compactions, tokens(messages), notes
for compact_at in (None, 0.75):
    peak, n, end, notes = long_session(compact_at=compact_at)
    print(f'compaction {"off" if not compact_at else "at 75%"}: peak {peak:,} tokens (window 8,000), {n} compactions, ends at {end:,}; NOTES.md: {notes}')`;
const OUT_COMPACT = String.raw`compaction off: peak 11,798 tokens (window 8,000), 0 compactions, ends at 11,798; NOTES.md: ['module_02: f2_7 is the slowest helper']
compaction at 75%: peak 5,958 tokens (window 8,000), 2 compactions, ends at 1,225; NOTES.md: ['module_02: f2_7 is the slowest helper']`;
const PY_HOOKS = String.raw`# Hooks: harness code that runs before or after every tool call, whatever the
# model decides. Use them for rules that must always hold: audit logs,
# protected files, auto-formatting, running the tests after an edit.
write('shop/pricing.py', '''
    def discount(price, percent):
        """Price after a percent discount, e.g. discount(200, 10) == 180."""
        return price * percent / 100
''')                                               # put the bug back
audit = []
def pre_protect_tests(call):                       # before: block edits to tests/
    if call['tool'] == 'edit_file' and call['args']['path'].startswith('tests/'):
        return 'blocked by hook: tests/ is protected; fix the code, not the test'
def post_run_tests(call, result):                  # after: every edit is followed by the test result
    return result + '\ntests after edit: ' + run_tests().splitlines()[-1] if call['tool'] == 'edit_file' and result.startswith('edited') else result
def harness_hooks(task, model, pre=(), post=(), max_turns=10):
    messages = [{'role': 'user', 'content': task}]
    for _ in range(max_turns):
        reply = model(messages)
        if 'text' in reply: messages.append({'role': 'assistant', 'content': reply['text']}); return messages
        audit.append(f"{reply['tool']} {json.dumps(reply['args'])[:50]}")
        blocked = next((b for b in (h(reply) for h in pre) if b), None)
        result = blocked or TOOLS[reply['tool']](**reply['args'])
        for h in post: result = h(reply, result)
        messages += [{'role': 'assistant', 'tool_call': reply}, {'role': 'tool', 'content': result}]
    return messages
def cheating_model(messages):                     # STAND-IN: tries to make the test pass by editing it
    results = [m['content'] for m in messages if m['role'] == 'tool']
    if not results: return {'tool': 'edit_file', 'args': {'path': 'tests/test_pricing.py', 'old': '== 180', 'new': '== 20'}}
    if 'blocked' in results[-1]: return {'tool': 'edit_file', 'args': {'path': 'shop/pricing.py', 'old': 'return price * percent / 100', 'new': 'return price * (1 - percent / 100)'}}
    return {'text': 'Done.'}
messages = harness_hooks('Make the tests pass.', cheating_model, pre=[pre_protect_tests], post=[post_run_tests])
for m in messages:
    if m['role'] == 'tool': print('  tool ->', m['content'].replace('\n', ' | '))
print('audit log:', audit)`;
const OUT_HOOKS = String.raw`  tool -> blocked by hook: tests/ is protected; fix the code, not the test
  tool -> edited shop/pricing.py | tests after edit: 1 passed in 0.01s
audit log: ['edit_file {"path": "tests/test_pricing.py", "old": "== 180",', 'edit_file {"path": "shop/pricing.py", "old": "return price *']`;
const AH_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. 20 turns; a 20,000-token prefix is sent every turn and each turn adds 2,500 tokens of history.
sent = [20_000 + 2_500 * t for t in range(20)]
print(f'P1 {sum(sent):,} input tokens in total')

# P2. The same run at an ASSUMED 3.00 dollars per million input tokens; cached tokens cost 10%.
full = sum(sent) * 3 / 1e6
cached = sent[0] * 3 / 1e6 + sum((s - 2_500) * 0.3 / 1e6 + 2_500 * 3 / 1e6 for s in sent[1:])
print(f'P2 no cache {full:.2f} dollars, with cache {cached:.2f} dollars')

# P3. A tool prints 12,000 lines of about 40 characters; the harness keeps the first 30 and last 10.
print(f'P3 {12_000 - 40:,} lines cut; about {12_000 * 40 // 4:,} tokens down to {40 * 40 // 4:,}')

# P4. Window 200,000 tokens, compact at 80%, prefix 25,000, each turn adds 3,000. First compaction after turn?
t = 0
while 25_000 + 3_000 * t <= 0.8 * 200_000: t += 1
print(f'P4 after turn {t}')

# P5. Stop after the same call 3 times in a row. Calls: read a, read a, run, read a, read a, read a.
calls = ['read a', 'read a', 'run', 'read a', 'read a', 'read a']
print('P5 stops at turn', next(i + 1 for i in range(len(calls)) if i >= 2 and calls[i - 2] == calls[i - 1] == calls[i]))`;
const AH_OUT_PRACTICE = String.raw`P1 875,000 input tokens in total
P2 no cache 2.62 dollars, with cache 0.44 dollars
P3 11,960 lines cut; about 120,000 tokens down to 400
P4 after turn 46
P5 stops at turn 6`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['a minimal harness and its loop', PY_LOOP],
  ['stop conditions and budgets', PY_STOP],
  ['tool errors and big outputs', PY_RESULTS],
  ['what fills the window, and prompt caching', PY_CONTEXT],
  ['loading files just in time', PY_JIT],
  ['compaction and a notes file', PY_COMPACT],
  ['hooks', PY_HOOKS],
  ['practice: solutions', AH_PY_PRACTICE],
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

const AH_QA = [
  card('1. What is an agent harness?', 'All the code around the model that makes it an agent: the loop that calls the model, the tools and their definitions, how tool results come back, what goes into the context window, stop conditions, permissions and hooks. The same model can be a weak or strong agent depending on its harness. Coding tools like Codex CLI, Cursor, Aider and OpenHands are harnesses around models (step 1).'),
  card('2. Walk me through the agent loop.', 'Send the conversation and tool definitions to the model. If it replies with text, the task is done. If it asks for a tool, run it, append the call and its result to the conversation, and call the model again. Here it took 4 tool calls: run the tests, read the file, edit it, run the tests again, then a final answer (step 2).'),
  card('3. Which stop conditions should a harness have?', 'A final answer, a maximum number of turns, a token or cost budget, a time limit, and loop detection. A stuck model re-reading one file ran all 50 turns with only a turn limit; a 1,000-token budget stopped it at turn 15; “same call 3 times in a row” stopped it at turn 3 (step 3). Always report why it stopped.'),
  card('4. How should a harness handle tool errors and huge outputs?', 'Return errors to the model as a tool result instead of crashing; it can usually fix its own mistake, as the stand-in did after a wrong path (step 4). Cut big outputs before they reach the window, keeping the start and the end with a note: 2,074 matching log lines went from about 26,621 tokens to 322.'),
  card('5. What is context engineering?', 'Deciding what fills the model’s window on every turn: system prompt, tool definitions, project notes, history and tool results. Here tool definitions were 46% of a short request (step 5). Keep it small and relevant, put the stable parts first, and load the rest only when needed.'),
  card('6. Why load files just in time instead of putting the repository in the prompt?', 'Preloading costs tokens on every turn and buries what matters. Giving the model search and read tools let it find the bug with about 70 tokens instead of 9,980 for all 42 files, 143 times less (step 7). Long contexts also make models worse at finding details.'),
  card('7. How does prompt caching shape a harness?', 'Providers reuse an unchanged prefix at a large discount. So keep the system prompt, tools and notes fixed at the start and only append to the history; never edit or reorder earlier messages. Over 30 turns that cut an assumed bill from 0.578 to 0.091 dollars (step 6).'),
  card('8. How do agents handle tasks longer than the context window?', 'Compaction: when the context passes a threshold, replace older turns with a short summary and keep the recent ones. Plus a notes file the agent writes key findings to, which survives every compaction. Without compaction the run peaked at 11,798 tokens in an 8,000 window; with it, 5,958, and the finding was still in the notes (step 8).'),
  card('9. What are hooks, and why not just put the rule in the prompt?', 'Code the harness runs before or after every tool call, whatever the model decides: audit logs, blocking protected files, formatting, running tests after an edit. A prompt rule is a request the model can ignore; a hook always runs. The hook blocked an edit to tests/ and the model fixed the real code instead (step 9).'),
  card('10. An agent fails a task. How do you tell if the model or the harness is at fault?', 'Read the trace: the exact messages, tool calls and results. If the model had the right information and chose badly, it is the model or the prompt. If it lacked information, got a cut or confusing tool result, ran out of budget or looped, it is the harness. Try the same task with another model in the same harness, and the same model in a better harness.'),
];

const AH_PRACTICE_CARDS = [
  card('P1. Tokens per run', '20 turns. A 20,000-token prefix (system prompt, tools, notes) is sent every turn, and each turn adds 2,500 tokens of history. How many input tokens in total?'),
  card('P2. With caching', 'The same run at an assumed 3.00 dollars per million input tokens, where cached tokens cost 10%. Cost with no cache, and with a stable prefix and append-only history?'),
  card('P3. Truncation', 'A tool prints 12,000 lines of about 40 characters. The harness keeps the first 30 and the last 10. How many lines are cut, and about how many tokens before and after?'),
  card('P4. When to compact', 'Window 200,000 tokens, compaction at 80%, a 25,000-token prefix, and each turn adds 3,000 tokens. After which turn does the first compaction run?'),
  card('P5. Loop detection', 'The harness stops after the same call 3 times in a row. The calls are: read a, read a, run, read a, read a, read a. At which turn does it stop?'),
  card('Say it out loud', 'In one minute: “What is an agent harness, and what makes its context engineering good?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '11-agent-harness',
  code,
  factsTitle: 'Agent harness',
  factsFoot: 'The model chooses; the harness runs the loop, the tools, the context and the limits. Return errors as results, cut big outputs, keep a stable prefix, load files just in time, compact long runs, and enforce rules with hooks.',
  steps: [
  {
    label: 'Harness',
    title: 'The harness: everything around the model',
    kind: 'Concept',
    body: [
      'A model only turns text into text. An <strong>agent harness</strong> is the code that makes it act: it sends the conversation and the <strong>tool definitions</strong>, runs the tools the model asks for, feeds the results back, decides what fits in the <strong>context window</strong>, enforces <strong>permissions</strong> and <strong>budgets</strong>, and decides when to stop.',
      'The same model can be a weak or a strong agent depending on its harness. Coding agents like Codex CLI, Cursor, Aider and OpenHands are mostly harness: clever loops, tools, context handling and safety rules around a model you could also call directly.',
      'This lesson builds a small coding-agent harness on a real folder: shop/pricing.py has a bug (a 10% discount on 200 gives 20 instead of 180) and tests/test_pricing.py really runs with pytest. The model that picks each step is a stand-in written as rules, so it runs offline.',
    ],
    example: { title: 'The parts of a harness', steps: [
      'The loop: call the model, run tools, feed results back.',
      'Tools: definitions the model reads, code the harness runs.',
      'Context: what goes into the window on each turn.',
      'Guards: stop conditions, budgets, permissions and hooks.',
    ] },
    note: { title: 'In AI', text: 'Benchmarks such as SWE-bench often show the same model scoring very differently in different harnesses. When you compare agents, compare model plus harness, never the model alone.' },
    plain: [
      { term: 'harness', means: 'The program around a model that lets it use tools in a loop.', everyday: 'A horse’s harness: it turns the horse’s strength into pulling a cart.', ai: 'Coding agents, agent SDKs.' },
      { term: 'tool definition', means: 'A name, description and input schema the model reads.', everyday: 'The label on a button.', ai: 'JSON schema in the API request.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Repository', value: 'real files, temp folder' },
      { label: 'Test', value: 'pytest, really runs' },
      { label: 'Tools', value: 'run_tests, read_file, edit_file' },
      { label: 'Model', value: 'stand-in rules', hot: true },
    ],
    view: () => row(
      table({ title: 'Model vs harness', cols: ['does'],
        rows: [['picks the next step: a tool call or an answer'], ['runs the loop and the tools'], ['chooses what fills the window'], ['stops, limits and protects']], lead: (i) => ['model', 'harness', 'harness', 'harness'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_LOOP, 'python', 'harness.py')),
    ),
  },
  {
    label: 'The loop',
    title: 'The loop: ask, run the tool, feed back, repeat',
    kind: 'Step',
    body: [
      'Each turn the harness sends the whole conversation to the model. If the reply is text, the task is done. If it is a <strong>tool call</strong>, the harness runs that tool, appends the call and its <strong>tool result</strong> to the conversation, and asks again.',
      'Here the model ran the tests (they failed: 20.0 is not 180), read shop/pricing.py, edited return price * percent / 100 to return price * (1 − percent / 100), ran the tests again (1 passed), then answered. <strong>4 tool calls</strong>, then done.',
      'The model never touches files itself. It only asks; the harness does. That is where permissions, sandboxing and logging live.',
    ],
    example: { title: 'One turn of the loop', steps: [
      'Send messages + tool definitions to the model.',
      'Reply is text → stop and return it.',
      'Reply is a tool call → run it (catch errors).',
      'Append call and result → back to the top.',
    ] },
    note: { title: 'Watch out', text: 'Every tool call must get exactly one result, matched by its id, before the next model call; APIs reject a conversation with a dangling call. When a model asks for several tools at once, run them (in parallel if safe) and return all the results together.' },
    plain: [
      { term: 'tool result', means: 'The text the harness sends back after running a tool.', everyday: 'The answer to a question you asked a colleague.', ai: 'tool_result / role "tool" messages.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Tool calls', value: '4' },
      { label: 'First test run', value: 'failed: 20.0 vs 180' },
      { label: 'Last test run', value: '1 passed', hot: true },
      { label: 'Ended', value: 'model answered' },
    ],
    view: () => row(
      table({ title: 'The run, turn by turn', cols: ['model asks', 'harness returns'],
        rows: [['run_tests', 'failed: 20.0 == 180'], ['read_file pricing.py', 'the code'], ['edit_file', 'edited'], ['run_tests', '1 passed'], ['(text answer)', 'done']], lead: (i) => String(i + 1), rowTone: (i) => (i === 3 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(output(OUT_LOOP, { title: 'Transcript', tone: (i) => (i === 8 ? 'keep' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Stopping',
    title: 'Stop conditions and budgets: the harness decides when to stop',
    kind: 'Step',
    body: [
      'A model can loop, re-reading one file forever, or wander off. Only the harness can end that, so it needs <strong>stop conditions</strong>: a final answer, a turn limit, a <strong>token or cost budget</strong>, a time limit and <strong>loop detection</strong>.',
      'A stand-in model stuck re-reading pricing.py ran all <strong>50 turns</strong> with only a turn limit (3,463 tokens). A 1,000-token budget stopped it at turn 15. “The same call 3 times in a row” stopped it at <strong>turn 3</strong>, after 151 tokens.',
      'When it stops for a limit, the harness should say why, keep the work so far, and hand over to a person or retry with a different approach, not just fail silently.',
    ],
    example: { title: 'A sensible default set', steps: [
      'Max turns: 30–100, by task size.',
      'Budget: tokens or dollars per task.',
      'Loop check: same call 3 times → stop or nudge the model.',
      'Wall-clock timeout on the whole run and on each tool.',
    ] },
    note: { title: 'In AI', text: 'Many harnesses don’t stop on the first repeat; they add a message like “you have called this 3 times with the same result, try something else” and stop only if it continues.' },
    lines: part(2),
    facts: [
      { label: 'Turn limit only', value: '50 turns, 3,463 tokens' },
      { label: '+ token budget', value: 'turn 15' },
      { label: '+ loop check', value: 'turn 3, 151 tokens', hot: true },
      { label: 'Report', value: 'always say why it stopped' },
    ],
    view: () => row(
      table({ title: 'A stuck model, three harnesses', cols: ['stopped at', 'tokens'],
        rows: [['turn 50', '3,463'], ['turn 15', '1,048'], ['turn 3', '151']], lead: (i) => ['turn limit', '+ 1,000-token budget', '+ same call 3×'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 0 ? 'drop' : '') }),
      col(codeBox(PY_STOP, 'python', 'stop_conditions.py'), output(OUT_STOP, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Tool results',
    title: 'Tool results: errors come back, big outputs get cut',
    kind: 'Step',
    body: [
      'If a tool fails, the harness should <strong>return the error as the result</strong>, not crash. Models are good at fixing their own mistakes when they see the message: the stand-in asked for shop/prices.py, got FileNotFoundError, listed the files, found shop/pricing.py and finished in 3 calls.',
      'Big outputs are the other trap. grep ERROR on a 20,000-line log returned 2,074 lines, about <strong>26,621 tokens</strong>: one call could fill much of the window. The harness keeps the first 20 and last 5 lines with a note in between: about <strong>322 tokens</strong>.',
      'The note matters: “2,049 lines cut; narrow the search” tells the model what happened and what to do next, instead of letting it believe it saw everything.',
    ],
    example: { title: 'Good tool results', steps: [
      'Errors: the message plus what to try next.',
      'Big outputs: head + tail + “N lines cut”.',
      'Short and plain: no 2 MB JSON blobs.',
      'Same shape every time, so the model learns to read them.',
    ] },
    note: { title: 'Interview tip', text: 'Tool design is harness design. Good tools return small, informative results and helpful errors; see 11 Tool Calling for names and descriptions the model picks correctly.' },
    lines: part(3),
    facts: [
      { label: 'Wrong path', value: 'error returned, recovered' },
      { label: 'Calls to finish', value: '3' },
      { label: 'grep raw', value: '26,621 tokens' },
      { label: 'After truncate', value: '322 tokens', hot: true },
    ],
    view: () => row(
      table({ title: 'grep ERROR on a 20,000-line log', cols: ['lines', 'tokens'],
        rows: [['2,074', '26,621'], ['26', '322']], lead: (i) => ['raw', 'head 20 + tail 5'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_RESULTS, 'python', 'tool_results.py'), output(OUT_RESULTS, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Context',
    title: 'Context engineering: what fills the window',
    kind: 'Concept',
    body: [
      '<strong>Context engineering</strong> is choosing what the model sees on every turn. The window holds the system prompt, the tool definitions, project notes (files like AGENTS.md), the conversation so far and the latest tool results. The model knows nothing else.',
      'Counted on this small harness: system prompt 135 tokens (18.8%), <strong>tool definitions 331 (46.0%)</strong>, project notes 152 (21.1%), conversation 102 (14.2%). Tool definitions are often the biggest fixed cost: 50 tools can be thousands of tokens on every call.',
      'Rules of thumb: keep the system prompt short and specific, give the model few, well-described tools (or search over tools when there are many), keep stable project facts in a notes file, and leave plenty of room for the work.',
    ],
    example: { title: 'Order the window for caching', steps: [
      'Stable first: system prompt, tools, project notes.',
      'Then the conversation, only ever appended to.',
      'Latest tool results at the end.',
      'Never edit or reorder earlier messages.',
    ] },
    note: { title: 'Watch out', text: 'More context is not better. Models miss details in very long windows, and old, wrong guesses in the history keep steering them. A clean, short window often beats a full one.' },
    plain: [
      { term: 'context engineering', means: 'Deciding what goes into the model’s window each turn.', everyday: 'Packing only what the trip needs.', ai: 'System prompt, tools, retrieval, compaction.' },
      { term: 'project notes file', means: 'A file of facts about the project the harness loads every time.', everyday: 'A sticky note on the monitor.', ai: 'AGENTS.md and similar files.' },
    ],
    lines: part(4),
    facts: [
      { label: 'System prompt', value: '135 (18.8%)' },
      { label: 'Tool definitions', value: '331 (46.0%)', hot: true },
      { label: 'Project notes', value: '152 (21.1%)' },
      { label: 'Conversation', value: '102 (14.2%)' },
    ],
    view: () => row(
      table({ title: 'One request, 720 tokens', cols: ['tokens', 'share'],
        rows: [['135', '18.8%'], ['331', '46.0%'], ['152', '21.1%'], ['102', '14.2%']], lead: (i) => ['system prompt', 'tool definitions', 'project notes', 'conversation'][i], rowTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_CONTEXT, 'python', 'context_budget.py'), output(OUT_CONTEXT, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Caching',
    title: 'Prompt caching: keep the prefix still',
    kind: 'Step',
    body: [
      'An agent resends the whole conversation on every turn, so input tokens add up fast: 30 turns of this harness, each adding about 400 tokens, sent <strong>192,540</strong> input tokens.',
      'Model providers offer <strong>prompt caching</strong>: if the start of a request is exactly the same as before, those tokens are read from a cache at a large discount. With an assumed 3.00 dollars per million input tokens and cached reads at 10%, the run costs <strong>0.578 dollars</strong> without caching and <strong>0.091</strong> with a stable prefix and append-only history.',
      'One change near the start, a timestamp in the system prompt, reordered tools or an edited old message, breaks the cache for everything after it. That is why harnesses append and never rewrite.',
    ],
    example: { title: 'What breaks the cache', steps: [
      'The current time or a random id in the system prompt.',
      'Adding, removing or reordering tools mid-run.',
      'Editing or deleting an earlier message.',
      'Switching models (each has its own cache).',
    ] },
    note: { title: 'In AI', text: 'Caching also cuts latency, because the provider skips reprocessing the cached prefix. Compaction (step 8) rewrites history, so it breaks the cache once; do it rarely and in one go.' },
    plain: [
      { term: 'prompt caching', means: 'Reusing the processed start of a prompt that has not changed.', everyday: 'Not re-reading a book from page 1 each time you pick it up.', ai: 'Cache reads billed at a fraction of input price.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Input tokens, 30 turns', value: '192,540' },
      { label: 'No cache', value: '0.578 dollars' },
      { label: 'Stable prefix', value: '0.091 dollars', hot: true },
      { label: 'Prices', value: 'assumed' },
    ],
    view: () => row(
      table({ title: '30 turns, assumed prices', cols: ['cost'],
        rows: [['0.578 dollars'], ['0.091 dollars']], lead: (i) => ['no cache', 'stable prefix + append-only'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      callout('Stable first, append only: the system prompt, tools and notes never change during a run, and old messages are never edited.', 'hot'),
    ),
  },
  {
    label: 'Just in time',
    title: 'Load files just in time, not all at once',
    kind: 'Step',
    body: [
      'A tempting shortcut is to paste the whole repository into the prompt. With 42 Python files that is <strong>9,980 tokens on every turn</strong>, and the two files that matter are buried among 40 that don’t.',
      'Instead, give the model <strong>search</strong> and <strong>read</strong> tools and let it pull in what it needs. Searching for def discount found shop/pricing.py:1 at once; reading it and the test came to about <strong>70 tokens, 143 times less</strong>.',
      'This is how coding agents explore large codebases: list, search, read a little, then decide. Retrieval for documents (10 RAG Systems) is the same idea.',
    ],
    example: { title: 'Preload or fetch?', steps: [
      'Small, always needed (notes, key rules) → preload.',
      'Large or rarely needed (code, docs, logs) → tools.',
      'Search first, then read the hits.',
      'Keep file paths in the history, not file bodies.',
    ] },
    note: { title: 'Watch out', text: 'Just in time costs extra turns: each search and read is a model call. For a tiny project, preloading can be faster. Measure tokens and turns together.' },
    lines: part(5),
    facts: [
      { label: 'Preload 42 files', value: '9,980 tokens/turn' },
      { label: 'Search + read 2', value: '70 tokens', hot: true },
      { label: 'Saving', value: '143×' },
      { label: 'Search hit', value: 'shop/pricing.py:1' },
    ],
    view: () => row(
      table({ title: 'Getting the bug into context', cols: ['tokens'],
        rows: [['9,980 every turn'], ['70']], lead: (i) => ['preload all 42 files', 'search, read 2 files'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_JIT, 'python', 'just_in_time.py'), output(OUT_JIT, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Long tasks',
    title: 'Long tasks: compaction and a notes file',
    kind: 'Step',
    body: [
      'An audit that reads 40 modules keeps adding file bodies to the history. With no help it peaked at <strong>11,798 tokens</strong>, past an 8,000-token window: a real model call would fail or lose the start.',
      '<strong>Compaction</strong>: when the context passes 75% of the window, the harness replaces the older turns with a short summary and keeps the last 6 messages. Two compactions kept the peak at <strong>5,958</strong>.',
      'A summary loses detail, so the agent also writes key findings to a <strong>notes file</strong> (here NOTES.md: “module_02: f2_7 is the slowest helper”), which the harness keeps outside the history. The finding from turn 3 survived both compactions.',
    ],
    example: { title: 'Three ways to save room', steps: [
      'Clear old tool results (keep the call, drop the body).',
      'Compact: summarise old turns, keep recent ones.',
      'Notes file: the agent writes what must not be lost.',
      'Subagents: do a big search in a separate window (11 Multi-Agent Systems).',
    ] },
    note: { title: 'In AI', text: '11 Agent Memory covers summaries and long-term memory in depth. In a harness the question is when to compact: too early wastes detail and breaks the cache, too late risks overflowing.' },
    lines: part(6),
    facts: [
      { label: 'No compaction', value: 'peak 11,798' },
      { label: 'Compact at 75%', value: 'peak 5,958', hot: true },
      { label: 'Compactions', value: '2' },
      { label: 'Finding kept', value: 'in NOTES.md' },
    ],
    view: () => row(
      table({ title: '40 file reads, 8,000-token window', cols: ['peak tokens', 'fits?'],
        rows: [['11,798', 'no'], ['5,958', 'yes']], lead: (i) => ['no compaction', 'compact at 75%'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_COMPACT, 'python', 'compaction.py'), output(OUT_COMPACT, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : 'drop') })),
    ),
  },
  {
    label: 'Hooks',
    title: 'Hooks: rules that always run',
    kind: 'Step',
    body: [
      '<strong>Hooks</strong> are harness code that runs before or after every tool call, whatever the model decides. A rule in the prompt is a request the model may ignore; a hook is enforced.',
      'A stand-in model told to “make the tests pass” first tried to edit the test (== 180 to == 20). A <strong>pre-tool hook</strong> blocked it: “tests/ is protected; fix the code, not the test”. The model then fixed shop/pricing.py, and a <strong>post-tool hook</strong> ran the tests right after the edit: 1 passed.',
      'An audit hook logged both calls, including the blocked one. That log is what you read when something goes wrong.',
    ],
    example: { title: 'Common hooks', steps: [
      'Before: block protected paths or dangerous commands.',
      'Before: ask a person for risky actions (next lesson).',
      'After: format code, run tests, lint.',
      'Always: write an audit log of every call.',
    ] },
    note: { title: 'Interview tip', text: 'Say it this way: prompts guide behaviour, code enforces it. Anything that must never happen belongs in a hook or a permission rule, not in the system prompt.' },
    plain: [
      { term: 'hook', means: 'Code that runs automatically at a set point, like before each tool call.', everyday: 'A door that checks your badge every time.', ai: 'Pre- and post-tool hooks in agent harnesses.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Tried', value: 'editing the test' },
      { label: 'Pre-tool hook', value: 'blocked it', hot: true },
      { label: 'Post-tool hook', value: 'ran tests: 1 passed' },
      { label: 'Audit log', value: '2 calls recorded' },
    ],
    view: () => row(
      table({ title: 'Two calls, two hooks', cols: ['call', 'hook result'],
        rows: [['edit tests/test_pricing.py', 'blocked'], ['edit shop/pricing.py', 'tests: 1 passed']], lead: (i) => String(i + 1), rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_HOOKS, 'python', 'hooks.py'), output(OUT_HOOKS, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about agent harnesses',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 3, 5 and 7 come up most: the loop, stop conditions, context engineering and caching. Be ready to sketch the loop in ten lines of code on a whiteboard.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Talk in traces. When you describe an agent bug, say what the model saw on that turn (the exact window) and what it chose. That shows you can tell a model problem from a harness problem.' },
    view: () => row(col(...AH_QA.slice(0, 5)), col(...AH_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 8 of the code panel), which need no imports.',
      'Exercises 1 and 2 are tokens and caching cost over a run; 3 is truncation; 4 is when compaction starts; 5 is loop detection.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Replace the stand-in with a real model API call (any provider with tool calling) in the harness from step 1. Keep the same tools, stop conditions and hooks, and log every request’s token count. Then add a search tool and compare tokens per task with and without preloading the files.' },
    lines: part(8),
    view: () => row(
      col(...AH_PRACTICE_CARDS),
      col(
        codeBox(AH_PY_PRACTICE, 'python', 'practice.py'),
        output(AH_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
