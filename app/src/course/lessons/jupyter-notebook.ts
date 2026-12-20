// 03 · Jupyter Notebook: cells (code and markdown), the kernel and its memory,
// run order and the out-of-order bug, Restart & Run All, Out vs print, magics,
// shell commands, rich display, the .ipynb file as JSON, moving code to .py,
// and where AI people use notebooks.
//
// Drawn as flat 2D diagrams: the notebook page itself (In [n] / Out[n] labels,
// rendered markdown, kernel status), the kernel's memory as a table, and the
// file on disk. Every In/Out number and output below came from a real
// ipykernel 6.25 (IPython 8.15) driven by jupyter_client 8.3; the .ipynb file
// was written by nbformat 5.11 (run, not typed). Only %pip was not run.
// Added for interview readiness: which Python the kernel runs (%pip vs !pip,
// ipykernel install), running notebooks as jobs (nbconvert --execute,
// papermill parameters, clearing outputs), 10 interview questions and 5
// practice exercises. Those cells ran on ipykernel 7.4 with Python 3.13, and
// the terminal lines with nbconvert 7.18 and papermill 2.7. Added in December
// 2026 after a gap check: a debugging and display step (%xmode, %debug,
// display, %env, %%writefile, %run, %matplotlib inline) and 2 more questions.

import { highlightLine } from '../../app/highlight';
import { esc } from '../../engine/measure';
import { span } from '../lines';
import type { Lesson } from '../types';
import { arrow, callout, code as codeBox, col, graph, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- notebook helper
// A Jupyter page drawn flat: a top bar (file name, kernel, status), then cells.
// Code cells get the classic "In [n]:" prompt; results get "Out[n]:"; printed
// text (a stream) has no prompt; markdown cells show rendered text.

type NbOut =
  | { out: number; text: string }        // execute_result: shown with Out[n]
  | { out: number; html: string }        // execute_result drawn as HTML (a DataFrame)
  | { stream: string; tone?: Tone };     // print() / magic output: no prompt

type NbCell =
  | { md: string; raw?: boolean; tone?: Tone }
  | { code: string; n?: number | '*' | null; outs?: NbOut[]; tone?: Tone; tag?: string };

const MONO = 'ui-monospace, "SF Mono", Menlo, monospace';
const prompt = (w: number) => `flex:none;width:${w}px;text-align:right;font:12px/1.55 ${MONO};padding-top:6px`;
/** Left bar of a cell: blue = selected (look here), amber = suspicious, faded = not run. */
const bar = (tone?: Tone) =>
  tone === 'hot' ? 'border-left:3px solid var(--brand);background:var(--brand-soft);'
    : tone === 'a' ? 'border-left:3px solid var(--amber);background:color-mix(in srgb, var(--amber) 12%, transparent);'
      : tone === 'keep' ? 'border-left:3px solid var(--keep);background:color-mix(in srgb, var(--keep) 10%, transparent);'
        : tone === 'drop' ? 'border-left:3px solid transparent;opacity:.5;'
          : 'border-left:3px solid transparent;';

function nbCell(c: NbCell, pw = 58): string {
  const PROMPT = prompt(pw);
  const wrap = (inner: string) => `<div style="${bar(c.tone)}border-radius:6px;padding:4px 8px 4px 0">${inner}</div>`;
  if ('md' in c) {
    const body = c.raw
      ? `<pre style="margin:0;flex:1;padding:6px 10px;border-radius:6px;border:1px solid var(--line-2);background:var(--panel-2);font:12.5px/1.55 ${MONO};white-space:pre">${esc(c.md)}</pre>`
      : `<div style="flex:1;padding:2px 10px;color:var(--ink)">${c.md}</div>`;
    return wrap(`<div style="display:flex;gap:8px"><span style="${PROMPT}"></span>${body}</div>`);
  }
  const n = c.n === undefined || c.n === null ? ' ' : String(c.n);
  const src = c.code.split('\n').map((l) => highlightLine(l, 'python')).join('\n');
  const input = `<div style="display:flex;gap:8px;align-items:flex-start"><span style="${PROMPT};color:var(--brand)">In&nbsp;[${n}]:</span>
    <pre style="margin:0;flex:1;min-width:0;padding:6px 10px;border-radius:6px;background:var(--code-bg);color:var(--code-ink);font:12.5px/1.55 ${MONO};white-space:pre;overflow-x:auto">${src}</pre></div>`;
  const outs = (c.outs ?? []).map((o) => {
    const label = 'stream' in o ? '' : `Out[${o.out}]:`;
    const body = 'html' in o ? `<div style="flex:1;padding:4px 10px">${o.html}</div>`
      : `<pre style="margin:0;flex:1;min-width:0;overflow-x:auto;padding:4px 10px;font:12.5px/1.55 ${MONO};white-space:pre;color:${'stream' in o && o.tone === 'drop' ? 'var(--rose)' : 'var(--ink)'}">${esc('stream' in o ? o.stream : o.text)}</pre>`;
    return `<div style="display:flex;gap:8px;align-items:flex-start"><span style="${PROMPT};color:var(--rose)">${label}</span>${body}</div>`;
  }).join('');
  const tag = c.tag ? `<div style="margin:2px 0 0 ${pw + 8}px;font-size:11.5px;font-weight:600;color:${c.tone === 'a' ? 'var(--amber)' : 'var(--ink-3)'}">${c.tag}</div>` : '';
  return wrap(input + outs + tag);
}

function notebook(o: { file: string; cells: NbCell[]; status?: string; width?: number; caption?: string; /** Prompt column width (default 58). */ pw?: number }): string {
  const busy = o.status && o.status !== 'Idle';
  const top = `<div style="display:flex;align-items:center;gap:8px;padding:7px 12px;background:var(--panel-2);border-bottom:1px solid var(--line);font-size:12px;white-space:nowrap">
    <b style="font:700 12.5px ${MONO}">${esc(o.file)}</b><span style="flex:1"></span>
    <span style="color:var(--ink-3)">Python 3 (ipykernel)</span>
    <span style="font-weight:600;color:${busy ? 'var(--amber)' : 'var(--ink-2)'}">${busy ? '●' : '○'} ${esc(o.status ?? 'Idle')}</span></div>`;
  return `<figure style="margin:0;width:${o.width ?? 470}px;max-width:100%">
    <div style="border:1px solid var(--line-2);border-radius:12px;background:var(--panel);overflow:hidden">${top}
    <div style="display:flex;flex-direction:column;gap:6px;padding:10px 10px 12px">${o.cells.map((c) => nbCell(c, o.pw)).join('')}</div></div>
    ${o.caption ? `<p class="cap">${o.caption}</p>` : ''}</figure>`;
}

/** The kernel's memory: one row per name it holds. */
const memory = (rows: [string, string, string][], o: { sub?: string; tone?: (i: number) => Tone; caption?: string } = {}) =>
  table({ title: 'kernel memory', sub: o.sub, cols: ['name', 'type', 'value'], rows, rowTone: o.tone, caption: o.caption });

// ---------------------------------------------------------------- code panel
// The lesson's notebook written as a plain script in "percent" format:
// every "# %%" line starts a new cell (VS Code and jupytext read this format).
const code = `# %% [markdown]
# # Review stars
# Six reviews, rated 1 to 5.

# %% a code cell
stars = [5, 2, 4, 1, 3, 5]
len(stars)                     # Out[2]: 6

# %% the kernel remembers names
avg = sum(stars) / len(stars)
%whos                          # avg, stars

# %% run order matters
threshold = 4
good = [s for s in stars if s >= threshold]
len(good)                      # 3, after Restart & Run All

# %% print vs the last expression
print(avg)                     # printed, no Out
round(avg, 2)                  # Out[5]: 3.33
max(stars);                    # ; hides the Out

# %% magics: commands for the notebook
%timeit sum(stars) / len(stars)
%pip install pandas            # into this kernel

# %% shell commands start with !
!ls
files = !ls

# %% which Python is the kernel?
import sys
sys.executable                 # .venv/bin/python
!python3 -c "import sys; print(sys.executable)"
%pip install -q tqdm           # into this kernel
!python3 -c "import tqdm"      # ModuleNotFoundError

# %% rich display: a table, not text
import pandas as pd
df = pd.read_csv("reviews.csv")
df                             # drawn as a table

# %% the .ipynb file is JSON
import nbformat
nb = nbformat.read("explore.ipynb", as_version=4)
[c.cell_type for c in nb.cells]

# %% reusable code lives in a .py file
%load_ext autoreload
%autoreload 2
from textstats import label
[label(s) for s in stars]      # [1, 0, 1, 0, 0, 1]

# %% from notebook to script
!python train.py               # {1: 3, 0: 3}

# %% run a notebook as a job
!jupyter nbconvert --to notebook --execute explore.ipynb --output ran.ipynb
!papermill explore.ipynb strict.ipynb -p threshold 5
!jupyter nbconvert --clear-output --inplace ran.ipynb

# %% debugging and display: %xmode, %debug, display, %env, %%writefile, %run
%xmode Minimal                        # one-line errors; %xmode Context brings back the full trace

def ratio(a, b):
    return a / b

ratio(3, 0)

%debug                                # opens the debugger where the error happened
# ipdb> p a, b      print values in that frame
# ipdb> u           go up to the caller
# ipdb> q           quit the debugger

from IPython.display import display, Markdown
display(Markdown('**4 of 6** reviews are good'))
print('done')

%env MODEL_NAME=small
import os
os.environ['MODEL_NAME']

%%writefile stats.py
stars = [5, 2, 4]
print('mean', sum(stars) / len(stars))

%run stats.py                         # runs the file in this kernel; its names stay
stars

%matplotlib inline
import matplotlib.pyplot as plt
plt.plot([1, 2, 3]);

# %% practice 1-3: one cell each, fresh kernel
stars = [5, 2, 4, 1, 3, 5]
sum(stars)                     # Out[1]: 20
Out[1] * 2, _                  # (40, 20)
In[1]                          # cell 1's source

# %% practice 2
%%timeit -n 100 -r 3
sum(s * s for s in range(10_000))

# %% practice 3
%reset -f
'stars' in dir()               # False

# %% practice 4-5: runs.py
import json, papermill as pm
nb = json.load(open("strict.ipynb"))
code = [c for c in nb["cells"] if c["cell_type"] == "code"]
print("P4", len(nb["cells"]), len(code), sum(len(c["outputs"]) for c in code))
found = {}
for t in [3, 4, 5]:
    pm.execute_notebook("explore.ipynb", f"run_{t}.ipynb",
                        parameters={"threshold": t}, progress_bar=False)
    out = json.load(open(f"run_{t}.ipynb"))["cells"][-1]["outputs"][0]["text"]
    found[t] = int("".join(out).split()[1])
print("P5", found)`;

// ---------------------------------------------------------------- real outputs
const WHOS_A = `Variable   Type     Data/Info
-----------------------------
avg        float    3.3333333333333335
stars      list     n=6`;

const TIMEIT = '174 ns ± 0.533 ns per loop (mean ± std. dev. of 7 runs, 10,000,000 loops each)';
const TIME = `CPU times: user 166 ms, sys: 2.97 ms, total: 169 ms
Wall time: 167 ms`;

const DF_PRINT = `         text  stars
0     love it      5
1    too slow      2
2  good value      4`;

const IPYNB = `{
 "cells": [
  {
   "cell_type": "markdown",
   "id": "4edfc050",
   "metadata": {},
   "source": [
    "# Review stars\\n",
    "Six reviews, rated 1 to 5."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 1,
   "id": "b4f3a560",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/plain": [
       "3.3333333333333335"
      ]
     },
     "execution_count": 1,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "stars = [5, 2, 4, 1, 3, 5]\\n",
    "sum(stars) / len(stars)"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3 (ipykernel)",
   "language": "python",
   "name": "python3"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}`;
const IPYNB_LINES = IPYNB.split('\n');
const IPYNB_A = IPYNB_LINES.slice(0, 22).join('\n');
const IPYNB_B = IPYNB_LINES.slice(22).join('\n');
/** The JSON at 12px, so both halves and the notebook fit in one row. */
const small = (html: string) => html.replace('<pre>', '<pre style="font-size:12px;line-height:1.45">');

const PY_TEXTSTATS = `def label(stars, threshold=4):
    """1 = positive review, 0 = not positive."""
    return 1 if stars >= threshold else 0


if __name__ == "__main__":
    print([label(s) for s in [5, 2, 4, 1, 3, 5]])`;

const PY_TRAIN = `import pandas as pd
from textstats import label

df = pd.read_csv("reviews.csv")
df["label"] = df["stars"].map(label)
print(df["label"].value_counts().to_dict())`;

const reviews: [string, number][] = [
  ['love it', 5], ['too slow', 2], ['good value', 4], ['broke fast', 1], ['it is ok', 3], ['very fast', 5],
];

// cells shared by the run-order steps
const CELL_A = 'stars = [5, 2, 4, 1, 3, 5]\nthreshold = 4';
const CELL_B = 'good = [s for s in stars if s >= threshold]\nlen(good)';
const CELL_C = 'threshold = 5';
const MD_SRC = '# Review stars\nSix reviews, rated 1 to 5.';
const MD_HTML = '<div style="font-size:19px;font-weight:700;margin:2px 0 4px">Review stars</div><p style="margin:0 0 4px;font-size:13.5px">Six reviews, rated 1 to 5.</p>';

// ---------------------------------------------------------------- environments, jobs and practice (real runs)
// Kernel cells below were run through jupyter_client 8.10 with ipykernel 7.4 on
// Python 3.13; the terminal lines with jupyter nbconvert 7.18 and papermill 2.7.
const KERNEL_ERR = `Traceback (most recent call last):
  File "<string>", line 1, in <module>
    import tqdm
ModuleNotFoundError: No module named 'tqdm'`;

const KERNELSPEC = `$ .venv/bin/python -m ipykernel install --user --name my-project --display-name "Python (my-project)"
Installed kernelspec my-project in /root/.local/share/jupyter/kernels/my-project
$ jupyter kernelspec list
Available kernels:
  python3       /tmp/venv/share/jupyter/kernels/python3
  my-project    /root/.local/share/jupyter/kernels/my-project`;

const JOB_TERM = `$ jupyter nbconvert --to notebook --execute explore.ipynb --output ran.ipynb
[NbConvertApp] Converting notebook explore.ipynb to notebook
[NbConvertApp] Writing 1652 bytes to ran.ipynb
$ papermill explore.ipynb strict.ipynb -p threshold 5 --no-progress-bar
Input Notebook:  explore.ipynb
Output Notebook: strict.ipynb
Executing notebook with kernel: python3
$ jupyter nbconvert --clear-output --inplace ran.ipynb
[NbConvertApp] Converting notebook ran.ipynb to notebook
[NbConvertApp] Writing 1553 bytes to ran.ipynb`;

const PY_P45 = `import json, papermill as pm
nb = json.load(open("strict.ipynb"))
code = [c for c in nb["cells"] if c["cell_type"] == "code"]
print("P4", len(nb["cells"]), len(code), sum(len(c["outputs"]) for c in code))
found = {}
for t in [3, 4, 5]:
    pm.execute_notebook("explore.ipynb", f"run_{t}.ipynb",
                        parameters={"threshold": t}, progress_bar=False)
    out = json.load(open(f"run_{t}.ipynb"))["cells"][-1]["outputs"][0]["text"]
    found[t] = int("".join(out).split()[1])
print("P5", found)`;
const OUT_P45 = `P4 4 3 1
P5 {3: 4, 4: 3, 5: 2}`;

// toolkit step added Dec 2026: these cells ran on ipykernel 7.4 with Python 3.13,
// driven by jupyter_client; the %debug answers were sent as typed input.
const PY_DEBUG = String.raw`%xmode Minimal                        # one-line errors; %xmode Context brings back the full trace

def ratio(a, b):
    return a / b

ratio(3, 0)

%debug                                # opens the debugger where the error happened
# ipdb> p a, b      print values in that frame
# ipdb> u           go up to the caller
# ipdb> q           quit the debugger

from IPython.display import display, Markdown
display(Markdown('**4 of 6** reviews are good'))
print('done')

%env MODEL_NAME=small
import os
os.environ['MODEL_NAME']

%%writefile stats.py
stars = [5, 2, 4]
print('mean', sum(stars) / len(stars))

%run stats.py                         # runs the file in this kernel; its names stay
stars

%matplotlib inline
import matplotlib.pyplot as plt
plt.plot([1, 2, 3]);`;
const OUT_DEBUG = String.raw`In [1]: %xmode Minimal
Exception reporting mode: Minimal
In [2]: ratio(3, 0)
ZeroDivisionError: division by zero
In [3]: %debug
> /tmp/ipykernel_5465/2027988840.py(2)ratio()
----> 2     return a / b
ipdb> p a, b
(3, 0)
ipdb> u
> /tmp/ipykernel_5465/2027988840.py(4)<module>()
----> 4 ratio(3, 0)
ipdb> q
In [4]: display(Markdown('**4 of 6** reviews are good'))
[shown as formatted text: text/markdown]
done
In [5]: %env MODEL_NAME=small ... os.environ['MODEL_NAME']
env: MODEL_NAME=small
Out[5]: 'small'
In [6]: %%writefile stats.py
Writing stats.py
In [7]: %run stats.py ... stars
mean 3.6666666666666665
Out[7]: [5, 2, 4]
In [8]: %matplotlib inline ... plt.plot([1, 2, 3]);
[a chart: image/png]`;

const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const NB_QA = [
  card('1. What is a kernel?', 'The running Python process behind the page. Cells are sent to it, it keeps every name in memory, and the page only shows what it sends back. Restarting the kernel wipes that memory; closing the tab does not (steps 2 and 4).'),
  card('2. What is the hidden-state problem, and how do you avoid it?', 'Cells can run in any order, so the page can show results the code on it no longer produces: len(good) showed 2 until Restart &amp; Run All gave 3. Restart and run all before you trust or share a result (steps 3 and 4).'),
  card('3. A package is installed but import fails in the notebook. What do you check?', 'sys.executable, to see which Python the kernel runs. !pip may install into the shell’s Python (/usr/bin/python3 here) instead. Use %pip install, or register the right environment with ipykernel install (step 8).'),
  card('4. What is the difference between %, %% and !?', 'A line magic (%timeit) works on one line; a cell magic (%%time) on the whole cell, and it must be the first line. ! sends the line to the shell, and files = !ls catches the output as a list (steps 6 and 7).'),
  card('5. What is inside an .ipynb file?', 'JSON: a list of cells, each with its type, source and saved outputs, plus metadata such as the kernelspec. That is why diffs are messy and why outputs should be cleared before committing (step 10).'),
  card('6. When do you use a notebook, and when a script?', 'Notebooks for exploring, plotting and explaining; scripts and modules for anything repeated, tested or run on a server. Move reusable functions into a .py file and import them, with %autoreload 2 while you edit (steps 11 and 12).'),
  card('7. How do you put a notebook into production, or run it on a schedule?', 'Run it headless: nbconvert --execute for a plain run, papermill to pass parameters and save one executed copy per run. Better still, move the logic to a script and keep the notebook as the report (step 13).'),
  card('8. How do you make a notebook reproducible?', 'Restart &amp; Run All before sharing; fix random seeds; pin package versions in requirements.txt; read data from a fixed path or version; and keep the environment’s kernel name in the notebook (steps 4, 8 and 13).'),
  card('9. What do _ and Out[n] hold?', 'IPython keeps every result: Out[1] is cell 1’s result, _ the most recent one, and In[1] the source of cell 1. In “Out[1] * 2, _” the _ is still 20, because it is read before the new result is stored (practice 1).'),
  card('10. Your notebook uses lots of memory. What can you do?', 'Delete big objects with del and %reset -f to clear every name, read only the columns and rows you need, and restart the kernel to really give memory back; plt.close figures you no longer need (practice 3).'),
  card('11. A cell raised an error. How do you find the cause in a notebook?', 'Run %debug in the next cell: it opens the debugger at the line that failed, where p shows values (a, b were 3 and 0), u moves to the caller and q quits. %xmode Minimal or Context changes how long tracebacks are; %pdb on opens the debugger automatically (step 14).'),
  card('12. How do notebooks show rich output, and how do you reuse a script in one?', 'display() sends objects with several formats (Markdown, HTML, PNG) and the front end picks the best one; %matplotlib inline shows plots under the cell. %%writefile saves a cell as a file, and %run runs a file inside the kernel so its names stay available (step 14).'),
];

const NB_PRACTICE_CARDS = [
  card('1. Result history', 'Set stars = [5, 2, 4, 1, 3, 5] and show sum(stars). In the next cell, show Out[1] * 2, _ together. Then show In[1]. Predict all three first.'),
  card('2. Time a cell', 'Time sum(s * s for s in range(10_000)) with %%timeit, 100 loops and 3 runs. How long is one loop?'),
  card('3. Clear memory', 'Run %reset -f, then check whether the name stars still exists.'),
  card('4. Read the file', 'Open strict.ipynb (from step 13) with the json module. Count all cells, the code cells, and the saved outputs.'),
  card('5. Many runs', 'Use papermill from Python to run explore.ipynb with threshold 3, 4 and 5, and collect how many good reviews each run printed.'),
  card('6. Say it out loud', 'Explain to a junior developer why a notebook can show a result that its own code no longer produces, and the one habit that prevents it.', 'keep'),
];

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '03-jupyter-notebook',
  code,
  lang: 'python',
  factsTitle: 'The notebook',
  factsFoot: 'A notebook is a page on top of a running Python process: the kernel.',
  steps: [
  {
    label: 'Cells',
    title: 'A notebook: a page of cells',
    kind: 'Concept',
    body: [
      'A <strong>Jupyter notebook</strong> is a page in your browser made of boxes called <strong>cells</strong>. You run one cell at a time and its result appears right under it. Code, results, charts and notes stay together on one page.',
      'There are two main kinds. A <strong>code cell</strong> holds Python; after it runs, its prompt changes from <code>In [ ]:</code> to <code>In [1]:</code>. A <strong>markdown cell</strong> holds notes written in <strong>Markdown</strong>, a plain-text way to format: <code>#</code> at the start of a line makes a heading.',
      'Press <strong>Shift + Enter</strong> to run the selected cell (a markdown cell “runs” by turning into formatted text). The blue bar on the left marks the selected cell.',
    ],
    example: { title: 'Read the page', steps: [
      'Left: the markdown cell while you type it: <code># Review stars</code>, then a line of text.',
      'Shift + Enter turns it into a big heading “Review stars” and a sentence.',
      'Cell <code>In [1]</code> makes a list of 6 star ratings. It shows nothing: an assignment has no result.',
      'Cell <code>In [2]</code> asks <code>len(stars)</code>; the answer <code>6</code> appears next to <code>Out[2]:</code>.',
    ] },
    note: { title: 'In AI', text: 'Notebooks are where most AI work starts: load a dataset, look at a few rows, try an idea, see the result in seconds.' },
    plain: [
      { term: 'notebook (.ipynb)', means: 'A page of cells that mixes code, its results and notes; saved as a .ipynb file.', everyday: 'A lab notebook: what you did, what came out, and your remarks, in order.', ai: 'The usual place to explore a dataset or try a model before writing real scripts.' },
      { term: 'cell', means: 'One box on the page that you run on its own.', everyday: 'One line of a calculator tape: type it, press =, see the answer under it.', ai: 'One cell loads data, the next cleans it, the next trains: each step checked on its own.' },
      { term: 'code cell / markdown cell', means: 'A code cell runs Python; a markdown cell holds formatted notes and runs nothing.', everyday: 'Sums on a worksheet versus the notes you scribble beside them.', ai: 'Markdown cells explain why a model or setting was chosen, next to the code.' },
      { term: 'In [n]: / Out[n]:', means: 'In [n] is the code of the n-th cell you ran; Out[n] is the value it gave back.', everyday: 'A numbered ticket and the matching numbered order at a counter.', ai: 'The numbers tell you the order in which a result was really made.' },
    ],
    lines: span(code, '# %% [markdown]', 'len(stars)'),
    facts: [
      { label: 'Cells', value: '3', hint: '1 markdown, 2 code' },
      { label: 'Run key', value: 'Shift + Enter' },
      { label: 'Out[2]', value: '6', hot: true },
    ],
    view: () => row(
      notebook({ file: 'explore.ipynb', width: 340, cells: [{ md: MD_SRC, raw: true, tone: 'hot' }],
        caption: 'Editing: the markdown cell shows its plain text.' }),
      arrow('Shift + Enter'),
      notebook({ file: 'explore.ipynb', cells: [
        { md: MD_HTML },
        { code: 'stars = [5, 2, 4, 1, 3, 5]', n: 1 },
        { code: 'len(stars)', n: 2, outs: [{ out: 2, text: '6' }], tone: 'hot' },
      ], caption: 'Rendered: a heading, then two code cells that have run.' }),
    ),
  },
  {
    label: 'Kernel',
    title: 'The kernel keeps every name in memory',
    kind: 'Concept',
    body: [
      'The page does not run your code. A separate Python process called the <strong>kernel</strong> does. Each time you run a cell, its code goes to the kernel, and the kernel sends the result back to the page.',
      'The kernel <strong>keeps</strong> everything you made. <code>stars</code> was made in cell 1, and cell 3 can still use it. That saved set of names and values is the kernel’s <strong>state</strong>. It lives in memory, not on the page: close the browser tab and the kernel still holds it.',
      '<code>%whos</code> asks the kernel to list what it holds (the <code>%</code> commands are explained in step 6). The status at the top right says <strong>Idle</strong> (waiting) or <strong>Busy</strong> (running a cell; that cell shows <code>In [*]</code>).',
    ],
    example: { steps: [
      'In [1]: the kernel stores <code>stars</code> → a list of 6 numbers.',
      'In [3]: it uses <code>stars</code> again: 20 / 6 = 3.3333333333333335, stored as <code>avg</code>.',
      'In [4]: <code>%whos</code> prints the 2 names it now holds, with type and value.',
    ] },
    note: { title: 'In AI', text: 'Loading a big dataset or model can take minutes. The kernel keeps it in memory, so every later cell reuses it at once instead of loading it again.' },
    plain: [
      { term: 'kernel', means: 'The Python process behind the page that runs each cell and keeps the results.', everyday: 'The kitchen behind a restaurant counter: you order at the counter, the kitchen cooks.', ai: 'Holds the loaded dataset and model between cells, often gigabytes.' },
      { term: 'state', means: 'Every name and value the kernel holds right now.', everyday: 'What is written on a whiteboard at this moment.', ai: 'A model half-trained in one cell is state; the next cell keeps training it.' },
      { term: 'Idle / Busy, In [*]', means: 'Idle: waiting for a cell. Busy: running one; that cell shows a star until it ends.', everyday: 'A “free” or “engaged” sign on a door.', ai: 'A long training cell stays at In [*] for minutes; the star tells you it is still going.' },
    ],
    lines: span(code, '# %% the kernel', '%whos'),
    facts: [
      { label: 'Names held', value: '2', hint: 'stars, avg' },
      { label: 'avg', value: '3.3333333333333335', hot: true },
      { label: 'Status', value: 'Idle' },
    ],
    view: () => row(
      notebook({ file: 'explore.ipynb', width: 480, cells: [
        { code: 'stars = [5, 2, 4, 1, 3, 5]', n: 1 },
        { code: 'len(stars)', n: 2, outs: [{ out: 2, text: '6' }] },
        { code: 'avg = sum(stars) / len(stars)', n: 3 },
        { code: '%whos', n: 4, outs: [{ stream: WHOS_A }], tone: 'hot' },
      ] }),
      arrow('code in, results out'),
      memory([['stars', 'list', '[5, 2, 4, 1, 3, 5]'], ['avg', 'float', '3.3333333333333335']], {
        sub: 'the kernel process', tone: (i) => (i === 1 ? 'hot' : ''),
        caption: 'Made by cells 1 and 3. They stay here until the kernel restarts.' }),
    ),
  },
  {
    label: 'Run order',
    title: 'Run order beats page order',
    kind: 'Step',
    body: [
      'Cells run in the order <strong>you click them</strong>, not the order on the page. The <code>In [n]</code> numbers show the real order.',
      'Here the page reads top to bottom: set <code>threshold = 4</code>, count the good reviews, then set <code>threshold = 5</code>. But the last cell was run <strong>second</strong> (In [2]) and the middle one <strong>third</strong> (In [3]). So the count used 5, not 4, and says <code>2</code>.',
      'Anyone who reads this page top to bottom expects 3 (the ratings 5, 4 and 5). The page and the kernel disagree. This is the most common notebook bug: <strong>hidden state</strong>.',
    ],
    example: { title: 'Follow the numbers', steps: [
      'In [1]: stars and threshold = 4.',
      'In [2] (the bottom cell): threshold = 5. The kernel forgets the 4.',
      'In [3] (the middle cell): keeps ratings ≥ 5 → [5, 5] → <code>len</code> is <strong>2</strong>.',
      'The kernel memory shows <code>threshold</code> is 5, while the top cell still says 4.',
    ] },
    note: { title: 'Watch out', text: 'A result made out of order looks right on the page and is wrong. Before you trust a number, check that the In numbers go 1, 2, 3 down the page.' },
    plain: [
      { term: 'execution count', means: 'The number in In [n]: how many cells the kernel had run when this one ran.', everyday: 'The number on a receipt: it tells you which sale came first.', ai: 'Shows whether a reported accuracy came from cells run in the order shown.' },
      { term: 'hidden state', means: 'A value in the kernel that no longer matches the code you can see.', everyday: 'A whiteboard someone changed after you copied from it.', ai: 'A model trained on data from a deleted cell cannot be rebuilt by anyone else.' },
    ],
    lines: span(code, '# %% run order', 'len(good)'),
    facts: [
      { label: 'Page order', value: '1 → 3 → 2', hint: 'In numbers top to bottom' },
      { label: 'threshold', value: '5', hint: 'the page says 4' },
      { label: 'Out[3]', value: '2', hot: true },
      { label: 'Expected', value: '3' },
    ],
    view: () => row(
      notebook({ file: 'explore.ipynb', width: 500, cells: [
        { code: CELL_A, n: 1 },
        { code: CELL_B, n: 3, outs: [{ out: 3, text: '2' }], tone: 'a', tag: 'ran 3rd: used threshold = 5' },
        { code: CELL_C, n: 2, tone: 'a', tag: 'ran 2nd' },
      ] }),
      arrow('memory now'),
      col(
        memory([['stars', 'list', '[5, 2, 4, 1, 3, 5]'], ['threshold', 'int', '5'], ['good', 'list', '[5, 5]']], {
          tone: (i) => (i === 1 ? 'hot' : '') }),
        callout('Read top to bottom: 3. The page shows: <strong>2</strong>.', 'null'),
      ),
    ),
  },
  {
    label: 'Restart',
    title: 'Restart & Run All: the honest check',
    kind: 'Step',
    body: [
      '<strong>Restart</strong> stops the kernel and starts a fresh one: its memory is empty and the count starts again at 1. <strong>Run All</strong> then runs every cell from top to bottom.',
      'Together (in JupyterLab: <em>Kernel → Restart Kernel and Run All Cells…</em>) they rebuild every result from the code on the page alone. Now the numbers go 1, 2, 3 down the page and the count is <code>3</code>, as a reader expects.',
      'Do this before you share a notebook, report a number, or commit it to git. If it fails or gives a different answer, the notebook depended on hidden state.',
    ],
    example: { steps: [
      'Restart: memory empty. (<code>%who</code> would print “Interactive namespace is empty.”)',
      'In [1]: stars and threshold = 4.',
      'In [2]: ratings ≥ 4 → [5, 4, 5] → <strong>3</strong>.',
      'In [3]: threshold = 5. It is last on the page, so it no longer changes the count.',
    ] },
    note: { title: 'Good habit', text: 'Restart & Run All is the notebook version of “does it run on a clean machine?”. Teams often require it before a notebook is reviewed.' },
    plain: [
      { term: 'restart the kernel', means: 'Stop the Python process and start a new one with empty memory.', everyday: 'Wiping the whiteboard clean.', ai: 'Also frees GPU memory held by a model you no longer need.' },
      { term: 'Run All', means: 'Run every cell, top to bottom, in page order.', everyday: 'Following a recipe from step 1 to the end without skipping.', ai: 'Proves that the reported accuracy comes from the code on the page.' },
      { term: 'reproducible', means: 'Someone else running the same code on the same data gets the same result.', everyday: 'A recipe that tastes the same when a friend cooks it.', ai: 'Results you cannot reproduce cannot be trusted or shipped.' },
    ],
    lines: span(code, '# %% run order', 'len(good)'),
    facts: [
      { label: 'Page order', value: '1 → 2 → 3' },
      { label: 'Out[2]', value: '3', hot: true },
      { label: 'Memory', value: 'rebuilt from the page' },
    ],
    view: () => row(
      notebook({ file: 'explore.ipynb', width: 490, cells: [
        { code: CELL_A, n: 1, tone: 'keep' },
        { code: CELL_B, n: 2, outs: [{ out: 2, text: '3' }], tone: 'keep', tag: 'ran 2nd: used threshold = 4' },
        { code: CELL_C, n: 3, tone: 'keep' },
      ], caption: 'After Kernel → Restart Kernel and Run All Cells.' }),
      arrow('fresh memory'),
      col(
        memory([['stars', 'list', '[5, 2, 4, 1, 3, 5]'], ['threshold', 'int', '5'], ['good', 'list', '[5, 4, 5]']], {
          sub: 'new kernel', tone: (i) => (i === 2 ? 'keep' : '') }),
        callout('In 1, 2, 3 down the page: <strong>3</strong> can be trusted.', 'keep'),
      ),
    ),
  },
  {
    label: 'Out vs print',
    title: 'The last line is shown as Out',
    kind: 'Step',
    body: [
      'If the <strong>last line</strong> of a cell is an expression (something with a value, like <code>round(avg, 2)</code>), Jupyter shows that value next to <code>Out[n]:</code>. Only the last line: in <code>len(stars)</code> then <code>max(stars)</code>, only the 5 is shown.',
      '<code>print()</code> is different: it writes text as the cell runs. Printed text has <strong>no Out label</strong>, and the value is not saved. An Out value is saved: <code>Out[2]</code> or <code>_</code> (the last result) give it back later.',
      'A <code>;</code> at the end of the last line hides the Out. Handy when a function returns something long you do not want to see.',
    ],
    example: { steps: [
      'In [5]: <code>print(avg)</code> writes 3.3333333333333335 (no label).',
      'Then <code>round(avg, 2)</code> is the last line → <code>Out[5]: 3.33</code>.',
      'In [6]: two expressions; only the last, <code>max(stars)</code> = 5, is shown.',
      'In [7]: <code>max(stars);</code> → nothing shown.',
    ] },
    note: { title: 'In AI', text: 'End a cell with <code>df.head()</code> or <code>model</code> to see it at once. Use print() inside loops, e.g. to show the loss after every epoch.' },
    plain: [
      { term: 'expression', means: 'Code that has a value, like 2 + 3 or len(stars). An assignment (x = 5) is not one.', everyday: '“2 + 3” on a calculator shows 5; storing a number in memory shows nothing.', ai: 'Ending a cell with df.shape shows the dataset size at a glance.' },
      { term: 'Out[n] vs print', means: 'Out[n] shows and saves the last line’s value; print only writes text.', everyday: 'A receipt you keep (Out) versus a shop announcement you just hear (print).', ai: 'Out keeps results you can reuse later as Out[n] or _.' },
      { term: '_ and ;', means: '_ is the last Out value; a ; at the end of the last line hides the Out.', everyday: '“Same again” at a café; a ; is saying “no receipt, thanks”.', ai: 'A ; stops a plot call from also printing a long list of objects.' },
    ],
    lines: span(code, '# %% print vs', 'max(stars);'),
    facts: [
      { label: 'print(avg)', value: 'printed', hint: 'no Out label' },
      { label: 'Out[5]', value: '3.33', hot: true },
      { label: 'Out[6]', value: '5', hint: 'last line only' },
      { label: 'In [7]', value: 'hidden by ;' },
    ],
    view: () => row(
      notebook({ file: 'explore.ipynb', cells: [
        { code: 'print(avg)\nround(avg, 2)', n: 5, outs: [{ stream: '3.3333333333333335' }, { out: 5, text: '3.33' }], tone: 'hot' },
        { code: 'len(stars)\nmax(stars)', n: 6, outs: [{ out: 6, text: '5' }] },
        { code: 'max(stars);', n: 7 },
      ] }),
      table({ title: 'what you see', cols: ['code', 'shown as', 'saved?'], rows: [
        ['print(avg)', 'text, no label', 'no'],
        ['round(avg, 2) (last)', 'Out[5]: 3.33', 'yes: Out[5]'],
        ['len(stars) (not last)', 'nothing', 'no'],
        ['max(stars);', 'nothing', 'no'],
      ], rowTone: (i) => (i === 1 ? 'hot' : ''), caption: 'Later, <code>Out[2]</code> gave back <strong>6</strong> in a real run: Out values stay in memory.' }),
    ),
  },
  {
    label: 'Magics',
    title: 'Magics: commands for the notebook itself',
    kind: 'Step',
    body: [
      'A line that starts with <code>%</code> is a <strong>magic</strong>: a command for IPython (the Python engine inside the kernel), not Python code. A <strong>line magic</strong> (<code>%</code>) works on its own line; a <strong>cell magic</strong> (<code>%%</code>) must be the first line and works on the whole cell.',
      '<code>%timeit</code> runs a line many times and reports the average time: here 10,000,000 loops, 7 rounds. <code>%%time</code> runs the whole cell once and reports how long it took. <strong>Wall time</strong> is clock time; CPU time is time the processor was busy.',
      '<code>%pip install pandas</code> installs a package into the Python <em>this kernel uses</em>. A plain <code>!pip</code> may install into a different Python, and then <code>import</code> still fails. (Not run here: it would download from the internet.)',
    ],
    example: { steps: [
      '<code>%timeit</code>: 7 rounds × 10,000,000 loops → 174 ns per loop (ns = billionth of a second).',
      '<code>%%time</code> on a loop of 1,000,000 additions → wall time 167 ms.',
      '<code>%pip install pandas</code> → In [ ] stays empty: not run in this lesson.',
    ] },
    note: { title: 'In AI', text: '%%time on a training or data-loading cell tells you where the minutes go. On Colab and Kaggle, %pip is how you add a missing library to the running kernel.' },
    plain: [
      { term: 'magic (% and %%)', means: 'A command for IPython itself. % works on one line; %% must be the first line and covers the whole cell.', everyday: 'Saying “timer on” to a coach, as opposed to doing the exercise.', ai: '%timeit compares two ways of preparing data before you pick one.' },
      { term: '%timeit / %%time', means: '%timeit repeats one line many times for a fair average; %%time times one run of the cell.', everyday: 'Timing 100 laps for an average lap versus timing one trip.', ai: 'Finds the slow cell in a pipeline: loading, tokenizing or training.' },
      { term: 'wall time vs CPU time', means: 'Wall time: real clock time passed. CPU time: time the processor spent working.', everyday: 'A 30-minute meal with 10 minutes of actual cooking.', ai: 'Waiting on a disk or network adds wall time but little CPU time.' },
      { term: '%pip', means: 'Installs a package into the same Python the kernel runs on.', everyday: 'Putting the tool in the toolbox you are actually using.', ai: 'Avoids “installed it but import still fails” on Colab or a lab server.' },
    ],
    lines: span(code, '# %% magics', '%pip install'),
    facts: [
      { label: '%timeit', value: '174 ns per loop', hint: '7 × 10,000,000' },
      { label: '%%time', value: '167 ms wall', hot: true },
      { label: '%pip', value: 'not run here' },
    ],
    view: () => notebook({ file: 'explore.ipynb', width: 800, cells: [
      { code: 'stars = [5, 2, 4, 1, 3, 5]', n: 1 },
      { code: '%timeit sum(stars) / len(stars)', n: 2, outs: [{ stream: TIMEIT }] },
      { code: '%%time\ntotal = 0\nfor i in range(1_000_000):\n    total += i', n: 3, outs: [{ stream: TIME }], tone: 'hot' },
      { code: '%pip install pandas', n: null, tone: 'drop', tag: 'not run here: it would download pandas into this kernel’s Python' },
    ], caption: 'Fresh kernel, so the count starts at 1. Times differ on every machine and every run.' }),
  },
  {
    label: 'Shell !',
    title: 'Shell commands with !',
    kind: 'Step',
    body: [
      'A line that starts with <code>!</code> is sent to the <strong>shell</strong> (the terminal’s command language, from the Linux lesson) instead of Python. <code>!ls</code> lists the files in the notebook’s folder; <code>!head -3 reviews.csv</code> shows the first 3 lines of a file.',
      'You can catch the output in a Python variable: <code>files = !ls</code> gives a list of strings, one per line, that the next lines of Python can use.',
      'The commands run in the folder the notebook was started from. That is why <code>pd.read_csv("reviews.csv")</code> finds the file without a full path.',
    ],
    example: { steps: [
      '<code>!ls</code> → 4 files: the notebook, the data, a module and a script.',
      '<code>!head -3 reviews.csv</code> → the header line and the first 2 reviews.',
      '<code>files = !ls</code> → <code>[\'explore.ipynb\', \'reviews.csv\', \'textstats.py\', \'train.py\']</code>.',
    ] },
    note: { title: 'In AI', text: 'On a cloud notebook you often start with !nvidia-smi (is there a GPU?), !ls to find the data, or !wget / !unzip to fetch a dataset.' },
    plain: [
      { term: '! (shell escape)', means: 'Runs the rest of the line as a terminal command, not as Python.', everyday: 'Stepping out of a meeting to make a quick phone call, then coming back.', ai: 'Check the GPU, unzip a dataset, or peek at a file without leaving the notebook.' },
      { term: 'working directory', means: 'The folder commands and file paths start from.', everyday: 'The room you are standing in: “the box on the table” means the table here.', ai: 'Why read_csv("data.csv") works in one notebook and fails in another.' },
    ],
    lines: span(code, '# %% shell', 'files = !ls'),
    facts: [
      { label: 'Files', value: '4' },
      { label: 'files', value: 'list of 4 str', hot: true },
      { label: 'Folder', value: 'where Jupyter started' },
    ],
    view: () => row(
      table({ title: 'my-project/', sub: 'the notebook’s folder', cols: ['file', 'what it is'], rows: [
        ['explore.ipynb', 'this notebook'], ['reviews.csv', '6 reviews: text, stars'], ['textstats.py', 'a Python module'], ['train.py', 'a script'],
      ], rowTone: (i) => (i === 0 ? 'hot' : '') }),
      notebook({ file: 'explore.ipynb', width: 550, cells: [
        { code: '!ls', n: 1, outs: [{ stream: 'explore.ipynb reviews.csv   textstats.py  train.py' }] },
        { code: '!head -3 reviews.csv', n: 2, outs: [{ stream: 'text,stars\nlove it,5\ntoo slow,2' }] },
        { code: 'files = !ls\nfiles', n: 3, outs: [{ out: 3, text: "['explore.ipynb', 'reviews.csv',\n 'textstats.py', 'train.py']" }], tone: 'hot' },
      ] }),
    ),
  },
  {
    label: 'Which Python?',
    title: 'Which Python is the kernel? %pip versus !pip',
    kind: 'Step',
    body: [
      'A computer often has several Pythons: the system one, a project’s virtual environment (<code>.venv</code>), a conda environment. A notebook’s kernel runs <strong>one</strong> of them, and <code>sys.executable</code> says which. Here it is the project’s <code>.venv</code>.',
      'A <code>!</code> command runs in the shell, which finds <strong>its own</strong> Python on the PATH: <code>/usr/bin/python3</code>, a different one. So <code>!pip install</code> can put a package where the kernel will never see it. <code>%pip install</code> always installs into the kernel’s own environment.',
      'The proof: after <code>%pip install -q tqdm</code>, the kernel imports tqdm 4.70.1, but <code>!python3 -c "import tqdm"</code> fails with ModuleNotFoundError. To make an environment show up in Jupyter’s kernel list, run <code>python -m ipykernel install --user --name my-project</code> with that environment’s Python.',
    ],
    example: { steps: [
      'In [1]: <code>sys.executable</code> → <code>/tmp/jn/my-project/.venv/bin/python</code> (where this run kept the project).',
      'In [2]: the shell’s python3 → <code>/usr/bin/python3</code>.',
      'In [3]: <code>%pip install -q tqdm</code> → installed into the .venv. In [4]: <code>tqdm.__version__</code> → \'4.70.1\'.',
      'In [5]: <code>!python3 -c "import tqdm"</code> → <strong>ModuleNotFoundError</strong>.',
    ] },
    note: { title: 'In AI', text: '“I installed it but import still fails” is the most common notebook problem, and the fix is almost always %pip, or registering the right environment as a kernel. Check sys.executable first; also print torch.__version__ before you debug a GPU error.' },
    plain: [
      { term: 'virtual environment (.venv)', means: 'A private folder with its own Python and packages, one per project.', everyday: 'A separate toolbox for each job, so tools from one never mix with another.', ai: 'Keeps one project’s PyTorch version from breaking another’s.' },
      { term: 'sys.executable', means: 'The full path of the Python program that is running this code.', everyday: 'Checking which car you are actually driving.', ai: 'The first thing to print when a package “is installed but cannot be found”.' },
      { term: '%pip vs !pip', means: '%pip installs into the kernel’s environment; !pip runs whichever pip the shell finds first.', everyday: 'Delivering to your own desk versus to “the office”, wherever the courier thinks that is.', ai: 'Use %pip in notebooks, always.' },
      { term: 'kernelspec', means: 'A small file that tells Jupyter how to start a kernel: which Python, and the name to show.', everyday: 'A contact card: name on the front, phone number on the back.', ai: 'ipykernel install --name adds your environment to the kernel menu.' },
    ],
    lines: span(code, '# %% which Python', '!python3 -c "import tqdm"'),
    facts: [
      { label: 'Kernel', value: '.venv/bin/python', hot: true },
      { label: 'Shell python3', value: '/usr/bin/python3' },
      { label: '%pip install', value: 'into the kernel' },
      { label: '! import tqdm', value: 'error' },
    ],
    view: () => row(
      notebook({ file: 'explore.ipynb · kernel: Python (my-project)', width: 600, pw: 52, cells: [
        { code: 'import sys\nsys.executable', n: 1, outs: [{ out: 1, text: "'/tmp/jn/my-project/.venv/bin/python'" }], tone: 'hot' },
        { code: '!python3 -c "import sys; print(sys.executable)"', n: 2, outs: [{ stream: '/usr/bin/python3' }], tone: 'a' },
        { code: '%pip install -q tqdm', n: 3, outs: [{ stream: 'Note: you may need to restart the kernel to use updated packages.' }] },
        { code: 'import tqdm\ntqdm.__version__', n: 4, outs: [{ out: 4, text: "'4.70.1'" }], tone: 'keep' },
        { code: '!python3 -c "import tqdm"', n: 5, outs: [{ stream: KERNEL_ERR, tone: 'drop' }], tone: 'a' },
      ], caption: 'pip’s upgrade notice under In [3] is left out. Kernel run with ipykernel 7.4 on Python 3.13.' }),
      col(
        table({ title: 'two Pythons on one machine', cols: ['who runs it', 'python', 'has tqdm?'], wave: true,
          rows: [['the kernel (code, %pip)', '.venv/bin/python', 'yes'], ['the shell (! lines)', '/usr/bin/python3', 'no']],
          rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
        output(KERNELSPEC, { title: 'Terminal: register the .venv as a kernel', tone: (i) => (i === 1 || i === 5 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Rich display',
    title: 'Rich display: a DataFrame shown as a table',
    kind: 'Step',
    body: [
      'A result can come back in <strong>several formats</strong> at once. A pandas <strong>DataFrame</strong> (a table of data in Python, from the pandas lesson) sends both <code>text/plain</code> and <code>text/html</code>. The notebook picks the richest one it can draw, so you see a real table with an index column on the left.',
      'With <code>print(df)</code> you only get the plain text version: aligned with spaces, no table. The same goes for charts: a matplotlib plot arrives as an image and is drawn under the cell.',
      'This is why notebooks are good for looking at data: rows, charts and numbers appear right where the code is.',
    ],
    example: { steps: [
      '<code>df = pd.read_csv("reviews.csv")</code> loads 6 rows and 2 columns.',
      'Last line <code>df</code> → Out[1] arrives as <code>text/plain</code> + <code>text/html</code>; the page draws the HTML table.',
      '<code>df.shape</code> → <code>(6, 2)</code>: 6 rows, 2 columns.',
      '<code>print(df.head(3))</code> → plain text only (right).',
    ] },
    note: { title: 'In AI', text: 'The first cells of almost every ML notebook are df.head(), df.shape and a few charts: you look at the data before you train on it.' },
    plain: [
      { term: 'DataFrame', means: 'A pandas table: named columns, numbered rows (the index).', everyday: 'A spreadsheet sheet held inside Python.', ai: 'The standard way to hold a tabular training set.' },
      { term: 'rich display', means: 'Showing a result as a table, image or formatted text, not only plain text.', everyday: 'A printed photo versus a written description of it.', ai: 'See a confusion matrix or loss curve right under the code that made it.' },
      { term: 'MIME type (text/plain, text/html)', means: 'A label that says what format some data is in.', everyday: 'The label on a parcel: “fragile: glass”.', ai: 'Lets one result be shown as a table in Jupyter and as text in a terminal.' },
    ],
    lines: span(code, '# %% rich display', 'drawn as a table'),
    facts: [
      { label: 'df.shape', value: '(6, 2)' },
      { label: 'Formats sent', value: 'text/plain, text/html', hot: true },
      { label: 'Drawn as', value: 'HTML table' },
    ],
    view: () => row(
      notebook({ file: 'explore.ipynb', width: 430, cells: [
        { code: 'import pandas as pd\ndf = pd.read_csv("reviews.csv")\ndf', n: 1, tone: 'hot', outs: [{ out: 1,
          html: table({ title: 'text/html', cols: ['text', 'stars'], rows: reviews, lead: (i) => String(i) }) }] },
        { code: 'df.shape', n: 2, outs: [{ out: 2, text: '(6, 2)' }] },
      ] }),
      arrow('same data, plain text'),
      col(
        codeBox('print(df.head(3))', 'python', 'In [3]'),
        output(DF_PRINT, { title: 'text/plain' }),
        callout('No table: print gives only the text version.', 'hot'),
      ),
    ),
  },
  {
    label: '.ipynb = JSON',
    title: 'The .ipynb file is JSON',
    kind: 'Concept',
    body: [
      'On disk a notebook is a <strong>JSON</strong> text file (JSON: nested lists and key–value pairs, like Python lists and dicts). It holds a list of <code>cells</code>; each cell has its <code>cell_type</code>, its <code>source</code> lines, and for code cells the <code>execution_count</code> and the saved <code>outputs</code>.',
      'Because outputs are saved inside the file, a notebook opens with its results already there, even before anything runs. But it also means a small code change makes a big, messy <strong>git diff</strong> (outputs, counts and ids all change).',
      'The <code>nbformat</code> library reads and writes this format: <code>nbformat.read("explore.ipynb", as_version=4)</code> gives you the cells as Python objects.',
    ],
    example: { steps: [
      'Cell 1: <code>"cell_type": "markdown"</code>, source <code>"# Review stars\\n"</code> and one more line.',
      'Cell 2: <code>"cell_type": "code"</code>, <code>"execution_count": 1</code>.',
      'Its output: <code>"output_type": "execute_result"</code> with <code>"text/plain": "3.3333333333333335"</code>.',
      'Read back in Python: <code>[c.cell_type for c in nb.cells]</code> → <code>[\'markdown\', \'code\']</code>.',
    ] },
    note: { title: 'In practice', text: 'Clear outputs before you commit, or use a tool that strips them (nbstripout) or pairs the notebook with a .py file (jupytext). Never commit a notebook whose outputs print secrets or API keys.' },
    plain: [
      { term: 'JSON', means: 'A text format of nested lists [ ] and key–value pairs { }.', everyday: 'A form with labelled boxes, some boxes holding smaller forms.', ai: 'Datasets, model configs and API replies are very often JSON.' },
      { term: 'nbformat', means: 'The Python library that reads, checks and writes .ipynb files.', everyday: 'A file clerk who knows exactly how the folders must be laid out.', ai: 'Tools use it to run notebooks as jobs or pull results out of them.' },
      { term: 'git diff noise', means: 'Changes in a file that are not real code changes, like new output or counts.', everyday: 'A changed date stamp on a letter whose text did not change.', ai: 'Stripping outputs keeps code reviews of notebooks readable.' },
    ],
    lines: span(code, '# %% the .ipynb', '[c.cell_type'),
    facts: [
      { label: 'Format', value: 'nbformat 4.5' },
      { label: 'Cells', value: '2', hint: 'markdown, code' },
      { label: 'Saved output', value: '3.3333333333333335', hot: true },
    ],
    view: () => row(
      small(output(IPYNB_A, { title: 'explore.ipynb · lines 1–22', tone: (i) => (/cell_type|execution_count/.test(IPYNB_LINES[i]) ? 'hot' : '') })),
      small(output(IPYNB_B, { title: 'lines 23–44', tone: (i) => (/output_type|3\.333/.test(IPYNB_LINES[i + 22]) ? 'keep' : /"source"/.test(IPYNB_LINES[i + 22]) ? 'hot' : '') })),
      notebook({ file: 'explore.ipynb', width: 316, pw: 46, cells: [
        { md: MD_HTML },
        { code: 'stars = [5, 2, 4, 1, 3, 5]\nsum(stars) / len(stars)', n: 1, outs: [{ out: 1, text: '3.3333333333333335' }] },
      ], caption: 'The same file, opened in Jupyter.' }),
    ),
  },
  {
    label: 'Move to .py',
    title: 'When code grows up, move it to a .py file',
    kind: 'Step',
    body: [
      'Notebooks are great for trying things, and poor for code you reuse: you cannot <code>import</code> a notebook, tests are awkward, and hidden state creeps in. When a piece of code works and you need it again, move it into a <strong>module</strong>: a plain <code>.py</code> file.',
      'Here <code>label()</code> lives in <code>textstats.py</code>. The notebook imports it; so can a script, a test, or a web app. The <code>if __name__ == "__main__":</code> part runs only when the file is run directly.',
      '<code>%autoreload 2</code> tells the kernel to reload changed modules before each cell. After the default in the file was changed from 4 to 5, In [3] used the new version with no restart.',
    ],
    example: { steps: [
      'In [2]: <code>[label(s) for s in stars]</code> → <code>[1, 0, 1, 0, 0, 1]</code> (≥ 4 is positive).',
      'Edit <code>textstats.py</code>: <code>threshold=4</code> → <code>threshold=5</code>, save.',
      'In [3]: the same line → <code>[1, 0, 0, 0, 0, 1]</code>: the 4-star review is no longer positive.',
      'In a terminal, <code>python textstats.py</code> runs the same function (file as shown, threshold 4).',
    ] },
    note: { title: 'Rule of thumb', text: 'Explore in the notebook; once a function is used twice or needs a test, it moves to a .py file. The notebook then reads like a short report that calls your modules.' },
    plain: [
      { term: 'module', means: 'A .py file whose functions other code can import.', everyday: 'A tool you put in the shared toolbox instead of leaving it on your desk.', ai: 'Data cleaning and metrics live in modules shared by notebooks and training scripts.' },
      { term: 'if __name__ == "__main__"', means: 'Code under it runs only when the file is run directly, not when imported.', everyday: 'A demo that plays only when you open the app itself, not when a friend borrows a part.', ai: 'Lets one file be both a library and a quick command-line check.' },
      { term: '%autoreload', means: 'Makes the kernel reload changed modules before running each cell.', everyday: 'A newspaper that swaps in the latest edition each time you look.', ai: 'Edit your .py in an editor and keep the big dataset loaded in the notebook.' },
    ],
    lines: span(code, '# %% reusable code', '[label(s) for s in stars]'),
    facts: [
      { label: 'Out[2]', value: '[1, 0, 1, 0, 0, 1]' },
      { label: 'After edit', value: '[1, 0, 0, 0, 0, 1]', hot: true },
      { label: 'Restart needed', value: 'no', hint: 'autoreload' },
    ],
    view: () => row(
      col(
        codeBox(PY_TEXTSTATS, 'python', 'textstats.py'),
        output('$ python textstats.py\n[1, 0, 1, 0, 0, 1]', { title: 'Terminal', tone: (i) => (i === 0 ? 'b' : '') }),
      ),
      notebook({ file: 'explore.ipynb', width: 440, cells: [
        { code: '%load_ext autoreload\n%autoreload 2', n: 1 },
        { code: 'from textstats import label\nstars = [5, 2, 4, 1, 3, 5]\n[label(s) for s in stars]', n: 2, outs: [{ out: 2, text: '[1, 0, 1, 0, 0, 1]' }] },
        { code: '[label(s) for s in stars]', n: 3, outs: [{ out: 3, text: '[1, 0, 0, 0, 0, 1]' }], tone: 'hot',
          tag: 'after threshold=4 → 5 was saved in textstats.py' },
      ] }),
    ),
  },
  {
    label: 'In AI',
    title: 'Where AI people use notebooks',
    kind: 'Why it matters',
    body: [
      'Notebooks are the <strong>exploration</strong> tool: look at the data, plot it, try a model on a small sample, compare a few settings, and write down what you saw. Many tutorials, papers and Kaggle solutions are shared as notebooks.',
      'Long or repeated jobs (training for hours, a nightly data pipeline, a web API) run as <strong>scripts</strong> instead: <code>python train.py</code> on a server, started by a scheduler, with no browser open. The same <code>textstats.py</code> feeds both.',
      'You will meet notebooks in several places: Jupyter and JupyterLab on your own computer, VS Code (which opens .ipynb files), and hosted ones in the browser such as Google Colab and Kaggle Notebooks.',
    ],
    example: { steps: [
      'Explore in <code>explore.ipynb</code>: 6 reviews, mean 3.33 stars.',
      'Move <code>label()</code> to <code>textstats.py</code>.',
      '<code>train.py</code> imports it and labels every review: <code>{1: 3, 0: 3}</code>, 3 positive and 3 not.',
      'Run it from a terminal or with <code>!python train.py</code> in a cell.',
    ] },
    note: { title: 'Next', text: 'In the coming lessons, every NumPy, pandas, Matplotlib and scikit-learn example can be typed into a notebook cell, one step at a time.' },
    plain: [
      { term: 'exploration', means: 'Trying things quickly to learn about the data or a model, before building for real.', everyday: 'Sketching on scrap paper before painting the wall.', ai: 'Finding bad labels, odd values or a good baseline model.' },
      { term: 'script', means: 'A .py file run from start to end with python file.py, no page and no hidden state.', everyday: 'A recipe card the whole kitchen follows the same way every time.', ai: 'Training, evaluation and data pipelines run as scripts on servers.' },
      { term: 'hosted notebook (Colab, Kaggle)', means: 'A notebook that runs on someone else’s computer, opened in your browser.', everyday: 'Using a library’s computer instead of buying one.', ai: 'A quick way to try a model when your own laptop is too small.' },
    ],
    lines: span(code, '# %% from notebook', '!python train.py'),
    facts: [
      { label: 'Explore', value: 'notebook' },
      { label: 'Reuse', value: '.py module' },
      { label: 'Run for real', value: 'script', hot: true },
      { label: 'Labels', value: '{1: 3, 0: 3}' },
    ],
    view: () => {
      const n = (id: string, x: number, label: string, sub: string, tone?: Tone) => ({ id, x, y: 34, box: 150, label, sub, tone });
      return col(
        graph({ w: 900, h: 76, nodes: [
          n('nb', 90, 'explore.ipynb', 'look, plot, try', 'hot'),
          n('mod', 340, 'textstats.py', 'reusable functions', 'a'),
          n('train', 590, 'train.py', 'python train.py', 'keep'),
          n('srv', 820, 'server / GPU', 'long runs, scheduled'),
        ], edges: [
          { from: 'nb', to: 'mod', dir: true, label: 'move code' },
          { from: 'mod', to: 'train', dir: true, label: 'import' },
          { from: 'train', to: 'srv', dir: true, label: 'run' },
        ] }),
        row(
          table({ title: 'where notebooks run', cols: ['tool', 'runs on'], rows: [
            ['Jupyter / JupyterLab', 'your computer'], ['VS Code', 'your computer'],
            ['Google Colab', 'Google’s machines'], ['Kaggle Notebooks', 'Kaggle’s machines'],
          ] }),
          col(
            codeBox(PY_TRAIN, 'python', 'train.py'),
            output('$ python train.py\n{1: 3, 0: 3}', { title: 'Terminal', tone: (i) => (i === 0 ? 'b' : 'keep') }),
          ),
        ),
      );
    },
  },
  {
    label: 'Run as a job',
    title: 'Run a notebook as a job: nbconvert and papermill',
    kind: 'Step',
    body: [
      'A notebook can run with no browser at all. <code>jupyter nbconvert --to notebook --execute explore.ipynb --output ran.ipynb</code> starts a kernel, runs every cell top to bottom (a true Restart &amp; Run All) and saves a copy with the outputs filled in.',
      '<strong>papermill</strong> adds parameters. Tag one cell <code>parameters</code> (here <code>threshold = 4</code>), then <code>papermill explore.ipynb strict.ipynb -p threshold 5</code> inserts a new cell, <code># Parameters</code> / <code>threshold = 5</code>, right after it and runs the lot. The saved copy shows <code>5 2</code>: 2 reviews have 5 stars.',
      'Before you commit a notebook to git, clear its outputs with <code>jupyter nbconvert --clear-output --inplace</code> (or the nbstripout tool), so diffs show code changes, not changed numbers and pictures. Here <code>ran.ipynb</code> went from 1,652 to 1,553 bytes; with charts the saving is far bigger.',
    ],
    example: { steps: [
      'explore.ipynb: 3 cells, threshold = 4 in the tagged cell.',
      'nbconvert --execute → ran.ipynb prints <code>4 3</code>.',
      'papermill -p threshold 5 → strict.ipynb prints <code>5 2</code>, with the injected cell visible.',
      'A loop over thresholds 3, 4, 5 gives 4, 3 and 2 good reviews (practice 5).',
    ] },
    note: { title: 'In AI', text: 'Teams run report notebooks every night with papermill, test that tutorial notebooks still run in CI with nbconvert --execute, and keep a saved, executed copy of each run as a record of exactly what was computed.' },
    plain: [
      { term: 'nbconvert --execute', means: 'Runs every cell of a notebook in a fresh kernel from a terminal and saves the result.', everyday: 'Pressing play on a recorded set of steps with nobody watching.', ai: 'Checks in CI that a notebook still runs from top to bottom.' },
      { term: 'papermill', means: 'Runs a notebook with parameters you pass in, saving a new copy for each run.', everyday: 'A form letter printed once per name on the list.', ai: 'Run the same analysis for each model, date or dataset.' },
      { term: 'parameters cell', means: 'The cell tagged “parameters”; papermill puts the new values in a cell right after it.', everyday: 'The settings page at the front of a report.', ai: 'Holds the threshold, date range or model name to change per run.' },
      { term: 'clear outputs', means: 'Removes saved results from the file so only the code is stored.', everyday: 'Wiping the whiteboard before you photograph the plan.', ai: 'Keeps git diffs readable and repositories small.' },
    ],
    lines: span(code, '# %% run a notebook as a job', '--clear-output'),
    facts: [
      { label: 'nbconvert run', value: '4 3' },
      { label: 'papermill -p threshold 5', value: '5 2', hot: true },
      { label: 'Cleared', value: '1,652 → 1,553 B' },
    ],
    view: () => row(
      col(
        output(JOB_TERM, { title: 'Terminal', tone: (i) => (i === 0 || i === 3 || i === 7 ? 'b' : '') }),
        table({ title: 'three files', cols: ['file', 'made by', 'prints'], wave: true,
          rows: [['explore.ipynb', 'you', 'nothing yet'], ['ran.ipynb', 'nbconvert --execute', '4 3'], ['strict.ipynb', 'papermill -p threshold 5', '5 2']],
          rowTone: (i) => (i === 2 ? 'keep' : '') }),
      ),
      notebook({ file: 'strict.ipynb', width: 470, cells: [
        { md: '<div style="font-size:19px;font-weight:700;margin:2px 0">Review stars</div>' },
        { code: 'threshold = 4', n: 1, tag: 'tag: parameters' },
        { code: '# Parameters\nthreshold = 5', n: 2, tone: 'hot', tag: 'tag: injected-parameters (added by papermill)' },
        { code: 'stars = [5, 2, 4, 1, 3, 5]\ngood = [s for s in stars if s >= threshold]\nprint(threshold, len(good))', n: 3, outs: [{ stream: '5 2' }], tone: 'keep' },
      ], caption: 'Run with papermill 2.7 and nbconvert 7.18.' }),
    ),
  },
  {
    label: 'Debug & display',
    title: 'Debug a failed cell, and the magics you use every week',
    kind: 'Toolkit',
    body: [
      'When a cell fails, run <code>%debug</code> in the next cell. It opens the debugger (ipdb) at the line that failed: <code>p a, b</code> printed (3, 0), so the bug is the zero; <code>u</code> moved up to the caller; <code>q</code> quits. <code>%xmode Minimal</code> shortens tracebacks to one line, <code>%xmode Context</code> brings them back, and <code>%pdb on</code> opens the debugger on every error.',
      '<code>display()</code> from IPython.display sends output in several formats at once; the page shows the richest one it supports, here formatted Markdown. <code>%matplotlib inline</code> draws charts under the cell as PNG images. <code>%env</code> sets an environment variable for the kernel, such as a model name or a cache folder.',
      '<code>%%writefile stats.py</code> saves a cell as a file, and <code>%run stats.py</code> runs a file inside the kernel, so its names (stars) stay available afterwards. They are the bridge from notebook experiments to reusable scripts (step 11).',
    ],
    example: { title: 'Debugging a failed cell', steps: [
      'Read the last line of the error first.',
      'Run %debug in a new cell.',
      'p name to inspect values; u and d to move between frames.',
      'q to quit, fix the cause, then Restart & Run All.',
    ] },
    note: { title: 'Watch out', text: 'Never leave %env with a real API key in a shared notebook: the cell, and often its output, are saved in the .ipynb file. Read secrets from the environment or a .env file that is not committed.' },
    plain: [
      { term: '%debug', means: 'Opens the debugger at the place the last error happened.', everyday: 'Rewinding a match to the moment of the foul.', ai: 'Finding a shape bug.' },
      { term: 'display()', means: 'Shows an object in its richest format.', everyday: 'Showing a photo, not describing it.', ai: 'Tables, Markdown, images.' },
      { term: '%run', means: 'Runs a Python file inside the current kernel.', everyday: 'Reading a recipe card aloud in your own kitchen.', ai: 'Reuse training scripts.' },
    ],
    lines: span(code, '# %% debugging and display', 'plt.plot([1, 2, 3]);'),
    facts: [
      { label: 'Error', value: 'ZeroDivisionError' },
      { label: 'ipdb> p a, b', value: '(3, 0)', hot: true },
      { label: 'display(Markdown)', value: 'text/markdown' },
      { label: '%run stats.py', value: 'mean 3.67' },
    ],
    view: () => row(
      table({ title: 'magics in this step', cols: ['does'], lead: (i) => ['%xmode', '%debug', 'display()', '%env', '%%writefile', '%run', '%matplotlib inline'][i],
        rows: [['traceback length'], ['debugger at the error'], ['rich output'], ['set an env variable'], ['save a cell as a file'], ['run a file in the kernel'], ['charts under cells']], rowTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_DEBUG, 'python', 'debug_display.ipynb'), output(OUT_DEBUG, { title: 'Cells and outputs', tone: (i) => (i === 3 ? 'drop' : i === 8 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Twelve questions interviewers ask about notebooks',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Notebook questions are usually about habits: 2 (hidden state), 3 (the wrong Python), 6 (notebook or script) and 8 (reproducibility). Interviewers ask them to find out whether your results can be trusted and rerun by someone else.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'In a take-home task, the notebook you hand in is judged on whether it runs top to bottom in a fresh kernel. Restart and run all before you send it, and say which Python and package versions you used.' },
    view: () => row(col(...NB_QA.slice(0, 6)), col(...NB_QA.slice(6))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise in your own notebook before you look at the answers. Exercises 1 to 3 are cells run in a real kernel, in this order; 4 and 5 are a script (the last part of the code panel) run in the folder from step 13.',
      'Exercise 1 has the trick: _ is read before the new result is stored, so it is 20, not 40. Exercise 2 is one run on this machine: about 346 μs per loop, and yours will differ.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run the cell.',
      'Write the code without looking at the solution.',
      'Compare with the cells and the P4 and P5 lines.',
      'Change one thing and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Add a second parameter, the stars list itself, and use papermill to run the notebook for two different review sets. Then open both executed copies and compare their outputs from a script.' },
    lines: span(code, '# %% practice', 'print("P5"'),
    view: () => row(
      col(...NB_PRACTICE_CARDS),
      col(
        notebook({ file: 'practice.ipynb', width: 520, pw: 52, cells: [
          { code: 'stars = [5, 2, 4, 1, 3, 5]\nsum(stars)', n: 1, outs: [{ out: 1, text: '20' }] },
          { code: 'Out[1] * 2, _', n: 2, outs: [{ out: 2, text: '(40, 20)' }], tone: 'hot' },
          { code: 'In[1]', n: 3, outs: [{ out: 3, text: "'stars = [5, 2, 4, 1, 3, 5]\\nsum(stars)'" }] },
          { code: '%%timeit -n 100 -r 3\nsum(s * s for s in range(10_000))', n: 4, outs: [{ stream: '346 μs ± 1.18 μs per loop (mean ± std. dev. of 3 runs, 100 loops each)' }] },
          { code: "%reset -f\n'stars' in dir()", n: 5, outs: [{ out: 5, text: 'False' }], tone: 'keep' },
        ] }),
        codeBox(PY_P45, 'python', 'runs.py'),
        output(OUT_P45, { title: 'Answers', tone: (i) => (i === 1 ? 'keep' : '') }),
      ),
    ),
  },
  ],
};
