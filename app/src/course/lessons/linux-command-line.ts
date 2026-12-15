// 02 · Linux & the command line: the shell, folders and paths, files,
// reading and searching logs, pipes, redirection, permissions, processes,
// environment variables, working on a remote GPU server, shell scripts and
// exit codes, curl, then ten interview questions and five practice exercises.
//
// Drawn as flat 2D diagrams: the folder tree, `ls -l` columns, rwx bits,
// a pipeline with the data shrinking, stdout/stderr arrows, local ↔ server.
// Every terminal below is real: run with bash 3.2 on this Mac, in a demo
// folder, on a real terminal (pty). Only two things are edited: the start of
// a long folder path is cut to "…", and in step 9 a `sleep 1` and bash's
// "Terminated" notice are left out. macOS tools differ a little from Linux
// ones (the @ in ls -l, spacing in wc / uniq, rsync wording); notes say so.
// The scripts, curl and practice terminals were run with bash 5.2 on Linux;
// the curl server was a local python3 -m http.server.

import type { Lesson } from '../types';
import { callout, code as codeBox, col, graph, output, row, table, cells } from '../views';
import type { GraphEdge, GraphNode, Tone } from '../views';

// ---------------------------------------------------------------- real terminals
const T1 = `$ echo "Hello from the shell"
Hello from the shell
$ date +%Y-%m-%d
2026-12-08
$ python3 --version
Python 3.10.16
$ ls
README.txt      models          train.log
data            scripts         train.sh
$ ls -F
README.txt      models/         train.log
data/           scripts/        train.sh*
$ ls -l data
total 32
-rw-r--r--@ 1 yaminyasin  wheel   2503 Dec  8 09:18 test.csv
-rw-r--r--@ 1 yaminyasin  wheel  10303 Dec  8 09:18 train.csv`;

const T2 = `$ pwd
…/agent-linux/ai-project
$ ls
README.txt      models          train.log
data            scripts         train.sh
$ cd data
$ pwd
…/agent-linux/ai-project/data
$ ls
test.csv        train.csv
$ cd ..
$ ls models
model.pt
$ cd ~
$ pwd
/Users/yaminyasin
$ cd -
…/agent-linux/ai-project`;

const T3 = `$ mkdir -p runs/run1
$ cp README.txt runs/run1/
$ ls runs/run1
README.txt
$ mv runs/run1 runs/first
$ ls runs
first
$ cp -r data data_copy
$ ls
README.txt      models          train.log
data            runs            train.sh
data_copy       scripts
$ rm -r data_copy
$ ls
README.txt      runs            train.sh
data            scripts
models          train.log`;

const T4 = `$ head -n 3 train.log
epoch 1 step 100 loss 2.160
epoch 1 step 200 loss 1.944
WARNING: GPU memory at 92%
$ tail -n 2 train.log
epoch 3 step 500 loss 0.493
epoch 3 done  val_loss 0.543
$ wc -l train.log
      25 train.log
$ wc -l data/train.csv data/test.csv
     801 data/train.csv
     201 data/test.csv
    1002 total
$ head -n 3 data/train.csv
text,label
review 1,1
review 2,0
$ du -sh data models
 16K    data
4.1M    models`;

const T5 = `$ grep "val_loss" train.log
epoch 1 done  val_loss 1.467
epoch 2 done  val_loss 0.886
epoch 3 done  val_loss 0.543
$ grep -c "WARNING" train.log
6
$ grep -n "ERROR" train.log
10:ERROR: NaN in batch 731, skipped
$ grep -i "nan" train.log
ERROR: NaN in batch 731, skipped
$ find . -name "*.csv"
./data/test.csv
./data/train.csv
$ find . -size +1M
./models/model.pt`;

const T6 = `$ cat train.log | wc -l
      25
$ grep -v "^epoch" train.log | wc -l
       7
$ grep -v "^epoch" train.log | sort | uniq -c
   1 ERROR: NaN in batch 731, skipped
   5 WARNING: GPU memory at 92%
   1 WARNING: slow batch
$ grep -v "^epoch" train.log | sort | uniq -c | sort -rn | head -n 1
   5 WARNING: GPU memory at 92%
$ grep "val_loss" train.log | tail -n 1
epoch 3 done  val_loss 0.543`;

const T7 = `$ echo "run 1: lr 0.001" > notes.txt
$ echo "run 2: lr 0.01" >> notes.txt
$ cat notes.txt
run 1: lr 0.001
run 2: lr 0.01
$ python3 scripts/train.py
training...
loss 0.42
warning: no GPU, using CPU
$ python3 scripts/train.py > out.log
warning: no GPU, using CPU
$ cat out.log
training...
loss 0.42
$ python3 scripts/train.py > out.log 2> err.log
$ cat err.log
warning: no GPU, using CPU
$ python3 scripts/train.py > all.log 2>&1
$ wc -l < all.log
       3`;

const T8 = `$ ls -l scripts
total 16
-rw-r--r--@ 1 yaminyasin  wheel   30 Dec  8 09:18 setup.sh
-rw-r--r--@ 1 yaminyasin  wheel  104 Dec  8 09:18 train.py
$ ./scripts/setup.sh
bash: ./scripts/setup.sh: Permission denied
$ chmod +x scripts/setup.sh
$ ls -l scripts/setup.sh
-rwxr-xr-x@ 1 yaminyasin  wheel  30 Dec  8 09:18 scripts/setup.sh
$ ./scripts/setup.sh
setup done
$ chmod 600 notes.txt
$ ls -l notes.txt
-rw-------@ 1 yaminyasin  wheel  31 Dec  8 09:18 notes.txt`;

const T9 = `$ nohup ./train.sh > run.out 2>&1 &
$ jobs
[1]+  Running                 nohup ./train.sh > run.out 2>&1 &
$ sleep 25
$ ps -o pid,etime,command -p $!
  PID ELAPSED COMMAND
78052   00:25 /bin/bash ./train.sh
$ cat run.out
epoch 1 loss 0.8
epoch 2 loss 0.7
$ kill %1
$ jobs`;

const T10 = `$ echo $HOME
/Users/yaminyasin
$ export PATH="/usr/local/bin:/usr/bin:/bin"
$ echo $PATH | tr ':' '\\n'
/usr/local/bin
/usr/bin
/bin
$ which python3 ls
/usr/local/bin/python3
/bin/ls
$ export HF_TOKEN="hf_demo_not_real"
$ printenv HF_TOKEN
hf_demo_not_real
$ python3 -c 'import os; print(os.getenv("HF_TOKEN"))'
hf_demo_not_real
$ unset HF_TOKEN
$ python3 -c 'import os; print(os.getenv("HF_TOKEN"))'
None`;

const T11 = `$ mkdir -p ../server_copy
$ rsync -av data/ ../server_copy/data/
Transfer starting: 3 files
./
test.csv
train.csv

sent 13041 bytes  received 70 bytes  1846619 bytes/sec
total size is 12806  speedup is 0.98
$ rsync -av data/ ../server_copy/data/
Transfer starting: 3 files

sent 137 bytes  received 20 bytes  38292 bytes/sec
total size is 12806  speedup is 81.57`;


// The pipeline of step 6, typed over four lines (a line that ends in | goes on).
const PIPE = `cat train.log |
  grep -v "^epoch" |
  sort | uniq -c |
  sort -rn | head -n 2`;
const PIPE_OUT = `   5 WARNING: GPU memory at 92%
   1 WARNING: slow batch`;
/** Two lines of T6: the counts before and after the filter. */
const T6_COUNTS = T6.split('\n').slice(0, 4).join('\n');

// Not run: there is no real server here. Shown to read, not as output.
const SERVER = `ssh you@gpu-box
nvidia-smi
scp data/train.csv you@gpu-box:~/ai-project/data/
rsync -av data/ you@gpu-box:~/ai-project/data/
exit`;

// ---------------------------------------------------------------- code panel
/** The commands of a transcript (the lines that start with "$ "). */
// scripts, curl and the practice: bash 5.2 on Linux
const SCRIPT = `#!/usr/bin/env bash
set -euo pipefail                  # stop at the first error
for lr in 0.1 0.01 0.001; do
  echo "training with lr=$lr"
  echo "lr=$lr loss=$(python3 -c "print(round(1 + $lr * 3, 2))")" >> runs.log
done
echo "done: $(wc -l < runs.log) runs"`;
const T12 = `$ chmod +x run_lrs.sh
$ ./run_lrs.sh
training with lr=0.1
training with lr=0.01
training with lr=0.001
done: 3 runs
$ cat runs.log
lr=0.1 loss=1.3
lr=0.01 loss=1.03
lr=0.001 loss=1.0
$ grep -q dog notes.txt; echo $?
1
$ grep -q cat notes.txt && echo found
found
$ ls missing.txt 2>/dev/null || echo 'no file, using defaults'
no file, using defaults`;
const T13 = `$ curl -s localhost:8765/health.json
{"status": "ok", "model": "tiny"}
$ curl -s -o /dev/null -w '%{http_code}\\n' localhost:8765/health.json
200
$ curl -s -o /dev/null -w '%{http_code}\\n' localhost:8765/missing
404
$ curl -s localhost:8765/health.json | python3 -m json.tool
{
    "status": "ok",
    "model": "tiny"
}`;
const TP = `# P1: the most common errors in a log
$ grep ERROR app.log | awk '{print $4}' | sort | uniq -c | sort -rn
      3 Timeout
      2 RateLimit
      1 KeyError
# P2: model files over 1 MB, and their total size
$ find runs -name '*.pt' -size +1M
runs/b/best.pt
runs/a/model.pt
$ find runs -name '*.pt' -size +1M -exec du -ch {} + | tail -1
4.8M	total
# P3: count the rows of every CSV at once
$ find data -name '*.csv' | sort | xargs wc -l
 2 data/test.csv
 3 data/train.csv
 5 total
# P4: last 2 lines of the log, then the count of each level
$ tail -n 2 app.log
2026-12-15 10:00:08 ERROR KeyError missing field
2026-12-15 10:00:09 ERROR RateLimit from API
$ awk '{print $3}' app.log | sort | uniq -c
      6 ERROR
      2 INFO
      1 WARN
# P5: did the command work? use the exit code
$ grep -q ERROR app.log && echo "errors found, exit code $?"
errors found, exit code 0
$ grep -q CRITICAL app.log || echo "no CRITICAL, exit code $?"
no CRITICAL, exit code 1`;

const cmds = (t: string) => t.split('\n').filter((l) => l.startsWith('$ ')).map((l) => l.slice(2)).join('\n');

const parts: [string, string][] = [
  ['# 1 the shell: a command, a flag, an argument', cmds(T1)],
  ['# 2 moving around: where am I, what is here', cmds(T2)],
  ['# 3 make, copy, move, delete', cmds(T3)],
  ['# 4 read a file without opening an editor', cmds(T4)],
  ['# 5 search inside files, and for files', cmds(T5)],
  ['# 6 pipes: one output becomes the next input', `${cmds(T6)}\n${PIPE}`],
  ['# 7 redirect output into files', cmds(T7)],
  ['# 8 permissions: who may read, write, run', cmds(T8)],
  ['# 9 a long job in the background', cmds(T9)],
  ['# 10 environment variables and PATH', cmds(T10)],
  ['# 11 a remote server (not run here)', `${SERVER}\n# run here, into a local folder:\n${cmds(T11)}`],
  ['# 12 a script: loops, variables, exit codes', `# run_lrs.sh\n${SCRIPT}\n# then, in the terminal:\n${cmds(T12)}`],
  ['# 13 curl: talk to a web API', cmds(T13)],
  ['# practice: a log, some checkpoints, two CSVs', TP.split('\n').filter((l) => l.startsWith('$ ') || l.startsWith('# P')).map((l) => l.replace(/^\$ /, '')).join('\n')],
];
const code = parts.map(([h, s]) => `${h}\n${s}`).join('\n\n');
/** Code-panel lines of part k (its comment line and its commands). */
function block(k: number): number[] {
  let start = 1;
  for (let i = 0; i < k; i += 1) start += parts[i][1].split('\n').length + 2;
  return Array.from({ length: parts[k][1].split('\n').length + 1 }, (_, i) => start + i);
}

// ---------------------------------------------------------------- diagram helpers
/** A real terminal: typed commands in violet; `mark` tints chosen lines. */
function term(text: string, mark: Record<string, Tone> = {}, title = 'Terminal · bash'): string {
  const lines = text.split('\n');
  return output(text, { title, tone: (i) => mark[lines[i]] ?? (lines[i].startsWith('$ ') ? 'b' : '') });
}

/** Boxes in a line, left to right, joined by arrows (for flows and pipelines). */
function flow(items: { label: string; sub?: string; tone?: Tone; dim?: boolean }[], o: { title?: string; gap?: number; y?: number; edge?: (i: number) => Partial<GraphEdge> } = {}): string {
  const gap = o.gap ?? 34, y = o.y ?? 22;
  let x = 4;
  const nodes: GraphNode[] = items.map((it, i) => {
    const box = it.label.length * 8 + 20;
    // Room for the sub text too, which can be wider than its box.
    const half = Math.max(box / 2, (it.sub?.length ?? 0) * 3.4 + 4);
    const n: GraphNode = { id: `n${i}`, x: x + half, y, box, label: it.label, sub: it.sub, tone: it.tone, dim: it.dim };
    x += half * 2 + gap;
    return n;
  });
  const edges: GraphEdge[] = items.slice(1).map((_, i) => ({ from: `n${i}`, to: `n${i + 1}`, dir: true, ...o.edge?.(i) }));
  return graph({ w: x - gap + 4, h: y + 40, nodes, edges, title: o.title });
}

// ---------------------------------------------------------------- interview and practice
const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const LX_QA = [
  card('1. Absolute versus relative path?', 'An absolute path starts at the root, /, and works from anywhere. A relative path starts where you are: data/train.csv, ../notes, ~ for home (step 2). Scripts that cd around should use absolute paths or paths relative to the script.'),
  card('2. How do you find something in a big log?', 'grep for lines that match, -i to ignore case, -n for line numbers, -r through folders; tail -f to follow a live log; less to scroll (steps 4 and 5). Chain them: grep ERROR app.log | awk … | sort | uniq -c counted the error types (practice 1).'),
  card('3. What is a pipe, and what is redirection?', 'A pipe | sends one command’s output into the next command’s input (step 6). Redirection sends it to a file: &gt; replaces, &gt;&gt; appends, 2&gt; captures errors, 2&gt;&amp;1 merges errors into output (step 7).'),
  card('4. Explain chmod 755.', 'Three digits for owner, group, others; each is read 4 + write 2 + run 1. 7 = rwx for you, 5 = r-x for the rest (step 8). A script needs x to run: chmod +x run_lrs.sh (step 12).'),
  card('5. How do you keep training running after you log out?', 'nohup … &amp; with output redirected to a log, or a tmux / screen session you can reattach to (steps 9 and 11). ps and top show it; kill PID stops it politely, kill -9 forces it.'),
  card('6. What is an environment variable, and PATH?', 'A named setting every program you start can read: export API_KEY=… (step 10). PATH lists the folders searched for commands, which is why which python can point at your venv. Keep secrets in env vars, not in code.'),
  card('7. What is an exit code?', '0 means success, anything else failure; $? holds the last one. grep with no match exits 1 (step 12). &amp;&amp; and || branch on it, set -e stops a script at the first failure, and CI passes or fails on it.'),
  card('8. How do you check disk space and big files?', 'df -h shows free space per disk; du -sh folder shows how much a folder uses; find runs -name "*.pt" -size +1M lists big checkpoints, 4.8M in total here (practice 2). Full disks are a top cause of crashed training runs.'),
  card('9. How do you test an API from the terminal?', 'curl -s URL prints the body; -w "%{http_code}" prints the status: 200 OK, 404 not found (step 13). Add -H for headers like the API key and -d for a JSON body; pipe into jq or json.tool to read it.'),
  card('10. How do you run a job every night?', 'cron: crontab -e and a line like 0 2 * * * /home/you/eval.sh &gt;&gt; eval.log 2&gt;&amp;1 runs it at 2:00 every day. Use absolute paths, because cron starts with a tiny PATH. On a team, a scheduler or CI job is easier to watch.'),
];

const LX_PRACTICE = [
  card('1. Top errors', 'From app.log, count each kind of ERROR (the 4th word) and list them most first, with one pipeline.'),
  card('2. Big checkpoints', 'Find every .pt file over 1 MB under runs/, then print their total size on one line.'),
  card('3. Rows in every CSV', 'Count the lines (header included) of every CSV under data/ in one command, with a total.'),
  card('4. Quick log check', 'Show the last 2 lines of app.log, then how many lines each level (INFO, WARN, ERROR) has.'),
  card('5. Exit codes', 'Use grep -q with && and || to print a message only when app.log has ERROR lines, and another only when it has no CRITICAL lines. What exit code does each grep give?'),
  card('6. Say it out loud', 'Explain to a teammate how you would start a 10-hour training run on a GPU server so it survives your laptop closing, and how you would check on it later.', 'keep'),
];

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '02-linux-command-line',
  lang: 'bash',
  code,
  factsTitle: 'Key facts',
  factsFoot: 'Every terminal here is real (bash on a Mac). Linux prints nearly the same; small differences are named in the notes.',
  steps: [
  {
    label: 'The shell',
    title: 'The shell: you type a command, it runs it',
    kind: 'Concept',
    body: [
      'A <strong>terminal</strong> is the window you type in. Inside it runs the <strong>shell</strong>: a program that reads one line you type, runs it, and prints what comes back. The most common shell on Linux is <strong>bash</strong>. The <code>$</code> at the start of a line is the <em>prompt</em>: the shell is waiting for you.',
      'Each line you type is a <strong>command</strong>. It starts with the program’s name, then extra words. A word that starts with a dash, like <code>-l</code>, is a <strong>flag</strong>: it changes how the program works. A plain word, like <code>data</code>, is an <strong>argument</strong>: what the program should work on.',
      'So <code>ls</code> lists the files here, <code>ls -F</code> adds a <code>/</code> after folders and a <code>*</code> after programs you can run, and <code>ls -l data</code> lists the folder <em>data</em> in the <em>long</em> form, one file per line with its size and date.',
    ],
    example: { title: 'Read ls -l data, word by word', steps: [
      '<code>ls</code>: the command (the program “list”).',
      '<code>-l</code>: a flag, “long form”: one line per file.',
      '<code>data</code>: the argument, the folder to list.',
      'Output: two files, test.csv (2,503 bytes) and train.csv (10,303 bytes).',
    ] },
    note: { title: 'In AI work', text: 'GPU servers in the cloud run Linux and usually have no screen or mouse: the terminal is the only way in. Training, checking the GPU and reading logs are all commands like these.' },
    plain: [
      { term: 'terminal', means: 'A window where you type text commands instead of clicking.', everyday: 'A chat window with your computer.', ai: 'Your only window into a cloud GPU server.' },
      { term: 'shell (bash)', means: 'The program inside the terminal that reads each command and runs it.', everyday: 'A waiter who takes your order and brings it from the kitchen.', ai: 'bash is the default on almost every Linux server you train on.' },
      { term: 'command', means: 'One line you type: a program’s name plus extra words.', everyday: 'One order: “coffee, large, to go”.', ai: '<code>python3 train.py</code> is a command.' },
      { term: 'flag / argument', means: 'A flag (starts with -) changes how it runs; an argument says what to work on.', everyday: '“large” is a flag; “coffee” is the argument.', ai: '<code>python3 train.py --epochs 3</code>: train.py is an argument, --epochs 3 a flag with a value.' },
    ],
    lines: block(0),
    facts: [
      { label: 'Prompt', value: '$', hint: 'waiting for you' },
      { label: 'Command', value: 'ls', hot: true },
      { label: 'Flag', value: '-l', hint: 'long form' },
      { label: 'Argument', value: 'data' },
    ],
    view: () => row(
      col(
        flow([
          { label: 'you', sub: 'types', tone: 'b' },
          { label: 'terminal', sub: 'window' },
          { label: 'bash', sub: 'reads + runs', tone: 'hot' },
          { label: 'ls, python3', sub: 'programs' },
        ], { title: 'who does what', gap: 18 }),
        flow([
          { label: 'ls', sub: 'command', tone: 'hot' },
          { label: '-l', sub: 'flag', tone: 'a' },
          { label: 'data', sub: 'argument', tone: 'keep' },
        ], { title: 'one command, three parts', gap: 30, edge: () => ({ dir: false, dash: true }) }),
        callout('A word with a dash changes <em>how</em>. A plain word says <em>what</em>.'),
      ),
      term(T1, { 'data/           scripts/        train.sh*': 'keep', 'README.txt      models/         train.log': 'keep' }),
    ),
  },
  {
    label: 'Paths',
    title: 'Moving around: folders, paths and where you are',
    kind: 'Concept',
    body: [
      'Files live in <strong>folders</strong> (Linux also calls them <em>directories</em>), and folders sit inside folders, like a tree upside down. The top is <code>/</code>, the <strong>root</strong>. On a Linux server your own folder, your <strong>home</strong>, is usually <code>/home/you</code>, and <code>~</code> is a short name for it.',
      'A <strong>path</strong> is the address of a file: the folders to walk through, joined by <code>/</code>. An <strong>absolute</strong> path starts at <code>/</code> and works from anywhere. A <strong>relative</strong> path starts from the folder you are in now: from <em>ai-project</em>, plain <code>data</code> means <em>ai-project/data</em>. <code>..</code> means “one folder up” and <code>.</code> means “this folder”.',
      'Three commands move you: <code>pwd</code> prints where you are, <code>ls</code> shows what is here, <code>cd</code> goes somewhere. <code>cd -</code> jumps back to the folder you were in before.',
    ],
    example: { title: 'From ai-project, go to data and back', steps: [
      '<code>pwd</code> → …/ai-project. You are here.',
      '<code>cd data</code> (relative) → now …/ai-project/data. <code>ls</code> shows the two CSV files.',
      '<code>cd ..</code> → one folder up, back in ai-project.',
      '<code>cd ~</code> → home. <code>cd -</code> → back to ai-project.',
    ] },
    note: { title: 'About the paths shown', text: 'The demo ran in a long temporary folder, so “…” stands for the start of the path, cut to fit. On this Mac home is /Users/yaminyasin; on a Linux server it is /home/<name>.' },
    plain: [
      { term: 'path', means: 'The address of a file: the folders to walk through, joined by /.', everyday: 'A street address: country / city / street / house.', ai: '<code>data/train.csv</code> is the path you pass to a training script.' },
      { term: 'absolute vs relative', means: 'Absolute starts at / and works from anywhere; relative starts from where you are now.', everyday: 'A full postal address vs “two doors down from here”.', ai: 'A script run from the wrong folder fails with “file not found” on a relative path.' },
      { term: 'home ~', means: 'Your own folder on the machine; ~ is a short name for it.', everyday: 'Your own room in a shared house.', ai: 'On a GPU server, your code and datasets usually live under ~.' },
    ],
    lines: block(1),
    facts: [
      { label: 'Where am I?', value: 'pwd', hot: true },
      { label: 'Go into', value: 'cd data' },
      { label: 'One up', value: 'cd ..' },
      { label: 'Home', value: '~' },
    ],
    view: () => row(
      col(
        graph({ w: 440, h: 234, title: 'the folder tree on a Linux server',
          nodes: [
            { id: 'root', x: 200, y: 18, box: 40, label: '/' },
            { id: 'home', x: 200, y: 64, box: 60, label: 'home' },
            { id: 'usr', x: 330, y: 64, box: 50, label: 'usr', dim: true },
            { id: 'you', x: 200, y: 110, box: 84, label: 'you = ~' },
            { id: 'proj', x: 200, y: 158, box: 110, label: 'ai-project', tone: 'hot' },
            { id: 'data', x: 46, y: 216, box: 58, label: 'data', tone: 'keep' },
            { id: 'models', x: 136, y: 216, box: 70, label: 'models' },
            { id: 'scripts', x: 236, y: 216, box: 78, label: 'scripts' },
            { id: 'log', x: 350, y: 216, box: 94, label: 'train.log' },
          ],
          edges: [
            { from: 'root', to: 'home', tone: 'a' }, { from: 'root', to: 'usr', dim: true },
            { from: 'home', to: 'you', tone: 'a' }, { from: 'you', to: 'proj', tone: 'a' },
            { from: 'proj', to: 'data', tone: 'keep' }, { from: 'proj', to: 'models' },
            { from: 'proj', to: 'scripts' }, { from: 'proj', to: 'log' },
          ] }),
        table({ title: 'standing in ai-project', cols: ['you type', 'kind', 'goes to'], wave: true,
          rows: [['/home/you/ai-project/data', 'absolute', 'data, from anywhere'], ['data', 'relative', 'ai-project/data'],
            ['..', 'relative', 'one up: you'], ['~', 'home', '/home/you']],
          cellTone: (i, j) => (j === 1 ? (i === 0 ? 'a' : i === 3 ? 'b' : 'keep') : ''),
          caption: 'Amber edges + green edge: the absolute path. Green edge only: the relative one.' }),
      ),
      term(T2, { '…/agent-linux/ai-project': 'hot', '…/agent-linux/ai-project/data': 'keep' }),
    ),
  },
  {
    label: 'Files',
    title: 'Make, copy, move and delete',
    kind: 'Concept',
    body: [
      '<code>mkdir</code> makes a folder; with <code>-p</code> it also makes the folders in between, so <code>mkdir -p runs/run1</code> makes <em>runs</em> and <em>run1</em> in one go. <code>cp</code> copies a file (from, to). <code>mv</code> moves it; moving inside the same folder is how you <strong>rename</strong>.',
      'Folders need <code>-r</code>, “<strong>recursive</strong>”: the command goes into the folder, and into every folder inside it. <code>cp -r data data_copy</code> copies the whole folder with everything in it.',
      '<code>rm</code> deletes. There is <strong>no Recycle Bin</strong> and no undo: <code>rm -r</code> on the wrong folder removes it and everything inside, for good. Run <code>ls</code> on the same path first, and use <code>rm -i</code> if you want it to ask before each file.',
    ],
    example: { title: 'Keep a copy of a run', steps: [
      '<code>mkdir -p runs/run1</code>: two new folders.',
      '<code>cp README.txt runs/run1/</code>: the file is now in two places.',
      '<code>mv runs/run1 runs/first</code>: same folder, new name.',
      '<code>cp -r data data_copy</code>, then <code>rm -r data_copy</code>: copied, then gone. The last <code>ls</code> proves it.',
    ] },
    note: { title: 'In AI work', text: 'Checkpoints and datasets are big. One careless rm -r on a shared server can wipe a week of training, and nobody can bring it back. Keep a copy somewhere else (cloud storage) before deleting.' },
    plain: [
      { term: 'directory', means: 'Another word for folder.', everyday: 'A drawer that can hold papers and smaller drawers.', ai: 'A dataset is usually one directory with thousands of files inside.' },
      { term: 'recursive (-r)', means: 'Do it to the folder and to everything inside it, all the way down.', everyday: 'Moving a whole box of boxes, not just the top box.', ai: '<code>cp -r checkpoints/ backup/</code> copies every saved model.' },
    ],
    lines: block(2),
    facts: [
      { label: 'New folder', value: 'mkdir -p' },
      { label: 'Copy folder', value: 'cp -r' },
      { label: 'Rename', value: 'mv old new' },
      { label: 'Undo for rm', value: 'none', hot: true },
    ],
    view: () => row(
      col(
        graph({ w: 400, h: 142, title: 'runs/ after mkdir, cp, mv',
          nodes: [
            { id: 'runs', x: 48, y: 22, box: 56, label: 'runs', tone: 'keep', sub: 'mkdir -p' },
            { id: 'run1', x: 190, y: 22, box: 56, label: 'run1', dim: true },
            { id: 'first', x: 330, y: 22, box: 64, label: 'first', tone: 'hot' },
            { id: 'readme', x: 330, y: 96, box: 104, label: 'README.txt', sub: 'copied in by cp' },
          ],
          edges: [
            { from: 'runs', to: 'run1', dim: true }, { from: 'run1', to: 'first', dir: true, dash: true, label: 'mv = rename', tone: 'hot' },
            { from: 'first', to: 'readme' },
          ] }),
        table({ title: 'what each line did', cols: ['command', 'what happened'], wave: true,
          rows: [['mkdir -p runs/run1', 'made 2 folders'], ['cp README.txt runs/run1/', 'copied: now 2 files'],
            ['mv runs/run1 runs/first', 'renamed the folder'], ['cp -r data data_copy', 'copied a whole folder'], ['rm -r data_copy', 'deleted, for good']],
          cellTone: (i, j) => (i === 4 ? 'null' : j === 0 ? 'b' : '') }),
        callout('<strong>rm has no undo.</strong> Check the path with <code>ls</code> first.', 'null'),
      ),
      term(T3, { 'data_copy       scripts': 'keep' }),
    ),
  },
  {
    label: 'Reading',
    title: 'Reading files: head, tail, wc and du',
    kind: 'Concept',
    body: [
      'A <strong>log file</strong> is a text file a program writes line by line while it runs. Our <em>train.log</em> has 25 lines: a loss after every 100 steps, some warnings and one error. You rarely need all of it.',
      '<code>head -n 3</code> prints the first 3 lines, <code>tail -n 2</code> the last 2. <code>wc -l</code> counts lines (“word count, lines”): the CSV has 801 lines, so 800 rows plus the header. <code>du -sh</code> shows how much disk space a folder uses (“disk usage, summary, human sizes”).',
      'To scroll a long file, use <code>less file</code> (space for the next page, <code>q</code> to quit). To watch a log grow while training runs, use <code>tail -f</code>: “follow”, it keeps printing new lines until you press Ctrl+C.',
    ],
    example: { title: 'Is training going well?', steps: [
      '<code>head -n 3 train.log</code>: it started with loss 2.160.',
      '<code>tail -n 2 train.log</code>: it ended at 0.493, val_loss 0.543. Loss went down.',
      '<code>wc -l data/train.csv</code>: 801 lines = 800 examples + 1 header.',
      '<code>du -sh models</code>: the model file takes 4.1M (about 4 MB) on disk.',
    ] },
    note: { title: 'On Linux', text: 'GNU wc prints the number without the leading spaces (“25 train.log”); the count is the same. On a server you will run tail -f train.log in one terminal while training runs in another.' },
    plain: [
      { term: 'log file', means: 'A text file a program adds lines to while it runs, as a diary.', everyday: 'A ship’s logbook: one line per event, newest at the bottom.', ai: 'Training prints loss to a log; <code>tail -f train.log</code> lets you watch it live.' },
      { term: 'tail -f', means: 'Show the end of a file and keep showing new lines as they arrive.', everyday: 'Watching the live score ticker instead of reading the paper.', ai: 'Watch loss drop during a run without stopping it.' },
    ],
    lines: block(3),
    facts: [
      { label: 'Lines in log', value: '25' },
      { label: 'First loss', value: '2.160' },
      { label: 'Last val_loss', value: '0.543', hot: true },
      { label: 'models/', value: '4.1M', hint: 'du -sh' },
    ],
    view: () => row(
      col(
        table({ title: 'train.log', sub: '25 lines', cols: ['line'], lead: (i) => ['1', '2', '3', '', '24', '25'][i],
          rows: [['epoch 1 step 100 loss 2.160'], ['epoch 1 step 200 loss 1.944'], ['WARNING: GPU memory at 92%'],
            ['… 20 more lines …'], ['epoch 3 step 500 loss 0.493'], ['epoch 3 done  val_loss 0.543']],
          cellTone: (i) => (i < 3 ? 'keep' : i > 3 ? 'b' : 'drop'), gapAfter: [2, 3],
          caption: 'Green: head -n 3. Violet: tail -n 2.' }),
        table({ title: 'reading tools', cols: ['command', 'shows'], wave: true,
          rows: [['head -n 3', 'first 3 lines'], ['tail -n 2', 'last 2 lines'], ['tail -f', 'new lines, live'],
            ['wc -l', 'number of lines'], ['less', 'scroll; q quits'], ['du -sh', 'size on disk']],
          cellTone: (_, j) => (j === 0 ? 'b' : '') }),
      ),
      term(T4, { '    1002 total': 'keep', '4.1M    models': 'hot', 'epoch 3 done  val_loss 0.543': 'keep' }),
    ),
  },
  {
    label: 'Searching',
    title: 'Searching: grep inside files, find for files',
    kind: 'Concept',
    body: [
      '<code>grep</code> prints only the lines that contain a <strong>pattern</strong>, a piece of text to look for. <code>grep "val_loss" train.log</code> pulls the 3 validation lines out of 25. Useful flags: <code>-c</code> counts the matches, <code>-n</code> adds the line number, <code>-i</code> ignores upper/lower case, <code>-v</code> keeps the lines that do <em>not</em> match.',
      '<code>find</code> looks for <em>files</em>, not text. <code>find . -name "*.csv"</code> walks through this folder (<code>.</code>) and every folder inside it, and prints each file whose name ends in .csv. The <code>*</code> means “any text here”. <code>find . -size +1M</code> finds files bigger than 1 MB.',
      'Together they answer most “where is it?” questions on a server you did not set up.',
    ],
    example: { title: 'Something went wrong in epoch 2', steps: [
      '<code>grep -c "WARNING" train.log</code> → 6 warnings.',
      '<code>grep -n "ERROR" train.log</code> → line 10: a NaN batch was skipped.',
      '<code>grep -i "nan"</code> finds it too, though the log writes NaN in capitals.',
      '<code>find . -size +1M</code> → only models/model.pt is big.',
    ] },
    note: { title: 'In AI work', text: 'NaN (“not a number”) in a loss means training blew up. grep -n "nan" -i on a log is often the first thing to run. On Linux, find may list files in a different order.' },
    plain: [
      { term: 'pattern', means: 'The text grep looks for in each line.', everyday: 'Ctrl+F in a document, but for many files at once.', ai: '<code>grep "loss" train.log</code> pulls every loss line out of a huge log.' },
      { term: 'wildcard *', means: 'Stands for any text in a file name.', everyday: 'A blank tile in Scrabble: it can be any letters.', ai: '<code>find . -name "*.pt"</code> finds every saved PyTorch model.' },
    ],
    lines: block(4),
    facts: [
      { label: 'val_loss lines', value: '3' },
      { label: 'Warnings', value: '6', hint: 'grep -c' },
      { label: 'Error at line', value: '10', hot: true },
      { label: 'Files > 1 MB', value: '1' },
    ],
    view: () => row(
      col(
        table({ title: 'grep -n "ERROR" train.log', sub: 'lines 8–11', cols: ['line', 'match?'], lead: (i) => String(i + 8),
          rows: [['epoch 1 done  val_loss 1.467', 'no'], ['epoch 2 step 100 loss 1.275', 'no'], ['ERROR: NaN in batch 731, skipped', 'yes → printed'], ['epoch 2 step 200 loss 1.147', 'no']],
          cellTone: (i) => (i === 2 ? 'null' : 'drop') }),
        graph({ w: 420, h: 136, title: 'find . -name "*.csv"', nodes: [
          { id: 'dot', x: 200, y: 18, box: 132, label: '. (ai-project)' },
          { id: 'data', x: 90, y: 70, box: 58, label: 'data' },
          { id: 'models', x: 300, y: 70, box: 70, label: 'models' },
          { id: 'test', x: 46, y: 120, box: 84, label: 'test.csv', tone: 'keep' },
          { id: 'train', x: 146, y: 120, box: 92, label: 'train.csv', tone: 'keep' },
          { id: 'pt', x: 300, y: 120, box: 84, label: 'model.pt', tone: 'a', sub: '' },
        ], edges: [
          { from: 'dot', to: 'data', tone: 'keep' }, { from: 'dot', to: 'models' },
          { from: 'data', to: 'test', tone: 'keep' }, { from: 'data', to: 'train', tone: 'keep' }, { from: 'models', to: 'pt', tone: 'a' },
        ] }),
        callout('Green: matches *.csv. Amber: matches -size +1M.', 'keep'),
      ),
      term(T5, { '10:ERROR: NaN in batch 731, skipped': 'null', 'ERROR: NaN in batch 731, skipped': 'null', './models/model.pt': 'a', '6': 'hot' }),
    ),
  },
  {
    label: 'Pipes',
    title: 'Pipes: chain small tools into one answer',
    kind: 'Concept',
    body: [
      'The <code>|</code> sign is a <strong>pipe</strong>. It takes what the command on the left would print and feeds it to the command on the right as its input, instead of showing it. Each tool does one small job; the pipe joins them like stations on a conveyor belt.',
      'Question: which problems happened most in this log? Read the pipeline left to right. <code>grep -v "^epoch"</code> drops the normal lines (<code>^</code> means “at the start of the line”): 25 lines become 7. <code>sort</code> puts equal lines next to each other. <code>uniq -c</code> squeezes each run of equal lines into one, with a count: 3 lines. <code>sort -rn</code> sorts by that number, biggest first. <code>head -n 2</code> keeps the top 2.',
      'Answer: the GPU memory warning, 5 times. No file was saved on the way; the data flowed straight through.',
    ],
    example: { title: 'Lines at each station', steps: [
      'cat train.log → <strong>25</strong> lines. grep -v "^epoch" → <strong>7</strong>.',
      'sort → still 7, now in order, so the 5 equal warnings sit together.',
      'uniq -c → <strong>3</strong> lines: 1 ERROR, 5 GPU memory, 1 slow batch.',
      'sort -rn → biggest first. head -n 2 → <strong>2</strong> lines.',
    ] },
    note: { title: 'On Linux', text: 'GNU uniq -c pads the counts with a few more spaces; the numbers are the same. A line that ends in | continues on the next line, so long pipelines can be typed over several lines, as here.' },
    plain: [
      { term: 'pipe |', means: 'Sends one command’s output straight into the next command as its input.', everyday: 'A factory conveyor belt: each station does one job and passes the item on.', ai: '<code>grep "loss" train.log | tail -n 5</code>: the last 5 loss values of a run.' },
      { term: 'filter', means: 'A command that reads lines in and passes only some (or changed ones) out.', everyday: 'A coffee filter: lots goes in, only what you want comes out.', ai: 'grep, sort, uniq, head are filters you chain to sum up a log.' },
    ],
    lines: block(5),
    facts: [
      { label: 'Lines in', value: '25' },
      { label: 'After grep -v', value: '7' },
      { label: 'After uniq -c', value: '3' },
      { label: 'Top problem', value: '5× GPU mem', hot: true },
    ],
    view: () => col(
      flow([
        { label: 'cat train.log', sub: '25 lines' },
        { label: 'grep -v ^epoch', sub: '7 lines', tone: 'b' },
        { label: 'sort', sub: '7, in order' },
        { label: 'uniq -c', sub: '3 counts', tone: 'a' },
        { label: 'sort -rn', sub: 'biggest first' },
        { label: 'head -n 2', sub: '2 lines', tone: 'keep' },
      ], { title: 'the pipeline: data shrinks at each |', gap: 26, edge: () => ({ tone: 'hot' }) }),
      row(
        col(codeBox(PIPE, 'bash', 'one command, 4 lines'), output(PIPE_OUT, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
        table({ title: 'after uniq -c', sub: '3 lines', cols: ['count', 'line'], wave: true,
          rows: [[1, 'ERROR: NaN in batch 731, skipped'], [5, 'WARNING: GPU memory at 92%'], [1, 'WARNING: slow batch']],
          cellTone: (i, j) => (i === 1 && j === 0 ? 'keep' : j === 0 ? 'a' : '') }),
        term(T6_COUNTS, { '      25': 'hot', '       7': 'hot' }, 'Counting'),
      ),
    ),
  },
  {
    label: 'Redirection',
    title: 'Redirection: send output into files',
    kind: 'Concept',
    body: [
      'Every program has three <strong>streams</strong>, like three pipes into and out of it. <strong>stdin</strong> (standard input, number 0) is what it reads, usually your keyboard. <strong>stdout</strong> (standard output, 1) is its normal output. <strong>stderr</strong> (standard error, 2) is a separate channel for warnings and errors. Both outputs show on the screen, so they look the same, but they are not.',
      'To <strong>redirect</strong> is to send a stream somewhere else. <code>&gt; file</code> sends stdout into a file and <em>replaces</em> what was there. <code>&gt;&gt; file</code> <em>adds</em> to the end. <code>2&gt; file</code> sends stderr. <code>&gt; all.log 2&gt;&amp;1</code> sends stdout to all.log, then stderr to “wherever 1 goes”: both into one file.',
      'Our train.py prints two normal lines and one warning on stderr. With <code>&gt; out.log</code> the two lines go into the file, but the warning still shows on screen: it went down the other pipe.',
    ],
    example: { title: 'Where did each line go?', steps: [
      '<code>python3 scripts/train.py</code>: all 3 lines on screen.',
      '<code>&gt; out.log</code>: “training…” and “loss 0.42” go to out.log; the warning stays on screen.',
      '<code>2&gt; err.log</code>: now the warning goes to err.log; the screen is empty.',
      '<code>&gt; all.log 2&gt;&amp;1</code>: all 3 in one file. <code>wc -l &lt; all.log</code> → 3.',
    ] },
    note: { title: 'In AI work', text: 'Training on a server: python train.py > train.log 2>&1 keeps both the loss lines and the errors in one file you can grep later. Without 2>&1 the crash message is lost when you log out.' },
    plain: [
      { term: 'stdin / stdout / stderr', means: 'A program’s three channels: input, normal output, and error output.', everyday: 'A shop’s front door in, the counter for orders out, and a separate complaints desk.', ai: 'PyTorch warnings and Python tracebacks come out on stderr, not stdout.' },
      { term: 'redirect (> >> 2>)', means: 'Send a stream into a file instead of the screen.', everyday: 'Forwarding your calls to voicemail.', ai: '<code>python train.py > train.log 2>&1</code> saves the whole run to a file.' },
    ],
    lines: block(6),
    facts: [
      { label: 'Replace', value: '>' },
      { label: 'Append', value: '>>' },
      { label: 'Errors', value: '2>' },
      { label: 'Both to one', value: '2>&1', hot: true },
    ],
    view: () => row(
      col(
        graph({ w: 430, h: 190, title: 'python3 scripts/train.py > out.log 2> err.log',
          nodes: [
            { id: 'kb', x: 46, y: 60, box: 80, label: 'keyboard', dim: true, sub: '0 stdin' },
            { id: 'py', x: 196, y: 60, box: 100, label: 'train.py', tone: 'hot', sub: 'running program' },
            { id: 'out', x: 372, y: 60, box: 80, label: 'out.log', tone: 'keep', sub: '1 stdout, via >' },
            { id: 'err', x: 372, y: 150, box: 80, label: 'err.log', tone: 'null', sub: '2 stderr, via 2>' },
          ],
          edges: [
            { from: 'kb', to: 'py', dir: true, dim: true },
            { from: 'py', to: 'out', dir: true, tone: 'keep', label: 'training… loss' },
            { from: 'py', to: 'err', dir: true, tone: 'null' },
          ] }),
        table({ title: 'the redirect signs', cols: ['you write', 'what it does'], wave: true,
          rows: [['> out.log', 'stdout into file (replace)'], ['>> notes.txt', 'stdout added at the end'], ['2> err.log', 'stderr into file'],
            ['> all.log 2>&1', 'both into one file'], ['< all.log', 'read input from a file']],
          cellTone: (i, j) => (j === 0 ? (i === 2 ? 'null' : i === 3 ? 'hot' : 'b') : '') }),
      ),
      term(T7, { 'warning: no GPU, using CPU': 'null', 'training...': 'keep', 'loss 0.42': 'keep', '       3': 'hot' }),
    ),
  },
  {
    label: 'Permissions',
    title: 'Permissions: who may read, write and run a file',
    kind: 'Concept',
    body: [
      'Every file has an <strong>owner</strong> (a user) and a <strong>group</strong> (a team of users). <code>ls -l</code> shows them, with the file’s <strong>permissions</strong> in the first column: three letters for the owner, three for the group, three for everyone else (“others”). <code>r</code> = read, <code>w</code> = write (change), <code>x</code> = execute (run as a program). A <code>-</code> means “not allowed”.',
      'setup.sh started as <code>rw-r--r--</code>: nobody may run it, so <code>./setup.sh</code> said <em>Permission denied</em>. <code>chmod +x</code> (“change mode, add execute”) turned it into <code>rwxr-xr-x</code>, and then it ran.',
      'Each group of three is also a number: r = 4, w = 2, x = 1, added up. rwx = 7, r-x = 5, so rwxr-xr-x is <strong>755</strong>. rw-r--r-- is <strong>644</strong> (normal files). <code>chmod 600</code> leaves only the owner able to read and write: right for a file with a secret key.',
    ],
    example: { title: 'Turn rwxr-xr-x into a number', steps: [
      'Owner rwx = 4 + 2 + 1 = <strong>7</strong>.',
      'Group r-x = 4 + 0 + 1 = <strong>5</strong>. Others r-x = <strong>5</strong>.',
      'So 755: the owner can change it, everyone can run it.',
      'rw------- = 6, 0, 0 → <strong>600</strong>, as chmod 600 notes.txt shows.',
    ] },
    note: { title: 'On Linux, and sudo', text: 'Linux ls -l has no @ after the letters (on a Mac it marks extra file info) and the group is often your user name. sudo runs one command as the all-powerful admin user “root”: only use it when you know why, never to “fix” a Permission denied in your own project.' },
    plain: [
      { term: 'permissions', means: 'Rules on each file: who may read it, change it, or run it.', everyday: 'Keys: some people get the front-door key, only you get the safe key.', ai: 'A shared GPU server keeps other users out of your checkpoints and API keys.' },
      { term: 'chmod +x', means: 'Allow a file to be run as a program.', everyday: 'Switching a machine’s power button on so it can start.', ai: '<code>chmod +x run_training.sh</code> before <code>./run_training.sh</code>.' },
      { term: 'sudo', means: 'Run one command as the admin user (root), who may do anything.', everyday: 'The building manager’s master key.', ai: 'Installing GPU drivers or system packages needs sudo; your training does not.' },
    ],
    lines: block(7),
    facts: [
      { label: 'r · w · x', value: '4 · 2 · 1' },
      { label: 'Script', value: '755', hot: true },
      { label: 'Normal file', value: '644' },
      { label: 'Secret file', value: '600' },
    ],
    view: () => col(
      table({ title: 'one line of ls -l, column by column', cols: ['permissions', 'links', 'owner', 'group', 'size', 'changed', 'name'],
        rows: [['-rwxr-xr-x@', '1', 'yaminyasin', 'wheel', '30', 'Dec  8 09:18', 'scripts/setup.sh'],
          ['who may do what', 'skip', 'a user', 'a team', 'bytes', 'date, time', 'path']],
        cellTone: (i, j) => (i === 0 ? (j === 0 ? 'hot' : '') : 'drop') }),
      row(
        col(
          cells({ title: 'rwxr-xr-x', sub: 'owner · group · others', items: ['r', 'w', 'x', 'r', '-', 'x', 'r', '-', 'x'], index: false, small: true, gapAfter: [2, 5],
            tone: (i) => (i < 3 ? 'keep' : i < 6 ? 'a' : 'b'), caption: '7 · 5 · 5 = 755' }),
          table({ title: 'as numbers', cols: ['mode', 'owner', 'group', 'others', 'use'], wave: true,
            rows: [['755', 'rwx', 'r-x', 'r-x', 'scripts'], ['644', 'rw-', 'r--', 'r--', 'normal files'], ['600', 'rw-', '---', '---', 'secrets']],
            cellTone: (_, j) => (j === 1 ? 'keep' : j === 2 ? 'a' : j === 3 ? 'b' : '') }),
        ),
        term(T8, { 'bash: ./scripts/setup.sh: Permission denied': 'null', 'setup done': 'keep' }),
      ),
    ),
  },
  {
    label: 'Processes',
    title: 'Processes: run a long job in the background',
    kind: 'Concept',
    body: [
      'A <strong>process</strong> is a program while it is running. The system gives each one a number, its <strong>PID</strong> (process ID). <code>ps</code> lists processes; <code>-o pid,etime,command</code> picks the columns: PID, time running, and the command.',
      'Normally the shell waits until a command ends. A <code>&amp;</code> at the end runs it as a <strong>background job</strong>: the prompt comes back at once and you keep working. <code>jobs</code> lists your jobs, <code>kill %1</code> stops job 1 (or <code>kill 78052</code> by PID).',
      'A job started in a terminal usually dies when you close the terminal or lose the connection. <code>nohup</code> (“no hang-up”) keeps it alive. So the classic way to start training on a server: <code>nohup ./train.sh &gt; run.out 2&gt;&amp;1 &amp;</code>, then read run.out whenever you like.',
    ],
    example: { title: 'A 60-second fake training run', steps: [
      'Start it with nohup and &: the prompt is back right away.',
      '<code>jobs</code> → [1] Running.',
      'After 25 s, <code>ps</code> shows PID 78052, ELAPSED 00:25; run.out already has 2 epochs.',
      '<code>kill %1</code> stops it; <code>jobs</code> then prints nothing.',
    ] },
    note: { title: 'In AI work', text: 'nohup python train.py > train.log 2>&1 & is the everyday pattern; tmux or screen do the same with a terminal you can reconnect to. top shows all processes live, and nvidia-smi lists the PIDs using the GPU. After kill, bash also prints a short “Terminated” notice (left out here).' },
    plain: [
      { term: 'process', means: 'A program that is running right now.', everyday: 'A recipe is the program; actually cooking it is the process.', ai: 'Each training run is a process using the GPU.' },
      { term: 'PID', means: 'The number the system gives each running process.', everyday: 'A ticket number at the deli counter.', ai: 'nvidia-smi shows the PID of the job holding GPU memory, so you can kill it.' },
      { term: 'background job (&, nohup)', means: '& runs a command without making you wait; nohup keeps it running after you log out.', everyday: 'Putting the washing machine on and going out.', ai: '<code>nohup python train.py &gt; train.log 2&gt;&amp;1 &amp;</code> trains overnight.' },
    ],
    lines: block(8),
    facts: [
      { label: 'PID', value: '78052' },
      { label: 'Running for', value: '00:25' },
      { label: 'Run in background', value: '&', hot: true },
      { label: 'Survive logout', value: 'nohup' },
    ],
    view: () => row(
      col(
        graph({ w: 300, h: 170, title: 'nohup ./train.sh > run.out 2>&1 &',
          nodes: [
            { id: 'sh', x: 70, y: 40, box: 100, label: 'your shell', tone: 'b', sub: 'prompt back at once', subUp: true },
            { id: 'job', x: 70, y: 124, box: 96, label: 'train.sh', tone: 'hot', sub: 'PID 78052' },
            { id: 'out', x: 236, y: 124, box: 84, label: 'run.out', tone: 'keep', sub: 'epoch 1, 2 …' },
          ],
          edges: [
            { from: 'sh', to: 'job', dir: true, tone: 'hot', label: '&' },
            { from: 'job', to: 'out', dir: true, tone: 'keep', label: '>' },
          ] }),
        table({ title: 'job tools', cols: ['command', 'does'], wave: true,
          rows: [['cmd &', 'run in background'], ['jobs', 'list my jobs'], ['ps', 'processes + PID'], ['kill %1', 'stop job 1'], ['nohup', 'survive logout']],
          cellTone: (_, j) => (j === 0 ? 'b' : '') }),
      ),
      term(T9, { '78052   00:25 /bin/bash ./train.sh': 'hot', 'epoch 1 loss 0.8': 'keep', 'epoch 2 loss 0.7': 'keep' }),
    ),
  },
  {
    label: 'Env & PATH',
    title: 'Environment variables, PATH, and keeping keys out of code',
    kind: 'Concept',
    body: [
      'An <strong>environment variable</strong> is a name with a text value that the shell keeps and hands to every program it starts. <code>$HOME</code> is one: your home folder. <code>export NAME="value"</code> sets one; <code>$NAME</code> reads it in the shell; Python reads it with <code>os.getenv("NAME")</code>; <code>unset</code> removes it.',
      '<strong>PATH</strong> is a special one: a list of folders, split by <code>:</code>, where the shell looks for a command you type. Typing <code>python3</code> makes the shell check /usr/local/bin, then /usr/bin, then /bin, and run the first match. <code>which python3</code> tells you which one that is. “command not found” means: in none of them.',
      'This is also where secret keys belong. Put an API key in an environment variable and read it in code. Never type the key into the code: code gets shared and pushed to GitHub, and the key goes with it.',
    ],
    example: { title: 'A token from the environment', steps: [
      '<code>export HF_TOKEN="hf_demo_not_real"</code> (a fake value).',
      'Python <code>os.getenv("HF_TOKEN")</code> → hf_demo_not_real: the program sees it.',
      '<code>unset HF_TOKEN</code>, run again → None: it is gone.',
      '<code>which python3</code> → /usr/local/bin/python3: the first PATH folder won.',
    ] },
    note: { title: 'About this demo', text: 'PATH was first set to a short list so the output stays readable; a real PATH has more folders. On a server, put export lines in ~/.bashrc so every new shell gets them, and never commit a file that holds real keys.' },
    plain: [
      { term: 'environment variable', means: 'A named setting the shell passes to every program it starts.', everyday: 'A note on the fridge everyone in the house can read.', ai: '<code>export OPENAI_API_KEY=…</code> or <code>HF_TOKEN</code>: the library reads the key from there.' },
      { term: 'PATH', means: 'The list of folders the shell searches, in order, for the command you type.', everyday: 'Checking the kitchen, then the garage, then the shed for a tool.', ai: 'Activating a Python venv puts its folder first in PATH, so python means that venv.' },
      { term: 'export', means: 'Set a variable so programs started from this shell can see it.', everyday: 'Writing the note on the fridge, not just remembering it.', ai: 'export CUDA_VISIBLE_DEVICES=0 tells PyTorch to use only GPU 0.' },
    ],
    lines: block(9),
    facts: [
      { label: 'Read in shell', value: '$HF_TOKEN' },
      { label: 'Read in Python', value: 'os.getenv' },
      { label: 'PATH folders', value: '3' },
      { label: 'Key in code?', value: 'never', hot: true },
    ],
    view: () => row(
      col(
        cells({ title: 'PATH', sub: 'searched left to right', items: ['/usr/local/bin', '/usr/bin', '/bin'], index: false,
          tone: (i) => (i === 0 ? 'keep' : ''), caption: 'python3 is found in the first folder' }),
        flow([
          { label: 'export HF_TOKEN', tone: 'b' },
          { label: 'environment', sub: 'kept by the shell' },
          { label: 'os.getenv', tone: 'keep', sub: 'Python reads it' },
        ], { title: 'how a key reaches your program', gap: 26 }),
        table({ title: 'where the key lives', cols: ['in the code', 'in the environment'],
          rows: [['key = "hf_abc123…"', 'os.getenv("HF_TOKEN")'], ['leaks with git push', 'stays on your machine']],
          cellTone: (_, j) => (j === 0 ? 'null' : 'keep') }),
      ),
      term(T10, { 'hf_demo_not_real': 'keep', 'None': 'null', '/usr/local/bin/python3': 'hot' }),
    ),
  },
  {
    label: 'Remote',
    title: 'Remote servers: ssh in, copy files, check the GPU',
    kind: 'Concept',
    body: [
      'A <strong>server</strong> is a computer somewhere else that you use over the network; GPU servers for training are rented this way. <strong>ssh</strong> (“secure shell”) opens a shell on it: <code>ssh you@gpu-box</code>, and from then on every command you type runs <em>there</em>. <code>exit</code> brings you back.',
      'To move files: <code>scp</code> (“secure copy”) copies like cp, but one side is <code>user@host:path</code>. <strong>rsync</strong> is smarter: it only sends what changed. Here it ran into a local folder: the first run sent all 13,041 bytes; the second sent 137, because nothing had changed.',
      'On the server, <code>nvidia-smi</code> shows each GPU: its name, memory used out of total, how busy it is, and which processes (PIDs) use it. Check it before training (is the GPU free?) and during (is it actually being used?).',
    ],
    example: { title: 'A first session on a GPU server', steps: [
      '<code>ssh you@gpu-box</code>: you get a prompt on the server.',
      '<code>nvidia-smi</code>: is the GPU free?',
      'From your laptop: <code>rsync -av data/ you@gpu-box:~/ai-project/data/</code>.',
      'On the server: <code>nohup python train.py &gt; train.log 2&gt;&amp;1 &amp;</code>, then <code>exit</code>. The job keeps running.',
    ] },
    note: { title: 'What was run here', text: 'There is no real server in this lesson, so ssh, scp and nvidia-smi are shown, not run (this Mac has no NVIDIA GPU). rsync was run for real into a local folder. On Linux, rsync prints “sending incremental file list” and slightly different totals.' },
    plain: [
      { term: 'server', means: 'A computer somewhere else that you use over the network.', everyday: 'A rented workshop across town with better tools than your garage.', ai: 'Cloud GPU machines (AWS, Lambda, RunPod) are servers you rent by the hour.' },
      { term: 'ssh', means: 'A safe, encrypted way to open a shell on another computer.', everyday: 'A phone line straight into the workshop, with a lock only you have the key for.', ai: '<code>ssh ubuntu@&lt;server-ip&gt;</code> is the first thing you do on a new GPU box.' },
      { term: 'scp / rsync', means: 'Copy files between your machine and a server; rsync only sends what changed.', everyday: 'A courier; rsync only ships the boxes that are new.', ai: 'Upload a dataset, download the trained checkpoint.' },
      { term: 'nvidia-smi', means: 'A tool that shows each NVIDIA GPU’s memory, load and users.', everyday: 'The dashboard of a car: fuel, speed, who is driving.', ai: 'Out-of-memory errors? nvidia-smi shows which process holds the memory.' },
    ],
    lines: block(10),
    facts: [
      { label: 'Log in', value: 'ssh' },
      { label: 'Copy changes', value: 'rsync -av', hot: true },
      { label: '1st run sent', value: '13,041 B' },
      { label: '2nd run sent', value: '137 B' },
    ],
    view: () => col(
      row(
        graph({ w: 420, h: 128, title: 'your laptop ↔ GPU server',
          nodes: [
            { id: 'lt', x: 64, y: 30, box: 104, label: 'terminal', tone: 'b', sub: 'laptop', subUp: false },
            { id: 'sv', x: 340, y: 30, box: 124, label: 'shell there', tone: 'hot' },
            { id: 'ld', x: 64, y: 104, box: 64, label: 'data/' },
            { id: 'sd', x: 340, y: 104, box: 64, label: 'data/', tone: 'keep', sub: '' },
          ],
          edges: [
            { from: 'lt', to: 'sv', dir: true, tone: 'hot', label: 'ssh: commands' },
            { from: 'ld', to: 'sd', dir: true, tone: 'keep', label: 'scp / rsync: files' },
          ] }),
        table({ title: 'reading nvidia-smi', sub: 'not run here', cols: ['field', 'tells you'], wave: true,
          rows: [['GPU name', 'which card'], ['Memory-Usage', 'used / total memory'], ['GPU-Util', 'how busy, 0–100%'], ['Processes', 'PIDs using it']],
          cellTone: (i, j) => (j === 0 ? (i === 1 ? 'hot' : 'b') : '') }),
      ),
      row(
        codeBox(SERVER, 'bash', 'on a real server (not run)'),
        term(T11, { 'sent 137 bytes  received 20 bytes  38292 bytes/sec': 'keep', 'sent 13041 bytes  received 70 bytes  1846619 bytes/sec': 'a' }, 'Terminal · rsync, run locally'),
      ),
    ),
  },
  {
    label: 'Scripts',
    title: 'Shell scripts: loops, variables and exit codes',
    kind: 'Step',
    body: [
      'A <strong>shell script</strong> is commands saved in a file, so a job you repeat becomes one command. The first line, <code>#!/usr/bin/env bash</code>, says which program runs it; <code>chmod +x</code> makes it runnable (the Permissions step). <code>set -euo pipefail</code> makes it stop at the first failing command instead of carrying on with bad data.',
      'Inside: <code>lr=0.1</code> sets a variable and <code>$lr</code> reads it; <code>for lr in 0.1 0.01 0.001; do … done</code> repeats for each value; <code>$( … )</code> runs a command and drops its output in place. Three training runs, one log line each.',
      'Every command ends with an <strong>exit code</strong>: 0 means success, anything else means failure, and <code>$?</code> holds the last one. grep finds no “dog”, so it exits <strong>1</strong>. <code>a &amp;&amp; b</code> runs b only if a worked; <code>a || b</code> runs b only if a failed. That is how scripts and CI decide what to do next.',
    ],
    example: { steps: [
      'The loop runs 3 times: lr = 0.1, 0.01, 0.001, each appended to runs.log with &gt;&gt;.',
      '<code>wc -l &lt; runs.log</code> → 3 → “done: 3 runs”.',
      'grep -q dog → not found → <code>$?</code> = <strong>1</strong>. grep -q cat → 0 → &amp;&amp; prints found.',
      'ls missing.txt fails → || prints the fallback message.',
    ] },
    note: { title: 'In AI', text: 'A sweep over learning rates, a nightly evaluation, a data download: all are usually a small bash script. CI pipelines (GitHub Actions) are shell commands whose exit codes pass or fail the build.' },
    plain: [
      { term: 'shell script', means: 'A text file of shell commands that runs as one program.', everyday: 'A recipe card you can hand to someone else to follow exactly.', ai: 'train.sh that sets variables, downloads data and starts training.' },
      { term: 'variable ($name)', means: 'name=value stores text; $name reads it back. No spaces around the =.', everyday: 'A sticky label on a jar: write once, read many times.', ai: 'MODEL=tiny, then python train.py --model "$MODEL".' },
      { term: 'exit code ($?)', means: 'A number every command returns: 0 for success, anything else for failure.', everyday: 'A thumbs up or thumbs down after each task.', ai: 'A failing test returns non-zero, and CI marks the build red.' },
      { term: '&& / ||', means: '&& runs the next command only on success; || only on failure.', everyday: '“If the shop is open, buy milk; otherwise go to the next one.”', ai: 'pip install -r requirements.txt && python train.py' },
    ],
    lines: block(11),
    facts: [
      { label: 'Runs logged', value: '3' },
      { label: 'Success', value: 'exit code 0' },
      { label: 'grep, no match', value: 'exit code 1', hot: true },
      { label: 'Safety line', value: 'set -euo pipefail' },
    ],
    view: () => row(
      col(
        codeBox(SCRIPT, 'bash', 'run_lrs.sh'),
        table({ title: 'exit codes decide', cols: ['write', 'runs the second part when'], wave: true,
          rows: [['a && b', 'a succeeded (exit 0)'], ['a || b', 'a failed (not 0)'], ['a ; b', 'always']],
          cellTone: (i, j) => (j === 0 ? (i === 0 ? 'keep' : i === 1 ? 'drop' : '') : '') }),
      ),
      term(T12, { 'done: 3 runs': 'keep', '1': 'drop', 'found': 'keep', 'no file, using defaults': 'a' }),
    ),
  },
  {
    label: 'curl',
    title: 'curl: talk to a web API from the terminal',
    kind: 'Step',
    body: [
      '<code>curl</code> sends a web request and prints the answer. It is the fastest way to check an API without writing code. Here a tiny local server stands in for a model service: <code>curl -s localhost:8765/health.json</code> returns its JSON (<code>-s</code> hides the progress bar).',
      'Every answer carries an <strong>HTTP status code</strong>. <code>-o /dev/null</code> throws the body away and <code>-w \'%{http_code}\'</code> prints just the code: <strong>200</strong> means OK, <strong>404</strong> means not found. Others you will meet: 401 (no or wrong key), 429 (too many requests: slow down), 500 (the server broke).',
      'Pipe the JSON into <code>python3 -m json.tool</code> to print it neatly (or into <code>jq</code>). To call a real model API you add a key and a body: <code>-H "Authorization: Bearer $API_KEY"</code> and <code>-d \'{"prompt": "…"}\'</code>, with the key read from an environment variable, never typed into the script.',
    ],
    example: { steps: [
      'GET /health.json → <code>{"status": "ok", "model": "tiny"}</code>.',
      'Same request, only the code → <strong>200</strong>.',
      'GET /missing → <strong>404</strong>.',
      'Piped into json.tool → one field per line.',
    ] },
    note: { title: 'In AI', text: 'Every LLM provider documents its API with a curl example first. Health checks on a deployed model are a curl in a loop, and a 429 is your sign to back off, as in the Python lesson’s retry step.' },
    plain: [
      { term: 'curl', means: 'A command that sends a web request and prints the reply.', everyday: 'Phoning a shop and writing down exactly what they say.', ai: 'curl https://api…/v1/chat with a key and JSON body calls a model.' },
      { term: 'HTTP status code', means: 'A three-digit number on every web reply: 2xx worked, 4xx your mistake, 5xx the server’s.', everyday: 'A delivery note: delivered, wrong address, or depot on fire.', ai: '429 means rate limited; 401 means a bad API key.' },
      { term: 'endpoint', means: 'One address on a server that does one job, like /health or /v1/chat.', everyday: 'One counter in a post office: parcels here, stamps there.', ai: 'A deployed model usually has /predict and /health endpoints.' },
    ],
    lines: block(12),
    facts: [
      { label: '/health.json', value: '200', hot: true },
      { label: '/missing', value: '404' },
      { label: 'Rate limited', value: '429' },
      { label: 'Bad key', value: '401' },
    ],
    view: () => row(
      table({ title: 'status codes you will meet', cols: ['code', 'means', 'do this'], wave: true,
        rows: [['200', 'OK', 'read the body'], ['401', 'no or wrong key', 'check the API key'], ['404', 'no such endpoint', 'check the URL'], ['429', 'too many requests', 'wait and retry'], ['500', 'server error', 'retry later, report it']],
        rowTone: (i) => (i === 0 ? 'keep' : i === 3 ? 'hot' : '') }),
      term(T13, { '200': 'keep', '404': 'drop' }),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Linux and the shell',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise whose terminal proves it.',
      'For AI roles these come up as “you are on a GPU server and…” questions. The most asked are 2 (searching logs), 5 (keeping a job running), 6 (environment variables) and 8 (disk space). Answer with the exact command, then what its output tells you.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say the command and what it does in one sentence.',
      'Give the flags you would use and an example from this lesson.',
      'Say what you would look for in the output.',
      'Name the common mistake: a missing x bit, a relative path in cron, a secret in a script.',
    ] },
    note: { title: 'Watch out', text: 'rm -rf with a variable in the path is how people delete whole folders by accident: if the variable is empty, the path changes. Check with echo or ls first, and quote variables: rm -rf "$DIR/tmp".' },
    view: () => row(col(...LX_QA.slice(0, 5)), col(...LX_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Make a folder with a small app.log, a few .pt files and two CSVs (or use your own project), and write each command before you look at the answer. The answers were printed by running the commands in the last part of the code panel, in bash 5.2 on Linux.',
      'Exercise 1 is the pipeline you will type most in real work: filter, cut out one field, sort, count, sort by count. Timeouts led with 3 of the 6 errors.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Say what the output should look like before you run it.',
      'Build pipelines one stage at a time, running after each |.',
      'Compare with the output for that exercise (they start # P1 … # P5).',
      'Change one flag (sort without -n, find without -size) and predict the difference.',
    ] },
    note: { title: 'Stretch', text: 'Turn exercise 1 into a script that takes the log file as its first argument ("$1"), exits with code 1 when there are more than 5 errors, and prints the top error. Then run it with && echo healthy || echo alert.' },
    lines: block(13),
    view: () => row(
      col(...LX_PRACTICE),
      term(TP, { '      3 Timeout': 'keep', '4.8M\ttotal': 'keep', ' 5 total': 'keep', 'errors found, exit code 0': 'keep', 'no CRITICAL, exit code 1': 'a' }, 'Answers · bash'),
    ),
  },
  ],
};
