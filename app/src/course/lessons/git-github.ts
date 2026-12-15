// 02 · Git & GitHub: version control, the three areas, commits and hashes,
// diff, branches and HEAD, merging, conflicts, undoing, remotes (clone, push,
// pull), forks and pull requests, .gitignore for AI projects, stash and rebase,
// reset and reflog, then ten interview questions and five practice exercises.
//
// Drawn as flat 2D diagrams: the three areas as boxes, the history as commit
// boxes with arrows to their parents, branch names and HEAD as labels that
// point at commits. Every output below was printed by git 2.39.5 on this Mac,
// in a throwaway repo with a demo identity (Ada, and Grace as a teammate).
// "origin" is a local bare repository, so nothing went online. Hashes are
// real but differ on every run. Only change: two long temp-folder paths are
// shortened to ".../" (in the init and push lines). The stash, rebase, reset,
// reflog and practice outputs were printed by git 2.43 in a second throwaway
// repo (terminal colour codes removed).

import type { Lesson } from '../types';
import { arrow, code as codeBox, col, graph, output, row, table } from '../views';
import type { GraphEdge, GraphNode, Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const SH_WHY = `ls               # the old way
git --version    # is Git installed?`;
const OUT_WHY = `$ ls
train.py
train_final.py
train_final_REAL.py
train_v2.py
$ git --version
git version 2.39.5 (Apple Git-154)`;
const OUT_LOG3 = `$ git log --oneline
6a47156 Lower learning rate
e58560e Train for 10 epochs
131820c Add training script`;

const SH_INIT = `mkdir tiny-model && cd tiny-model
git init -b main
# write train.py and README.md
git status -s
git add train.py README.md
git status`;
const OUT_INIT_A = `$ git init -b main
Initialized empty Git repository in .../tiny-model/.git/
$ git status -s
?? README.md
?? train.py`;
const OUT_INIT_B = `$ git add train.py README.md
$ git status
On branch main

No commits yet

Changes to be committed:
  (use "git rm --cached <file>..." to unstage)
\tnew file:   README.md
\tnew file:   train.py`;

const SH_COMMIT = `git commit -m 'Add training script'
# edit train.py: epochs = 5 → 10
git add train.py
git commit -m 'Train for 10 epochs'
git log --oneline
git log -1`;
const OUT_COMMIT = `$ git commit -m 'Add training script'
[main (root-commit) 131820c] Add training script
 2 files changed, 4 insertions(+)
 create mode 100644 README.md
 create mode 100644 train.py
$ git add train.py
$ git commit -m 'Train for 10 epochs'
[main e58560e] Train for 10 epochs
 1 file changed, 1 insertion(+), 1 deletion(-)
$ git log --oneline
e58560e Train for 10 epochs
131820c Add training script
$ git log -1
commit e58560e895c31bbd177cc0c718d681b16046da0b
Author: Ada <ada@example.com>
Date:   Mon Dec 7 21:01:25 2026 +0500

    Train for 10 epochs`;

const SH_DIFF = `# edit train.py: lr = 0.01 → 0.001
git status -s
git diff
git add train.py
git diff --staged --stat
git commit -m 'Lower learning rate'
git log --oneline`;
const OUT_DIFF = `$ git status -s
 M train.py
$ git diff
diff --git a/train.py b/train.py
index 5923188..74e60d1 100644
--- a/train.py
+++ b/train.py
@@ -1,3 +1,3 @@
-lr = 0.01
+lr = 0.001
 epochs = 10
 print("training...")
$ git add train.py
$ git diff --staged --stat
 train.py | 2 +-
 1 file changed, 1 insertion(+), 1 deletion(-)`;
const OUT_DIFF_B = `$ git commit -m 'Lower learning rate'
[main 6a47156] Lower learning rate
 1 file changed, 1 insertion(+), 1 deletion(-)
$ git log --oneline
6a47156 Lower learning rate
e58560e Train for 10 epochs
131820c Add training script`;

const SH_BRANCH = `git switch -c dropout
# add the line: dropout = 0.2
git commit -am 'Add dropout'
git branch
git log --oneline --all --decorate`;
const OUT_BRANCH = `$ git switch -c dropout
Switched to a new branch 'dropout'
$ git commit -am 'Add dropout'
[dropout 95c1aeb] Add dropout
 1 file changed, 1 insertion(+)
$ git branch
* dropout
  main
$ git log --oneline --all --decorate
95c1aeb (HEAD -> dropout) Add dropout
6a47156 (main) Lower learning rate
e58560e Train for 10 epochs
131820c Add training script`;

const SH_MERGE = `git switch main
git merge dropout  # fast-forward
git switch -c batch-size
# add: batch_size = 32
git commit -am 'Use batch size 32'
git switch main
# README: add one line
git commit -am 'Describe the project'
git merge batch-size --no-edit
git log --oneline --graph`;
const OUT_MERGE_A = `$ git merge dropout
Updating 6a47156..95c1aeb
Fast-forward
 train.py | 1 +
 1 file changed, 1 insertion(+)
$ git merge batch-size --no-edit
Merge made by the 'ort' strategy.
 train.py | 1 +
 1 file changed, 1 insertion(+)`;
const OUT_MERGE_B = `$ git log --oneline --graph
*   81325ac Merge branch 'batch-size'
|\\  
| * edd5407 Use batch size 32
* | 3c0a29a Describe the project
|/  
* 95c1aeb Add dropout
* 6a47156 Lower learning rate
* e58560e Train for 10 epochs
* 131820c Add training script`;

const SH_CONFLICT = `git switch -c high-lr
# edit: lr = 0.001 → 0.1
git commit -am 'Try lr 0.1'
git switch main
# edit: lr = 0.001 → 0.005
git commit -am 'Try lr 0.005'
git merge high-lr
cat train.py
git status -s
# keep lr = 0.005, delete markers
git add train.py
git commit --no-edit`;
const OUT_CONFLICT_FILE = `$ cat train.py
<<<<<<< HEAD
lr = 0.005
=======
lr = 0.1
>>>>>>> high-lr
epochs = 10
print("training...")
dropout = 0.2
batch_size = 32`;
const OUT_CONFLICT = `$ git merge high-lr
Auto-merging train.py
CONFLICT (content): Merge conflict in train.py
Automatic merge failed; fix conflicts and then commit the result.
$ git status -s
UU train.py
$ git add train.py
$ git commit --no-edit
[main 9d1ee85] Merge branch 'high-lr'`;

const SH_UNDO = `# oops: train.py overwritten
git status -s
git add train.py
git status -s
git restore --staged train.py
git status -s
git restore train.py
git status -s
wc -l train.py
# edit: epochs = 10 → 1000
git commit -am 'Train for 1000 epochs'
git revert HEAD --no-edit
git log --oneline -3
grep epochs train.py`;
const OUT_UNDO_A = `$ git status -s
 M train.py
$ git add train.py
$ git status -s
M  train.py
$ git restore --staged train.py
$ git status -s
 M train.py
$ git restore train.py
$ git status -s
$ wc -l train.py
       5 train.py`;
const OUT_UNDO_B = `$ git commit -am 'Train for 1000 epochs'
[main 4c4bf60] Train for 1000 epochs
 1 file changed, 1 insertion(+), 1 deletion(-)
$ git revert HEAD --no-edit
[main 87df6f9] Revert "Train for 1000 epochs"
 Date: Mon Dec 7 21:01:27 2026 +0500
 1 file changed, 1 insertion(+), 1 deletion(-)
$ git log --oneline -3
87df6f9 Revert "Train for 1000 epochs"
4c4bf60 Train for 1000 epochs
9d1ee85 Merge branch 'high-lr'
$ grep epochs train.py
epochs = 10`;

const SH_REMOTE = `git init --bare -b main ../origin.git
git remote add origin ../origin.git
git remote -v
git push -u origin main
# Grace, in the parent folder:
git clone origin.git teammate
cd teammate
# README: add run instructions
git commit -am 'Add run instructions'
git push
# Ada, back in tiny-model:
git pull
git log --oneline --decorate -3`;
const OUT_REMOTE_ADA = `$ git init --bare -b main ../origin.git
Initialized empty Git repository in .../origin.git/
$ git remote add origin ../origin.git
$ git remote -v
origin\t../origin.git (fetch)
origin\t../origin.git (push)
$ git push -u origin main
To ../origin.git
 * [new branch]      main -> main
branch 'main' set up to track 'origin/main'.`;
const OUT_REMOTE_GRACE = `$ git clone origin.git teammate
Cloning into 'teammate'...
done.
$ git commit -am 'Add run instructions'
[main a268479] Add run instructions
 1 file changed, 1 insertion(+)
$ git push
To .../origin.git
   87df6f9..a268479  main -> main`;
const OUT_REMOTE_PULL = `$ git pull
From ../origin
   87df6f9..a268479  main       -> origin/main
Updating 87df6f9..a268479
Fast-forward
 README.md | 1 +
 1 file changed, 1 insertion(+)
$ git log --oneline --decorate -3
a268479 (HEAD -> main, origin/main) Add run instructions
87df6f9 Revert "Train for 1000 epochs"
4c4bf60 Train for 1000 epochs`;

const SH_PR = `git switch -c fix-typo
# README: "learn git" → "learn Git"
git commit -am 'Fix typo in README'
git push -u origin fix-typo
git branch -r
# then on github.com:
# Compare & pull request → review → Merge`;
const OUT_PR = `$ git switch -c fix-typo
Switched to a new branch 'fix-typo'
$ git commit -am 'Fix typo in README'
[fix-typo 0d53fed] Fix typo in README
 1 file changed, 1 insertion(+), 1 deletion(-)
$ git push -u origin fix-typo
To ../origin.git
 * [new branch]      fix-typo -> fix-typo
branch 'fix-typo' set up to track 'origin/fix-typo'.
$ git branch -r
  origin/fix-typo
  origin/main`;

const SH_IGNORE = `git switch main
# data/train.csv, model.pt, .env appear
git status -s
printf 'data/\\n*.pt\\n.env\\n' > .gitignore
cat .gitignore
git status -s
git check-ignore -v data/train.csv model.pt .env
git add .gitignore
git commit -m 'Ignore data, models and secrets'`;
const OUT_IGNORE = `$ git status -s
?? .env
?? data/
?? model.pt
$ cat .gitignore
data/
*.pt
.env
$ git status -s
?? .gitignore
$ git check-ignore -v data/train.csv model.pt .env
.gitignore:1:data/\tdata/train.csv
.gitignore:2:*.pt\tmodel.pt
.gitignore:3:.env\t.env
$ git commit -m 'Ignore data, models and secrets'
[main 66eeb5b] Ignore data, models and secrets
 1 file changed, 3 insertions(+)
 create mode 100644 .gitignore`;

// a fresh repo (git 2.43): stash, rebase, reset and reflog, then the practice
const SH_STASH = `# a fresh repo: you are halfway through an edit on main
git status -s
git stash                     # put the edit aside
git status -s
git switch -c add-eval
# eval.py: new file, staged
git commit -m 'Add eval script'
git switch main
git stash pop -q              # take the edit back
git status -s
git commit -am 'Lower learning rate'
git log --oneline --graph --all
git switch add-eval
git rebase main               # replay add-eval on top of main
git log --oneline --graph --all`;
const OUT_STASH = `$ git status -s
 M train.py
$ git stash
Saved working directory and index state WIP on main: e443137 Add training script
$ git status -s
$ git switch -c add-eval
Switched to a new branch 'add-eval'
$ git commit -m 'Add eval script'
[add-eval 89592e6] Add eval script
 1 file changed, 1 insertion(+)
 create mode 100644 eval.py
$ git switch main
Switched to branch 'main'
$ git stash pop -q
$ git status -s
 M train.py
$ git commit -am 'Lower learning rate'
[main 03f54c6] Lower learning rate
 1 file changed, 1 insertion(+), 1 deletion(-)
$ git log --oneline --graph --all
* 89592e6 Add eval script
| * 03f54c6 Lower learning rate
|/  
* e443137 Add training script
$ git switch add-eval
Switched to branch 'add-eval'
$ git rebase main
Successfully rebased and updated refs/heads/add-eval.
$ git log --oneline --graph --all
* 0b0967b Add eval script
* 03f54c6 Lower learning rate
* e443137 Add training script`;

const SH_RESET = `git commit -qam 'WIP'
git commit -qam 'WIP again'
git log --oneline -3
git reset --soft HEAD~2       # undo 2 commits, keep the changes staged
git status -s
git commit -qm 'Train for 8 epochs'
git log --oneline -3
git reset --hard HEAD~1       # undo the commit AND the changes
git log --oneline -2
git reflog -3                 # every place HEAD has been
git reset --hard HEAD@{1}     # back to before the hard reset
git log --oneline -2`;
const OUT_RESET = `$ git commit -qam 'WIP'
$ git commit -qam 'WIP again'
$ git log --oneline -3
ea9fd72 WIP again
eba6ab8 WIP
03f54c6 Lower learning rate
$ git reset --soft HEAD~2
$ git status -s
M  train.py
$ git commit -qm 'Train for 8 epochs'
$ git log --oneline -3
65689a2 Train for 8 epochs
03f54c6 Lower learning rate
e443137 Add training script
$ git reset --hard HEAD~1
HEAD is now at 03f54c6 Lower learning rate
$ git log --oneline -2
03f54c6 Lower learning rate
e443137 Add training script
$ git reflog -3
03f54c6 HEAD@{0}: reset: moving to HEAD~1
65689a2 HEAD@{1}: commit: Train for 8 epochs
03f54c6 HEAD@{2}: reset: moving to HEAD~2
$ git reset --hard HEAD@{1}
HEAD is now at 65689a2 Train for 8 epochs
$ git log --oneline -2
65689a2 Train for 8 epochs
03f54c6 Lower learning rate`;

const SH_PRACTICE = `# P1: undo the last commit, keep the work
git reset --soft HEAD~1
git status -s
git commit -qm 'Log the loss'
# P2: copy one commit onto another branch
git switch -qc hotfix HEAD~3
git cherry-pick main
git log --oneline -2
git switch -q main
# P3: find the commit that broke the learning rate
git bisect start main main~5
git bisect run grep -q 'lr = 0.01' train.py | grep 'first bad commit'
git log --oneline -1 c0b3e2e
git bisect reset
# P4: undo it without rewriting history
git revert --no-edit c0b3e2e
cat train.py
# P5: stop tracking a secret that was committed
git rm --cached -q .env
echo .env >> .gitignore
git add .gitignore
git commit -qm 'Stop tracking .env'
git ls-files .env
git status -s`;
const OUT_PRACTICE = `# P1
$ git reset --soft HEAD~1
$ git status -s
A  f5.txt
$ git commit -qm 'Log the loss'
# P2
$ git switch -qc hotfix HEAD~3
$ git cherry-pick main
[hotfix fff6667] Log the loss
 Date: Tue Dec 15 15:08:44 2026 +0000
 1 file changed, 1 insertion(+)
 create mode 100644 f5.txt
$ git log --oneline -2
fff6667 Log the loss
6a8b98a Add eval script
$ git switch -q main
# P3
$ git bisect start main main~5
Bisecting: 2 revisions left to test after this (roughly 1 step)
[6a8b98abdd78930d2dd2147a0598ccefe860bfee] Add eval script
$ git bisect run grep -q 'lr = 0.01' train.py | grep 'first bad commit'
c0b3e2ec09b6ebe97d8878f7f7184f1f147c3d45 is the first bad commit
bisect found first bad commit
$ git log --oneline -1 c0b3e2e
c0b3e2e Try a bigger learning rate
$ git bisect reset
Previous HEAD position was c0b3e2e Try a bigger learning rate
Switched to branch 'main'
# P4
$ git revert --no-edit c0b3e2e
[main 1ae72b8] Revert "Try a bigger learning rate"
 Date: Tue Dec 15 15:08:44 2026 +0000
 2 files changed, 1 insertion(+), 2 deletions(-)
 delete mode 100644 f3.txt
$ cat train.py
lr = 0.01
# P5
$ git rm --cached -q .env
$ echo .env >> .gitignore
$ git add .gitignore
$ git commit -qm 'Stop tracking .env'
$ git ls-files .env
$ git status -s`;

// ---------------------------------------------------------------- code panel
// The whole lesson as one shell session; each step lights up its own block.
const parts: [string, string][] = [
  ['# why: one file, many versions', SH_WHY],
  ['# a repository and its three areas', SH_INIT],
  ['# commits and the log', SH_COMMIT],
  ['# diff: what changed?', SH_DIFF],
  ['# branches and HEAD', SH_BRANCH],
  ['# merge: fast-forward and merge commit', SH_MERGE],
  ['# a merge conflict', SH_CONFLICT],
  ['# undo: restore and revert', SH_UNDO],
  ['# remotes: push, clone, pull', SH_REMOTE],
  ['# GitHub: branch, push, pull request', SH_PR],
  ['# .gitignore: data, models, secrets', SH_IGNORE],
  ['# stash and rebase', SH_STASH],
  ['# reset and reflog', SH_RESET],
  ['# practice: a throwaway repo with six commits', SH_PRACTICE],
];
const code = parts.map(([h, s]) => `${h}\n${s}`).join('\n\n');
/** Code-panel lines of part k (its comment line and its snippet). */
function block(k: number): number[] {
  let start = 1;
  for (let i = 0; i < k; i += 1) start += parts[i][1].split('\n').length + 2;
  return Array.from({ length: parts[k][1].split('\n').length + 1 }, (_, i) => start + i);
}

// ---------------------------------------------------------------- diagram helpers
/** A terminal: command lines ($ …) in blue, `tone` for the other lines. */
const sh = (text: string, title: string, tone?: (i: number, line: string) => Tone) => {
  const lines = text.split('\n');
  return output(text, { title, tone: (i) => (lines[i].startsWith('$ ') ? 'b' : tone?.(i, lines[i]) ?? '') });
};
/** A commit drawn as a box with its short hash; `msg` goes under (or over) it. */
const cm = (id: string, x: number, y: number, msg?: string, tone?: Tone, up = false): GraphNode =>
  ({ id, x, y, box: 74, label: id, sub: msg, subUp: up, tone });
/** A label (branch name or HEAD) drawn as a small box. */
const lbl = (id: string, x: number, y: number, tone: Tone = 'b', w = 66): GraphNode => ({ id, x, y, box: w, label: id, tone });
/** An arrow from a child to its parent commit, or from a label to what it points at. */
const to = (from: string, toId: string, tone?: Tone, label?: string): GraphEdge => ({ from, to: toId, dir: true, tone, label });

// ---------------------------------------------------------------- interview and practice
const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const GIT_QA = [
  card('1. Git versus GitHub?', 'Git is the version-control tool on your computer: commits, branches, history. GitHub is a website that hosts a copy of the repository and adds pull requests, reviews, issues and Actions (steps 1 and 10).'),
  card('2. Walk me through the three areas.', 'Working folder (your edits), staging area (what goes into the next commit, via git add), and the repository (saved commits). git status -s shows the first two letters side by side (steps 2 and 3).'),
  card('3. Merge versus rebase?', 'Merge joins two lines with a merge commit and keeps history as it happened (step 6). Rebase replays your commits on top of the other branch: a straight line, but new hashes, 89592e6 became 0b0967b (step 12). Rebase your own branch; merge shared ones.'),
  card('4. How do you resolve a merge conflict?', 'Git stops and marks the clash with &lt;&lt;&lt;&lt;&lt;&lt;&lt;, ======= and &gt;&gt;&gt;&gt;&gt;&gt;&gt;. Open the file, keep the right lines, delete the markers, git add it, then commit (step 7). Talk to whoever wrote the other side if the right answer is unclear.'),
  card('5. reset, revert or restore?', 'restore undoes file edits; revert adds a new commit that cancels an old one, safe on shared branches (step 8); reset moves the branch back, --soft keeps changes staged, --hard deletes them (step 13). Never reset commits others already pulled.'),
  card('6. You ran git reset --hard by mistake. Now what?', 'Open git reflog: it lists every place HEAD has been. Find the lost commit, here HEAD@{1} = 65689a2, and git reset --hard HEAD@{1} (step 13). Only edits that were never committed are truly gone.'),
  card('7. git fetch versus git pull?', 'fetch downloads new commits into origin/main but leaves your branch alone; pull is fetch plus merge (or rebase with --rebase) into your branch (step 9). Fetch first when you want to look before you mix.'),
  card('8. What does git stash do?', 'It shelves uncommitted changes and cleans the folder, so you can switch branches; git stash pop brings them back (step 12). git stash list shows the shelf.'),
  card('9. How do you find which commit broke something?', 'git bisect: mark one bad and one good commit and Git halves the range each round, like binary search. git bisect run with a test command does it alone: it found “Try a bigger learning rate” (practice 3). Then git revert it (practice 4).'),
  card('10. You committed a secret. What do you do?', 'First revoke the key: anyone who saw it can use it. Then git rm --cached .env and add it to .gitignore (practice 5); the secret is still in old commits, so rewrite history with a tool like git filter-repo and force-push if it reached GitHub. Prevent it with .gitignore from day one (step 11).'),
];

const GIT_PRACTICE = [
  card('1. Undo a commit, keep the work', 'Your last commit was premature. Undo it but keep its changes staged, then commit again. Which reset flag, and what does git status -s show in between?'),
  card('2. Copy one commit', 'Make a branch hotfix three commits back, then copy only main’s newest commit onto it with cherry-pick. Why does it get a new hash?'),
  card('3. Find the bad commit', 'Six commits; somewhere lr = 0.01 became lr = 10. Use git bisect run with grep to find the first bad commit without checking each by hand.'),
  card('4. Undo it safely', 'Cancel the bad commit from exercise 3 without rewriting history. What does train.py say afterwards?'),
  card('5. Stop tracking a secret', '.env was committed by mistake. Stop tracking it but keep the file on disk, and make sure Git ignores it from now on.'),
  card('6. Say it out loud', 'Explain to a teammate the difference between merge and rebase, and when rebasing would hurt the team.', 'keep'),
];

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '02-git-github',
  lang: 'bash',
  code,
  factsTitle: 'This step',
  factsFoot: 'Git saves versions on your computer. GitHub keeps a copy online so others can see it, review it and add to it.',
  steps: [
  {
    label: 'Why',
    title: 'Why version control: one file, every version',
    kind: 'Why it matters',
    body: [
      'You change <code>train.py</code>, the model gets worse, and you want yesterday’s version back. Without a tool you end up with copies: <code>train_v2.py</code>, <code>train_final.py</code>, <code>train_final_REAL.py</code>. Nobody knows which one gave which result.',
      '<strong>Version control</strong> is a tool that keeps every saved version of your project, with who saved it, when and why. <strong>Git</strong> is the version control tool almost everyone uses. It runs on your own computer, in the terminal.',
      '<strong>GitHub</strong> is a website that stores Git projects online, so you have a backup and can work with others. Git is the tool; GitHub is one place to keep what Git makes. This lesson does Git first, then GitHub.',
    ],
    example: { title: 'Three versions of train.py', steps: [
      'Old way: 4 files, and names that only guess at the order.',
      'Git way: 1 file, <code>train.py</code>, plus a list of saved versions (right).',
      'Each version has a message, e.g. “Lower learning rate”, and you can go back to any of them.',
    ] },
    plain: [
      { term: 'version control', means: 'A tool that remembers every saved version of your files and lets you go back to any of them.',
        everyday: 'The version history of a Google Doc, but for a whole project folder.',
        ai: 'Knowing exactly which code and settings produced a model or a result.' },
      { term: 'Git', means: 'The version control program you run in the terminal; it works offline on your computer.',
        everyday: 'A camera for your project folder that takes a labelled photo whenever you ask.',
        ai: 'Tracking training scripts, configs, prompts and notebooks.' },
      { term: 'GitHub', means: 'A website that hosts Git projects online and adds teamwork tools on top.',
        everyday: 'A shared online drive, made for Git projects.',
        ai: 'Where most AI code lives: PyTorch, transformers, course repos, your portfolio.' },
    ],
    note: { title: 'In AI work', text: 'An experiment is code + settings + data. Git keeps the code and settings, so for any result you can say exactly which version of train.py produced it.' },
    lines: block(0),
    facts: [
      { label: 'Tool', value: 'Git', hint: '2.39.5 here' },
      { label: 'Old way', value: '4 copies' },
      { label: 'Git way', value: '1 file', hot: true },
      { label: 'Versions kept', value: 'all' },
    ],
    view: () => row(
      col(
        codeBox(SH_WHY, 'bash', 'terminal'),
        sh(OUT_WHY, 'Output: the old way', (i) => (i >= 1 && i <= 4 ? 'a' : '')),
      ),
      arrow('with Git'),
      col(
        graph({ w: 430, h: 92, title: 'with Git: one train.py, three saved versions',
          nodes: [cm('131820c', 60, 26, 'Add training script'), cm('e58560e', 210, 26, 'Train for 10 epochs'),
            cm('6a47156', 360, 26, 'Lower learning rate', 'keep')],
          edges: [to('6a47156', 'e58560e'), to('e58560e', '131820c')],
          caption: 'Each box is a saved version. The arrow points to the one before it.' }),
        sh(OUT_LOG3, 'Output: the list of versions', (i) => (i === 1 ? 'keep' : '')),
      ),
    ),
  },
  {
    label: 'Three areas',
    title: 'A repository and its three areas',
    kind: 'Concept',
    body: [
      '<code>git init</code> turns a folder into a <strong>repository</strong> (“repo” for short): a project folder that Git watches. Git keeps its records in a hidden folder inside it, <code>.git</code>.',
      'A change moves through three areas. The <strong>working folder</strong> is your files as you edit them. The <strong>staging area</strong> is the list of changes you picked for the next save. The <strong>repository</strong> (inside .git) holds the saved versions.',
      '<code>git add</code> moves a change into the staging area; <code>git commit</code> (next step) saves what is staged. <code>git status</code> says where each file is: <code>??</code> means Git does not track the file yet; “Changes to be committed” means staged.',
    ],
    example: { title: 'Follow train.py', steps: [
      'Written in an editor → in the working folder. <code>git status -s</code> shows <code>?? train.py</code>.',
      '<code>git add train.py</code> → in the staging area: “new file: train.py”.',
      'Not saved yet. That needs <code>git commit</code>.',
    ] },
    plain: [
      { term: 'repository', means: 'A project folder whose full history Git keeps, in a hidden .git folder.',
        everyday: 'A photo album that holds every past version of the folder, not just the current one.',
        ai: 'One repo per project: the training code, configs and eval scripts together.' },
      { term: 'staging area', means: 'The changes you have picked for the next commit, and only those.',
        everyday: 'A shopping basket: you fill it, then pay for everything in it at once.',
        ai: 'Save the model change but leave out the debug print you added along the way.' },
    ],
    note: { title: 'In AI work', text: 'The staging area lets you save part of your work. You changed the model and also added a quick test print: stage the model change, leave the print out of the commit.' },
    lines: block(1),
    facts: [
      { label: 'Start', value: 'git init' },
      { label: 'Hidden folder', value: '.git' },
      { label: '??', value: 'untracked', hint: 'Git ignores it for now' },
      { label: 'Areas', value: '3', hot: true },
    ],
    view: () => col(
      graph({ w: 920, h: 74,
        nodes: [
          { id: 'wf', x: 120, y: 22, box: 200, label: 'working folder', tone: 'a', sub: 'your files as you edit them' },
          { id: 'st', x: 460, y: 22, box: 200, label: 'staging area', tone: 'b', sub: 'picked for the next commit' },
          { id: 'repo', x: 800, y: 22, box: 200, label: 'repository (.git)', tone: 'keep', sub: 'saved commits' },
        ],
        edges: [to('wf', 'st', 'hot', 'git add'), to('st', 'repo', 'hot', 'git commit')] }),
      row(
        col(
          codeBox(SH_INIT, 'bash', 'terminal'),
          sh(OUT_INIT_A, 'Output: two new files', (i) => (i >= 3 ? 'a' : '')),
        ),
        sh(OUT_INIT_B, 'Output: after git add', (i) => (i >= 8 ? 'b' : '')),
      ),
    ),
  },
  {
    label: 'Commits',
    title: 'Commits: saved versions with a message',
    kind: 'Concept',
    body: [
      'A <strong>commit</strong> is a saved version of the staged files, with a short message saying what changed. <code>git commit -m "message"</code> makes one. Our first commit saves train.py and README.md.',
      'Each commit gets a <strong>hash</strong>: an ID worked out from its content, 40 letters and digits long, like <code>e58560e895c3…</code>. Git usually shows the first 7: <code>e58560e</code>. Each commit also points back to its <strong>parent</strong>, the commit before it. That chain is the history.',
      'We change epochs from 5 to 10, add, and commit again. <code>git log --oneline</code> lists the history, newest first; <code>git log -1</code> shows the newest commit in full.',
    ],
    example: { title: 'Two saves', steps: [
      'Commit 1: <strong>131820c</strong> “Add training script”. No parent: it is the first (the root).',
      'Edit epochs = 5 → 10, <code>git add</code>, <code>git commit</code> → <strong>e58560e</strong>.',
      'e58560e points back to 131820c, its parent.',
    ] },
    plain: [
      { term: 'commit', means: 'One saved version of the project, with a message, an author and a time.',
        everyday: 'A save point in a game: you can always load it again.',
        ai: 'Commit before each training run, so the run can be tied to exact code.' },
      { term: 'hash', means: 'The unique ID of a commit, made from its content; the short form is the first 7 characters.',
        everyday: 'A receipt number: quote it and anyone can find that exact purchase.',
        ai: 'Experiment trackers (MLflow, Weights & Biases) store the commit hash next to each run.' },
    ],
    note: { title: 'In AI work', text: 'Write messages a future you can search: “Train for 10 epochs” beats “update”. When last week’s run was better, the log tells you which commit to go back to.' },
    lines: block(2),
    facts: [
      { label: 'Commits', value: '2' },
      { label: 'Newest', value: 'e58560e', hot: true },
      { label: 'Short hash', value: '7 chars' },
      { label: 'Full hash', value: '40 chars' },
    ],
    view: () => row(
      col(
        graph({ w: 360, h: 92, title: 'the history so far',
          nodes: [cm('131820c', 70, 26, 'Add training script'), cm('e58560e', 270, 26, 'Train for 10 epochs', 'keep')],
          edges: [to('e58560e', '131820c', undefined, 'parent')] }),
        table({ title: 'what commit e58560e stores', cols: ['field', 'value'], wave: true,
          rows: [['hash', 'e58560e895c3…'], ['parent', '131820c'], ['author', 'Ada <ada@example.com>'], ['message', 'Train for 10 epochs']],
          cellTone: (i, j) => (j === 1 && i === 0 ? 'keep' : '') }),
        codeBox(SH_COMMIT, 'bash', 'terminal'),
      ),
      sh(OUT_COMMIT, 'Output', (i, l) => (/^(\[main|e58560e|commit )/.test(l) && i > 1 ? 'keep' : '')),
    ),
  },
  {
    label: 'Diff',
    title: 'Diff: see exactly what changed',
    kind: 'Step',
    body: [
      'Before you commit, check what you changed. <code>git diff</code> compares the working folder with the last commit and prints only the lines that differ.',
      'Read it line by line: <code>-</code> is the old line (rose), <code>+</code> is the new one (green), and lines starting with a space are unchanged, shown for context. <code>@@ -1,3 +1,3 @@</code> means “lines 1–3 of the old file, lines 1–3 of the new one”.',
      'After <code>git add</code>, plain <code>git diff</code> shows nothing; <code>git diff --staged</code> shows what is staged. <code>--stat</code> sums it up: 1 line in, 1 line out. Then we commit “Lower learning rate”.',
    ],
    example: { title: 'lr = 0.01 → 0.001', steps: [
      '<code>git status -s</code> shows <code>&nbsp;M train.py</code>: modified, not staged yet.',
      '<code>git diff</code>: <code>-lr = 0.01</code> and <code>+lr = 0.001</code>. Nothing else changed.',
      'Add and commit → <strong>6a47156</strong>. The history now has 3 commits.',
    ] },
    plain: [
      { term: 'diff', means: 'A list of the lines that were removed (-) and added (+) between two versions.',
        everyday: '“Track changes” in Word: crossed-out old text next to the new text.',
        ai: 'Read the diff before a long training run, and in every code review.' },
    ],
    note: { title: 'In AI work', text: 'Always read the diff before a long training run. A changed seed, a leftover debug flag or a wrong learning rate shows up there in a second, before it costs hours of GPU time.' },
    lines: block(3),
    facts: [
      { label: 'Old line', value: '-lr = 0.01' },
      { label: 'New line', value: '+lr = 0.001', hot: true },
      { label: 'Changed', value: '1 in, 1 out' },
      { label: 'New commit', value: '6a47156' },
    ],
    view: () => row(
      col(
        codeBox(SH_DIFF, 'bash', 'terminal'),
        sh(OUT_DIFF_B, 'Output: commit and log', (i) => (i === 4 ? 'keep' : '')),
      ),
      sh(OUT_DIFF, 'Output: the diff', (_i, l) => (/^-lr/.test(l) ? 'null' : /^\+lr/.test(l) ? 'keep' : /^@@/.test(l) ? 'a' : '')),
    ),
  },
  {
    label: 'Branches',
    title: 'Branches and HEAD: try an idea on the side',
    kind: 'Concept',
    body: [
      'A <strong>branch</strong> is a name that points at a commit. <code>main</code> is the branch Git made for us; it points at our newest commit, 6a47156. A new branch lets you try an idea without touching main.',
      '<code>git switch -c dropout</code> makes a branch called dropout and moves you onto it. We add <code>dropout = 0.2</code> and commit (<code>-am</code> = add every changed file, then commit). The dropout branch moves forward to 95c1aeb; main stays at 6a47156.',
      '<strong>HEAD</strong> is Git’s “you are here” marker: it points at the branch you are on. <code>git branch</code> marks it with <code>*</code>; <code>git log --decorate</code> prints <code>HEAD -&gt; dropout</code>.',
    ],
    example: { title: 'Try dropout safely', steps: [
      '<code>git switch -c dropout</code>: a new name at 6a47156, and HEAD moves to it.',
      'Commit “Add dropout” → <strong>95c1aeb</strong>. dropout moves there; main does not.',
      '<code>git switch main</code> would put train.py back without the dropout line.',
    ] },
    plain: [
      { term: 'branch', means: 'A movable name for a line of commits; each new commit moves the branch forward.',
        everyday: 'A copy of a recipe you can experiment on, while the original stays safe.',
        ai: 'One branch per experiment: dropout, bigger-batch, new-tokenizer.' },
      { term: 'HEAD', means: 'Git’s marker for where you are now: the branch (and so the commit) you have checked out.',
        everyday: 'The “you are here” dot on a mall map.',
        ai: 'Tells you which experiment’s code is in your folder before you start a run.' },
    ],
    note: { title: 'In AI work', text: 'Keep main as the version that works. A failed idea is just a branch you never merge, and you can still look at it later.' },
    lines: block(4),
    facts: [
      { label: 'main →', value: '6a47156' },
      { label: 'dropout →', value: '95c1aeb', hot: true },
      { label: 'HEAD →', value: 'dropout' },
      { label: 'Branches', value: '2' },
    ],
    view: () => col(
      graph({ w: 720, h: 128, title: 'commits, branch names and HEAD',
        nodes: [
          cm('131820c', 60, 86, 'Add training script'), cm('e58560e', 200, 86, 'Train for 10 epochs'),
          cm('6a47156', 340, 86, 'Lower learning rate'), cm('95c1aeb', 480, 86, 'Add dropout', 'keep'),
          lbl('main', 340, 22), lbl('dropout', 480, 22), lbl('HEAD', 620, 22, 'hot'),
        ],
        edges: [to('95c1aeb', '6a47156'), to('6a47156', 'e58560e'), to('e58560e', '131820c'),
          to('main', '6a47156', 'b'), to('dropout', '95c1aeb', 'b'), to('HEAD', 'dropout', 'hot')] }),
      row(
        codeBox(SH_BRANCH, 'bash', 'terminal'),
        sh(OUT_BRANCH, 'Output', (_i, l) => (/HEAD ->|^\* dropout/.test(l) ? 'hot' : '')),
      ),
    ),
  },
  {
    label: 'Merge',
    title: 'Merge: fast-forward or a merge commit',
    kind: 'Concept',
    body: [
      'To <strong>merge</strong> is to bring the commits of one branch into another. Switch to the branch that should receive them (main), then run <code>git merge dropout</code>.',
      'If main has not moved since dropout split off, Git just slides the main label forward to 95c1aeb. That is a <strong>fast-forward</strong>: no new commit is made.',
      'If both branches got new commits (main: “Describe the project”, batch-size: “Use batch size 32”), Git makes a <strong>merge commit</strong>, 81325ac, with <em>two</em> parents. In <code>git log --graph</code> the two lines meet there.',
    ],
    example: { title: 'Two merges', steps: [
      'main at 6a47156, dropout at 95c1aeb, main has no new commits → fast-forward: main jumps to 95c1aeb.',
      'Then main gets 3c0a29a and batch-size gets edd5407: the lines split.',
      '<code>git merge batch-size</code> → merge commit <strong>81325ac</strong>, parents 3c0a29a and edd5407.',
    ] },
    plain: [
      { term: 'merge', means: 'Combining the work of one branch into another.',
        everyday: 'Two people edited copies of one essay; you combine both sets of edits into one.',
        ai: 'An experiment branch beat main on the eval: merge it so it becomes the new baseline.' },
      { term: 'fast-forward', means: 'A merge where the target branch had no new work, so its label just moves forward.',
        everyday: 'Catching up on a series: you just watch the next episodes, nothing to combine.',
        ai: 'Most merges of a single experiment branch into an unchanged main.' },
      { term: 'merge commit', means: 'A commit with two parents that joins two lines of work.',
        everyday: 'The point where two roads join into one.',
        ai: 'Records the moment an idea joined main, useful when tracing a change in results.' },
    ],
    note: { title: 'In AI work', text: 'When an experiment branch beats main on your evaluation, merge it. The merge commit records when that idea became the new baseline.' },
    lines: block(5),
    facts: [
      { label: 'Fast-forward', value: 'no new commit' },
      { label: 'Merge commit', value: '81325ac', hot: true },
      { label: 'Its parents', value: '2', hint: '3c0a29a, edd5407' },
      { label: 'Strategy', value: 'ort', hint: 'Git’s default way to merge' },
    ],
    view: () => col(
      row(
        graph({ w: 400, h: 128, title: '1 · fast-forward: main slides forward',
          nodes: [cm('e58560e', 42, 86), cm('6a47156', 156, 86), cm('95c1aeb', 270, 86, undefined, 'keep'),
            { ...lbl('main', 156, 22, 'b'), id: 'old', label: 'main', dim: true }, lbl('main', 270, 22, 'hot'), lbl('dropout', 360, 86, 'b', 72)],
          edges: [to('95c1aeb', '6a47156'), to('6a47156', 'e58560e'), { ...to('old', '6a47156'), dim: true, dash: true },
            to('main', '95c1aeb', 'hot'), to('dropout', '95c1aeb', 'b')],
          caption: 'Faded: where main was before.' }),
        graph({ w: 470, h: 168, title: '2 · merge commit: two parents',
          nodes: [cm('95c1aeb', 50, 85), cm('3c0a29a', 190, 40, 'Describe the project', '', true), cm('edd5407', 190, 130, 'Use batch size 32', 'a'),
            cm('81325ac', 330, 85, undefined, 'keep'), lbl('main', 430, 85, 'hot', 56)],
          edges: [to('3c0a29a', '95c1aeb'), to('edd5407', '95c1aeb'), to('81325ac', '3c0a29a', 'keep'), to('81325ac', 'edd5407', 'keep'),
            to('main', '81325ac', 'hot')] }),
      ),
      row(
        codeBox(SH_MERGE, 'bash', 'terminal'),
        sh(OUT_MERGE_A, 'Output: the two merges', (_i, l) => (/Fast-forward|Merge made/.test(l) ? 'keep' : '')),
        sh(OUT_MERGE_B, 'Output: the history', (i) => (i === 1 ? 'keep' : i === 3 ? 'a' : '')),
      ),
    ),
  },
  {
    label: 'Conflict',
    title: 'Merge conflicts: when both changed the same line',
    kind: 'Step',
    body: [
      'A <strong>merge conflict</strong> happens when two branches changed the same line in different ways. Git cannot guess which one you want, so it stops and asks you.',
      'Here main set <code>lr = 0.005</code> and branch high-lr set <code>lr = 0.1</code>. <code>git merge high-lr</code> prints CONFLICT and writes both versions into train.py between markers: <code>&lt;&lt;&lt;&lt;&lt;&lt;&lt; HEAD</code> (your side), <code>=======</code> (the split), <code>&gt;&gt;&gt;&gt;&gt;&gt;&gt; high-lr</code> (their side).',
      'To fix it, edit the file: keep the line you want and delete the three marker lines. Then <code>git add train.py</code> and <code>git commit</code>. <code>UU</code> in <code>git status -s</code> means “not merged yet: fix me”.',
    ],
    example: { title: 'Fix it', steps: [
      'Open train.py: lines 1–5 are the conflict (left).',
      'Keep <code>lr = 0.005</code> (say it trained better); delete <code>lr = 0.1</code> and the 3 markers.',
      '<code>git add</code>, <code>git commit --no-edit</code> → merge commit <strong>9d1ee85</strong>.',
    ] },
    plain: [
      { term: 'merge conflict', means: 'Two branches changed the same lines differently, so a person must choose the result.',
        everyday: 'Two people wrote different times into the same slot of a shared calendar.',
        ai: 'Common in config files when two people tune the same setting, such as the learning rate.' },
    ],
    note: { title: 'In AI work', text: 'Decide a conflict by the results, not by who merges last. If both values are worth keeping, make one a setting you can choose at run time.' },
    lines: block(6),
    facts: [
      { label: 'Ours (HEAD)', value: 'lr = 0.005' },
      { label: 'Theirs', value: 'lr = 0.1' },
      { label: 'Status', value: 'UU', hint: 'unmerged' },
      { label: 'Fixed in', value: '9d1ee85', hot: true },
    ],
    view: () => row(
      col(
        codeBox(SH_CONFLICT, 'bash', 'terminal'),
        graph({ w: 380, h: 168,
          nodes: [cm('81325ac', 46, 85), cm('d68e17c', 180, 40, 'main: lr = 0.005', 'keep', true), cm('58782e7', 180, 130, 'high-lr: lr = 0.1', 'null'),
            cm('9d1ee85', 320, 85, 'fixed by hand', 'hot', true)],
          edges: [to('d68e17c', '81325ac'), to('58782e7', '81325ac'), to('9d1ee85', 'd68e17c', 'keep'), to('9d1ee85', '58782e7', 'null')] }),
      ),
      col(
        sh(OUT_CONFLICT, 'Output', (_i, l) => (/CONFLICT|^UU/.test(l) ? 'null' : /^\[main/.test(l) ? 'keep' : '')),
        sh(OUT_CONFLICT_FILE, 'train.py during the conflict', (i) => (i === 2 ? 'keep' : i === 4 ? 'null' : i >= 1 && i <= 5 ? 'a' : '')),
      ),
    ),
  },
  {
    label: 'Undo',
    title: 'Undo: restore a file, revert a commit',
    kind: 'Step',
    body: [
      'Git has a different undo for each area. <code>git restore train.py</code> throws away your edits in the working folder and puts back the last committed version. Careful: those edits are gone for good.',
      '<code>git restore --staged train.py</code> takes a change back out of the staging area but keeps the edit in the file. In <code>git status -s</code> the left letter is the staging area and the right letter the working folder: <code>M&nbsp;</code> staged, <code>&nbsp;M</code> not staged.',
      'For a bad commit that is already saved, use <code>git revert</code>. It makes a <em>new</em> commit that does the opposite, so the history stays honest. “Train for 1000 epochs” (4c4bf60) is undone by 87df6f9, and epochs is 10 again.',
    ],
    example: { title: 'Two accidents', steps: [
      'train.py overwritten with 1 line and staged by mistake → <code>M&nbsp; train.py</code>.',
      '<code>restore --staged</code> → <code>&nbsp;M train.py</code>; <code>restore</code> → clean, and <code>wc -l</code> counts 5 lines again.',
      'Bad commit 4c4bf60 → <code>git revert HEAD</code> → 87df6f9; <code>grep</code> shows epochs = 10.',
    ] },
    plain: [
      { term: 'restore', means: 'Put a file back to how it was in the last commit (or take it out of the staging area).',
        everyday: 'Closing a document without saving: back to the last saved copy.',
        ai: 'Throw away quick hacks in a notebook or script before you commit.' },
      { term: 'revert', means: 'Make a new commit that cancels an old one, without deleting the old one.',
        everyday: 'A correction printed in the next day’s newspaper, instead of tearing out the page.',
        ai: 'Undo a bad config change on main while keeping the record of runs that used it.' },
    ],
    note: { title: 'In AI work', text: 'On shared branches, revert instead of rewriting history. Experiment logs point at commit hashes; deleting commits (git reset --hard, then a force push) can make a logged run impossible to reproduce.' },
    lines: block(7),
    facts: [
      { label: 'Edits only', value: 'restore' },
      { label: 'Unstage', value: 'restore --staged' },
      { label: 'Saved commit', value: 'revert', hot: true },
      { label: 'Revert commit', value: '87df6f9' },
    ],
    view: () => row(
      col(
        sh(OUT_UNDO_A, 'Terminal: restore', (_i, l) => (l === 'M  train.py' ? 'b' : l === ' M train.py' ? 'a' : /5 train/.test(l) ? 'keep' : '')),
        table({ title: 'which undo?', cols: ['the mistake is…', 'command'], wave: true,
          rows: [['in the working folder', 'git restore'], ['in the staging area', 'restore --staged'], ['in a commit', 'git revert']],
          cellTone: (i, j) => (j === 1 ? (['a', 'b', 'keep'] as Tone[])[i] : '') }),
      ),
      sh(OUT_UNDO_B, 'Terminal: revert', (_i, l) => (/^\[main 4c4bf60|^4c4bf60/.test(l) ? 'null' : /^\[main 87df|^87df|^epochs/.test(l) ? 'keep' : '')),
    ),
  },
  {
    label: 'Remotes',
    title: 'Remotes: push, clone and pull',
    kind: 'Concept',
    body: [
      'So far everything lives on one computer. A <strong>remote</strong> is another copy of the repository somewhere else, usually on GitHub. By habit the main remote is called <strong>origin</strong>. Here origin is a folder on this Mac (<code>origin.git</code>) so the lesson runs offline; with GitHub only the address changes.',
      '<strong>push</strong> sends your new commits to the remote. <strong>clone</strong> copies a whole remote repository, history included, into a new folder. <strong>pull</strong> fetches the commits others pushed and merges them into your branch.',
      'Ada pushes main. Her teammate Grace clones origin, commits “Add run instructions” (a268479) and pushes. Ada runs <code>git pull</code>: a fast-forward from 87df6f9 to a268479. <code>origin/main</code> is Ada’s note of where main is on origin.',
    ],
    example: { title: 'Ada and Grace', steps: [
      'Ada: <code>git push -u origin main</code> → origin now has main (<code>-u</code> remembers origin for later pushes).',
      'Grace: <code>git clone</code>, commit a268479, <code>git push</code> → origin moves 87df6f9..a268479.',
      'Ada: <code>git pull</code> → her main and origin/main are both at a268479.',
    ] },
    plain: [
      { term: 'remote', means: 'Another copy of the repo, on a server or another folder; origin is the usual name.',
        everyday: 'The cloud copy of your phone’s photos.',
        ai: 'A GitHub repo, or a Hugging Face Hub repo for a model or dataset.' },
      { term: 'clone', means: 'Download a full copy of a remote repo, with its whole history.',
        everyday: 'Photocopying a whole binder, not just the last page.',
        ai: 'git clone a course repo or a model repo to run it on your machine.' },
      { term: 'push', means: 'Upload your new commits to the remote.',
        everyday: 'Posting your new pages into the shared binder.',
        ai: 'Share an experiment branch so a teammate can rerun it.' },
      { term: 'pull', means: 'Download the remote’s new commits and merge them into your branch.',
        everyday: 'Getting the pages others added to the shared binder.',
        ai: 'Start each day with git pull before you train on stale code.' },
    ],
    note: { title: 'In AI work', text: 'Hugging Face Hub model and dataset repos are Git repos: you clone, commit and push to them the same way. Large files go through Git LFS, an add-on that stores big files outside the normal history.' },
    lines: block(8),
    facts: [
      { label: 'Remote name', value: 'origin' },
      { label: 'Grace pushed', value: 'a268479' },
      { label: 'Ada pulled', value: 'fast-forward', hot: true },
      { label: 'Copies of the repo', value: '3' },
    ],
    view: () => col(
      row(
        graph({ w: 560, h: 110, title: 'three copies of one repo',
          nodes: [
            { id: 'ada', x: 80, y: 28, box: 150, label: 'Ada: tiny-model', tone: 'b', sub: 'pulls a268479' },
            { id: 'org', x: 280, y: 28, box: 130, label: 'origin.git', tone: 'keep', sub: 'shared copy (GitHub)' },
            { id: 'gr', x: 480, y: 28, box: 150, label: 'Grace: teammate', tone: 'a', sub: 'clones, pushes' },
          ],
          edges: [to('ada', 'org', 'hot', 'push'), to('gr', 'org', 'a', 'push')],
          caption: 'Each copy has the full history. origin is the one everyone pushes to.' }),
        sh(OUT_REMOTE_GRACE, 'Grace’s terminal', (_i, l) => (/a268479/.test(l) ? 'a' : '')),
      ),
      row(
        sh(OUT_REMOTE_ADA, 'Ada’s terminal'),
        sh(OUT_REMOTE_PULL, 'Ada’s terminal, later', (_i, l) => (/^a268479|Fast-forward/.test(l) ? 'keep' : '')),
      ),
    ),
  },
  {
    label: 'Pull request',
    title: 'GitHub: forks and pull requests',
    kind: 'Concept',
    body: [
      'On GitHub you often want to change a project you cannot push to. A <strong>fork</strong> is your own copy of someone else’s repository, on GitHub. You clone your fork, work on a branch, and push that branch to your fork.',
      'A <strong>pull request</strong> (PR) is a request on GitHub: “please merge my branch into your main”. It shows the diff, runs automatic checks, and lets people comment on single lines. When it is approved, someone clicks Merge.',
      'The Git part runs here for real: branch fix-typo, one commit, <code>git push -u origin fix-typo</code> (origin plays your fork). The PR itself is a button on github.com, so it is drawn, not run. Even in your own repo, a PR per branch is a good habit: a review before main changes.',
    ],
    example: { title: 'Fix a typo in someone’s project', steps: [
      'Fork their repo on github.com, then <code>git clone</code> your fork.',
      '<code>git switch -c fix-typo</code>, commit, <code>git push -u origin fix-typo</code>.',
      'On GitHub: “Compare &amp; pull request” → they review the diff → Merge.',
    ] },
    plain: [
      { term: 'fork', means: 'Your own copy of someone else’s repo on GitHub, which you are allowed to push to.',
        everyday: 'Copying a friend’s recipe into your own notebook before changing it.',
        ai: 'Fork an open-source AI library to fix a bug or add a feature.' },
      { term: 'pull request', means: 'A page on GitHub that asks to merge one branch into another, with the diff and a discussion.',
        everyday: 'Handing in an edited draft and asking the editor to accept it.',
        ai: 'Where a teammate reviews a new prompt, eval or training config before it reaches main.' },
    ],
    note: { title: 'In AI work', text: 'Open-source AI projects such as transformers and PyTorch take changes only through pull requests, and their automatic checks run the tests on every PR.' },
    lines: block(9),
    facts: [
      { label: 'Branch', value: 'fix-typo' },
      { label: 'Commit', value: '0d53fed' },
      { label: 'Pushed to', value: 'origin/fix-typo', hot: true },
      { label: 'Merge', value: 'on github.com' },
    ],
    view: () => col(
      graph({ w: 920, h: 172, title: 'the fork and pull request flow',
        nodes: [
          { id: 'up', x: 100, y: 52, box: 170, label: 'their repo', tone: 'keep', sub: 'on GitHub' },
          { id: 'fk', x: 380, y: 52, box: 170, label: 'your fork', tone: 'b', sub: 'on GitHub (= origin)', subUp: true },
          { id: 'lp', x: 380, y: 142, box: 170, label: 'your laptop', tone: 'a' },
          { id: 'pr', x: 660, y: 52, box: 170, label: 'pull request', tone: 'hot', sub: 'diff, checks, review', subUp: true },
          { id: 'mg', x: 660, y: 142, box: 170, label: 'merged into main', tone: 'keep' },
        ],
        edges: [to('up', 'fk', undefined, '1 fork'), { ...to('fk', 'lp', undefined, '2 clone'), shift: 14 },
          { ...to('lp', 'fk', 'a', '3 push branch'), shift: 14 }, to('fk', 'pr', 'hot', '4 open PR'), to('pr', 'mg', 'keep')] }),
      row(
        codeBox(SH_PR, 'bash', 'terminal'),
        sh(OUT_PR, 'Output', (_i, l) => (/fix-typo -> fix-typo|origin\/fix-typo$/.test(l) ? 'keep' : '')),
      ),
    ),
  },
  {
    label: '.gitignore',
    title: '.gitignore: keep data, models and keys out',
    kind: 'Why it matters',
    body: [
      'Some files must never be committed. Data and model files are big (often gigabytes) and change often; Git keeps every version forever, so the repo gets huge. Secrets such as API keys must never leave your computer.',
      'A <strong>.gitignore</strong> file lists name patterns for Git to ignore. <code>data/</code> ignores the whole folder, <code>*.pt</code> any file ending in .pt (PyTorch model weights), <code>.env</code> the file that holds your keys. Commit the .gitignore itself.',
      'Before it, <code>git status -s</code> showed <code>?? .env</code>, <code>?? data/</code> and <code>?? model.pt</code>: one <code>git add .</code> away from a commit. After it, only .gitignore shows. <code>git check-ignore -v</code> prints which rule hides each file.',
    ],
    example: { title: 'Three files Git now ignores', steps: [
      '<code>data/train.csv</code> → rule 1, <code>data/</code>: the training data.',
      '<code>model.pt</code> → rule 2, <code>*.pt</code>: saved model weights.',
      '<code>.env</code> → rule 3, <code>.env</code>: holds <code>API_KEY=…</code>.',
    ] },
    plain: [
      { term: '.gitignore', means: 'A text file of name patterns that Git should never track.',
        everyday: 'A “do not pack” list stuck to your suitcase.',
        ai: 'Keeps datasets, checkpoints (.pt, .safetensors) and .env API keys out of the repo.' },
    ],
    note: { title: 'In AI work', text: 'If a key was ever committed and pushed, deleting the file later is not enough: it stays in the history. Revoke the key with the provider and make a new one. Keep data in cloud storage or on the Hugging Face Hub, and write in Git which version you used.' },
    lines: block(10),
    facts: [
      { label: 'Rules', value: '3' },
      { label: 'Ignored', value: 'data/, *.pt, .env', hot: true },
      { label: 'Tracked', value: '.gitignore' },
      { label: 'Commit', value: '66eeb5b' },
    ],
    view: () => row(
      col(
      table({ title: 'the project folder', cols: ['file', 'what it is', 'in Git?'], wave: true,
        rows: [
          ['train.py', 'training code', 'yes'],
          ['README.md', 'notes', 'yes'],
          ['.gitignore', 'the ignore rules', 'yes'],
          ['data/train.csv', 'training data', 'no · data/'],
          ['model.pt', 'model weights', 'no · *.pt'],
          ['.env', 'API key', 'no · .env'],
        ],
        cellTone: (i, j) => (j === 2 ? (i < 3 ? 'keep' : 'null') : ''),
        caption: 'Code and rules go in Git. Data, weights and secrets stay out.' }),
        codeBox(SH_IGNORE, 'bash', 'terminal'),
      ),
      col(
        sh(OUT_IGNORE, 'Output', (i, l) => (i >= 1 && i <= 3 ? 'null' : /^\.gitignore:/.test(l) ? 'keep' : '')),
      ),
    ),
  },
  {
    label: 'Stash & rebase',
    title: 'Stash an edit, then rebase instead of merge',
    kind: 'Step',
    body: [
      'A fresh repo. You are halfway through an edit to train.py when something else needs doing. <code>git stash</code> puts the unfinished edit on a shelf and leaves the folder clean; <code>git stash pop</code> takes it back off later, on any branch.',
      'Now main and add-eval have both moved on from the same commit, so the history splits (first log). A merge would join them with a merge commit. <code>git rebase main</code> does something else: it <strong>replays</strong> add-eval’s commits on top of the newest main, giving one straight line (second log).',
      'Look at the hash: “Add eval script” was 89592e6 and is now <strong>0b0967b</strong>. Rebase makes new commits and throws the old ones away. That is fine on your own branch, but never rebase commits other people already pulled, because their copies still have the old ones.',
    ],
    example: { steps: [
      '<code> M train.py</code> → git stash → status is clean.',
      'Commit on add-eval (89592e6), back to main, stash pop, commit 03f54c6: two lines from e443137.',
      'git rebase main on add-eval → its commit is replayed after 03f54c6.',
      'One straight line: e443137 → 03f54c6 → <strong>0b0967b</strong> (new hash).',
    ] },
    plain: [
      { term: 'stash', means: 'Put unfinished, uncommitted changes aside on a shelf, and bring them back later with stash pop.', everyday: 'Sliding a half-done puzzle into a drawer to clear the table.', ai: 'Pause a half-tuned config to fix an urgent bug on main.' },
      { term: 'rebase', means: 'Replay a branch’s commits on top of another branch, making new commits and a straight history.', everyday: 'Rewriting your notes as if you had started after the latest meeting.', ai: 'Bring your experiment branch up to date with main before opening a pull request.' },
      { term: 'rewriting history', means: 'Replacing commits with new ones (new hashes), as rebase and reset do.', everyday: 'Reprinting a book with changes: old copies no longer match the new one.', ai: 'Logged runs point at hashes; rewritten hashes break that link.' },
    ],
    note: { title: 'Golden rule', text: 'Rebase only your own branch, before others use it. On a shared branch, merge. “Squash and merge” on GitHub does a similar clean-up for you when a pull request lands.' },
    lines: block(11),
    facts: [
      { label: 'stash', value: 'edit put aside' },
      { label: 'Before rebase', value: '2 lines' },
      { label: 'After', value: '1 straight line', hot: true },
      { label: 'Old → new hash', value: '89592e6 → 0b0967b' },
    ],
    view: () => col(
      row(
        graph({ w: 330, h: 150, title: 'before: two lines',
          nodes: [cm('e443137', 50, 75), cm('03f54c6', 180, 30, 'Lower learning rate', '', true), cm('89592e6', 180, 120, 'Add eval script', 'a'),
            lbl('main', 285, 30, 'b', 56), lbl('add-eval', 285, 120, 'a', 72)],
          edges: [to('03f54c6', 'e443137'), to('89592e6', 'e443137'), to('main', '03f54c6', 'b'), to('add-eval', '89592e6', 'a')] }),
        graph({ w: 440, h: 110, title: 'after git rebase main: one line',
          nodes: [cm('e443137', 50, 60), cm('03f54c6', 170, 60), cm('0b0967b', 290, 60, 'Add eval script', 'keep'), lbl('add-eval', 395, 60, 'hot', 72)],
          edges: [to('03f54c6', 'e443137'), to('0b0967b', '03f54c6', 'keep'), to('add-eval', '0b0967b', 'hot')] }),
      ),
      row(
        codeBox(SH_STASH, 'bash', 'terminal'),
        sh(OUT_STASH, 'Output', (_i, l) => (/Successfully rebased|0b0967b/.test(l) ? 'keep' : /89592e6/.test(l) ? 'a' : '')),
      ),
    ),
  },
  {
    label: 'Reset & reflog',
    title: 'Reset moves the branch; reflog remembers everything',
    kind: 'Step',
    body: [
      '<code>git reset</code> moves the current branch back to an older commit. What happens to the work in between depends on the flag. <code>--soft</code> keeps it <strong>staged</strong>: two messy “WIP” commits become one clean “Train for 8 epochs”. <code>--mixed</code> (the default) keeps it but unstaged. <code>--hard</code> <strong>throws it away</strong>, from the folder too.',
      'A hard reset looks final, but Git keeps a diary of every place HEAD has been: the <strong>reflog</strong>. It shows 65689a2 one move ago, as HEAD@{1}. <code>git reset --hard HEAD@{1}</code> brings the lost commit straight back.',
      'Compare with revert from the Undo step: revert adds a new commit and is safe on shared branches; reset rewrites your branch and is for local clean-up before you push.',
    ],
    example: { steps: [
      'Two commits: WIP (eba6ab8), WIP again (ea9fd72).',
      'reset --soft HEAD~2 → <code>M&nbsp; train.py</code> still staged → commit once: 65689a2.',
      'reset --hard HEAD~1 → 65689a2 vanishes from the log.',
      'reflog: HEAD@{1} = 65689a2 → reset --hard HEAD@{1} → <strong>back</strong>.',
    ] },
    plain: [
      { term: 'reset --soft / --mixed / --hard', means: 'Move the branch back; soft keeps changes staged, mixed keeps them unstaged, hard deletes them.', everyday: 'Tearing pages out of a notebook: keep them in a folder, on the desk, or in the bin.', ai: 'Squash messy experiment commits into one clean one before a pull request.' },
      { term: 'reflog', means: 'Git’s private diary of every commit HEAD pointed at, kept for about 90 days by default.', everyday: 'A browser history that still has the page you closed.', ai: 'Rescue a training script you reset away by mistake.' },
      { term: 'HEAD~2 / HEAD@{1}', means: 'HEAD~2 is two commits back in history; HEAD@{1} is where HEAD was one move ago.', everyday: '“Two chapters back” versus “the page I was on before I jumped”.', ai: 'Quick ways to name a commit without copying its hash.' },
    ],
    note: { title: 'In AI work', text: 'Only uncommitted work is truly lost by reset --hard: Git never saved it. Commit often, even as WIP, then tidy up with reset --soft before you push.' },
    lines: block(12),
    facts: [
      { label: 'WIP commits', value: '2 → 1', hint: 'reset --soft' },
      { label: 'reset --hard', value: 'commit gone' },
      { label: 'reflog HEAD@{1}', value: '65689a2', hot: true },
      { label: 'Recovered', value: 'yes' },
    ],
    view: () => row(
      col(
        table({ title: 'git reset, three ways', cols: ['flag', 'branch moves', 'changes are'], wave: true,
          rows: [['--soft', 'yes', 'kept, staged'], ['--mixed (default)', 'yes', 'kept, unstaged'], ['--hard', 'yes', 'thrown away']],
          rowTone: (i) => (i === 2 ? 'drop' : i === 0 ? 'keep' : '') }),
        codeBox(SH_RESET, 'bash', 'terminal'),
      ),
      sh(OUT_RESET, 'Output', (_i, l) => (/HEAD@\{1\}|is now at 65689a2/.test(l) ? 'keep' : /^65689a2 Train/.test(l) ? 'hot' : '')),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Git',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise whose output proves it.',
      'The most asked are 3 (merge versus rebase), 4 (conflicts) and 5 (reset, revert or restore). Story questions are common too, like 6 and 10: say the steps in order, calmly, and mention what you would do to stop it happening again.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what the command does in one plain sentence.',
      'Give an example from this lesson’s output.',
      'Say when you would use it on a real team.',
      'Name the risk: rewritten history, lost edits, a leaked secret.',
    ] },
    note: { title: 'Watch out', text: 'Never force-push a shared branch without telling the team. It replaces history everyone else has, and their next pull fails or brings the old commits back.' },
    view: () => row(col(...GIT_QA.slice(0, 5)), col(...GIT_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Make a throwaway repo with six commits (or use any test repo) and run each exercise before you look at the answer. The answers were printed by running the commands in the last part of the code panel, with git 2.43.',
      'Exercises 3 and 4 are one real story: bisect finds the commit that set the learning rate to 10 in one round of halving plus a test, and revert cancels it without touching history. train.py says lr = 0.01 again.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Say what you expect git status or git log to show before you run it.',
      'Type the commands yourself; don’t paste.',
      'Compare with the output for that exercise (they start # P1 … # P5).',
      'Undo it again and try another way: reset --mixed, revert a different commit.',
    ] },
    note: { title: 'Stretch', text: 'Make two commits on a branch, then squash them into one with git rebase -i HEAD~2 (change the second line from pick to squash). Compare the result with reset --soft from step 13.' },
    lines: block(13),
    view: () => row(
      col(...GIT_PRACTICE),
      col(codeBox(SH_PRACTICE, 'bash', 'practice.sh'), sh(OUT_PRACTICE, 'Answers', (_i, l) => (l.startsWith('# P') ? 'hot' : /first bad commit|^lr = 0.01/.test(l) ? 'keep' : ''))),
    ),
  },
  ],
};
