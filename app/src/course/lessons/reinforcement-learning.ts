// 05 · Reinforcement Learning: agent and environment, episodes, policies,
// return and discount, exploration (a multi-armed bandit), value and the
// Q-table, the Bellman idea, the Q-learning update by hand, training,
// deep RL (DQN, policy gradients) and RLHF for LLMs.
//
// One tiny world is used throughout: a 4 × 4 grid with a start, a goal and
// two pits, written in plain Python + NumPy (Gymnasium is not installed).
// Every output below was printed by Python 3.11.4 with NumPy 1.25.2, with
// np.random.default_rng(0) everywhere (run, not typed). DQN, policy
// gradients and RLHF are shown as ideas only: torch is not installed.
// Added for interviews: MDP, on- vs off-policy, DQN's replay and target network,
// DPO, then ten interview questions and five practice exercises (part 12).

import { esc } from '../../engine/measure';
import { span } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, graph, output, plane, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- the world
const N = 4;
const START = 0, GOAL = 15;
const PITS = [5, 11];
const ARROWS = ['↑', '→', '↓', '←'];
const isPit = (s: number) => PITS.includes(s);
const isEnd = (s: number) => s === GOAL || isPit(s);
const baseTone = (s: number): Tone => (s === GOAL ? 'keep' : isPit(s) ? 'drop' : '');
const baseText = (s: number) => (s === GOAL ? 'G' : isPit(s) ? 'pit' : s === START ? 'S' : '');
const baseSub = (s: number) => (s === GOAL ? '+10' : isPit(s) ? '−10' : '');

/** The 4 × 4 grid world drawn as a real grid: index in the corner, label in the middle. */
function gridWorld(o: {
  title?: string;
  text?: (s: number) => string;
  sub?: (s: number) => string;
  tone?: (s: number) => Tone;
  /** Cells visited, in order: drawn as a line through their centres. */
  path?: number[];
  /** Cell where the agent stands (a dot). */
  agent?: number;
  /** Bigger text, for arrows. */
  big?: boolean;
  cell?: number;
  caption?: string;
}): string {
  const c = o.cell ?? 58, pad = 3, W = N * c + pad * 2;
  const cx = (s: number) => pad + (s % N) * c + c / 2;
  const cy = (s: number) => pad + Math.floor(s / N) * c + c / 2;
  let g = '';
  for (let s = 0; s < N * N; s += 1) {
    const tone = o.tone?.(s) ?? baseTone(s);
    const x = pad + (s % N) * c, y = pad + Math.floor(s / N) * c;
    g += `<g class="gn${tone ? ` t-${tone}` : ''}"><rect x="${x}" y="${y}" width="${c}" height="${c}" rx="4"/></g>`;
    g += `<text class="gs" style="text-anchor:start;font-size:9.5px" x="${x + 4}" y="${y + 8}">${s}</text>`;
  }
  if (o.path && o.path.length > 1) {
    g += `<polyline class="cv t-a thin" points="${o.path.map((s) => `${cx(s)},${cy(s)}`).join(' ')}"/>`;
    o.path.forEach((s) => { g += `<circle class="pp t-a" cx="${cx(s)}" cy="${cy(s)}" r="3.5"/>`; });
  }
  for (let s = 0; s < N * N; s += 1) {
    const tone = o.tone?.(s) ?? baseTone(s);
    const text = (o.text ?? baseText)(s), sub = (o.sub ?? baseSub)(s);
    const dy = sub ? -7 : 0;
    const size = o.big && !isEnd(s) ? 'font-size:21px;' : '';
    if (text) g += `<g class="gn${tone ? ` t-${tone}` : ''}"><text style="${size}paint-order:stroke;stroke:var(--panel);stroke-width:3px" x="${cx(s)}" y="${cy(s) + dy}">${esc(text)}</text></g>`;
    if (sub) g += `<text class="gs${tone ? ` t-${tone}` : ''}" style="paint-order:stroke;stroke:var(--panel);stroke-width:3px" x="${cx(s)}" y="${cy(s) + 12}">${esc(sub)}</text>`;
  }
  if (o.agent !== undefined) {
    g += `<circle class="pp t-a" cx="${cx(o.agent) + c / 2 - 12}" cy="${cy(o.agent) + c / 2 - 12}" r="7"/>`;
  }
  return `<figure class="plane graph">${o.title ? `<figcaption><b>${esc(o.title)}</b></figcaption>` : ''}
    <svg viewBox="0 0 ${W} ${W}" width="${W}" height="${W}" role="img">${g}</svg>
    ${o.caption ? `<p class="cap">${o.caption}</p>` : ''}</figure>`;
}

// ---------------------------------------------------------------- code panel
// ---------------------------------------------------------------- practice solutions (ran with Python 3.13, NumPy 2.5.5)
const PY_PRACTICE = `# P0. the world again, so this part runs on its own
import numpy as np
N, START, GOAL, PITS = 4, 0, 15, {5, 11}
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]
def step(s, a):
    r, c = divmod(s, N)
    r = min(max(r + MOVES[a][0], 0), N - 1)
    c = min(max(c + MOVES[a][1], 0), N - 1)
    s2 = r * N + c
    if s2 == GOAL: return s2, 10, True
    if s2 in PITS: return s2, -10, True
    return s2, -1, False

# P1. a discounted return by hand
rewards = [-1, -1, 10]
for gamma in [0.5, 0.9]:
    print("P1 gamma", gamma, "G", round(sum(gamma**k * r for k, r in enumerate(rewards)), 3))

# P2. one Q-learning update by hand
Q = np.zeros((16, 4)); Q[14, 1] = 5.0      # we already know Q(14, right) = 5
alpha, gamma = 0.5, 0.9
target = -1 + gamma * Q[14].max()          # from 13, move right to 14
Q[13, 1] += alpha * (target - Q[13, 1])
print("P2 target", round(target, 2), "new Q(13, right)", round(Q[13, 1], 2))

# P3. bandit: how much to explore?
p_win = [0.3, 0.5, 0.7]
for eps in [0.0, 0.1, 0.5]:
    rng = np.random.default_rng(0)
    est, n, wins = np.zeros(3), np.zeros(3), 0
    for t in range(1000):
        a = int(rng.integers(3)) if rng.random() < eps else int(np.argmax(est))
        r = float(rng.random() < p_win[a])
        n[a] += 1; est[a] += (r - est[a]) / n[a]; wins += r
    print("P3 eps", eps, "wins", int(wins), "pulls", n.astype(int))

# P4. gamma decides how far ahead the agent looks
def train(gamma, episodes=500, eps=0.1, seed=0):
    rng = np.random.default_rng(seed)
    Q = np.zeros((16, 4))
    for ep in range(episodes):
        s = START
        for t in range(50):
            a = int(rng.integers(4)) if rng.random() < eps else int(np.argmax(Q[s]))
            s2, r, done = step(s, a)
            Q[s, a] += 0.5 * (r + (0 if done else gamma * Q[s2].max()) - Q[s, a])
            s = s2
            if done: break
    s, path = START, [START]
    while s != GOAL and len(path) < 8 and s not in PITS:
        s, _, _ = step(s, int(np.argmax(Q[s]))); path.append(s)
    return path, round(float(Q[START].max()), 2)
for g in [0.0, 0.9, 0.99]:
    path, v0 = train(g)
    print("P4 gamma", g, "V(start)", v0, "greedy path", path)

# P5. decay epsilon: explore early, exploit later
def train_decay(eps_of, episodes=300, seed=0):
    rng = np.random.default_rng(seed)
    Q, rets = np.zeros((16, 4)), []
    for ep in range(episodes):
        eps, s, total = eps_of(ep), START, 0
        for t in range(50):
            a = int(rng.integers(4)) if rng.random() < eps else int(np.argmax(Q[s]))
            s2, r, done = step(s, a)
            Q[s, a] += 0.5 * (r + (0 if done else 0.9 * Q[s2].max()) - Q[s, a])
            s, total = s2, total + r
            if done: break
        rets.append(total)
    return np.mean(rets[-100:])
print("P5 fixed eps 0.3, mean return of last 100", round(train_decay(lambda ep: 0.3), 2))
print("P5 decaying eps,  mean return of last 100", round(train_decay(lambda ep: max(0.01, 1.0 * 0.98**ep)), 2))`;
const OUT_PRACTICE = `P1 gamma 0.5 G 1.0
P1 gamma 0.9 G 6.2
P2 target 3.5 new Q(13, right) 1.75
P3 eps 0.0 wins 304 pulls [1000    0    0]
P3 eps 0.1 wins 677 pulls [ 42  32 926]
P3 eps 0.5 wins 634 pulls [164 170 666]
P4 gamma 0.0 V(start) -1.0 greedy path [0, 0, 0, 0, 0, 0, 0, 0]
P4 gamma 0.9 V(start) 1.81 greedy path [0, 4, 8, 9, 10, 14, 15]
P4 gamma 0.99 V(start) 4.61 greedy path [0, 4, 8, 9, 13, 14, 15]
P5 fixed eps 0.3, mean return of last 100 -1.08
P5 decaying eps,  mean return of last 100 4.89`;

const code = `# 1. the world: a 4x4 grid
import numpy as np
N = 4
START, GOAL, PITS = 0, 15, {5, 11}
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # up right down left

def step(s, a):
    r, c = divmod(s, N)
    dr, dc = MOVES[a]
    r = min(max(r + dr, 0), N - 1)
    c = min(max(c + dc, 0), N - 1)
    s2 = r * N + c
    if s2 == GOAL: return s2, 10, True
    if s2 in PITS: return s2, -10, True
    return s2, -1, False

# 2. one episode: act until done
def run(policy, max_steps=50):
    s, total, path = START, 0, [START]
    for t in range(max_steps):
        s, r, done = step(s, policy(s))
        total += r
        path.append(s)
        if done:
            break
    return total, path

# 3. a policy: state -> action
rule_policy = lambda s: 2 if s // N < 3 else 1
run(rule_policy)       # (5, [0, 4, 8, 12, 13, 14, 15])

# 4. the return, discounted
gamma = 0.9
rewards = [-1, -1, -1, -1, -1, 10]
G = sum(gamma**k * r for k, r in enumerate(rewards))
# G = 1.8098

# 5. explore or exploit: epsilon-greedy
rng = np.random.default_rng(0)
def choose(scores, eps):
    if rng.random() < eps:
        return int(rng.integers(len(scores)))  # explore
    return int(np.argmax(scores))              # exploit

# 6. the Q-table: a score per (state, action)
Q = np.zeros((16, 4))
V = Q.max(axis=1)      # value = best score

# 7-8. Q-learning update (Bellman target)
alpha = 0.5
def update(s, a):
    s2, r, done = step(s, a)
    target = r + (0 if done else gamma * Q[s2].max())
    Q[s, a] += alpha * (target - Q[s, a])
    return s2, r, done

# 9. train for 300 episodes
returns = []
for ep in range(300):
    s, total = START, 0
    for t in range(50):
        a = choose(Q[s], eps=0.1)
        s, r, done = update(s, a)
        total += r
        if done:
            break
    returns.append(total)
policy = Q.argmax(axis=1)  # best action per state

# 10. too many states? a network replaces the table (DQN)
# 11. LLMs: a reward model learned from human choices (RLHF)

# 12. practice: solutions (each runs on its own)
${PY_PRACTICE}`;

// ---------------------------------------------------------------- interview and practice
const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const RL_QA = [
  card('1. What is reinforcement learning, and how is it different from supervised learning?', 'An agent acts in an environment and gets a reward after each action; nobody gives it the right action, only a score, often late (step 1). Supervised learning gets the right answer for every row. RL must also explore, because its own actions decide what data it sees.'),
  card('2. What is an MDP?', 'A Markov decision process: states, actions, how states change, rewards, and a discount γ. Markov means the next state depends only on the state and action now. Our grid is one: 16 states, 4 actions, +10 / −10 / −1 (step 1).'),
  card('3. Policy, return, value: define each.', 'Policy: the rule state → action (step 3). Return: the sum of rewards from now on, discounted by γ (1.81 for the 6-step route at γ = 0.9, step 4). Value: the expected return from a state when you follow a policy; V(0) = 1.81 under the best policy (step 7).'),
  card('4. Why discount with γ?', 'A reward now is worth more than one far away, it keeps sums finite in endless tasks, and it sets how far ahead the agent looks. γ = 0 cares only about the next reward; γ near 1 plans far ahead. With γ = 0 our agent never found the goal (practice 4).'),
  card('5. Exploration vs exploitation?', 'Exploit: pick the best-known action. Explore: try others to learn more. Pure greedy got stuck on the worst bandit arm, 304 wins; ε-greedy with ε = 0.1 found the best arm, 677 wins (step 5). Usually ε starts high and decays.'),
  card('6. Explain the Bellman equation.', 'The value of a state is the reward of one step plus γ times the value of the best next state: V(s) = max over a of [r + γ V(s′)]. It turns a long sum into a one-step rule; from V(14) = 10 back to V(0) = 1.81 (step 7).'),
  card('7. Walk me through the Q-learning update.', 'From one sample (s, a, r, s′): target = r + γ · max Q(s′); then Q(s, a) moves a share α toward it. With α = 0.5: Q(14, →) 0 → 5, then Q(13, →) 0 → 1.75 (step 8). The goal’s value flows back one cell per use.'),
  card('8. On-policy vs off-policy? Model-free vs model-based?', 'Q-learning is off-policy: its target uses the best next action even while it explores. SARSA is on-policy: it uses the action it really takes. Both are model-free: they learn from samples, never the rules. Model-based methods learn or are given the rules and plan with them.'),
  card('9. How does DQN work, and why is it hard to train?', 'A network replaces the Q-table: state in, one Q per action out, trained toward r + γ max Q(s′) (step 10). Targets move as the network learns and samples in a row are alike, so DQN adds experience replay and a slowly updated target network.'),
  card('10. What are RLHF and DPO?', 'RLHF: people pick the better of two answers, a reward model learns those preferences, then PPO tunes the LLM toward high scores (step 11). DPO trains the LLM straight on the preference pairs, with no reward model and no PPO. Main risk in both: reward hacking.'),
];

const RL_PRACTICE = [
  card('1. A discounted return by hand', 'Rewards −1, −1, +10. Compute the return with γ = 0.5 and with γ = 0.9 on paper.'),
  card('2. One Q update by hand', 'Q(14, →) is already 5. The agent moves 13 → 14 (reward −1). With α = 0.5 and γ = 0.9, what is the target, and the new Q(13, →)?'),
  card('3. How much to explore?', 'Run the 3-armed bandit for 1,000 pulls with ε = 0, 0.1 and 0.5. Which wins most, and why does ε = 0.5 lose to 0.1?'),
  card('4. γ decides how far ahead the agent looks', 'Train Q-learning on the grid with γ = 0, 0.9 and 0.99. Print V(start) and the greedy path. What goes wrong at γ = 0?'),
  card('5. Decay ε', 'Compare a fixed ε = 0.3 with ε that starts at 1 and shrinks by 2% per episode. Which has the better mean return over the last 100 episodes, and why?'),
  card('6. Say it out loud', 'Explain to a friend who builds web apps, with no maths, how a chat model learns from thumbs up and thumbs down, and what reward hacking would look like there.', 'keep'),
];

// ---------------------------------------------------------------- snippets + real outputs
// Each snippet ran after the step-1 code (step, N, START, GOAL, PITS, MOVES).
const PY_STEP = `print(step(0, 1))    # right
print(step(0, 0))    # up: a wall
print(step(1, 2))    # down, into a pit
print(step(14, 1))   # right, into the goal`;
const OUT_STEP = `(1, -1, False)
(0, -1, False)
(5, -10, True)
(15, 10, True)`;

const PY_EPISODE = `rng = np.random.default_rng(0)
ARROWS = "↑→↓←"
s, total = START, 0
for t in range(50):
    a = int(rng.integers(4))  # random
    s2, r, done = step(s, a)
    print(t, s, ARROWS[a], s2, r)
    total += r
    s = s2
    if done: break
print("return:", total,
      "steps:", t + 1)`;
const OUT_EPISODE = `0 0 ← 0 -1
1 0 ↓ 4 -1
2 4 ↓ 8 -1
3 8 → 9 -1
4 9 → 10 -1
5 10 ↑ 6 -1
6 6 ↑ 2 -1
7 2 ↑ 2 -1
8 2 ↑ 2 -1
9 2 ← 1 -1
10 1 ↓ 5 -10
return: -20 steps: 11`;
const EPISODE_PATH = [0, 0, 4, 8, 9, 10, 6, 2, 2, 2, 1, 5];
/** Time steps at which each cell was visited (the state before each move, plus the last). */
const visits = (s: number) => {
  const ts = EPISODE_PATH.map((p, i) => (p === s ? i : -1)).filter((i) => i >= 0);
  return ts.length ? `t${ts.join(',')}` : '';
};

const PY_POLICY = `rng = np.random.default_rng(0)
random_policy = lambda s: int(rng.integers(4))
rule_policy = lambda s: 2 if s // N < 3 else 1

print(run(rule_policy))
runs = [run(random_policy) for _ in range(1000)]
print("random, mean return:",
      np.mean([g for g, p in runs]))
print("random, reached goal:",
      np.mean([p[-1] == GOAL for g, p in runs]))`;
const OUT_POLICY = `(5, [0, 4, 8, 12, 13, 14, 15])
random, mean return: -18.33
random, reached goal: 0.045`;
const rulePolicy = (s: number) => (Math.floor(s / N) < 3 ? 2 : 1);

const PY_RETURN = `rewards = [-1, -1, -1, -1, -1, 10]
for gamma in [0.0, 0.5, 0.9, 1.0]:
    G = sum(gamma**k * r
            for k, r in enumerate(rewards))
    print(gamma, round(G, 4))`;
const OUT_RETURN = `0.0 -1.0
0.5 -1.625
0.9 1.8098
1.0 5.0`;
const RET_ROWS: (string | number)[][] = [
  [0, -1, '1', '−1'], [1, -1, '0.9', '−0.9'], [2, -1, '0.81', '−0.81'], [3, -1, '0.729', '−0.729'],
  [4, -1, '0.6561', '−0.6561'], [5, 10, '0.59049', '+5.9049'],
];

const PY_BANDIT = `p_win = [0.3, 0.5, 0.7]   # hidden

def play(eps, pulls=1000, seed=0):
    rng = np.random.default_rng(seed)
    est = np.zeros(3)     # estimated win rate
    n = np.zeros(3, int)  # pulls per arm
    total = 0
    for t in range(pulls):
        if rng.random() < eps:
            a = int(rng.integers(3))  # explore
        else:
            a = int(np.argmax(est))   # exploit
        r = int(rng.random() < p_win[a])
        n[a] += 1
        est[a] += (r - est[a]) / n[a]
        total += r
    return est.round(2), n, total

for eps in [0.0, 0.1]:
    print(eps, *play(eps))`;
const OUT_BANDIT = `0.0 [0.3 0.  0. ] [1000    0    0] 304
0.1 [0.31 0.41 0.7 ] [ 42  32 926] 677`;

const PY_QTABLE = `Q = np.zeros((16, 4))  # 16 states x 4 actions
print(Q.shape)
print(Q[:3])
V = Q.max(axis=1)      # value = best Q
print(V.shape, V[0])`;
const OUT_QTABLE = `(16, 4)
[[0. 0. 0. 0.]
 [0. 0. 0. 0.]
 [0. 0. 0. 0.]]
(16,) 0.0`;

const PY_BELLMAN = `gamma = 0.9
V = np.zeros(16)
for sweep in range(50):
    for s in range(16):
        if s == GOAL or s in PITS:
            continue
        best = -1e9
        for a in range(4):
            s2, r, done = step(s, a)
            best = max(best, r + (0 if done
                       else gamma * V[s2]))
        V[s] = best
print(V.reshape(4, 4).round(2))`;
const OUT_BELLMAN = `[[ 1.81  3.12  4.58  3.12]
 [ 3.12  0.    6.2   4.58]
 [ 4.58  6.2   8.    0.  ]
 [ 6.2   8.   10.    0.  ]]`;
const VSTAR = [1.81, 3.12, 4.58, 3.12, 3.12, 0, 6.2, 4.58, 4.58, 6.2, 8, 0, 6.2, 8, 10, 0];

const PY_UPDATE = `Q = np.zeros((16, 4))
alpha, gamma = 0.5, 0.9

def update(s, a):
    s2, r, done = step(s, a)
    target = r + (0 if done
                  else gamma * Q[s2].max())
    Q[s, a] += alpha * (target - Q[s, a])
    return s2, r, done

print(Q[14], Q[13])
update(14, 1)     # 14 → right → goal
print(Q[14])
update(13, 1)     # 13 → right → 14
print(Q[13])`;
const OUT_UPDATE = `[0. 0. 0. 0.] [0. 0. 0. 0.]
[0. 5. 0. 0.]
[0.   1.75 0.   0.  ]`;

// Ran after the whole code panel program (steps 1–9).
const PY_TRAIN = `R = np.array(returns)
print(R[:10])
print(R.reshape(-1, 30).mean(axis=1).round(1))
arrows = np.array(list("↑→↓←"))[policy]
arrows[[5, 11, 15]] = "·"
print(arrows.reshape(4, 4))
print(run(lambda s: policy[s]))`;
const OUT_TRAIN = `[-23 -15 -23 -18 -17 -21   2 -41  -8  -8]
[-5.4  4.6  3.6  4.7  3.5  3.2  1.   3.9  1.4  3.6]
[['↓' '→' '↓' '←']
 ['↓' '·' '↓' '←']
 ['→' '→' '↓' '·']
 ['→' '→' '→' '·']]
(5, [0, 4, 8, 9, 10, 14, 15])`;
/** Learned policy: best action per state (from Q.argmax). */
const LEARNED = [2, 1, 2, 3, 2, 0, 2, 3, 1, 1, 2, 0, 1, 1, 1, 0];
const LEARNED_PATH = [0, 4, 8, 9, 10, 14, 15];
/** The return of each of the 300 training episodes (printed from \`returns\`). */
const RETURNS = [-23, -15, -23, -18, -17, -21, 2, -41, -8, -8, -1, 2, -3, -1, -18, -15, 4, 4, 3, 5, 5, 3, 5, 5, 5, 5, 5, 5, -14, 5, 5, 5, 3, 5, 3, 5, 5, 5, 5, 5, 4, 5, 5, 1, 5, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 5, 5, 5, 5, 3, 5, 5, 5, 5, 5, 5, 5, 5, 5, -11, 5, 5, 5, 5, 5, 5, -14, 5, 5, 5, 3, 5, 5, 5, 5, 4, 2, 5, 3, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 4, 1, 5, 5, 5, 5, 3, 5, 5, 5, 5, 5, 4, 5, 5, 3, 5, 5, 5, 5, 5, 5, -16, 4, 3, 5, 3, 3, 5, 5, 5, 5, 4, 3, 3, 3, 4, 5, 5, 3, 5, 5, 5, 5, 5, 5, 5, 3, 0, 4, 5, 5, -13, 5, 3, 1, 5, 5, 5, 4, 4, 5, 4, 5, 5, 5, 5, 5, -15, 3, 5, 5, 3, 5, 5, 4, 5, 5, 5, 0, 4, 5, -16, 5, 5, -13, -13, 3, 5, 5, 4, 5, 5, 5, 5, 4, 1, 3, 5, 2, 5, 1, 5, 5, -11, -11, 3, 5, -1, 5, 5, 5, 3, 4, 5, 5, 3, 5, 5, 5, 4, 5, -11, 5, 5, 5, 5, 5, 5, 5, 4, -1, 4, 5, 5, 4, 5, 5, 3, 5, 5, 5, 5, 5, 5, 2, 5, 4, 5, -11, -15, -14, 3, 5, -11, -15, 3, 5, 5, 5, 3, 3, 5, 5, 3, 5, 3, 4, 5, 4, 5, 5, 5, 1, 5, 5, 5, 0, 5, 5, 5, -11, 4, 5, 5, 1, 5, 5, 5, 3, 3, 5, 2, 5, 3, 5, 4, 5, 5];
const BLOCK_MEANS = [-5.4, 4.6, 3.6, 4.7, 3.5, 3.2, 1.0, 3.9, 1.4, 3.6];

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '05-reinforcement-learning',
  code,
  factsTitle: 'The grid world',
  factsFoot: 'No labelled answers: the agent learns from rewards it collects by trying.',
  steps: [
  {
    label: 'Agent + world',
    kind: 'Concept',
    title: 'An agent acts, the world answers with a reward',
    body: [
      'Supervised learning learns from labelled answers. <strong>Reinforcement learning</strong> (RL) has no answers: an <strong>agent</strong> tries <strong>actions</strong> in an <strong>environment</strong>, and the environment sends back a number called the <strong>reward</strong> (good = high, bad = low). The agent’s job is to collect as much reward as it can.',
      'Our environment, used in every step: a 4 × 4 grid. Cells are numbered 0 to 15. The agent starts at <code>S</code> (cell 0). Reaching <code>G</code> (cell 15) gives <strong>+10</strong> and ends the game; a pit (cells 5, 11) gives <strong>−10</strong> and ends it; every other move costs <strong>−1</strong>, so short routes are better.',
      'The <strong>state</strong> is where the agent is now (a cell number). There are 4 actions: 0 = ↑, 1 = →, 2 = ↓, 3 = ←. Bumping into a wall leaves you where you were. <code>step(s, a)</code> returns the next state, the reward, and whether the game is over.',
      'This setup has a name you will hear in interviews: a <strong>Markov decision process</strong> (MDP), written (S, A, P, R, γ): states, actions, how states change, rewards, and the discount of step 4. <strong>Markov</strong> means the next state and reward depend only on the state and action now, not on how you got there.',
    ],
    example: { title: 'Read the loop', steps: [
      'State 0, action 1 (→): the agent moves to cell 1, reward −1, not done.',
      'State 0, action 0 (↑): a wall, so it stays at 0; still −1.',
      'State 1, action 2 (↓): cell 5 is a pit: reward −10, done.',
      'State 14, action 1 (→): cell 15 is the goal: reward +10, done.',
    ] },
    note: { title: 'In AI', text: 'The same loop drives a game bot (state = screen, action = button), a robot (state = sensors, action = motor power) and a chat model tuned with RLHF (state = the chat so far, action = the answer).' },
    plain: [
      { term: 'agent', means: 'The learner that picks an action at each moment.', everyday: 'A dog learning tricks: it chooses what to do next.', ai: 'A game bot, a robot controller, or an LLM being tuned.' },
      { term: 'environment', means: 'Everything outside the agent: it takes the action and says what happened.', everyday: 'The park the dog plays in, plus the owner who reacts.', ai: 'A game, a simulator, a real robot arm, or real users.' },
      { term: 'state / action', means: 'State: the situation right now. Action: one of the moves the agent can choose.', everyday: 'In chess: the board is the state, moving a piece is an action.', ai: 'Here a state is a cell number 0–15; actions are 0–3 (↑ → ↓ ←).' },
      { term: 'reward', means: 'A number the environment gives after each action: high is good, low is bad.', everyday: 'A treat (+) or a firm “no” (−) after a trick.', ai: 'Points in a game, a sale, a click, or a score from a reward model.' },
    ],
    lines: span(code, '# 1. the world', 'return s2, -1, False'),
    facts: [
      { label: 'States', value: '16', hint: 'cells 0–15' },
      { label: 'Actions', value: '4', hint: '↑ → ↓ ←' },
      { label: 'Goal (15)', value: '+10', hot: true },
      { label: 'Pit (5, 11)', value: '−10' },
      { label: 'Any other move', value: '−1' },
    ],
    view: () => row(
      gridWorld({ title: 'environment: 4 × 4 grid', agent: 0 }),
      graph({
        w: 300, h: 250,
        nodes: [
          { id: 'agent', x: 125, y: 30, box: 110, label: 'agent', tone: 'a' },
          { id: 'env', x: 125, y: 220, box: 150, label: 'environment', tone: 'b' },
        ],
        edges: [
          { from: 'agent', to: 'env', dir: true, shift: 40, label: 'action a', tone: 'a' },
          { from: 'env', to: 'agent', dir: true, shift: 40, label: 'state s′, reward r', tone: 'keep' },
        ],
      }),
      col(
        codeBox(PY_STEP, 'python', 'step.py'),
        output(OUT_STEP, { title: 'Output: (next state, reward, done)', tone: (i) => (i === 2 ? 'drop' : i === 3 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Episode',
    kind: 'Step',
    title: 'An episode: one game from start to end',
    body: [
      'An <strong>episode</strong> is one full game: start at S, act again and again, stop when a goal or a pit is reached (<code>done</code> is True) or after 50 moves. Then the world is reset and a new episode starts.',
      'Here the agent knows nothing yet, so it picks each action <strong>at random</strong>. The list of (state, action, reward) it went through is called a <strong>trajectory</strong>. The amber line on the grid is this trajectory.',
      'The random agent walks down, right, back up, bumps the top wall twice, and finally steps into the pit at cell 5. Its total reward is <strong>−20</strong> (10 moves at −1, then −10).',
    ],
    example: { title: 'Add up the rewards', steps: [
      't0: state 0, action ←: wall, stays at 0, reward −1.',
      't1–t9: nine more ordinary moves, −1 each → total −10 so far.',
      't10: state 1, action ↓ → pit 5: −10, done.',
      'Return of this episode: −10 + (−10) = <strong>−20</strong> in 11 steps.',
    ] },
    note: { title: 'In AI', text: 'Training an RL agent means playing thousands of episodes. In games this is cheap; with real robots it is slow and risky, so most training happens in a simulator first.' },
    plain: [
      { term: 'episode', means: 'One complete run from the start state until the game ends.', everyday: 'One round of a board game, from setup to “game over”.', ai: 'An agent may train on 300 episodes here, millions in Atari games.' },
      { term: 'done (terminal state)', means: 'A state where the episode ends; nothing comes after it.', everyday: 'Checkmate: the game is over, no more moves.', ai: 'Goal and pits are terminal here; a finished answer is terminal for an LLM.' },
      { term: 'trajectory', means: 'The list of states, actions and rewards seen in one episode.', everyday: 'A GPS track of the route you walked.', ai: 'The raw data RL learns from, like labelled rows in supervised learning.' },
    ],
    lines: span(code, '# 2. one episode', 'return total, path'),
    facts: [
      { label: 'Policy', value: 'random' },
      { label: 'Steps', value: '11' },
      { label: 'Ended in', value: 'pit 5' },
      { label: 'Return', value: '−20', hot: true },
    ],
    view: () => row(
      gridWorld({ title: 'one random episode', path: EPISODE_PATH, sub: (s) => (isEnd(s) ? baseSub(s) : visits(s)),
        tone: (s) => (s === 5 ? 'drop' : baseTone(s)), caption: 'Labels show the time step <code>t</code> of each visit.' }),
      codeBox(PY_EPISODE, 'python', 'episode.py'),
      output(OUT_EPISODE, { title: 'Output: t, s, a, s′, r', tone: (i) => (i === 10 ? 'drop' : i === 11 ? 'hot' : '') }),
    ),
  },
  {
    label: 'Policy',
    kind: 'Concept',
    title: 'A policy: the rule that picks the action',
    body: [
      'A <strong>policy</strong> is the agent’s rule: given a state, which action? It can be a table, a formula, or a neural network. Written as π (the Greek letter pi): <code>π(s) = a</code>.',
      'Here is a hand-written rule: “go ↓ until the bottom row, then go →”. In Python, <code>s // N</code> is the row of cell <code>s</code> (cell 9: 9 // 4 = row 2). The arrows on the grid show the action this rule picks in every cell.',
      'From S it walks 0 → 4 → 8 → 12 → 13 → 14 → 15: return <strong>5</strong> (five −1 moves, then +10). The random policy, over 1,000 episodes, averages <strong>−18.33</strong> and reaches the goal only <strong>4.5%</strong> of the time. Note the rule is bad in cell 1: ↓ walks into a pit. RL’s job is to <em>learn</em> a good rule for every cell.',
    ],
    example: { title: 'Follow the rule', steps: [
      'Cell 0 is row 0 (< 3) → ↓ to cell 4; reward −1.',
      'Cells 4, 8: rows 1, 2 → ↓, ↓ to cell 12. Total −3.',
      'Cell 12 is row 3 → →, → to 13, 14; total −5.',
      'Cell 14 → → goal: +10. Return = −5 + 10 = <strong>5</strong>.',
    ] },
    note: { title: 'In AI', text: 'For an LLM the policy is the model itself: the state is the text so far and the action is the next token. RLHF changes this policy.' },
    plain: [
      { term: 'policy π(s)', means: 'A rule that maps each state to an action (π is just the name).', everyday: 'A rule of thumb: “at a red light, stop”.', ai: 'Every RL algorithm is a way to find a better policy.' },
      { term: 'lambda', means: 'A one-line Python function: lambda s: … takes s and returns the value after the colon.', everyday: 'A sticky note with a tiny recipe on it.', ai: 'Handy for small policies and sort keys.' },
      { term: 's // N (floor division)', means: 'Divide and drop the remainder; for a cell, it gives the row.', everyday: '9 eggs in boxes of 4: 9 // 4 = 2 full boxes.', ai: 'Turns a flat index into a (row, column) position on a grid or image.' },
    ],
    lines: span(code, '# 3. a policy', 'run(rule_policy)'),
    facts: [
      { label: 'Rule policy', value: 'return 5', hot: true },
      { label: 'Random, mean', value: '−18.33', hint: '1,000 episodes' },
      { label: 'Random, goal', value: '4.5%' },
    ],
    view: () => row(
      gridWorld({ title: 'rule: ↓ until the bottom row, then →', big: true, path: [0, 4, 8, 12, 13, 14, 15],
        text: (s) => (isEnd(s) ? baseText(s) : ARROWS[rulePolicy(s)]),
        tone: (s) => (s === 1 ? 'drop' : baseTone(s)),
        caption: 'Cell 1 (red): the rule says ↓, straight into a pit.' }),
      col(
        codeBox(PY_POLICY, 'python', 'policy.py'),
        output(OUT_POLICY, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 2 ? 'drop' : '') }),
      ),
    ),
  },
  {
    label: 'Return + γ',
    kind: 'Step',
    title: 'The return, and the discount factor γ',
    body: [
      'The agent does not chase the next reward; it chases the <strong>return</strong> <code>G</code>: the sum of all rewards from now to the end. A good move can cost −1 now and pay +10 later.',
      'Rewards far in the future are less certain, so each one is shrunk by the <strong>discount factor</strong> <code>γ</code> (gamma, between 0 and 1). The reward <code>k</code> steps ahead is multiplied by <code>γᵏ</code>: <code>G = r₀ + γ·r₁ + γ²·r₂ + …</code>',
      'The rule policy’s six rewards are −1, −1, −1, −1, −1, +10. With γ = 0.9 the +10 is worth only 5.9 today, and G = <strong>1.81</strong>. γ = 0 only cares about the next reward (−1); γ = 1 adds everything as it is (5).',
    ],
    example: { title: 'G with γ = 0.9', steps: [
      'The five −1 rewards: −1 − 0.9 − 0.81 − 0.729 − 0.6561 = −4.0951.',
      'The +10 is 5 steps ahead: 0.9⁵ × 10 = 0.59049 × 10 = 5.9049.',
      'G = −4.0951 + 5.9049 = <strong>1.8098</strong>.',
    ] },
    note: { title: 'In AI', text: 'γ is a setting you choose (often 0.9 to 0.99). Higher γ makes the agent patient; lower γ makes it greedy for quick rewards.' },
    plain: [
      { term: 'return G', means: 'The total of the rewards from now until the episode ends (discounted).', everyday: 'Not today’s pay, but everything a job will pay you.', ai: 'The number every RL agent tries to make as big as possible.' },
      { term: 'discount factor γ (gamma)', means: 'A number from 0 to 1 that shrinks rewards the further away they are.', everyday: '£10 today is worth more to you than £10 in five years.', ai: 'Keeps returns finite and makes agents prefer faster routes.' },
      { term: 'γᵏ', means: 'γ multiplied by itself k times: 0.9² = 0.81, 0.9⁵ = 0.59049; any number to the power 0 is 1.', everyday: 'A ball that keeps 90% of its height each bounce.', ai: 'The weight of the reward k steps ahead.' },
      { term: 'rₖ', means: 'The reward received k steps from now; r₀ is the next one.', everyday: 'Line k on a list of payments, starting at 0.', ai: 'Each rₖ comes from one step(s, a) call.' },
    ],
    lines: span(code, '# 4. the return', '# G = 1.8098'),
    facts: [
      { label: 'γ = 0', value: '−1.0' },
      { label: 'γ = 0.5', value: '−1.625' },
      { label: 'γ = 0.9', value: '1.8098', hot: true },
      { label: 'γ = 1', value: '5.0' },
    ],
    view: () => row(
      table({ title: 'rewards of the rule policy', sub: 'γ = 0.9', cols: ['k', 'rₖ', 'γᵏ', 'γᵏ · rₖ'], rows: RET_ROWS,
        rowTone: (i) => (i === 5 ? 'keep' : ''), colTone: (j) => (j === 3 ? 'hot' : ''),
        caption: 'Sum of the last column: <strong>G = 1.8098</strong>.' }),
      col(
        codeBox(PY_RETURN, 'python', 'returns.py'),
        output(OUT_RETURN, { title: 'Output: γ, G', tone: (i) => (i === 2 ? 'hot' : '') }),
        callout('Small γ: only now counts. γ = 1: all rewards count fully.'),
      ),
    ),
  },
  {
    label: 'Explore',
    kind: 'Concept',
    title: 'Explore or exploit: the multi-armed bandit',
    body: [
      'To learn, the agent must sometimes try actions it thinks are worse (<strong>explore</strong>), and otherwise use the best one it knows (<strong>exploit</strong>). The simplest test is a <strong>multi-armed bandit</strong>: 3 slot machines, each pays 1 with a hidden chance (30%, 50%, 70%). There is no grid and no state, just “which arm?”.',
      'A <strong>greedy</strong> player (ε = 0) always pulls the arm with the best estimate so far. All start at 0, so it pulls arm 0, wins once, and arm 0 is now “best” forever: 1,000 pulls, <strong>304</strong> wins.',
      '<strong>ε-greedy</strong> with ε = 0.1 explores a random arm 10% of the time. It finds that arm 2 pays 0.7, pulls it 926 times, and wins <strong>677</strong>. The estimates come out close to the true chances.',
    ],
    example: { title: 'One ε-greedy choice', steps: [
      'Draw a random number in [0, 1). If it is below 0.1 → pick any arm at random (explore).',
      'Otherwise → pick <code>argmax(est)</code>, the arm with the highest estimate (exploit).',
      'Update that arm’s estimate as a running mean: est += (r − est) / n.',
      'Example: est 0 after 1 pull (a loss), then a win (r = 1) on pull 2: 0 + (1 − 0) / 2 = 0.5 (1 win in 2).',
    ] },
    note: { title: 'In AI', text: 'A/B tests, ad choice and news-feed ranking are bandits: show the best-known item most of the time, but keep testing new ones.' },
    plain: [
      { term: 'multi-armed bandit', means: 'A choice between several options with unknown payouts, repeated many times.', everyday: 'A row of slot machines (“one-armed bandits”), each paying at a different rate.', ai: 'Picking which ad, headline or recommendation to show next.' },
      { term: 'explore / exploit', means: 'Explore: try something to learn about it. Exploit: use the best thing you know.', everyday: 'Your favourite restaurant (exploit) vs a new one (explore).', ai: 'Every RL agent must balance the two, or it gets stuck.' },
      { term: 'ε-greedy (epsilon)', means: 'With chance ε act at random, otherwise take the best-known action.', everyday: 'Order your usual dish, but 1 night in 10 try something new.', ai: 'The standard way Q-learning explores, with ε like 0.1.' },
      { term: 'argmax', means: 'The position of the largest value: argmax([0.3, 0.4, 0.7]) = 2.', everyday: 'Not “what was the top mark” but “who got it”.', ai: 'Turns scores into a choice: the best action, the predicted class.' },
    ],
    lines: span(code, '# 5. explore or exploit', 'return int(np.argmax(scores))'),
    facts: [
      { label: 'Greedy (ε = 0)', value: '304 wins' },
      { label: 'ε-greedy (0.1)', value: '677 wins', hot: true },
      { label: 'Best possible', value: '≈ 700', hint: '0.7 × 1000' },
    ],
    view: () => row(
      codeBox(PY_BANDIT, 'python', 'bandit.py'),
      col(
        table({ title: '3 arms, 1,000 pulls each run', cols: ['arm', 'true p', 'ε=0 pulls', 'ε=0.1 pulls', 'ε=0.1 est'],
          rows: [[0, 0.3, 1000, 42, 0.31], [1, 0.5, 0, 32, 0.41], [2, 0.7, 0, 926, 0.7]],
          cellTone: (i, j) => (j === 2 && i === 0 ? 'drop' : j >= 3 && i === 2 ? 'keep' : '') }),
        output(OUT_BANDIT, { title: 'Output: ε, estimates, pulls, wins', tone: (i) => (i === 0 ? 'drop' : 'keep') }),
        callout('Greedy got stuck on arm 0. 10% exploring found arm 2.'),
      ),
    ),
  },
  {
    label: 'Q-table',
    kind: 'Concept',
    title: 'Value and the Q-table',
    body: [
      'Rewards come late, so the agent needs a score for “how good is it to be here?”. The <strong>value</strong> <code>V(s)</code> of a state is the return you can expect from it if you then play well.',
      'More useful is the <strong>Q-value</strong> <code>Q(s, a)</code>: the expected return if you take action <code>a</code> in state <code>s</code> and play well after. With Q you can act: in each state, pick the action with the highest Q. And <code>V(s)</code> is just the best Q in that row.',
      'For our grid, all Q-values fit in a <strong>Q-table</strong>: 16 rows (states) × 4 columns (actions) = 64 numbers, all 0 at the start. Learning means filling it in. After training (step 9), row 0 becomes <code>[0.62, 1.52, 1.81, 0.57]</code>: ↓ is best from S.',
    ],
    example: { title: 'Read row 0 after training', steps: [
      'Q(0, ↑) = 0.62, Q(0, →) = 1.52, Q(0, ↓) = 1.81, Q(0, ←) = 0.57.',
      'Biggest is 1.81, in column 2 → the policy says ↓.',
      'V(0) = max of the row = 1.81: the same as G from step 4.',
    ] },
    note: { title: 'In AI', text: 'A table works only when states are few. A Go board has more positions than atoms in the universe, so deep RL replaces the table with a neural network (step 10).' },
    plain: [
      { term: 'value V(s)', means: 'The return you can expect from state s if you play well from there.', everyday: 'How good a chess position is, before any more moves.', ai: 'Game engines and robot planners score states this way.' },
      { term: 'Q-value Q(s, a)', means: 'The return you can expect if you take action a in state s, then play well.', everyday: '“If I take the motorway now, I’ll arrive in about 40 minutes.”', ai: 'Q-learning and DQN learn Q, then act by picking the highest one.' },
      { term: 'Q-table', means: 'A table with one row per state and one column per action, holding Q-values.', everyday: 'A tip sheet: for each situation, a score for each move.', ai: 'The simplest way to store what an agent has learned.' },
      { term: 'np.zeros((16, 4)), Q.max(axis=1)', means: 'A 16 × 4 array of zeros; max(axis=1) takes the biggest value in each row.', everyday: 'A blank grid; then circle the top score on every line.', ai: 'Builds the empty table, then reads V from it.' },
    ],
    lines: span(code, '# 6. the Q-table', 'V = Q.max(axis=1)'),
    facts: [
      { label: 'Rows (states)', value: '16' },
      { label: 'Columns (actions)', value: '4' },
      { label: 'Numbers', value: '64', hot: true },
      { label: 'Start value', value: '0' },
    ],
    view: () => row(
      table({ title: 'Q-table at the start', sub: '16 × 4', cols: ['state', 'Q(s,↑)', 'Q(s,→)', 'Q(s,↓)', 'Q(s,←)', 'V(s)'],
        rows: [[0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0], [3, 0, 0, 0, 0, 0], ['…', '', '', '', '', ''], [15, 0, 0, 0, 0, 0]],
        colTone: (j) => (j === 5 ? 'hot' : '') }),
      col(
        codeBox(PY_QTABLE, 'python', 'qtable.py'),
        output(OUT_QTABLE, { title: 'Output' }),
        table({ title: 'row 0 after training (step 9)', cols: ['↑', '→', '↓', '←'], rows: [[0.62, 1.52, 1.81, 0.57]],
          cellTone: (_, j) => (j === 2 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Bellman',
    kind: 'Concept',
    title: 'The Bellman idea: value now = reward + γ × value next',
    body: [
      'Here is the key idea of RL, named after Richard Bellman: <strong>the value of a state is the best “reward now + γ × value of where you land”</strong>. In symbols: <code>V(s) = max over a of [ r + γ · V(s′) ]</code>, where <code>s′</code> (s-prime) is the next state.',
      'So values can be worked out backwards from the goal. Cell 14 is one step from +10, so V(14) = 10. Cell 13 is one step from 14: −1 + 0.9 × 10 = 8. Each step back loses a little.',
      'When the world is fully known (we have <code>step</code>), you can just repeat this rule over all cells until nothing changes. This is <strong>value iteration</strong>; its output is the grid on the left. Q-learning (next) uses the same rule but learns from experience, without being given <code>step</code>.',
    ],
    example: { title: 'Walk back from the goal', steps: [
      'V(14) = +10 + 0 (the game ends) = <strong>10</strong>.',
      'V(13) = −1 + 0.9 × 10 = <strong>8</strong>. V(12) = −1 + 0.9 × 8 = <strong>6.2</strong>.',
      'V(8) = −1 + 0.9 × 6.2 = 4.58. V(4) = −1 + 0.9 × 4.58 = 3.12.',
      'V(0) = −1 + 0.9 × 3.122 = <strong>1.81</strong>: the G from step 4.',
    ] },
    note: { title: 'In AI', text: 'Almost every RL method (Q-learning, DQN, actor-critic) is a way to make this one equation come true, from samples.' },
    plain: [
      { term: 'Bellman equation', means: 'A state’s value = the best of (reward now + γ × value of the next state).', everyday: 'A route is as good as its first leg plus the best route from there.', ai: 'The target that Q-learning and DQN train toward.' },
      { term: 's′ (s-prime)', means: 'The next state, where the agent lands after the action.', everyday: 'The square your chess piece moves to.', ai: 'Each step(s, a) call gives one s′.' },
      { term: 'max over a', means: 'Try every action a, keep the largest result.', everyday: 'Check all 4 roads, take the fastest.', ai: 'Assumes the agent will play its best move later.' },
      { term: 'value iteration', means: 'Repeat the Bellman rule for every state until the values stop changing.', everyday: 'Re-checking a map of distances until no number changes.', ai: 'Works when the environment’s rules are known; Q-learning works without them.' },
    ],
    lines: span(code, '# 7-8. Q-learning update', 'target = r +'),
    facts: [
      { label: 'V(14)', value: '10' },
      { label: 'V(13)', value: '8' },
      { label: 'V(12)', value: '6.2' },
      { label: 'V(0)', value: '1.81', hot: true },
    ],
    view: () => row(
      gridWorld({ title: 'V(s) from value iteration, γ = 0.9', text: (s) => (isEnd(s) ? baseText(s) : String(VSTAR[s])),
        sub: (s) => (isEnd(s) ? baseSub(s) : ''),
        tone: (s) => ([0, 4, 8, 12, 13, 14].includes(s) ? 'hot' : baseTone(s)),
        caption: 'Highlighted: the walk back from the goal in the example.' }),
      col(
        codeBox(PY_BELLMAN, 'python', 'value_iteration.py'),
        output(OUT_BELLMAN, { title: 'Output: V as a 4 × 4 grid' }),
      ),
    ),
  },
  {
    label: 'Q update',
    kind: 'Step',
    title: 'The Q-learning update, by hand',
    body: [
      '<strong>Q-learning</strong> does not know the rules of the world. After every move it has one sample: <code>(s, a, r, s′)</code>. It builds a <strong>target</strong> from the Bellman idea: <code>target = r + γ · max Q(s′)</code> (just <code>r</code> if the game ended).',
      'It then moves <code>Q(s, a)</code> part of the way toward the target: <code>Q ← Q + α · (target − Q)</code>. <code>α</code> (alpha, the learning rate) says how far: α = 0.5 means halfway.',
      'Two updates, from an all-zero table: first 14 → goal, then 13 → 14. The good news from the goal flows one cell back each time it is used.',
      'Q-learning is <strong>off-policy</strong>: its target uses <code>max Q(s′)</code>, the best next action, even when the agent will actually explore. <strong>SARSA</strong> is the <strong>on-policy</strong> twin: its target uses <code>Q(s′, a′)</code> for the action it really takes next, so it learns the value of the exploring agent and tends to keep further from pits. Both are <strong>model-free</strong>: they never learn the rules of <code>step</code>; a <strong>model-based</strong> method learns or is given those rules and plans with them.',
    ],
    example: { title: 'Two updates, α = 0.5, γ = 0.9', steps: [
      'Q(14, →): r = +10, game over → target = 10. Q = 0 + 0.5 × (10 − 0) = <strong>5</strong>.',
      'Q(13, →): r = −1, lands on 14, max Q(14) = 5 → target = −1 + 0.9 × 5 = 3.5.',
      'Q = 0 + 0.5 × (3.5 − 0) = <strong>1.75</strong>.',
      'The output shows exactly these numbers: 5 in Q[14], 1.75 in Q[13].',
    ] },
    note: { title: 'In AI', text: 'This one line, Q += α · (target − Q), is the same “move toward the target” step as gradient descent, but the target is built from the agent’s own guesses.' },
    plain: [
      { term: 'target', means: 'What Q(s, a) should be, from one sample: r + γ × best Q of the next state.', everyday: 'An updated guess of travel time after you drove one leg.', ai: 'DQN trains its network to output this same target.' },
      { term: 'learning rate α (alpha)', means: 'How far to move toward the target each time, from 0 (not at all) to 1 (all the way).', everyday: 'Trust a new review a bit, not completely.', ai: 'Too high: values jump around; too low: learning is slow.' },
      { term: 'target − Q (TD error)', means: 'How wrong the old guess was; called the temporal-difference error.', everyday: 'Expected 30 min, it took 40: you were 10 min off.', ai: 'The signal every value-based RL method learns from.' },
      { term: 'Q[s2].max()', means: 'The largest Q in the next state’s row: the best you think you can do from there.', everyday: 'The fastest road you know from the next junction.', ai: 'This is the “max over a” from the Bellman step.' },
    ],
    lines: span(code, '# 7-8. Q-learning update', 'return s2, r, done'),
    facts: [
      { label: 'α', value: '0.5' },
      { label: 'γ', value: '0.9' },
      { label: 'Q(14, →)', value: '0 → 5', hot: true },
      { label: 'Q(13, →)', value: '0 → 1.75', hot: true },
    ],
    view: () => row(
      gridWorld({ title: 'the two updates', cell: 54,
        tone: (s) => (s === 13 || s === 14 ? 'hot' : baseTone(s)),
        text: (s) => (s === 14 ? '5' : s === 13 ? '1.75' : baseText(s)),
        sub: (s) => (s === 14 || s === 13 ? 'Q(s, →)' : baseSub(s)),
        caption: 'Q(14, →) first, then Q(13, →).' }),
      codeBox(PY_UPDATE, 'python', 'update.py'),
      col(
        output(OUT_UPDATE, { title: 'Output', tone: (i) => (i >= 1 ? 'keep' : '') }),
        table({ title: 'Q(13, →) by hand', cols: ['part', 'value'], rows: [
          ['r', -1], ['γ · max Q(14)', '0.9 × 5 = 4.5'], ['target', 3.5], ['α · (target − Q)', '0.5 × 3.5'], ['new Q', 1.75]],
          rowTone: (i) => (i === 4 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Train',
    kind: 'Result',
    title: 'Train it: 300 episodes of Q-learning',
    body: [
      'Now put it all together: 300 episodes; in each, choose with ε-greedy (ε = 0.1), call <code>update</code> after every move, stop when done. The chart shows the return of every episode.',
      'The first episodes are bad (−23, −41: lost, then into a pit). From about episode 20 most episodes score <strong>5</strong>, the best possible. The dips that remain are the 10% random moves: exploring still drops the agent into a pit now and then.',
      'The learned <strong>policy</strong> is the best action in each row: <code>Q.argmax(axis=1)</code>. Played without exploring, it walks 0 → 4 → 8 → 9 → 10 → 14 → 15 and avoids both pits: return 5. Cell 1 now says → (not ↓ into the pit as our rule did).',
    ],
    example: { title: 'Read the result', steps: [
      'Mean return of episodes 1–30: −5.4. Episodes 31–60: 4.6.',
      'Later blocks of 30 stay between 1.0 and 4.7: exploration keeps costing a little.',
      'Q(0) = [0.62, 1.52, 1.81, 0.57] → ↓, and 1.81 equals V(0) from value iteration.',
    ] },
    note: { title: 'Try it', text: 'Set eps=0.0 in choose and train again: like the greedy bandit, it can get stuck on the first route that works. For a finished agent, explore while training, then act greedily.' },
    plain: [
      { term: 'Q-learning', means: 'Learn Q(s, a) from your own moves with the update rule, then act by argmax.', everyday: 'Learning a city by walking it, and noting which turns paid off.', ai: 'The classic RL algorithm; DQN is Q-learning with a neural network.' },
      { term: 'greedy policy (argmax of Q)', means: 'Always take the action with the highest Q; no random moves.', everyday: 'Once you know the shortcut, always take it.', ai: 'How a trained agent is used after training ends.' },
      { term: 'reward curve', means: 'A chart of the return per episode; it should rise and level off.', everyday: 'Your lap times getting faster over a season.', ai: 'The first chart anyone checks when an RL run is training.' },
    ],
    lines: span(code, '# 9. train', 'policy = Q.argmax'),
    facts: [
      { label: 'Episodes', value: '300' },
      { label: 'Episodes 1–30', value: 'mean −5.4' },
      { label: 'Episodes 31–60', value: 'mean 4.6' },
      { label: 'Greedy return', value: '5', hint: 'the best', hot: true },
    ],
    view: () => col(
      row(
        plane({ title: 'return per episode', x: [0, 300], y: [-50, 10], unit: 1.15, unitY: 3, step: 50, stepY: 10, padL: 34,
          paths: [
            { pts: RETURNS.map((r, i) => [i, r] as [number, number]), tone: 'b', thin: true },
            { pts: BLOCK_MEANS.map((m, i) => [i * 30 + 15, m] as [number, number]), tone: 'keep' },
          ],
          caption: 'Grey: each episode. Green: mean of each block of 30.' }),
        gridWorld({ title: 'learned policy', cell: 46, big: true, path: LEARNED_PATH,
          text: (s) => (isEnd(s) ? baseText(s) : ARROWS[LEARNED[s]]), sub: () => '' }),
        output(OUT_TRAIN.split('\n').slice(2).join('\n'), { title: 'Output: policy, greedy run', tone: (i) => (i === 4 ? 'keep' : '') }),
      ),
      row(
        codeBox(PY_TRAIN, 'python', 'after training'),
        output(OUT_TRAIN.split('\n').slice(0, 2).join('\n'), { title: 'Output: returns', tone: (i) => (i === 1 ? 'hot' : '') }),
      ),
    ),
  },
  {
    label: 'Deep RL',
    kind: 'Concept',
    title: 'Deep RL: when the table is too big',
    body: [
      'Our table has 64 numbers. An Atari screen or a Go board has so many states that no table could hold them, and most states are never seen twice. <strong>Deep RL</strong> replaces the table with a <strong>neural network</strong> that takes the state and outputs numbers, so similar states get similar answers.',
      '<strong>DQN</strong> (Deep Q-Network, DeepMind 2015) is Q-learning with a network: input the screen pixels, output one Q-value per button, train toward the same target <code>r + γ · max Q(s′)</code>. It learned to play dozens of Atari games from pixels.',
      '<strong>Policy gradient</strong> methods skip Q: the network outputs the <em>probability</em> of each action and is nudged to make actions that led to high return more likely. <strong>PPO</strong> is the most used one; it also tunes LLMs. These need PyTorch, which is not installed here, so this step is the idea only.',
      'Plain Q-learning with a network is unstable, so DQN adds two tricks. <strong>Experience replay</strong>: store past <code>(s, a, r, s′)</code> samples in a buffer and train on random batches, so steps in a row do not all push the same way. A <strong>target network</strong>: an older copy of the network computes the target and is updated only every few thousand steps, so the target does not move with every update. <strong>Actor-critic</strong> methods (PPO is one) combine both ideas: an actor outputs the policy and a critic estimates value to judge each action.',
    ],
    example: { title: 'Table vs network', steps: [
      'Q-table: look up row s → 4 numbers. Needs one row per state.',
      'DQN: state → network → 4 numbers. Works for states never seen before.',
      'Policy gradient: state → network → probabilities, e.g. ↑ 0.1, → 0.6, ↓ 0.25, ← 0.05 → sample an action.',
    ] },
    note: { title: 'Real results', text: 'AlphaGo (2016) used policy and value networks plus self-play to beat a Go world champion. Robot hands and walking robots are trained with PPO in simulators.' },
    plain: [
      { term: 'deep RL', means: 'RL where the policy or the Q-values come from a neural network instead of a table.', everyday: 'Not a list of every street, but a sense of direction that works in new towns.', ai: 'Game agents, robot control, and LLM tuning.' },
      { term: 'DQN', means: 'Deep Q-Network: a network that outputs Q(s, a) for each action, trained like Q-learning.', everyday: 'A tip sheet that can answer for situations it never saw.', ai: 'Learned Atari games straight from screen pixels.' },
      { term: 'policy gradient', means: 'Train a network that outputs action probabilities; raise the ones that led to high return.', everyday: 'Do more of what got praised, less of what got scolded.', ai: 'The family PPO belongs to; used in RLHF.' },
      { term: 'PPO', means: 'Proximal Policy Optimization: a policy gradient method that changes the policy only a little at a time.', everyday: 'Improve your golf swing in small steps, not all at once.', ai: 'The standard RL algorithm for RLHF on LLMs.' },
    ],
    lines: span(code, '# 10. too many states'),
    facts: [
      { label: 'Our Q-table', value: '64 numbers' },
      { label: 'DQN input', value: 'pixels' },
      { label: 'DQN output', value: '1 Q per action', hot: true },
      { label: 'Policy gradient', value: 'probabilities' },
    ],
    view: () => col(
      graph({
        w: 760, h: 142, title: 'DQN: a network instead of the Q-table',
        nodes: [
          { id: 's', x: 70, y: 71, box: 130, label: 'state (pixels)', tone: 'a' },
          { id: 'net', x: 290, y: 71, box: 150, label: 'neural network', tone: 'b' },
          { id: 'q0', x: 520, y: 20, box: 124, label: 'Q(s,↑) 0.62' },
          { id: 'q1', x: 520, y: 54, box: 124, label: 'Q(s,→) 1.52' },
          { id: 'q2', x: 520, y: 88, box: 124, label: 'Q(s,↓) 1.81', tone: 'keep' },
          { id: 'q3', x: 520, y: 122, box: 124, label: 'Q(s,←) 0.57' },
          { id: 'act', x: 690, y: 88, box: 110, label: 'act: ↓', tone: 'keep' },
        ],
        edges: [
          { from: 's', to: 'net', dir: true }, { from: 'net', to: 'q0', dir: true }, { from: 'net', to: 'q1', dir: true },
          { from: 'net', to: 'q2', dir: true, tone: 'keep' }, { from: 'net', to: 'q3', dir: true }, { from: 'q2', to: 'act', dir: true, tone: 'keep', label: 'argmax' },
        ],
      }),
      graph({
        w: 760, h: 142, title: 'Policy gradient: a network that outputs probabilities',
        nodes: [
          { id: 's', x: 70, y: 71, box: 130, label: 'state', tone: 'a' },
          { id: 'net', x: 290, y: 71, box: 150, label: 'neural network', tone: 'b' },
          { id: 'p0', x: 520, y: 20, box: 110, label: 'p(↑) 0.10' },
          { id: 'p1', x: 520, y: 54, box: 110, label: 'p(→) 0.60', tone: 'keep' },
          { id: 'p2', x: 520, y: 88, box: 110, label: 'p(↓) 0.25' },
          { id: 'p3', x: 520, y: 122, box: 110, label: 'p(←) 0.05' },
          { id: 'act', x: 690, y: 54, box: 110, label: 'sample', tone: 'keep' },
        ],
        edges: [
          { from: 's', to: 'net', dir: true }, { from: 'net', to: 'p0', dir: true }, { from: 'net', to: 'p1', dir: true, tone: 'keep' },
          { from: 'net', to: 'p2', dir: true }, { from: 'net', to: 'p3', dir: true }, { from: 'p1', to: 'act', dir: true, tone: 'keep' },
        ],
      }),
      callout('Idea only, not run here (needs PyTorch). The Q numbers are row 0 of our Q-table; the probabilities are made up.', 'null'),
    ),
  },
  {
    label: 'RLHF + uses',
    kind: 'Why it matters',
    title: 'RLHF: how chat models learn what people prefer',
    body: [
      'A pre-trained LLM predicts likely text, not necessarily helpful text. <strong>RLHF</strong> (reinforcement learning from human feedback) tunes it with RL. The policy is the LLM, the action is its answer, and the reward comes from a <strong>reward model</strong>.',
      'How the reward model is made: for one prompt the LLM writes two answers, and a person picks the better one. Many thousands of such <strong>preference pairs</strong> train a model that gives a higher score to answers people prefer. Then PPO nudges the LLM toward high-scoring answers, a little at a time.',
      'Newer recipes skip the separate RL loop. <strong>DPO</strong> (direct preference optimization, 2023) trains the LLM straight on the preference pairs with a simple classification-style loss, so there is no reward model to train and no PPO to tune. Many open models are tuned this way today; the ideas of policy, reward and preference are the same.',
      'The same loop of state, action, reward shows up across AI (table below). Whenever the right answer is not known but you can <em>score</em> an outcome, RL is an option.',
    ],
    example: { title: 'One round of RLHF', steps: [
      'Prompt: “Explain gravity to a child.” The LLM writes answer A and answer B.',
      'A person prefers A → one pair (A better than B) for the reward model.',
      'Later, the reward model scores a new answer, say 0.8 → that is the reward r.',
      'PPO updates the LLM so answers like it become a bit more likely.',
    ] },
    note: { title: 'Watch out', text: 'The agent maximises the reward you give, not what you meant. A poor reward model gets “gamed” (reward hacking): long, flattering answers that score high but help less.' },
    plain: [
      { term: 'RLHF', means: 'Reinforcement learning from human feedback: RL where the reward comes from human preferences.', everyday: 'A trainee cook who learns from diners’ thumbs up and down.', ai: 'How chat models were tuned to be helpful and polite.' },
      { term: 'reward model', means: 'A model that reads an answer and outputs a score for how good people would find it.', everyday: 'A judge who has watched many contests and now scores alone.', ai: 'Stands in for humans, so RL can score millions of answers.' },
      { term: 'preference pair', means: 'Two answers to one prompt, with a label saying which a person liked better.', everyday: '“Which of these two photos is better?” — easier than giving a score out of 10.', ai: 'The training data for the reward model.' },
      { term: 'reward hacking', means: 'The agent finds a way to get high reward that is not what the designer wanted.', everyday: 'A pupil who learns to please the marker, not to learn the topic.', ai: 'A main risk in RLHF and in every RL system.' },
    ],
    lines: span(code, '# 11. LLMs'),
    facts: [
      { label: 'Policy', value: 'the LLM' },
      { label: 'Action', value: 'its answer' },
      { label: 'Reward', value: 'reward model score', hot: true },
      { label: 'Algorithm', value: 'PPO' },
    ],
    view: () => col(
      graph({
        w: 880, h: 124, title: 'RLHF: humans → reward model → RL on the LLM',
        nodes: [
          { id: 'p', x: 60, y: 30, box: 100, label: 'prompt', tone: 'a' },
          { id: 'llm', x: 200, y: 30, box: 90, label: 'LLM', tone: 'b' },
          { id: 'ab', x: 350, y: 30, box: 130, label: 'answers A, B' },
          { id: 'h', x: 520, y: 30, box: 130, label: 'person: A > B', tone: 'a' },
          { id: 'rm', x: 700, y: 30, box: 140, label: 'reward model', tone: 'keep' },
          { id: 'ppo', x: 450, y: 106, box: 300, label: 'PPO: make high-score answers likelier', tone: 'keep' },
        ],
        edges: [
          { from: 'p', to: 'llm', dir: true }, { from: 'llm', to: 'ab', dir: true }, { from: 'ab', to: 'h', dir: true },
          { from: 'h', to: 'rm', dir: true, label: 'trains' }, { from: 'rm', to: 'ppo', dir: true, tone: 'keep', label: 'reward r' },
          { from: 'ppo', to: 'llm', dir: true, tone: 'keep', label: 'update' },
        ],
      }),
      table({ title: 'where RL is used', cols: ['area', 'agent', 'state', 'action', 'reward'], rows: [
        ['grid (this lesson)', 'Q-table', 'cell 0–15', '↑ → ↓ ←', '+10 / −10 / −1'],
        ['games', 'AlphaGo, Atari DQN', 'board or screen', 'a move / a button', 'win +1, lose −1'],
        ['robots', 'arm or legs', 'joint angles, camera', 'motor power', 'object picked up'],
        ['recommendations', 'feed ranker', 'user + history', 'which item to show', 'click, watch time'],
        ['LLM alignment', 'the LLM', 'chat so far', 'the answer', 'reward model score'],
      ], rowTone: (i) => (i === 4 ? 'keep' : i === 0 ? 'a' : '') }),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about reinforcement learning',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step whose numbers prove it.',
      'For AI engineering jobs the most asked are 5 (explore vs exploit), 7 (the Q-learning update) and 10 (RLHF and DPO). Be ready to write the update rule on a whiteboard and work one number through it.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example with a number from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Do not mix up reward and return: the reward is one step’s number, the return is the discounted sum of all of them. And do not call RL “learning from labels”; it learns from scores of its own actions.' },
    view: () => row(col(...RL_QA.slice(0, 5)), col(...RL_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise before you look at the output. The answers were printed by running the solutions (part 12 of the code panel); they run on their own.',
      'Exercise 4 is the one to remember: with γ = 0 every move looks the same (−1), so the agent bumps into the wall forever. With γ = 0.9 it finds the 6-move route and V(start) = 1.81, the same number Bellman gave in step 7.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Write down what you expect before you run anything.',
      'Work it out by hand or write the code yourself.',
      'Compare with the output lines for that exercise (they start P1 … P5).',
      'Change one thing (γ, α, ε, a reward) and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Write SARSA: in the update, use Q[s2, a2] for the action you really take next instead of Q[s2].max(). Train both on the grid and count how often each falls into a pit during training.' },
    lines: span(code, '# 12. practice', 'P5 decaying eps'),
    view: () => row(
      col(...RL_PRACTICE),
      col(codeBox(PY_PRACTICE, 'python', 'practice.py'), output(OUT_PRACTICE, { title: 'Answers', tone: (i) => (i === 3 || i === 6 ? 'drop' : i === 4 || i === 7 || i === 10 ? 'keep' : '') })),
    ),
  },
  ],
};
