"""
Lesson 031 - Exploration, generalisation and when to stop

Three questions every RL project hits once the learner works.

  1. Exploration: how does an agent find a prize it has never seen? We put a
     small kiosk next to the start and the real depot far away, and compare
     five ways of trying things: never exploring, epsilon-greedy, a fading
     epsilon, optimistic starting values, and a bonus for rarely tried moves.
  2. Generalisation: does the policy still work in a town it wasn't trained
     in? We generate towns at random, keep some sealed for testing, and
     compare a table that remembers positions with a tiny policy that reads
     what's around it.
  3. When to stop: learning curves over seeds, a stopping rule that uses
     validation towns, what peeking at the test does, and how much noise a
     Monte Carlo evaluation adds.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It saves `output/exploration.png` next to this script
(ignored by git). It needs only numpy and matplotlib and takes about half a
minute on a laptop CPU.
"""

from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)


def show(label, value):
    print(f"  {label:<52} -> {value}")


MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ARROWS = "^>v<"
A = 4
GAMMA = 0.95


# ---------------------------------------------------------------------------
# A town, built from a map. The model (P, R) is for us, to grade exactly;
# agents only ever see what rollouts give them.
# ---------------------------------------------------------------------------
class Town:
    def __init__(self, rows, slip=0.1, move_reward=-1.0, prizes=None):
        self.map = rows
        self.R_, self.C_ = len(rows), len(rows[0])
        prizes = prizes or {"G": 10.0, "H": -10.0}
        self.cells = [(r, c) for r in range(self.R_) for c in range(self.C_) if rows[r][c] != "#"]
        self.index = {rc: i for i, rc in enumerate(self.cells)}
        S = self.S = len(self.cells)
        self.start = self.index[next(rc for rc in self.cells if rows[rc[0]][rc[1]] == "S")]
        self.goal = self.index[next(rc for rc in self.cells if rows[rc[0]][rc[1]] == "G")]
        self.terminal = np.array([rows[r][c] in prizes for r, c in self.cells])
        self.reward_of = np.array([prizes.get(rows[r][c], move_reward) for r, c in self.cells])
        self.P = np.zeros((S, A, S))
        for s, rc in enumerate(self.cells):
            if self.terminal[s]:
                self.P[s, :, s] = 1.0
                continue
            for a in range(A):
                for b, p in [(a, 1 - slip), ((a + 1) % 4, slip / 2), ((a + 3) % 4, slip / 2)]:
                    self.P[s, a, self.index[self.step_to(rc, b)]] += p
        self.R = self.P @ self.reward_of * ~self.terminal[:, None]
        self.cum = self.P.cumsum(axis=2)
        V = np.zeros(S)
        for _ in range(1000):
            Q = self.R + GAMMA * self.P @ V
            V = Q.max(axis=1)
        self.vstar, self.qstar = V, Q

    def step_to(self, rc, a):
        r, c = rc[0] + MOVES[a][0], rc[1] + MOVES[a][1]
        if 0 <= r < self.R_ and 0 <= c < self.C_ and self.map[r][c] != "#":
            return (r, c)
        return rc

    def move(self, s, a, rng):
        return min(int(np.searchsorted(self.cum[s, a], rng.random())), self.S - 1)

    def grade(self, pi, steps=50):
        """Exact value from the start, and the chance of being at the depot
        within `steps` moves, for a (possibly stochastic) policy pi[s, a]."""
        P_pi = np.einsum("sa,sax->sx", pi, self.P)
        v = np.linalg.solve(np.eye(self.S) - GAMMA * P_pi, (pi * self.R).sum(axis=1))
        d = np.zeros(self.S)
        d[self.start] = 1.0
        for _ in range(steps):
            d = d @ P_pi
        return v[self.start], d[self.goal]

    def picture(self, pi):
        return "  ".join("".join(self.map[r][c] if self.map[r][c] in "#GHK"
                                 else ARROWS[pi[self.index[(r, c)]].argmax()] for c in range(self.C_))
                         for r in range(self.R_))


def greedy(Q):
    return np.eye(A)[Q.argmax(axis=1)]


# ---------------------------------------------------------------------------
# 1. Exploration: a kiosk next door, the depot far away
# ---------------------------------------------------------------------------
print("\n1. Exploration: a small prize nearby, a big one far away")
EXPLORE_MAP = ["K.S.......",
               "..........",
               "..........",
               ".........G"]
town1 = Town(EXPLORE_MAP, slip=0.1, move_reward=0.0, prizes={"G": 10.0, "K": 2.0})
kiosk = town1.index[(0, 0)]
kiosk_pi = np.eye(A)[np.full(town1.S, 3)]
show("V*(start): head for the depot", f"{town1.vstar[town1.start]:.2f}")
show("value of going straight to the kiosk", f"{town1.grade(kiosk_pi)[0]:.2f}")


def explore_run(strategy, episodes=500, seed=0, alpha=0.2, max_steps=200):
    """Q-learning in the kiosk town with one of six ways of exploring."""
    rng = np.random.default_rng(seed)
    Q = np.full((town1.S, A), 10.0 if strategy == "optimistic" else 0.0)
    Q[town1.terminal] = 0.0
    N = np.zeros((town1.S, A))
    c = {"bonus 3": 3.0, "bonus 10": 10.0}.get(strategy, 0.0)
    depot_trips, earned = 0, []
    for ep in range(episodes):
        eps = {"eps 0.1": 0.1, "eps 1 -> 0.05": max(0.05, 1 - ep / (episodes / 2))}.get(strategy, 0.0)
        s, G, disc = town1.start, 0.0, 1.0
        for _ in range(max_steps):
            score = Q[s] + c / np.sqrt(1 + N[s])          # c = 0 unless it's a bonus strategy
            if rng.random() < eps:
                a = int(rng.integers(A))
            else:
                a = int(rng.choice(np.flatnonzero(score == score.max())))
            s2 = town1.move(s, a, rng)
            r = town1.reward_of[s2]
            target = r if town1.terminal[s2] else r + GAMMA * Q[s2].max()
            Q[s, a] += alpha * (target - Q[s, a])
            N[s, a] += 1
            G += disc * r
            disc *= GAMMA
            s = s2
            if town1.terminal[s]:
                break
        depot_trips += s == town1.goal
        earned.append(G)
    v, _ = town1.grade(greedy(Q))
    return v, depot_trips, np.mean(earned), Q


STRATS = ["greedy", "eps 0.1", "eps 1 -> 0.05", "optimistic", "bonus 3", "bonus 10"]
SEEDS1 = 12
explore = {}
for strat in STRATS:
    res = [explore_run(strat, seed=sd) for sd in range(SEEDS1)]
    explore[strat] = res
    found = np.mean([r[0] > town1.vstar[town1.start] - 0.5 for r in res])
    show(f"{strat}: final policy heads for the depot",
         f"{found:4.0%} of seeds | depot trips {np.mean([r[1] for r in res]):5.1f} of 500 "
         f"| reward/trip {np.mean([r[2] for r in res]):.2f}")
show("seed 0, eps 0.1: greedy policy", town1.picture(greedy(explore["eps 0.1"][0][3])))
show("seed 0, bonus 10: greedy policy", town1.picture(greedy(explore["bonus 10"][0][3])))


# ---------------------------------------------------------------------------
# 2. Generalisation: random towns, some sealed for testing
# ---------------------------------------------------------------------------
print("\n2. Generalisation: does the policy work in a town it hasn't seen?")


def bfs(rows, src, blocked="#H"):
    R_, C_ = len(rows), len(rows[0])
    dist = {src: 0}
    q = deque([src])
    while q:
        r, c = q.popleft()
        for dr, dc in MOVES:
            n = (r + dr, c + dc)
            if 0 <= n[0] < R_ and 0 <= n[1] < C_ and n not in dist and rows[n[0]][n[1]] not in blocked:
                dist[n] = dist[(r, c)] + 1
                q.append(n)
    return dist


def random_town(rng, size=6, walls=6, drains=4, slip=0.1):
    while True:
        g = [["." for _ in range(size)] for _ in range(size)]
        start = (size - 1, 0)
        free = [(r, c) for r in range(size) for c in range(size) if (r, c) != start]
        goal = free[rng.integers(len(free))]
        if abs(goal[0] - start[0]) + abs(goal[1] - start[1]) < size - 1:
            continue
        g[start[0]][start[1]], g[goal[0]][goal[1]] = "S", "G"
        rest = [rc for rc in free if rc != goal]
        pick = rng.choice(len(rest), walls + drains, replace=False)
        for k, i in enumerate(pick):
            g[rest[i][0]][rest[i][1]] = "#" if k < walls else "H"
        rows = ["".join(row) for row in g]
        if goal in bfs(rows, start):
            return Town(rows, slip=slip)


def features(town):
    """phi[s, a, k]: what a rider standing in s can see about moving a.
    Nothing about absolute position, so it can travel to new towns."""
    gr, gc = town.cells[town.goal]
    F = np.zeros((town.S, A, 6))
    for s, (r, c) in enumerate(town.cells):
        d0 = abs(r - gr) + abs(c - gc)
        for a in range(A):
            nr, nc = r + MOVES[a][0], c + MOVES[a][1]
            nxt = town.step_to((r, c), a)
            d1 = abs(nxt[0] - gr) + abs(nxt[1] - gc)
            ch = town.map[nxt[0]][nxt[1]]
            near = sum(1 for dr, dc in MOVES
                       if 0 <= nxt[0] + dr < town.R_ and 0 <= nxt[1] + dc < town.C_
                       and town.map[nxt[0] + dr][nxt[1] + dc] == "H")
            F[s, a] = [nxt == (r, c), ch == "H", ch == "G", d1 < d0, d1 > d0, near / 2]
    return F


FEATURE_NAMES = ["bump into wall/edge", "step into a drain", "step onto the depot",
                 "gets closer to depot", "gets further away", "drains next to it"]


def prep(town):
    town.F = features(town)
    town.dist = np.array([abs(r - town.cells[town.goal][0]) + abs(c - town.cells[town.goal][1])
                          for r, c in town.cells]) / 10
    return town


rng_towns = np.random.default_rng(31)
TRAIN = [prep(random_town(rng_towns)) for _ in range(50)]
VALID = [prep(random_town(rng_towns)) for _ in range(50)]
TEST = [prep(random_town(rng_towns)) for _ in range(200)]
show("towns: train / validation / test (all different)", f"{len(TRAIN)} / {len(VALID)} / {len(TEST)}")
show("example training town", "  ".join(TRAIN[0].map))
show("example test town", "  ".join(TEST[0].map))


def policy_from_w(town, w):
    z = town.F @ w
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def score_towns(towns, pol):
    """Mean over towns of (exact chance home within 50 moves, regret V* - V)."""
    out = np.array([(t.grade(pol(t))[1], t.vstar[t.start] - t.grade(pol(t))[0]) for t in towns])
    return out.mean(axis=0)


def q_learning_positions(towns, episodes=3000, seed=0, eps=0.1, alpha=0.2, size=6):
    """Tabular Q-learning where the state is the rider's (row, col) only."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((size, size, A))
    for ep in range(episodes):
        t = towns[ep % len(towns)]
        s = t.start
        for _ in range(200):
            r, c = t.cells[s]
            a = int(rng.integers(A)) if rng.random() < eps else int(np.argmax(Q[r, c]))
            s2 = t.move(s, a, rng)
            rew = t.reward_of[s2]
            target = rew if t.terminal[s2] else rew + GAMMA * Q[t.cells[s2]].max()
            Q[r, c, a] += alpha * (target - Q[r, c, a])
            s = s2
            if t.terminal[s]:
                break
    return lambda town: np.eye(A)[[int(np.argmax(Q[rc])) for rc in town.cells]]


def train_features(towns, episodes=3000, lr=0.05, lr_b=0.05, seed=0, log_every=None, log_towns=()):
    """REINFORCE with a learned baseline, over the six features.
    One random training town per trip."""
    rng = np.random.default_rng(seed)
    w, u = np.zeros(towns[0].F.shape[2]), np.zeros(2)
    log = []
    for ep in range(1, episodes + 1):
        t = towns[rng.integers(len(towns))]
        pi = policy_from_w(t, w)
        s, traj = t.start, []
        for _ in range(100):
            a = min(int(np.searchsorted(pi[s].cumsum(), rng.random())), A - 1)
            s2 = t.move(s, a, rng)
            traj.append((s, a, t.reward_of[s2]))
            s = s2
            if t.terminal[s]:
                break
        G = 0.0
        for k in range(len(traj) - 1, -1, -1):
            s, a, r = traj[k]
            G = r + GAMMA * G
            psi = np.array([1.0, t.dist[s]])
            adv = G - u @ psi
            u += lr_b * adv * psi
            w += lr * GAMMA ** k * adv * (t.F[s, a] - pi[s] @ t.F[s])
        if log_every and ep % log_every == 0:
            pol = lambda town: policy_from_w(town, w)
            log.append([ep] + [score_towns(ts, pol)[0] for ts in log_towns] + list(w))
    return w, np.array(log)


tab1 = q_learning_positions(TRAIN[:1], episodes=2000)
show("table, trained on 1 town: home in 50, that town", f"{score_towns(TRAIN[:1], tab1)[0]:.1%}")
show("table, trained on 1 town: home in 50, test towns", f"{score_towns(TEST, tab1)[0]:.1%}")
tab50 = q_learning_positions(TRAIN, episodes=5000)
show("table, trained on 50 towns: home in 50, train", f"{score_towns(TRAIN, tab50)[0]:.1%}")
show("table, trained on 50 towns: home in 50, test", f"{score_towns(TEST, tab50)[0]:.1%}")

feat = {}
for n in [1, 5, 50]:
    w, _ = train_features(TRAIN[:n], episodes=3000)
    feat[n] = w
    pol = lambda town, w=w: policy_from_w(town, w)
    tr, te = score_towns(TRAIN[:n], pol), score_towns(TEST, pol)
    show(f"features, trained on {n} town(s): home in 50, train/test",
         f"{tr[0]:.1%} / {te[0]:.1%} | regret on test {te[1]:.2f}")
w50 = feat[50]
show("learned weights (features, 50 towns)", " ".join(f"{x:+.1f}" for x in w50))
for name, x in zip(FEATURE_NAMES, w50):
    show(f"   {name}", f"{x:+.2f}")
oracle = score_towns(TEST, lambda t: greedy(t.qstar))
show("for reference: best policy per test town (planner)", f"{oracle[0]:.1%}")

rng_shift = np.random.default_rng(310)
BIG = [prep(random_town(rng_shift, size=10, walls=16, drains=10)) for _ in range(100)]
SLIPPY = [prep(random_town(rng_shift, slip=0.4)) for _ in range(100)]
pol50 = lambda town: policy_from_w(town, w50)
show("features (50 towns) on 10x10 towns: home in 50", f"{score_towns(BIG, pol50)[0]:.1%} "
     f"(planner {score_towns(BIG, lambda t: greedy(t.qstar))[0]:.1%})")
show("features (50 towns) on slip-0.4 towns: home in 50", f"{score_towns(SLIPPY, pol50)[0]:.1%} "
     f"(planner {score_towns(SLIPPY, lambda t: greedy(t.qstar))[0]:.1%})")
show("table (50 towns) on slip-0.4 towns: home in 50", f"{score_towns(SLIPPY, tab50)[0]:.1%}")


# ---------------------------------------------------------------------------
# 3. When to stop
# ---------------------------------------------------------------------------
print("\n3. When to stop: curves, seeds, a stopping rule and honest scores")
SEEDS3, EPISODES3, EVERY = 8, 3000, 150
curves = np.array([train_features(TRAIN, episodes=EPISODES3, seed=sd, log_every=EVERY,
                                  log_towns=(VALID, TEST))[1] for sd in range(SEEDS3)])
x = curves[0, :, 0]
val, test = curves[:, :, 1], curves[:, :, 2]
for ep in [150, 600, 1500, 3000]:
    i = int(np.where(x == ep)[0][0])
    show(f"after {ep:>5,} trips: validation home in 50",
         f"mean {val[:, i].mean():.1%} | worst seed {val[:, i].min():.1%} | best {val[:, i].max():.1%}")


def stop_at(v, patience=4, tol=0.005):
    best, best_i, wait = -1, 0, 0
    for i, s in enumerate(v):
        if s > best + tol:
            best, best_i, wait = s, i, 0
        else:
            wait += 1
            if wait >= patience:
                return i, best_i
    return len(v) - 1, best_i


stops = [stop_at(val[k]) for k in range(SEEDS3)]
W = curves[:, :, 3:]                                   # the weights at every check
show("rule: stop after 4 checks without +0.5 points", "(validation towns only)")
show("   trips used per seed", ", ".join(f"{int(x[i]):,}" for i, _ in stops))
show("   compute saved against 3,000 trips", f"{1 - np.mean([x[i] for i, _ in stops]) / EPISODES3:.0%}")
show("   test: checkpoint the rule kept | the last one",
     f"{np.mean([test[k, b] for k, (_, b) in enumerate(stops)]):.1%} | {test[:, -1].mean():.1%}")

# Peeking: choose the checkpoint by its score on a small test set
rng_fresh = np.random.default_rng(3100)
FRESH = [prep(random_town(rng_fresh)) for _ in range(200)]
SMALL = TEST[:20]
peek_small, peek_fresh, val_fresh = [], [], []
for k in range(SEEDS3):
    sc = [score_towns(SMALL, lambda t, w=W[k, i]: policy_from_w(t, w))[0] for i in range(len(x))]
    i = int(np.argmax(sc))
    peek_small.append(sc[i])
    peek_fresh.append(score_towns(FRESH, lambda t, w=W[k, i]: policy_from_w(t, w))[0])
    b = stops[k][1]
    val_fresh.append(score_towns(FRESH, lambda t, w=W[k, b]: policy_from_w(t, w))[0])
show("peeking: best checkpoint on 20 test towns, its score", f"{np.mean(peek_small):.1%}")
show("   the same checkpoints on 200 fresh towns", f"{np.mean(peek_fresh):.1%}")
show("   validation's choice on 200 fresh towns", f"{np.mean(val_fresh):.1%}")
show("   last checkpoint on 200 fresh towns",
     f"{np.mean([score_towns(FRESH, lambda t, w=W[k, -1]: policy_from_w(t, w))[0] for k in range(SEEDS3)]):.1%}")

# Seeds: how sure are we of the mean? (t interval; t values for 2, 7 degrees of freedom)
T95 = {3: 4.30, 8: 2.36}
i600 = int(np.where(x == 600)[0][0])
for name, col in [("600 trips", i600), ("3,000 trips", -1)]:
    for k in [3, 8]:
        v = test[:k, col]
        half = T95[k] * v.std(ddof=1) / np.sqrt(k)
        show(f"test after {name}, {k} seeds: mean, 95% interval",
             f"{v.mean():.1%} [{v.mean() - half:.1%}, {v.mean() + half:.1%}]")

# Monte Carlo evaluation noise, on the first seed's final policy
w_final = W[0, -1]
rng_mc = np.random.default_rng(1)


def mc_home(town, w, n, rng):
    pi = policy_from_w(town, w)
    hits = 0
    for _ in range(n):
        s = town.start
        for _ in range(50):
            a = min(int(np.searchsorted(pi[s].cumsum(), rng.random())), A - 1)
            s = town.move(s, a, rng)
            if town.terminal[s]:
                break
        hits += s == town.goal
    return hits / n


for n_towns, n_trips in [(10, 10), (50, 20), (200, 20)]:
    exact = score_towns(TEST[:n_towns], lambda t: policy_from_w(t, w_final))[0]
    ests = [np.mean([mc_home(t, w_final, n_trips, rng_mc) for t in TEST[:n_towns]]) for _ in range(5)]
    show(f"{n_towns} towns x {n_trips} trips: exact | 5 estimates",
         f"{exact:.1%} | " + " ".join(f"{e:.1%}" for e in ests))

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axes[0]
for strat in STRATS:
    vals = [r[0] for r in explore[strat]]
    ax.scatter([strat] * len(vals), vals, alpha=0.5)
ax.axhline(town1.vstar[town1.start], color="k", ls="--", lw=1, label="V*(start)")
ax.set_ylabel("true value of the final policy")
ax.set_title("Exploration: who finds the far depot?")
ax.tick_params(axis="x", labelrotation=20)
ax.legend(fontsize=8)
ax = axes[1]
labels = ["table, 1 town", "table, 50 towns", "features, 1", "features, 5", "features, 50", "planner"]
tr_scores = [score_towns(TRAIN[:1], tab1)[0], score_towns(TRAIN, tab50)[0]] + \
    [score_towns(TRAIN[:n], lambda t, w=feat[n]: policy_from_w(t, w))[0] for n in [1, 5, 50]] + [np.nan]
te_scores = [score_towns(TEST, tab1)[0], score_towns(TEST, tab50)[0]] + \
    [score_towns(TEST, lambda t, w=feat[n]: policy_from_w(t, w))[0] for n in [1, 5, 50]] + [oracle[0]]
xs = np.arange(len(labels))
ax.bar(xs - 0.2, tr_scores, 0.4, label="training towns")
ax.bar(xs + 0.2, te_scores, 0.4, label="sealed test towns")
ax.set_xticks(xs, labels, rotation=20, fontsize=8)
ax.set_ylabel("chance home within 50 moves")
ax.set_title("Generalisation needs the right inputs")
ax.legend(fontsize=8)
ax = axes[2]
for k in range(SEEDS3):
    ax.plot(x, val[k], color="tab:blue", alpha=0.4, label="validation, each seed" if k == 0 else None)
ax.plot(x, test.mean(axis=0), color="tab:red", lw=2, label="test, mean of seeds")
for k, (i, _) in enumerate(stops):
    ax.axvline(x[i], color="grey", lw=0.6, alpha=0.6)
ax.set_xlabel("trips")
ax.set_ylabel("chance home within 50 moves")
ax.set_title("When to stop (grey: where the rule stopped)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "exploration.png", dpi=120)
print("\nSaved output/exploration.png")
