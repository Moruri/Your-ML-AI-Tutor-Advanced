"""
Lesson 028 - Value methods: Q-learning you can debug

Lesson 027 found the best policy for the grid town by value iteration, which
needs the full transition table. A real agent doesn't get that table: it only
gets to ride, one step at a time. Q-learning learns the value of every
(state, action) pair from those steps alone.

Because this town is small, we *do* know the right answer: value iteration on
the true model gives Q*. That makes this a lesson about debugging. We can watch
Q fill in, measure exactly how wrong it is, and plant the classic bugs to see
what each one looks like from the outside.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It saves `output/q_learning.png` next to this script
(ignored by git). It needs only numpy and matplotlib and takes about half a
minute on a laptop CPU.
"""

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


# ---------------------------------------------------------------------------
# 0. Lesson 027's town (slip 0.2, gamma 0.95, every move costs 1)
# ---------------------------------------------------------------------------
MAP = ["......",
       ".##.#.",
       "......",
       "SHHHHG"]
ROWS, COLS = len(MAP), len(MAP[0])
ACTIONS = ["up", "right", "down", "left"]
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ARROWS = "^>v<"
SLIP, GAMMA = 0.2, 0.95

cells = [(r, c) for r in range(ROWS) for c in range(COLS) if MAP[r][c] != "#"]
index = {rc: i for i, rc in enumerate(cells)}
S, A = len(cells), len(ACTIONS)
START = index[(3, 0)]
TERMINAL = np.array([MAP[r][c] in "GH" for r, c in cells])
ROAD = ~TERMINAL


def step_to(rc, a):
    r, c = rc[0] + MOVES[a][0], rc[1] + MOVES[a][1]
    if 0 <= r < ROWS and 0 <= c < COLS and MAP[r][c] != "#":
        return (r, c)
    return rc


def arrival_reward(rc):
    return {"G": 10.0, "H": -10.0}.get(MAP[rc[0]][rc[1]], -1.0)


P = np.zeros((S, A, S))
R = np.zeros((S, A))
for s, rc in enumerate(cells):
    if TERMINAL[s]:
        P[s, :, s] = 1.0
        continue
    for a in range(A):
        for b, p in [(a, 1 - SLIP), ((a + 1) % 4, SLIP / 2), ((a + 3) % 4, SLIP / 2)]:
            nxt = step_to(rc, b)
            P[s, a, index[nxt]] += p
            R[s, a] += p * arrival_reward(nxt)


class Town:
    """What the agent actually sees: reset() and step(a). No tables."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.s = START
        return self.s

    def step(self, a):
        nxt = self.rng.choice(S, p=P[self.s, a])
        self.s = nxt
        return nxt, arrival_reward(cells[nxt]), bool(TERMINAL[nxt])


# The answer key: Q* from value iteration on the true model (lesson 027).
V = np.zeros(S)
for _ in range(2000):
    Qstar = R + GAMMA * P @ V
    V = Qstar.max(axis=1)
Qstar[TERMINAL] = 0.0


def greedy_value(Q):
    """Exact value from the start of acting greedily on Q (uses the model,
    which only we, the debuggers, are allowed to look at)."""
    pi = Q.argmax(axis=1)
    P_pi, R_pi = P[np.arange(S), pi], R[np.arange(S), pi]
    return np.linalg.solve(np.eye(S) - GAMMA * P_pi, R_pi)[START]


def picture(pi):
    rows = []
    for r in range(ROWS):
        rows.append("".join(MAP[r][c] if MAP[r][c] in "#GH" else ARROWS[pi[index[(r, c)]]]
                            for c in range(COLS)))
    return "  ".join(rows)


print("0. The answer key")
show("V*(start) = max_a Q*(start, a)", f"{Qstar[START].max():.3f}")
show("Q*(start, .) for up / right / down / left", " / ".join(f"{q:.2f}" for q in Qstar[START]))
show("optimal policy", picture(Qstar.argmax(axis=1)))

# ---------------------------------------------------------------------------
# 1. One update by hand
# ---------------------------------------------------------------------------
print("\n1. One Q-learning update")
Q = np.zeros((S, A))
Q[index[(2, 1)]] = [-2.0, -1.5, -3.0, -2.5]     # pretend we've learned something here
s, a, r, s2 = index[(2, 0)], 1, -1.0, index[(2, 1)]
alpha = 0.1
target = r + GAMMA * Q[s2].max()
show("transition", f"{cells[s]} --right--> {cells[s2]}, reward {r}")
show("target r + gamma max_a' Q(s', a')", f"{r} + {GAMMA} x {Q[s2].max()} = {target:.3f}")
show("TD error (target - Q(s, a))", f"{target - Q[s, a]:.3f}")
Q[s, a] += alpha * (target - Q[s, a])
show("new Q(s, a) with alpha 0.1", f"{Q[s, a]:.4f}")
show("if s' were terminal, the target would be", "just r: nothing comes after the end")

# ---------------------------------------------------------------------------
# 2. Training, with the answer key beside it
# ---------------------------------------------------------------------------


def run(episodes=5000, alpha=0.1, eps=0.1, q0=0.0, seed=28, method="q",
        mask_terminal=True, alpha_decay=False, snapshots=(), log_every=50):
    env, rng = Town(seed), np.random.default_rng(seed + 1)
    Q = np.full((S, A), q0)
    Q[TERMINAL] = q0 if not mask_terminal else 0.0
    visits = np.zeros((S, A))
    log, snaps, online = [], {}, []

    def act(s):
        if rng.random() < eps:
            return int(rng.integers(A))
        best = np.flatnonzero(Q[s] == Q[s].max())
        return int(rng.choice(best))            # break ties at random

    for ep in range(1, episodes + 1):
        s, G, t = env.reset(), 0.0, 0
        a = act(s)
        for t in range(200):
            s2, r, done = env.step(a)
            a2 = act(s2)
            visits[s, a] += 1
            step = 0.4 / visits[s, a] ** 0.6 if alpha_decay else alpha
            if method == "q":
                nxt = Q[s2].max()               # off-policy: the best next action
            else:
                nxt = Q[s2, a2]                 # SARSA: the action we will actually take
            if done and mask_terminal:
                nxt = 0.0
            Q[s, a] += step * (r + GAMMA * nxt - Q[s, a])
            G += GAMMA ** t * r
            s, a = s2, a2
            if done:
                break
        online.append(G)
        if ep in snapshots:
            snaps[ep] = Q.max(axis=1).copy()
        if ep % log_every == 0:
            err = np.abs(Q - Qstar)[ROAD].max()
            log.append((ep, err, greedy_value(Q)))
    return Q, visits, np.array(log), snaps, np.array(online)


print("\n2. Q-learning, alpha 0.1, epsilon 0.1, Q starts at 0, 5,000 trips")
SNAPS = (1, 10, 100, 1000, 5000)
Q, visits, log, snaps, online = run(snapshots=SNAPS)
for ep, err, gv in log[[0, 1, 3, 9, 19, 39, 59, 99]]:
    show(f"after {int(ep):>5} trips", f"max |Q - Q*| {err:6.2f} | greedy policy's true V(start) {gv:7.3f}")
show("answer key V*(start)", f"{Qstar[START].max():.3f}")
show("learned greedy policy", picture(Q.argmax(axis=1)))
show("same as the optimal one on every road cell?", bool((Q.argmax(1) == Qstar.argmax(1))[ROAD].all()))
worst = np.unravel_index(np.argmax(np.where(ROAD[:, None], np.abs(Q - Qstar), 0)), Q.shape)
show("worst (state, action) and how often it was tried", f"{cells[worst[0]]} {ACTIONS[worst[1]]}: error {abs(Q - Qstar)[worst]:.2f}, {int(visits[worst])} visits")
common = visits >= 500
show("max error on pairs tried 500+ times", f"{np.abs(Q - Qstar)[common].max():.2f} ({int(common.sum())} pairs)")

# ---------------------------------------------------------------------------
# 3. Watching the values fill in
# ---------------------------------------------------------------------------
print("\n3. max_a Q(s, a) after n trips (rows of the town, terminal cells blank)")


def value_rows(v):
    out = []
    for r in range(ROWS):
        out.append(" ".join("   ##" if MAP[r][c] == "#" else "    " + MAP[r][c] if MAP[r][c] in "GH"
                            else f"{v[index[(r, c)]]:5.1f}" for c in range(COLS)))
    return out


Vstar_vec = Qstar.max(axis=1)
for ep in SNAPS:
    print(f"   after {ep} trip(s):")
    for line in value_rows(snaps[ep]):
        print("      " + line)
print("   answer key V*:")
for line in value_rows(Vstar_vec):
    print("      " + line)
show("trips per state, least visited road cell", f"{cells[np.argmin(np.where(ROAD, visits.sum(1), 1e9))]}: {int(visits.sum(1)[ROAD].min())} visits")

# ---------------------------------------------------------------------------
# 4. Three planted bugs, and what each looks like
# ---------------------------------------------------------------------------
print("\n4. Planted bugs (5,000 trips each, same seed)")
cases = [
    ("correct (alpha 0.1, eps 0.1, Q0 = 0)", dict()),
    ("bug: bootstrap through the end, Q0 = +20", dict(mask_terminal=False, q0=20.0)),
    ("bug: no exploration, Q0 = -30", dict(eps=0.0, q0=-30.0)),
    ("bug: alpha = 1 (trust every trip fully)", dict(alpha=1.0)),
]
curves = {}


def report(label, kw):
    Qb, vb, lb, _, ob = run(**kw)
    curves[label] = lb
    common = vb >= 500
    err = np.abs(Qb - Qstar)[common].max() if common.any() else float("nan")
    show(label, f"Q(start) {Qb[START].max():6.2f} | err, common pairs {err:5.2f} | greedy V(start) {lb[-1, 2]:6.2f}")
    return Qb, vb, ob


for label, kw in cases:
    Qb, vb, _ = report(label, kw)
    if kw.get("eps") == 0.0:
        tried = np.argwhere(vb > 0)
        show("   road (state, action) pairs never tried", f"{int((vb[ROAD] == 0).sum())} of {int(ROAD.sum()) * A}")
        show("   what it did instead", ", ".join(f"{cells[i]} {ACTIONS[j]} x {int(vb[i, j]):,}" for i, j in tried))

# ---------------------------------------------------------------------------
# 5. Noise, step sizes and learning from someone else's driving
# ---------------------------------------------------------------------------
print("\n5a. The step size: constant or shrinking")
report("constant alpha 0.1 (from section 2)", dict())
del curves["constant alpha 0.1 (from section 2)"]          # same run as "correct"
report("alpha = 0.4 / n^0.6, n = tries of that pair", dict(alpha_decay=True))

print("\n5b. Off-policy: behave at random (epsilon 1), learn anyway")
for label, method in [("Q-learning, epsilon 1", "q"), ("SARSA, epsilon 1", "sarsa")]:
    Qm, vm, lm, _, om = run(method=method, eps=1.0, alpha_decay=True)
    show(label, f"Q(start) {Qm[START].max():6.2f} | greedy V(start) {lm[-1, 2]:6.2f} | its own trips {om.mean():6.2f}")
P_rand, R_rand = P.mean(axis=1), R.mean(axis=1)
V_rand = np.linalg.solve(np.eye(S) - GAMMA * P_rand, R_rand)
show("for reference: V*(start) / random policy's V(start)", f"{Qstar[START].max():.2f} / {V_rand[START]:.2f}")

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
for label, lb in curves.items():
    ax[0].plot(lb[:, 0], lb[:, 1], label=label)
    ax[1].plot(lb[:, 0], lb[:, 2], label=label)
ax[0].set_yscale("log"); ax[0].set_xlabel("trips"); ax[0].set_ylabel("max |Q - Q*| over road cells (log)")
ax[0].set_title("4. How wrong is Q?")
ax[1].axhline(Qstar[START].max(), ls="--", color="k", label="V*(start)")
ax[1].set_xlabel("trips"); ax[1].set_ylabel("true value of the greedy policy")
ax[1].set_title("4. How good is the policy it implies?")
ax[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "q_learning.png", dpi=110)
print(f"\nSaved {OUT.relative_to(HERE)}/q_learning.png")
