"""
Lesson 027 - What reinforcement learning is actually optimising

Every lesson so far had a label to learn from. Reinforcement learning doesn't:
an agent acts, the world answers with a new situation and a number, and the
agent is judged on the numbers it collects over time. This script writes that
down exactly, for a rider crossing a small grid town to a depot:

- a Markov decision process: states, actions, transition probabilities,
  rewards and a discount;
- a return: the discounted sum of rewards along one trip;
- a policy: a rule for choosing actions;
- the value of a policy, found three ways (simulation, a linear solve and
  repeated sweeps), and the best policy, found by value iteration.

Then it changes the discount, the slip and the step cost to show that "what
the agent wants" is nothing more than the numbers we wrote down.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It saves `output/grid_values.png` next to this script
(ignored by git). It needs only numpy and matplotlib and runs in a few seconds.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(27)


def show(label, value):
    print(f"  {label:<52} -> {value}")


# ---------------------------------------------------------------------------
# 1. The world, written down: a Markov decision process
# ---------------------------------------------------------------------------
# S start, G depot (+10, trip ends), H open drain (-10, trip ends),
# # building (can't enter), . road. Every move costs 1.
MAP = ["......",
       ".##.#.",
       "......",
       "SHHHHG"]
ROWS, COLS = len(MAP), len(MAP[0])
ACTIONS = ["up", "right", "down", "left"]
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ARROWS = "^>v<"

cells = [(r, c) for r in range(ROWS) for c in range(COLS) if MAP[r][c] != "#"]
index = {rc: i for i, rc in enumerate(cells)}
S, A = len(cells), len(ACTIONS)
START = index[(3, 0)]
TERMINAL = np.array([MAP[r][c] in "GH" for r, c in cells])


def step_to(rc, a):
    r, c = rc[0] + MOVES[a][0], rc[1] + MOVES[a][1]
    if 0 <= r < ROWS and 0 <= c < COLS and MAP[r][c] != "#":
        return (r, c)
    return rc                                   # bump: stay where you are


def arrival_reward(rc):
    return {"G": 10.0, "H": -10.0}.get(MAP[rc[0]][rc[1]], -1.0)


def build_mdp(slip=0.2, step_cost=1.0):
    """P[s, a, s'] and expected reward R[s, a]. With probability `slip` the
    bike skids to one of the two sideways directions instead (half each)."""
    P = np.zeros((S, A, S))
    R = np.zeros((S, A))
    for s, rc in enumerate(cells):
        if TERMINAL[s]:
            P[s, :, s] = 1.0                    # absorbing, no more reward
            continue
        for a in range(A):
            for b, p in [(a, 1 - slip), ((a + 1) % 4, slip / 2), ((a + 3) % 4, slip / 2)]:
                nxt = step_to(rc, b)
                r = arrival_reward(nxt)
                if r == -1.0:
                    r = -step_cost
                P[s, a, index[nxt]] += p
                R[s, a] += p * r
    return P, R


print("1. The Markov decision process")
P, R = build_mdp()
show("grid / road cells / actions", f"{ROWS} x {COLS} / {S} states / {A}")
show("table sizes P[s, a, s'] and R[s, a]", f"{P.shape} and {R.shape}")
show("every P[s, a, :] sums to 1", bool(np.allclose(P.sum(axis=2), 1)))
s0 = index[(2, 1)]
row = {cells[j]: round(float(p), 2) for j, p in enumerate(P[s0, 1]) if p > 0}
show("from (2, 1), push right: where you end up", row)
show("expected reward of that move R[s, a]", f"{R[s0, 1]:.2f}")

# ---------------------------------------------------------------------------
# 2. One trip and its return
# ---------------------------------------------------------------------------
print("\n2. The return of one trip")


def ride(plan_or_policy, P, max_steps=200):
    """Run one trip. Returns the rewards seen and the cells visited."""
    s, rewards, path = START, [], [cells[START]]
    for t in range(max_steps):
        if TERMINAL[s]:
            break
        if callable(plan_or_policy):
            a = plan_or_policy(s)
        else:
            if t >= len(plan_or_policy):
                break
            a = plan_or_policy[t]
        nxt = rng.choice(S, p=P[s, a])
        r = arrival_reward(cells[nxt])
        rewards.append(r)
        s = nxt
        path.append(cells[s])
    return rewards, path


P0, _ = build_mdp(slip=0.0)
plan = [0] + [1] * 5 + [2]                     # up, right five times, down
rewards, path = ride(plan, P0)
show("plan", " ".join(ACTIONS[a] for a in plan))
show("rewards on a no-slip road", rewards)
for g in [1.0, 0.9, 0.5]:
    G = sum(g ** t * r for t, r in enumerate(rewards))
    show(f"return G with gamma = {g}", f"{G:.3f}")
G = 0.0
for r in reversed(rewards):                     # the same, backwards: G_t = r_t + gamma G_{t+1}
    G = r + 0.9 * G
show("gamma = 0.9 again, computed backwards", f"{G:.3f}")
show("effective horizon 1 / (1 - gamma) for 0.9 / 0.99", f"{1 / 0.1:.0f} / {1 / 0.01:.0f} steps")

# ---------------------------------------------------------------------------
# 3. Policies, judged by simulation
# ---------------------------------------------------------------------------
print("\n3. Three policies, 4,000 simulated trips each (slip 0.2, gamma 0.95)")
GAMMA = 0.95


def policy_from_grid(arrows):
    """Turn a picture of arrows into a policy table pi[s] = action."""
    pi = np.zeros(S, dtype=int)
    for s, (r, c) in enumerate(cells):
        ch = arrows[r][c]
        pi[s] = ARROWS.index(ch) if ch in ARROWS else 0
    return pi


EDGE = policy_from_grid([">>>>>v",
                         "v##v#v",
                         ">>>>>v",
                         "^....."])     # up once, then hug the drains along row 2
ROUND = policy_from_grid([">>>>>v",
                          "^##^#v",
                          "^<<<>v",
                          "^....."])    # climb to the top road and go round


def simulate(policy, P, n=4000, gamma=GAMMA):
    returns, crash, home, steps = [], 0, 0, []
    for _ in range(n):
        rewards, path = ride(policy, P)
        returns.append(sum(gamma ** t * r for t, r in enumerate(rewards)))
        end = MAP[path[-1][0]][path[-1][1]]
        crash += end == "H"
        home += end == "G"
        steps.append(len(rewards))
    se = np.std(returns) / np.sqrt(n)
    return np.mean(returns), se, crash / n, home / n, np.mean(steps)


policies = {
    "uniformly random": lambda s: rng.integers(A),
    "hug the drains (row 2)": lambda s: EDGE[s],
    "go round the top (row 0)": lambda s: ROUND[s],
}
mc = {}
for name, pol in policies.items():
    m, se, cr, hm, st = simulate(pol, P)
    mc[name] = m
    show(name, f"mean return {m:6.2f} +/- {se:.2f} | home {hm:5.1%} | drain {cr:5.1%} | {st:4.1f} steps")

# ---------------------------------------------------------------------------
# 4. The value of a policy, exactly
# ---------------------------------------------------------------------------
print("\n4. Policy evaluation: the Bellman equation V = R_pi + gamma P_pi V")


def evaluate_exact(pi, P, R, gamma=GAMMA):
    P_pi = P[np.arange(S), pi]                  # (S, S): where this policy takes you
    R_pi = R[np.arange(S), pi]
    return np.linalg.solve(np.eye(S) - gamma * P_pi, R_pi)


def evaluate_sweeps(pi, P, R, gamma=GAMMA, tol=1e-8):
    V, sweeps = np.zeros(S), 0
    P_pi, R_pi = P[np.arange(S), pi], R[np.arange(S), pi]
    while True:
        new = R_pi + gamma * P_pi @ V
        sweeps += 1
        if np.max(np.abs(new - V)) < tol:
            return new, sweeps
        V = new


for name, pi in [("hug the drains (row 2)", EDGE), ("go round the top (row 0)", ROUND)]:
    V = evaluate_exact(pi, P, R)
    Vs, n = evaluate_sweeps(pi, P, R)
    show(name, f"V(start) exact {V[START]:6.3f} | sweeps {Vs[START]:6.3f} after {n} | simulated {mc[name]:6.2f}")

# random policy: average the Bellman backup over actions instead of picking one
P_rand, R_rand = P.mean(axis=1), R.mean(axis=1)
V_rand = np.linalg.solve(np.eye(S) - GAMMA * P_rand, R_rand)
show("uniformly random", f"V(start) exact {V_rand[START]:6.3f} | simulated {mc['uniformly random']:6.2f}")

# ---------------------------------------------------------------------------
# 5. The best policy, and what it depends on
# ---------------------------------------------------------------------------
print("\n5. Value iteration: V(s) <- max_a [R(s, a) + gamma sum_s' P V(s')]")


def value_iteration(P, R, gamma, tol=1e-10):
    V, sweeps = np.zeros(S), 0
    while True:
        Q = R + gamma * P @ V                   # (S, A)
        new = Q.max(axis=1)
        sweeps += 1
        if np.max(np.abs(new - V)) < tol:
            return new, Q.argmax(axis=1), sweeps
        V = new


def picture(pi, V=None):
    lines = []
    for r in range(ROWS):
        out = ""
        for c in range(COLS):
            ch = MAP[r][c]
            out += ch if ch in "#GH" else ARROWS[pi[index[(r, c)]]]
        lines.append(out)
    return lines


Vstar, pistar, n = value_iteration(P, R, GAMMA)
show("sweeps to converge / V*(start)", f"{n} / {Vstar[START]:.3f}")
for line in picture(pistar):
    print("      " + line)
show("'round the top' against the best policy, V(start)", f"{evaluate_exact(ROUND, P, R)[START]:.3f} vs best {Vstar[START]:.3f}")

print("\n   Same town, different numbers:")
settings = [
    ("slip 0.2, gamma 0.95, step cost 1", 0.2, 0.95, 1.0),
    ("no slip,  gamma 0.95, step cost 1", 0.0, 0.95, 1.0),
    ("slip 0.1, gamma 0.95, step cost 1", 0.1, 0.95, 1.0),
    ("slip 0.2, gamma 0.99, step cost 0", 0.2, 0.99, 0.0),
    ("slip 0.2, gamma 0.5,  step cost 1", 0.2, 0.5, 1.0),
    ("slip 0.2, gamma 0.95, step cost 5", 0.2, 0.95, 5.0),
]
results = {}
for label, slip, g, cost in settings:
    Pk, Rk = build_mdp(slip, cost)
    Vk, pik, _ = value_iteration(Pk, Rk, g)
    results[label] = (Vk, pik)
    first = ACTIONS[pik[START]]
    route = "row 2 (drains)" if pik[index[(2, 0)]] == 1 else "row 0 (top)" if pik[index[(2, 0)]] == 0 else ACTIONS[pik[index[(2, 0)]]]
    # how often does the best policy get home, under its own world?
    _, _, cr, hm, st = simulate(lambda s: pik[s], Pk, n=2000, gamma=g)
    show(label, f"first move {first:<5} | from (2,0): {route:<14} | home {hm:5.1%} drain {cr:5.1%}")
    print("        " + "  ".join(picture(pik)))

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
for ax, label in zip(axes, [settings[0][0], settings[1][0], settings[5][0]]):
    Vk, pik = results[label]
    grid = np.full((ROWS, COLS), np.nan)
    for s, (r, c) in enumerate(cells):
        if not TERMINAL[s]:
            grid[r, c] = Vk[s]
    im = ax.imshow(grid, cmap="viridis")
    for s, (r, c) in enumerate(cells):
        if TERMINAL[s]:
            ax.text(c, r, MAP[r][c], ha="center", va="center", fontsize=14,
                    color="green" if MAP[r][c] == "G" else "red", weight="bold")
        else:
            ax.text(c, r, f"{ARROWS[pik[s]]}\n{Vk[s]:.1f}", ha="center", va="center", color="w", fontsize=8)
    ax.set_title(label, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.03)
fig.suptitle("5. Optimal values V* and actions: same town, different numbers")
fig.tight_layout()
fig.savefig(OUT / "grid_values.png", dpi=110)
print(f"\nSaved {OUT.relative_to(HERE)}/grid_values.png")
