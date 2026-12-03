"""
Lesson 029 - Policy gradients and REINFORCE

Lesson 028 learned values and acted greedily on them. Today we skip values
altogether: we give the rider a stochastic policy with adjustable knobs and
push those knobs, by gradient ascent, in whatever direction makes the expected
return go up. The policy gradient theorem says how to estimate that direction
from nothing but trips, and REINFORCE is the simplest algorithm that uses it.

The catch is noise. A single trip says very little about which of its choices
were good, so the raw gradient estimate is wildly variable. Most of this lesson
is about measuring that variance and cutting it down without adding bias.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It saves `output/reinforce.png` next to this script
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
# The grid town from lessons 027-028 (slip 0.2, gamma 0.95, every move costs 1)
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
CUM_P = P.cumsum(axis=2)
REWARD_OF = np.array([arrival_reward(rc) for rc in cells])

V = np.zeros(S)
for _ in range(2000):
    V = (R + GAMMA * P @ V).max(axis=1)
VSTAR = V[START]


def softmax(theta):
    z = np.exp(theta - theta.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def exact(pi):
    """Value of a *stochastic* policy pi[s, a], exactly, with the model.
    Returns V(s) for every state and the discounted visit counts from start."""
    P_pi = np.einsum("sa,sax->sx", pi, P)
    R_pi = (pi * R).sum(axis=1)
    M = np.linalg.inv(np.eye(S) - GAMMA * P_pi)
    return M @ R_pi, M[START]


def rollout(theta, rng, max_steps=200):
    """One trip under softmax(theta). Only uses what an agent may see."""
    pi = softmax(theta)
    s, states, actions, rewards = START, [], [], []
    for _ in range(max_steps):
        a = int(np.searchsorted(pi[s].cumsum(), rng.random() * pi[s].sum()))
        a = min(a, A - 1)
        s2 = int(np.searchsorted(CUM_P[s, a], rng.random()))
        s2 = min(s2, S - 1)
        states.append(s), actions.append(a), rewards.append(REWARD_OF[s2])
        s = s2
        if TERMINAL[s]:
            break
    return np.array(states), np.array(actions), np.array(rewards)


def rewards_to_go(rewards):
    G, out = 0.0, np.zeros(len(rewards))
    for t in range(len(rewards) - 1, -1, -1):
        G = rewards[t] + GAMMA * G
        out[t] = G
    return out


def picture(pi):
    rows = []
    for r in range(ROWS):
        rows.append("".join(MAP[r][c] if MAP[r][c] in "#GH" else ARROWS[pi[index[(r, c)]].argmax()]
                            for c in range(COLS)))
    return "  ".join(rows)


# ---------------------------------------------------------------------------
# 1. The policy gradient theorem on a three-armed bandit
# ---------------------------------------------------------------------------
print("1. The log-derivative trick on a three-armed bandit")
means = np.array([1.0, 2.0, 1.5])
theta = np.zeros(3)
pi = np.exp(theta) / np.exp(theta).sum()
J = pi @ means
exact_grad = pi * (means - J)                 # d/dtheta of sum_a pi(a) r(a)
fd = np.array([(np.exp(theta + h) / np.exp(theta + h).sum() @ means - J) / 1e-6
               for h in np.eye(3) * 1e-6])
show("J(theta) = expected payout at theta = 0", f"{J:.3f}")
show("exact gradient pi(a) (r(a) - J)", np.array2string(exact_grad, precision=3))
show("finite-difference check", np.array2string(fd, precision=3))
rng = np.random.default_rng(29)
for n in [10, 100, 10_000]:
    a = rng.choice(3, size=n, p=pi)
    r = means[a] + rng.normal(0, 1, n)
    score = np.eye(3)[a] - pi                # grad log pi(a) for a softmax
    est = (r[:, None] * score).mean(axis=0)
    show(f"estimate mean(r x grad log pi), {n:>6,} pulls", np.array2string(est, precision=3))

# ---------------------------------------------------------------------------
# 2. The same theorem on the town, checked against the exact gradient
# ---------------------------------------------------------------------------
print("\n2. The policy gradient on the town, at the uniform random policy")
theta0 = np.zeros((S, A))
pi0 = softmax(theta0)
V0, d0 = exact(pi0)
Q0 = R + GAMMA * P @ V0
true_grad = d0[:, None] * pi0 * (Q0 - V0[:, None])      # the theorem, exactly
true_grad[TERMINAL] = 0.0
show("J = V(start) of the random policy", f"{V0[START]:.3f}")
show("|exact gradient|", f"{np.linalg.norm(true_grad):.3f}")
s_big = np.unravel_index(np.abs(true_grad).argmax(), true_grad.shape)
show("biggest component", f"{cells[s_big[0]]} {ACTIONS[s_big[1]]}: {true_grad[s_big]:+.3f}")


def grad_estimate(states, actions, rewards, kind, theta, baseline=None):
    pi = softmax(theta)
    T = len(rewards)
    disc = GAMMA ** np.arange(T)
    if kind == "whole":
        G0 = (disc * rewards).sum()
        weight = np.full(T, G0)            # every step gets the whole trip's return
    else:
        weight = disc * rewards_to_go(rewards)   # gamma^t G_t
        if kind == "const":
            weight = weight - disc * baseline
        elif kind == "state":
            weight = weight - disc * baseline[states]
    g = np.zeros((S, A))
    np.add.at(g, states, weight[:, None] * (np.eye(A)[actions] - pi[states]))
    return g


N = 3000
trips = [rollout(theta0, rng, max_steps=500) for _ in range(N)]
mean_return = np.mean([(GAMMA ** np.arange(len(r)) * r).sum() for _, _, r in trips])
kinds = [("whole", "whole return G_0 on every step", None),
         ("togo", "reward-to-go G_t", None),
         ("const", "reward-to-go minus average return", mean_return),
         ("state", "reward-to-go minus V(s_t)", V0)]
variance = {}
for kind, label, b in kinds:
    G = np.array([grad_estimate(s, a, r, kind, theta0, b) for s, a, r in trips])
    var = G.reshape(N, -1).var(axis=0).sum()
    m = G.mean(axis=0)
    cos = (m * true_grad).sum() / np.linalg.norm(m) / np.linalg.norm(true_grad)
    batches = G[: N // 10 * 10].reshape(-1, 10, S, A).mean(axis=1).reshape(-1, S * A)
    cos10 = (batches @ true_grad.ravel()) / np.linalg.norm(batches, axis=1) / np.linalg.norm(true_grad)
    variance[kind] = var
    show(label, f"variance {var:7.1f} | cos(mean, truth) {cos:.3f} | cos, 10 trips {cos10.mean():.2f}")
show("variance ratio, whole return vs V(s_t) baseline", f"{variance['whole'] / variance['state']:.1f}x")

# ---------------------------------------------------------------------------
# 3. REINFORCE, with and without a baseline
# ---------------------------------------------------------------------------
print("\n3. REINFORCE: 3,000 trips, 5 seeds, step size 0.1")


def reinforce(episodes=3000, lr=0.1, baseline=True, beta=0.0, beta_end=None, seed=0,
              log_every=50):
    """REINFORCE with an optional learned baseline and an optional entropy
    bonus beta, which can fade linearly to beta_end over training."""
    rng = np.random.default_rng(seed)
    theta = np.zeros((S, A))
    b = np.zeros(S)                       # a learned, per-state average return
    log = []
    for ep in range(1, episodes + 1):
        s, a, r = rollout(theta, rng)
        Gt = rewards_to_go(r)
        if baseline:
            adv = Gt - b[s]
            np.add.at(b, s, 0.1 * (Gt - b[s]) / np.bincount(s, minlength=S)[s])
        else:
            adv = Gt
        pi = softmax(theta)
        w = lr * GAMMA ** np.arange(len(r)) * adv
        g = w[:, None] * (np.eye(A)[a] - pi[s])
        bt = beta if beta_end is None else beta + (beta_end - beta) * (ep - 1) / episodes
        if bt:
            ps = pi[s]
            H = -(ps * np.log(ps)).sum(axis=1, keepdims=True)
            g += lr * bt * (-ps * (np.log(ps) + H))     # gradient of the entropy
        np.add.at(theta, s, g)
        if ep % log_every == 0:
            p = softmax(theta)
            ent = -(p * np.log(p)).sum(axis=1)[ROAD].mean()
            log.append((ep, exact(p)[0][START], ent))
    return theta, np.array(log)


def summary(logs, ep):
    vals = logs[:, ep // 50 - 1, 1]
    return f"V(start) mean {vals.mean():6.2f} | worst seed {vals.min():6.2f}"


runs = {}
for name, kw in [("no baseline", dict(baseline=False)), ("with baseline", dict(baseline=True))]:
    runs[name] = [reinforce(seed=sd, **kw) for sd in range(5)]
    logs = np.array([lg for _, lg in runs[name]])
    for ep in [250, 1000, 3000]:
        show(f"{name}, after {ep:>5,} trips", summary(logs, ep))
show("for reference: V*(start) / random policy", f"{VSTAR:.2f} / {V0[START]:.2f}")
pi_b = softmax(runs["with baseline"][0][0])
show("seed 0, with baseline: most likely actions", picture(pi_b))
show("seed 0, with baseline: P(right) at the start", f"{pi_b[START, 1]:.3f}")
show("value of driving straight into the drain", f"{R[START, 1] + GAMMA * P[START, 1] @ exact(pi_b)[0]:.2f}")

# ---------------------------------------------------------------------------
# 4. Getting out of the drain: an entropy bonus
# ---------------------------------------------------------------------------
print("\n4. An entropy bonus, 6,000 trips, 5 seeds (all with baseline)")
bonus_runs = {}
for name, kw in [("no bonus", dict()),
                 ("constant bonus 1", dict(beta=1.0)),
                 ("bonus 3, fading to 0", dict(beta=3.0, beta_end=0.0))]:
    bonus_runs[name] = np.array([reinforce(episodes=6000, seed=sd, **kw)[1] for sd in range(5)])
    for ep in [1000, 6000]:
        show(f"{name}, after {ep:>5,} trips", summary(bonus_runs[name], ep))
theta_f, _ = reinforce(episodes=6000, beta=3.0, beta_end=0.0, seed=0)
show("seed 0, fading bonus: most likely actions", picture(softmax(theta_f)))
show("for reference: V*(start) / drain route / top route", f"{VSTAR:.2f} / -5.05 / -5.51")

# ---------------------------------------------------------------------------
# 5. Step size: too small, about right, too big
# ---------------------------------------------------------------------------
print("\n5. Step size (fading bonus, 6,000 trips, 5 seeds)")
lr_logs = {}
for lr in [0.02, 0.1, 0.5]:
    logs = np.array([reinforce(episodes=6000, lr=lr, beta=3.0, beta_end=0.0, seed=sd)[1]
                     for sd in range(5)])
    lr_logs[lr] = logs
    show(f"lr {lr:<4}", f"{summary(logs, 6000)} | entropy {logs[:, -1, 2].mean():.2f}")
show("entropy of a uniform choice of 4 actions", f"{np.log(4):.2f}")

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axes[0]
labels = [lab for _, lab, _ in kinds]
ax.barh(range(4), [variance[k] for k, _, _ in kinds], color="tab:purple")
ax.set_yticks(range(4), [lab.replace(" minus", "\nminus") for lab in labels])
ax.set_xscale("log")
ax.invert_yaxis()
ax.set_xlabel("total variance of a one-trip gradient estimate (log)")
ax.set_title("Same gradient, very different noise")
ax = axes[1]
for (name, logs), colour in zip(bonus_runs.items(), ["tab:red", "tab:orange", "tab:blue"]):
    for i in range(len(logs)):
        ax.plot(logs[i, :, 0], logs[i, :, 1], color=colour, alpha=0.6, label=name if i == 0 else None)
ax.axhline(VSTAR, color="k", ls="--", lw=1, label="V*(start)")
ax.axhline(-10.2, color="grey", ls=":", lw=1, label="straight into the drain")
ax.set_xlabel("trips")
ax.set_ylabel("true V(start) of the policy")
ax.set_title("REINFORCE with baseline, 5 seeds each")
ax.legend(fontsize=8)
ax = axes[2]
for lr, logs in lr_logs.items():
    ax.plot(logs[0, :, 0], logs[:, :, 2].mean(axis=0), label=f"lr {lr}")
ax.set_xlabel("trips")
ax.set_ylabel("mean policy entropy on the road")
ax.set_title("How fast the policy becomes certain")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "reinforce.png", dpi=120)
print("\nSaved output/reinforce.png")
