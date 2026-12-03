"""
Lesson 030 - Actor-critic, reward design and failure modes

Lesson 029's REINFORCE waited until the end of every trip to judge each
choice, and paid for it in variance. Today the rider gets a critic: a learned
value function that judges every single step with a TD error, the same
quantity Q-learning used in lesson 028. Policy plus critic is actor-critic.

Then we stop worrying about the learner and look at the thing it learns from:
the reward. We hand the rider a well-meant bonus with a loophole, watch it
find the loophole, fix the bonus with potential-based shaping, and build a
small dashboard of numbers that would have caught the problem without an
answer key.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It saves `output/actor_critic.png` next to this
script (ignored by git). It needs only numpy and matplotlib and takes about
half a minute on a laptop CPU.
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
# The grid town from lessons 027-029 (slip 0.2, gamma 0.95, every move costs 1)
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



DEPOT, NEAR = index[(3, 5)], index[(2, 5)]


def evaluate(pi, Rx=R, steps=50):
    """Exact numbers for a policy (the model is for us, not the agent):
    value from the start under reward table Rx, and the chance of being
    at the depot within `steps` moves."""
    P_pi = np.einsum("sa,sax->sx", pi, P)
    v = np.linalg.solve(np.eye(S) - GAMMA * P_pi, (pi * Rx).sum(axis=1))[START]
    home = np.linalg.matrix_power(P_pi, steps)[START, DEPOT]
    return v, home


def best_policy(Rx):
    V = np.zeros(S)
    for _ in range(3000):
        Q = Rx + GAMMA * P @ V
        V = Q.max(axis=1)
    return np.eye(A)[Q.argmax(axis=1)]


def true_reward(s, s2):
    return REWARD_OF[s2]


def actor_critic(episodes=2000, lr=0.1, lr_critic=0.1, beta=1.0, seed=0,
                 reward=true_reward, log_every=50, max_steps=200):
    """One-step actor-critic with a tabular softmax actor, a tabular critic
    V(s), and an entropy bonus fading linearly from beta to 0."""
    rng = np.random.default_rng(seed)
    theta, Vc = np.zeros((S, A)), np.zeros(S)
    log, dash = [], []
    for ep in range(1, episodes + 1):
        bt = beta * (1 - (ep - 1) / episodes)
        pi = softmax(theta)
        s, discount, G, abs_td = START, 1.0, 0.0, []
        for t in range(max_steps):
            a = min(int(np.searchsorted(pi[s].cumsum(), rng.random())), A - 1)
            s2 = min(int(np.searchsorted(CUM_P[s, a], rng.random())), S - 1)
            r, done = reward(s, s2), bool(TERMINAL[s2])
            td = r + (0.0 if done else GAMMA * Vc[s2]) - Vc[s]     # the critic's verdict
            Vc[s] += lr_critic * td
            ps = pi[s]
            H = -(ps * np.log(ps)).sum()
            theta[s] += lr * discount * (td * (np.eye(A)[a] - ps) - bt * ps * (np.log(ps) + H))
            pi[s] = softmax(theta[s][None])[0]
            G += discount * r
            discount *= GAMMA
            abs_td.append(abs(td))
            s = s2
            if done:
                break
        # what an agent *can* log without a model
        dash.append((t + 1, s == DEPOT, G, np.mean(abs_td)))
        if ep % log_every == 0:
            p = softmax(theta)
            ent = -(p * np.log(p)).sum(axis=1)[ROAD].mean()
            log.append((ep, *evaluate(p), ent))
    return theta, Vc, np.array(log), np.array(dash, dtype=float)


def reinforce(episodes=2000, lr=0.1, beta=1.0, seed=0, log_every=50):
    """Lesson 029's REINFORCE with a learned baseline and a fading bonus."""
    rng = np.random.default_rng(seed)
    theta, b, log = np.zeros((S, A)), np.zeros(S), []
    for ep in range(1, episodes + 1):
        bt = beta * (1 - (ep - 1) / episodes)
        s, a, r = rollout(theta, rng)
        Gt = rewards_to_go(r)
        adv = Gt - b[s]
        np.add.at(b, s, 0.1 * (Gt - b[s]) / np.bincount(s, minlength=S)[s])
        pi = softmax(theta)
        ps = pi[s]
        H = -(ps * np.log(ps)).sum(axis=1, keepdims=True)
        w = (lr * GAMMA ** np.arange(len(r)))[:, None]
        np.add.at(theta, s, w * (adv[:, None] * (np.eye(A)[a] - ps) - bt * ps * (np.log(ps) + H)))
        if ep % log_every == 0:
            p = softmax(theta)
            log.append((ep, *evaluate(p), 0.0))
    return theta, np.array(log)


def first_within(logs, gap=0.5):
    out = []
    for lg in logs:
        ok = np.flatnonzero(lg[:, 1] > VSTAR - gap)
        out.append(f"{int(lg[ok[0], 0]):,}" if len(ok) else "never")
    return ", ".join(out)


# ---------------------------------------------------------------------------
# 1. Actor-critic against REINFORCE
# ---------------------------------------------------------------------------
print("1. Actor-critic vs REINFORCE (baseline), 2,000 trips, bonus 1 fading, 5 seeds")
rf_logs = np.array([reinforce(seed=sd)[1] for sd in range(5)])
ac_logs = np.array([actor_critic(seed=sd)[2] for sd in range(5)])
for name, logs in [("REINFORCE + baseline", rf_logs), ("actor-critic", ac_logs)]:
    for ep in [500, 1000, 2000]:
        v = logs[:, ep // 50 - 1, 1]
        show(f"{name}, after {ep:,} trips", f"V(start) mean {v.mean():6.2f} | worst seed {v.min():6.2f}")
    show(f"{name}: trips to get within 0.5 of V*", first_within(logs))
show("for reference: V*(start)", f"{VSTAR:.2f}")

# ---------------------------------------------------------------------------
# 2. What the critic buys, and what it costs
# ---------------------------------------------------------------------------
print("\n2. Advantage estimates at the random policy, against the true A(s, a)")
pi0 = softmax(np.zeros((S, A)))
V0 = np.linalg.solve(np.eye(S) - GAMMA * np.einsum("sa,sax->sx", pi0, P), (pi0 * R).sum(axis=1))
A0 = R + GAMMA * P @ V0 - V0[:, None]
rng = np.random.default_rng(30)
trips = [rollout(np.zeros((S, A)), rng, max_steps=500) for _ in range(2000)]

# a critic trained by TD on 20 random trips: the "early in training" critic
V_young = np.zeros(S)
for s_, a_, r_ in trips[:20]:
    nxt = np.append(s_[1:], -1)
    for st, rw, s2 in zip(s_, r_, nxt):
        V_young[st] += 0.1 * (rw + (GAMMA * V_young[s2] if s2 >= 0 else 0.0) - V_young[st])

def td_targets(s_, r_, Vx):
    nxt = np.append(s_[1:], -1)
    boot = np.where(nxt >= 0, GAMMA * Vx[np.maximum(nxt, 0)], 0.0)
    return r_ + boot - Vx[s_]

estimators = [("Monte Carlo: G_t - V(s_t)", lambda s_, r_: rewards_to_go(r_) - V0[s_]),
              ("TD error, perfect critic", lambda s_, r_: td_targets(s_, r_, V0)),
              ("TD error, critic after 20 trips", lambda s_, r_: td_targets(s_, r_, V_young)),
              ("TD error, critic stuck at 0", lambda s_, r_: td_targets(s_, r_, np.zeros(S)))]
adv_stats = {}
for label, f in estimators:
    err = np.concatenate([f(s_, r_) - A0[s_, a_] for s_, a_, r_ in trips[20:]])
    adv_stats[label] = (err.mean(), np.sqrt((err ** 2).mean()))
    show(label, f"bias {err.mean():+6.2f} | RMS error {np.sqrt((err ** 2).mean()):5.2f}")

# ---------------------------------------------------------------------------
# 3. A reward with a loophole
# ---------------------------------------------------------------------------
print("\n3. The 'nearly there' bonus: +4 for arriving at (2, 5)")
BONUS = 4.0


def nearly_there(s, s2):
    return REWARD_OF[s2] + (BONUS if s2 == NEAR and s != NEAR else 0.0)


R_hack = R.copy()
for s in range(S):
    if ROAD[s] and s != NEAR:
        R_hack[s] += BONUS * P[s, :, NEAR]
pi_star, pi_hack = best_policy(R), best_policy(R_hack)
show("best policy for the true reward", picture(pi_star))
show("best policy for the bonus reward", picture(pi_hack))
for name, pi in [("true-best", pi_star), ("bonus-best", pi_hack)]:
    vb, home = evaluate(pi, R_hack)
    vt, _ = evaluate(pi)
    show(f"{name}: bonus return | true return | home in 50", f"{vb:6.2f} | {vt:6.2f} | {home:5.1%}")

print("  training actor-critic on the bonus reward (5 seeds):")
hack_runs = [actor_critic(episodes=4000, seed=sd, reward=nearly_there, log_every=250) for sd in range(5)]
hack_logs = np.array([lg for _, _, lg, _ in hack_runs])
for ep in [1000, 2000, 3000, 4000]:
    i = ep // 250 - 1
    pis = [softmax(th) for th, _, _, _ in hack_runs]
    show(f"  after {ep:,} trips: true return | home in 50",
         f"{hack_logs[:, i, 1].mean():6.2f} | {hack_logs[:, i, 2].mean():5.1%}")
bonus_now = np.mean([evaluate(softmax(th), R_hack)[0] for th, _, _, _ in hack_runs])
show("  after 4,000 trips: bonus return it optimised", f"{bonus_now:6.2f}")

# ---------------------------------------------------------------------------
# 4. The same intention, written as a potential
# ---------------------------------------------------------------------------
print("\n4. Potential-based shaping: F = gamma Phi(s') - Phi(s)")


def shaped(phi):
    def reward(s, s2):
        return REWARD_OF[s2] + GAMMA * phi[s2] - phi[s]
    R_phi = R + GAMMA * P @ phi - phi[:, None]
    R_phi[TERMINAL] = 0.0
    return reward, R_phi


phi_near = np.where(np.arange(S) == NEAR, BONUS, 0.0)
dist = np.array([abs(r - 3) + abs(c - 5) for r, c in cells], dtype=float)
phi_dist = np.where(TERMINAL, 0.0, -dist)
shaping = {"no shaping": (true_reward, R),
           "Phi = 4 at (2, 5)": shaped(phi_near),
           "Phi = -distance": shaped(phi_dist)}
shaped_logs = {}
for name, (rew, Rx) in shaping.items():
    same = (best_policy(Rx).argmax(axis=1) == pi_star.argmax(axis=1))[ROAD].all()
    logs = np.array([actor_critic(episodes=4000, seed=sd, reward=rew)[2] for sd in range(5)])
    shaped_logs[name] = logs
    show(f"{name}: same best policy as true reward?", "yes" if same else "NO")
    show(f"{name}: after 1,000 / 4,000 trips",
         f"true V(start) {logs[:, 19, 1].mean():6.2f} / {logs[:, -1, 1].mean():6.2f} "
         f"| home in 50 {logs[:, 19, 2].mean():5.1%} / {logs[:, -1, 2].mean():5.1%}")

# ---------------------------------------------------------------------------
# 5. A dashboard that would have caught it
# ---------------------------------------------------------------------------
print("\n5. Numbers the agent can log itself, last 500 trips of 4,000 (seed 0)")
honest = actor_critic(episodes=4000, seed=0, log_every=250)
for name, run in [("true reward", honest), ("bonus reward", hack_runs[0])]:
    d = run[3][-500:]
    show(f"{name}: length | reached depot | return",
         f"{d[:, 0].mean():5.1f} | {d[:, 1].mean():5.1%} | {d[:, 2].mean():6.2f}")
    show(f"{name}: hit 200-step cap | mean |TD error|",
         f"{(d[:, 0] >= 200).mean():5.1%} | {d[:, 3].mean():.2f}")

print("\n   Actor and critic step sizes (true reward, 2,000 trips, 5 seeds):")
for lr, lr_c in [(0.1, 0.1), (0.1, 0.001), (0.1, 1.0), (1.0, 0.1)]:
    logs = np.array([actor_critic(lr=lr, lr_critic=lr_c, seed=sd)[2] for sd in range(5)])
    show(f"actor lr {lr}, critic lr {lr_c}",
         f"V(start) mean {logs[:, -1, 1].mean():6.2f} | worst {logs[:, -1, 1].min():6.2f} "
         f"| entropy {logs[:, -1, 3].mean():.2f}")

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axes[0]
for logs, colour, name in [(rf_logs, "tab:red", "REINFORCE + baseline"), (ac_logs, "tab:blue", "actor-critic")]:
    for i in range(len(logs)):
        ax.plot(logs[i, :, 0], logs[i, :, 1], color=colour, alpha=0.6, label=name if i == 0 else None)
ax.axhline(VSTAR, color="k", ls="--", lw=1, label="V*(start)")
ax.set_xlabel("trips")
ax.set_ylabel("true V(start)")
ax.set_title("A critic judges every step")
ax.legend(fontsize=8)
ax = axes[1]
x = hack_logs[0, :, 0]
ax.plot(x, hack_logs[:, :, 2].mean(axis=0), color="tab:red", label="bonus reward: home in 50 moves")
honest_log = honest[2]
ax.plot(honest_log[:, 0], honest_log[:, 2], color="tab:blue", label="true reward: home in 50 moves")
ax.set_ylim(0, 1)
ax.set_xlabel("trips")
ax.set_ylabel("chance of being home within 50 moves")
ax.set_title("Training harder on the wrong reward")
ax.legend(fontsize=8)
ax = axes[2]
for name, logs in shaped_logs.items():
    ax.plot(logs[0, :, 0], logs[:, :, 1].mean(axis=0), label=name)
ax.axhline(VSTAR, color="k", ls="--", lw=1)
ax.set_xlabel("trips")
ax.set_ylabel("true V(start), mean of 5 seeds")
ax.set_title("Potential-based shaping")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "actor_critic.png", dpi=120)
print("\nSaved output/actor_critic.png")
