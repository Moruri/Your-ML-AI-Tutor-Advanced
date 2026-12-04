"""
Lesson 032 - Mini-project: a small agent or a small Transformer

Phase 3 ends with a project. Track A (worked in full here) trains a small
reinforcement-learning agent for a real kind of decision: how many charged
batteries a depot should order each evening. Track B (a starter) sets up a
small Transformer task with the baselines it has to beat.

The method is the same as lesson 020's: write the plan first, build baselines
that are hard to beat, tune on validation, open a sealed test once, stress the
result, and write it up for the person who has to act on it.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It saves `output/restock.png` next to this script
(ignored by git). It needs only numpy and matplotlib and takes about half a
minute on a laptop CPU.
"""

from math import exp, lgamma, log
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
# 1. The depot, as a simulator
# ---------------------------------------------------------------------------
print("\n1. The battery depot")
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
LAM = np.array([6, 6, 7, 7, 9, 13, 11], dtype=float)      # mean swaps a day
CAP = 20                                                   # charging racks
PRICE, UNIT, DELIVERY, HOLD, LOST = 5.0, 2.0, 6.0, 0.5, 2.0
GAMMA = 0.99
NX, ND, NL = CAP + 1, 7, CAP + 1                           # stock, weekday, order-up-to


def day(x, d, level, demand):
    """Tonight's stock x, tomorrow is weekday d, order up to `level`.
    Returns (profit tomorrow, stock left tomorrow night). Works on arrays."""
    q = np.maximum(0, level - x)
    y = x + q
    sales = np.minimum(y, demand)
    lost = demand - sales
    left = y - sales
    profit = PRICE * sales - UNIT * q - DELIVERY * (q > 0) - HOLD * left - LOST * lost
    return profit, left


show("mean swaps Mon..Sun", " ".join(f"{d} {l:g}" for d, l in zip(DAYS, LAM)))
show("price / battery cost / delivery / hold / lost", f"{PRICE:g} / {UNIT:g} / {DELIVERY:g} / {HOLD:g} / {LOST:g}")


def demand_streams(n_years, seed, scale=1.0):
    rng = np.random.default_rng(seed)
    days = np.arange(365)
    return rng.poisson(scale * LAM[days % 7], size=(n_years, 365))


def run_policy(policy, streams):
    """policy[x, d] -> order-up-to level. Same demand for every policy
    (common random numbers), so differences are about decisions, not luck.
    Returns mean daily profit per year and the share of days with lost swaps."""
    n = len(streams)
    x = np.full(n, 10)
    total, short = np.zeros(n), np.zeros(n)
    for t in range(365):
        d = t % 7
        level = policy[x, d]
        profit, x_new = day(x, d, level, streams[:, t])
        short += streams[:, t] > np.maximum(x, level)
        total += profit
        x = x_new
    return total / 365, short / 365


VALID = demand_streams(20, seed=3201)
TEST = demand_streams(20, seed=3202)          # sealed until section 5
show("simulated years: validation / sealed test", f"{len(VALID)} / {len(TEST)}")

# The planner: value iteration with the true demand rates. An agent never
# has these; it's here as a ceiling.
DMAX = 45


def build_model(lam):
    """Expected profit and next-stock probabilities for Poisson rates lam[d]."""
    exp_r = np.zeros((NX, ND, NL))
    nxt = np.zeros((NX, ND, NL, NX))
    for d in range(ND):
        p = np.array([exp(k * log(lam[d]) - lam[d] - lgamma(k + 1)) for k in range(DMAX + 1)])
        p[-1] += 1 - p.sum()
        for x in range(NX):
            for L in range(NL):
                prof, left = day(x, d, L, np.arange(DMAX + 1))
                exp_r[x, d, L] = p @ prof
                np.add.at(nxt[x, d, L], left, p)
    return exp_r, nxt


def plan(exp_r, nxt, iters=3000):
    V = np.zeros((NX, ND))
    for _ in range(iters):
        Q = exp_r + GAMMA * np.einsum("xdly,yd->xdl", nxt, np.roll(V, -1, axis=1))
        V = Q.max(axis=2)
    return Q.argmax(axis=2)


PLANNER = plan(*build_model(LAM))

# ---------------------------------------------------------------------------
# 2. Baselines and the agent (tuned on validation only)
# ---------------------------------------------------------------------------
print("\n2. Baselines and the agent, chosen on validation")
results = {}


def fixed_rule(level):
    return np.full((NX, ND), level)


def s_S_rule(s, S):
    pol = np.repeat(np.arange(NX)[:, None], ND, axis=1)   # order nothing...
    pol[: s + 1] = S                                      # ...unless stock <= s
    return pol


results["top up to 15 every night"] = fixed_rule(15)
best = max(((run_policy(fixed_rule(S), VALID)[0].mean(), S) for S in range(NL)))
results[f"order-up-to {best[1]} (tuned)"] = fixed_rule(best[1])
best_sS = max(((run_policy(s_S_rule(s, S), VALID)[0].mean(), s, S)
               for S in range(NL) for s in range(S)))
SS_NAME = f"(s, S) = ({best_sS[1]}, {best_sS[2]}) (tuned)"
results[SS_NAME] = s_S_rule(best_sS[1], best_sS[2])


def q_learn(days, seed=0, gamma=0.99, alpha0=1.0, eps_end=0.02, log_every=None):
    """Tabular Q-learning on the simulator. State (stock, weekday),
    action = order-up-to level. Step size alpha0 / visits^0.6, epsilon
    fading from 1 to eps_end over the first half, optimistic start
    (lesson 031). gamma is the agent's own discount: a training knob."""
    rng = np.random.default_rng(seed)
    q_init = PRICE * LAM.mean() / (1 - gamma)           # every day a sell-out day
    Q = np.full((NX, ND, NL), q_init)
    N = np.zeros((NX, ND, NL))
    x, log_, earned = 10, [], []
    demand = rng.poisson(LAM[np.arange(days) % 7])
    for t in range(days):
        d = t % 7
        eps = max(eps_end, 1 - t / (days / 2))
        L = int(rng.integers(NL)) if rng.random() < eps else int(Q[x, d].argmax())
        r, x2 = day(x, d, L, demand[t])
        N[x, d, L] += 1
        target = r + gamma * Q[x2, (d + 1) % 7].max()
        Q[x, d, L] += alpha0 / N[x, d, L] ** 0.6 * (target - Q[x, d, L])
        earned.append(r)
        x = int(x2)
        if log_every and (t + 1) % log_every == 0:
            log_.append((t + 1, run_policy(Q.argmax(axis=2), VALID[:5])[0].mean()))
    return Q.argmax(axis=2), np.array(log_), np.array(earned), N


tuning = {}
for g in [0.99, 0.9, 0.8, 0.7]:
    for days in [100_000, 300_000]:
        pol, _, _, _ = q_learn(days, seed=0, gamma=g)
        tuning[(days, g)] = run_policy(pol, VALID)[0].mean()
        show(f"agent: gamma {g}, {days:>7,} days: validation", f"{tuning[(days, g)]:.2f} a day")
AGENT_DAYS, AGENT_GAMMA = max(tuning, key=tuning.get)
show("chosen by validation", f"gamma {AGENT_GAMMA}, {AGENT_DAYS:,} days")

agent_runs = [q_learn(AGENT_DAYS, seed=sd, gamma=AGENT_GAMMA, log_every=AGENT_DAYS // 20) for sd in range(3)]
for sd, run in enumerate(agent_runs):
    show(f"agent seed {sd}: validation", f"{run_policy(run[0], VALID)[0].mean():.2f} a day")
results["Q-learning agent (seed 0)"] = agent_runs[0][0]
results["planner (knows the true rates)"] = PLANNER

for name, pol in results.items():
    prof, short = run_policy(pol, VALID)
    show(f"validation: {name}", f"{prof.mean():6.2f} a day | days short {short.mean():.1%}")

# ---------------------------------------------------------------------------
# 3. Is the gain real? Paired differences, year by year
# ---------------------------------------------------------------------------
print("\n3. Is the gain real? (validation, paired by year)")
T95_19 = 2.09
ref = run_policy(results[SS_NAME], VALID)[0]
for name in ["Q-learning agent (seed 0)", "planner (knows the true rates)"]:
    diff = run_policy(results[name], VALID)[0] - ref
    half = T95_19 * diff.std(ddof=1) / np.sqrt(len(diff))
    show(f"{name} minus (s, S)", f"{diff.mean():+.2f} a day [{diff.mean() - half:+.2f}, {diff.mean() + half:+.2f}]"
         f" | better in {np.mean(diff > 0):.0%} of years")
show("same comparison, ignoring the pairing: spread", f"years vary by +-{ref.std(ddof=1):.2f} a day on their own")
def orders(pol, d):
    return np.maximum(0, pol[:, d] - np.arange(NX))


show("Fri night, stock 0..20: planner orders", " ".join(str(v) for v in orders(PLANNER, 5)))
show("Fri night, stock 0..20: agent (seed 0) orders",
     " ".join(str(v) for v in orders(results["Q-learning agent (seed 0)"], 5)))
show("Mon night, stock 0..20: planner orders", " ".join(str(v) for v in orders(PLANNER, 1)))
visits = agent_runs[0][3].sum(axis=2)
rare = visits < 50
show("agent: states tried fewer than 50 times", f"{rare.mean():.0%} of states, stock {np.argwhere(rare)[:, 0].min()} or more")
show("agent: share of training days in those states", f"{visits[rare].sum() / visits.sum():.2%}")

# ---------------------------------------------------------------------------
# 4. Stress test: the world moves
# ---------------------------------------------------------------------------
print("\n4. Stress test: new flats open, demand up 30% (20 new simulated years)")
SHIFT = demand_streams(20, seed=3203, scale=1.3)
PLANNER_SHIFT = plan(*build_model(1.3 * LAM))
for name, pol in list(results.items()) + [("planner, re-solved for the new rates", PLANNER_SHIFT)]:
    prof, short = run_policy(pol, SHIFT)
    show(f"+30%: {name}", f"{prof.mean():6.2f} a day | days short {short.mean():.1%}")
SHIFT_TUNE = demand_streams(20, seed=3204, scale=1.3)
best_shift = max(((run_policy(s_S_rule(s, S), SHIFT_TUNE)[0].mean(), s, S)
                  for S in range(NL) for s in range(S)))
show("+30%: (s, S) re-tuned on 20 other +30% years",
     f"({best_shift[1]}, {best_shift[2]}) -> {run_policy(s_S_rule(best_shift[1], best_shift[2]), SHIFT)[0].mean():.2f} a day")

# What did learning cost while it happened?
earned = agent_runs[0][2]
show("agent while learning: first simulated year", f"{earned[:365].mean():.2f} a day")
show("agent while learning: final simulated year", f"{earned[-365:].mean():.2f} a day")

# ---------------------------------------------------------------------------
# 5. Open the sealed test, once
# ---------------------------------------------------------------------------
print("\n5. The sealed test (20 new years, opened once)")
ref_t = run_policy(results[SS_NAME], TEST)[0]
for name, pol in results.items():
    prof, short = run_policy(pol, TEST)
    show(f"test: {name}", f"{prof.mean():6.2f} a day | days short {short.mean():.1%}")
for name in ["Q-learning agent (seed 0)", "planner (knows the true rates)"]:
    diff = run_policy(results[name], TEST)[0] - ref_t
    half = T95_19 * diff.std(ddof=1) / np.sqrt(len(diff))
    show(f"test: {name} minus (s, S)", f"{diff.mean():+.2f} a day [{diff.mean() - half:+.2f}, {diff.mean() + half:+.2f}]")
seeds_t = [run_policy(r[0], TEST)[0].mean() for r in agent_runs]
show("test: agent, 3 training seeds", " | ".join(f"{v:.2f}" for v in seeds_t))

# ---------------------------------------------------------------------------
# 7. Track B starter: a small Transformer that sorts
# ---------------------------------------------------------------------------
print("\n7. Track B starter: sort eight digits")
rng_b = np.random.default_rng(32)
LEN = 8
pool = rng_b.integers(0, 10, size=(60_000, LEN))
keys = np.unique(pool, axis=0)
rng_b.shuffle(keys)
train_x, test_x = keys[:20_000], keys[20_000:22_000]
train_y, test_y = np.sort(train_x, axis=1), np.sort(test_x, axis=1)
show("strings: train / test (no overlap)", f"{len(train_x):,} / {len(test_x):,}")
show("example", "".join(map(str, test_x[0])) + ">" + "".join(map(str, test_y[0])))
# Baseline 1: the most common digit at each output position
maj = np.array([np.bincount(train_y[:, j], minlength=10).argmax() for j in range(LEN)])
pred = np.tile(maj, (len(test_x), 1))
show("position majority: per digit | whole string", f"{(pred == test_y).mean():.1%} | {(pred == test_y).all(axis=1).mean():.1%}")
# Baseline 2: teacher-forced bigram, the output's previous digit -> next
big = np.zeros((10, 10))
for row in train_y:
    np.add.at(big, (row[:-1], row[1:]), 1)
nxt = big.argmax(axis=1)
pred2 = np.concatenate([np.full((len(test_y), 1), maj[0]), nxt[test_y[:, :-1]]], axis=1)
show("bigram, given the true previous digit: per digit", f"{(pred2 == test_y).mean():.1%}")
# Baseline 3: copy the input as it is
show("copy the input: per digit | whole string",
     f"{(test_x == test_y).mean():.1%} | {(test_x == test_y).all(axis=1).mean():.1%}")

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axes[0]
for sd, run in enumerate(agent_runs):
    ax.plot(run[1][:, 0], run[1][:, 1], label=f"agent seed {sd}")
for name, colour in [(SS_NAME, "tab:green"), ("planner (knows the true rates)", "k")]:
    ax.axhline(run_policy(results[name], VALID[:5])[0].mean(), color=colour, ls="--", lw=1, label=name)
ax.set_xlabel("simulated days of training")
ax.set_ylabel("profit a day (5 validation years)")
ax.set_title("The agent learns, slowly")
ax.legend(fontsize=7)
ax = axes[1]
names = list(results)
test_scores = [run_policy(results[n], TEST)[0].mean() for n in names]
shift_scores = [run_policy(results[n], SHIFT)[0].mean() for n in names]
xs = np.arange(len(names))
ax.bar(xs - 0.2, test_scores, 0.4, label="sealed test")
ax.bar(xs + 0.2, shift_scores, 0.4, label="demand +30%")
ax.set_xticks(xs, [n.split(" (")[0] if not n.startswith("(") else "(s, S)" for n in names], rotation=20, fontsize=7)
ax.set_ylabel("profit a day")
ax.set_title("Test and stress test")
ax.legend(fontsize=8)
ax = axes[2]
for name, pol, colour in [("agent", results["Q-learning agent (seed 0)"], "tab:blue"),
                          ("planner", PLANNER, "k"), ("(s, S)", results[SS_NAME], "tab:green")]:
    ax.plot(range(NX), orders(pol, 5), color=colour, marker="o", ms=3, label=f"{name}")
ax.set_xlabel("stock tonight")
ax.set_ylabel("batteries ordered")
ax.set_title("Friday night: ordering for Saturday")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "restock.png", dpi=120)
print("\nSaved output/restock.png")
