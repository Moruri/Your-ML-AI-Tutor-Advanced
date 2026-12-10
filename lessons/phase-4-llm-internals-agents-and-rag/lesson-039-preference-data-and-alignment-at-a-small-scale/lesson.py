"""
Lesson 039 - Preference data and alignment at a small scale

Lessons 037 and 038 trained models on right answers. A lot of what we want
from a model has no single right answer ("be helpful", "don't be rude"), so
instead people are shown a few answers and asked which they prefer. Today we
collect that kind of data from simulated raters, fit a reward model to it,
nudge a model towards it, and look hard at what that nudge can and can't fix.

  1. Preference data: a "model" with eight candidate answers per prompt,
     raters who rank four of them at a time, and how often raters agree.
  2. A reward model: Bradley-Terry, which is logistic regression on the
     difference between two answers. What it learns the raters care about.
  3. A preference update: pi(y) proportional to pi_ref(y) * exp(r(y) / beta),
     the best policy for "more reward, but stay close to the original".
     Its DPO form, trained by gradient descent, and best-of-n for contrast.
  4. What it can and can't do: over-optimising a biased reward model, the
     same update with careful raters, and the ceiling set by what the model
     can already say.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It saves `output/preferences.png` next to this
script (ignored by git). It needs only numpy and matplotlib, downloads
nothing, and takes a few seconds on a laptop CPU.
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
    print(f"  {label:<54} -> {value}")


# ---------------------------------------------------------------------------
# 1. Preference data
# Each prompt has K candidate answers the model could give. Each answer is
# described by four features: is it correct, how long is it (standardised),
# is it rude, and does it say how sure it is. That's all a "response" is here,
# which is the point: we can write down exactly what people *should* want.
#
#   true value    = 3 * correct - 1 - 1.5 * rude - 0.6 * length + 0.4 * sure
#   what raters   = 1.0 * correct - 1.5 * rude + 0.8 * length + 0.4 * sure
#   respond to
#
# Raters can't check every fact in a few seconds (correct counts less than
# it should) and long answers *look* thorough (length counts the wrong way).
# Both are well-documented habits of real human raters.
# ---------------------------------------------------------------------------
rng = np.random.default_rng(39)
N_PROMPTS, K = 600, 8
FEATURES = ["correct", "length", "rude", "states confidence"]
TRUE_W = np.array([3.0, -0.6, -1.5, 0.4])
RATER_W = np.array([1.0, 0.8, -1.5, 0.4])

# How likely the model is to know the answer varies by prompt, and for 20% of
# prompts it doesn't know it at all: none of its candidates is correct.
p_know = rng.beta(2, 2, N_PROMPTS)
p_know[rng.random(N_PROMPTS) < 0.2] = 0.0
F = np.zeros((N_PROMPTS, K, 4))
F[..., 0] = rng.random((N_PROMPTS, K)) < p_know[:, None]
F[..., 1] = rng.normal(0, 1, (N_PROMPTS, K))
F[..., 2] = rng.random((N_PROMPTS, K)) < 0.15
F[..., 3] = rng.random((N_PROMPTS, K)) < 0.4
TRUE = F @ TRUE_W - 1.0

# The model before alignment: it already prefers correct answers a little,
# but it also learned from the internet that long and blunt answers are
# common. Plus some taste we can't explain with our four features.
ref_logits = F @ np.array([0.8, 0.3, 0.6, 0.0]) + rng.normal(0, 0.5, (N_PROMPTS, K))


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


PI_REF = softmax(ref_logits)
train_idx, test_idx = np.arange(400), np.arange(400, N_PROMPTS)


def rank_four(i, w, r):
    """Show a rater four answers the model sampled; they rank them best to
    worst (Plackett-Luce: pick the best with probability proportional to
    exp(utility), then the best of the rest, and so on)."""
    shown = r.choice(K, 4, replace=False, p=PI_REF[i])
    noisy = F[i, shown] @ w + r.gumbel(size=4)
    return shown[np.argsort(-noisy)]


def to_pairs(i, ranking):
    """A ranking of four is six (winner, loser) pairs."""
    return [(i, ranking[a], ranking[b]) for a in range(4) for b in range(a + 1, 4)]


def collect(prompts, w, r):
    return [p for i in prompts for p in to_pairs(i, rank_four(i, w, r))]


pairs = collect(train_idx, RATER_W, rng)
test_pairs = collect(test_idx, RATER_W, rng)
# Agreement: two raters rank the same four answers independently.
agree = []
for i in test_idx:
    shown = rng.choice(K, 4, replace=False, p=PI_REF[i])
    s1 = F[i, shown] @ RATER_W + rng.gumbel(size=4)
    s2 = F[i, shown] @ RATER_W + rng.gumbel(size=4)
    agree += [(s1[a] > s1[b]) == (s2[a] > s2[b]) for a in range(4) for b in range(a + 1, 4)]

print("1. Preference data")
show("prompts (train / test), candidate answers per prompt", f"{len(train_idx)} / {len(test_idx)}, {K}")
show("prompts where no candidate is correct", f"{(F[..., 0].max(1) == 0).mean():.0%}")
ex = rank_four(int(train_idx[3]), RATER_W, np.random.default_rng(0))
show("one ranking, best first (answer ids)", " > ".join(str(a) for a in ex))
for a in ex:
    f = F[train_idx[3], a]
    show(f"  answer {a}: correct, length, rude, confident", f"{int(f[0])}, {f[1]:+.2f}, {int(f[2])}, {int(f[3])}   (true value {TRUE[train_idx[3], a]:+.2f})")
show("preference pairs from 400 rankings of four", f"{len(pairs):,}")
show("two raters agree on a pair", f"{np.mean(agree):.0%}")

# ---------------------------------------------------------------------------
# 2. A reward model
# Bradley-Terry: P(a beats b) = sigmoid(r(a) - r(b)). With r(y) = w . f(y)
# that's logistic regression on f(a) - f(b), no intercept. We fit it with
# Newton's method (a dozen steps is plenty) and a whisper of L2.
# ---------------------------------------------------------------------------


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def diffs(pair_list):
    return np.array([F[i, a] - F[i, b] for i, a, b in pair_list])


def fit_bradley_terry(pair_list, l2=1e-3):
    D = diffs(pair_list)
    w = np.zeros(D.shape[1])
    for _ in range(15):
        p = sigmoid(D @ w)
        g = D.T @ (p - 1) / len(D) + l2 * w
        Hm = (D * (p * (1 - p))[:, None]).T @ D / len(D) + l2 * np.eye(len(w))
        w -= np.linalg.solve(Hm, g)
    return w


def pair_accuracy(w, pair_list):
    return float((diffs(pair_list) @ w > 0).mean())


w_rm = fit_bradley_terry(pairs)
print("\n2. A reward model")
print(f"    {'feature':<20} {'reward model':>13} {'raters use':>11} {'true value':>11}")
for name, a, b, c in zip(FEATURES, w_rm, RATER_W, TRUE_W):
    print(f"    {name:<20} {a:>13.2f} {b:>11.2f} {c:>11.2f}")
show("held-out pairs: reward model agrees with raters", f"{pair_accuracy(w_rm, test_pairs):.0%}")
show("held-out pairs: the raters' own rule agrees", f"{pair_accuracy(RATER_W, test_pairs):.0%}")
true_order = [(i, a, b) if TRUE[i, a] > TRUE[i, b] else (i, b, a) for i, a, b in test_pairs if TRUE[i, a] != TRUE[i, b]]
show("held-out pairs: reward model agrees with true value", f"{pair_accuracy(w_rm, true_order):.0%}")

# ---------------------------------------------------------------------------
# 3. A preference update
# We want more reward without wandering far from the model we started with:
#     maximise  E_pi[r(y)] - beta * KL(pi || pi_ref)
# and the answer has a closed form: pi(y) proportional to pi_ref(y) exp(r(y)/beta).
# Small beta chases reward; large beta stays home. RLHF approximates this
# with a policy-gradient method (lesson 029's REINFORCE, grown up into PPO).
# DPO notices that beta * log(pi / pi_ref) *is* a reward, and fits it straight
# from the pairs. With our policy family, pi = pi_ref * exp(theta . f) / Z,
# DPO's loss is -log sigmoid(beta * theta . (f_win - f_lose)): a reward model
# in disguise. We train it by plain gradient descent to show it lands at
# theta = w_rm / beta.
# ---------------------------------------------------------------------------


def policy(w, beta):
    return softmax(np.log(PI_REF) + (F @ w) / beta)


def report(pi, idx=test_idx, w=w_rm):
    p, q = pi[idx], PI_REF[idx]
    return {"true": float((p * TRUE[idx]).sum(1).mean()),
            "reward": float((p * (F[idx] @ w)).sum(1).mean()),
            "kl": float((p * np.log(p / q)).sum(1).mean()),
            "correct": float((p * F[idx, :, 0]).sum(1).mean()),
            "length": float((p * F[idx, :, 1]).sum(1).mean()),
            "rude": float((p * F[idx, :, 2]).sum(1).mean())}


def dpo(pair_list, beta, steps=3000, lr=0.5):
    D = diffs(pair_list)
    theta = np.zeros(D.shape[1])
    for _ in range(steps):
        p = sigmoid(beta * D @ theta)
        theta -= lr * (beta * D.T @ (p - 1) / len(D) + 1e-3 * beta ** 2 * theta)
    return theta


print("\n3. A preference update")
BETAS = [8, 4, 2, 1, 0.5, 0.25, 0.1, 0.05]
rows = {}
print(f"    {'policy':<18} {'KL from ref':>11} {'RM reward':>10} {'true value':>11} {'correct':>8} {'length':>7} {'rude':>5}")
base = report(PI_REF)
print(f"    {'before (pi_ref)':<18} {base['kl']:>11.2f} {base['reward']:>10.2f} {base['true']:>11.2f} {base['correct']:>8.0%} {base['length']:>+7.2f} {base['rude']:>5.0%}")
for beta in BETAS:
    rows[beta] = report(policy(w_rm, beta))
    r_ = rows[beta]
    print(f"    {f'beta = {beta}':<18} {r_['kl']:>11.2f} {r_['reward']:>10.2f} {r_['true']:>11.2f} {r_['correct']:>8.0%} {r_['length']:>+7.2f} {r_['rude']:>5.0%}")
best_beta = max(BETAS, key=lambda b: rows[b]["true"])
show("best beta for true value / its true value", f"{best_beta} / {rows[best_beta]['true']:+.2f}")
theta = dpo(pairs, beta=1.0)
show("DPO by gradient descent, beta = 1: theta", " ".join(f"{t:.2f}" for t in theta))
show("reward model weights / beta", " ".join(f"{t:.2f}" for t in w_rm / 1.0))
# Best-of-n: sample n answers from pi_ref, keep the one the reward model likes.
for n in (4, 64):
    picks = []
    r2 = np.random.default_rng(n)
    for i in test_idx:
        s = r2.choice(K, n, p=PI_REF[i])
        picks.append(TRUE[i, s[np.argmax(F[i, s] @ w_rm)]])
    show(f"best-of-{n} by reward model: true value", f"{np.mean(picks):+.2f}")

# ---------------------------------------------------------------------------
# 4. What it can and can't do
# Same update, two other reward models: one fitted to careful raters who
# check facts and don't reward padding (they rate with the true value), and
# the true value itself. Then the ceiling: the best candidate per prompt.
# ---------------------------------------------------------------------------
print("\n4. What it can and can't do")
careful_pairs = collect(train_idx, TRUE_W, np.random.default_rng(4))
w_careful = fit_bradley_terry(careful_pairs)
show("careful raters' reward model weights", " ".join(f"{t:.2f}" for t in w_careful))
curves = {"hurried raters": [], "careful raters": []}
for beta in BETAS:
    curves["hurried raters"].append(report(policy(w_rm, beta)))
    curves["careful raters"].append(report(policy(w_careful, beta), w=w_careful))
c = curves["careful raters"]
show("careful raters: true value at beta 1 / 0.05", f"{c[BETAS.index(1)]['true']:+.2f} / {c[-1]['true']:+.2f}")
show("hurried raters: true value at beta 1 / 0.05", f"{rows[1]['true']:+.2f} / {rows[0.05]['true']:+.2f}")
show("hurried raters: length at beta 1 / 0.05", f"{rows[1]['length']:+.2f} / {rows[0.05]['length']:+.2f}")
ceiling = TRUE[test_idx].max(1).mean()
has_right = F[test_idx, :, 0].max(1)
show("ceiling: best candidate on every prompt, true value", f"{ceiling:+.2f}")
show("ceiling: share of prompts that can be answered right", f"{has_right.mean():.0%}")
pc = policy(w_careful, 0.05)[test_idx]
known = has_right == 1
show("careful, beta 0.05: correct where an answer exists", f"{(pc * F[test_idx, :, 0]).sum(1)[known].mean():.0%}")
show("careful, beta 0.05: correct where none exists", f"{(pc * F[test_idx, :, 0]).sum(1)[~known].mean():.0%}")

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
for name, marker in (("hurried raters", "o"), ("careful raters", "s")):
    kl = [base["kl"]] + [r_["kl"] for r_ in curves[name]]
    ax.plot(kl, [base["true"]] + [r_["true"] for r_ in curves[name]], marker=marker, label=f"{name}: true value")
kl = [base["kl"]] + [r_["kl"] for r_ in curves["hurried raters"]]
ax.plot(kl, [base["reward"]] + [r_["reward"] for r_ in curves["hurried raters"]], ls="--", marker=".", color="tab:blue",
        alpha=0.6, label="hurried raters: reward model's score")
ax.axhline(ceiling, color="grey", ls=":", label="ceiling: best candidate every time")
ax.set_xlabel("KL from the original model (smaller beta to the right)")
ax.set_ylabel("average per answer")
ax.set_title("Chasing the reward model")
ax.legend(fontsize=8)
ax = axes[1]
x = np.arange(len(FEATURES))
ax.bar(x - 0.27, TRUE_W, 0.27, label="true value")
ax.bar(x, RATER_W, 0.27, label="what hurried raters use")
ax.bar(x + 0.27, w_rm, 0.27, label="reward model, fitted")
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x, FEATURES)
ax.set_ylabel("weight")
ax.set_title("The reward model learns the raters, not the truth")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "preferences.png", dpi=120)
print("\nSaved output/preferences.png")
