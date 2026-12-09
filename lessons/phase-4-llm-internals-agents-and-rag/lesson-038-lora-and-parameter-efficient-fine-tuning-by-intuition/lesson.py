"""
Lesson 038 - LoRA and parameter-efficient fine-tuning, by intuition

Lesson 037 fine-tuned every weight of a small model. That's fine for a few
thousand numbers and ruinous for a few billion: every task needs its own full
copy, training needs memory for every gradient, and the base model drifts
away from what it used to do. Today we freeze the base, train a small
low-rank correction on top, and count exactly what moved.

  1. A base model and a new job: a small numpy network that already does
     task A, and a task B that needs a change to its first layer.
  2. Full fine-tuning: every weight moves. How well it learns B from a few
     hundred examples, what it does to A, and what its change looks like.
  3. LoRA: freeze W, learn W + (alpha / r) * B @ A with B starting at zero.
     Ranks 1 to 32 against full fine-tuning and a head-only baseline.
  4. Counting what moved: merging the adapter back in, storage for many
     tasks, and a task whose change is *not* low-rank, where LoRA struggles.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It saves `output/lora.png` next to this script
(ignored by git). It needs only numpy and matplotlib, downloads nothing, and
takes about twenty seconds on a laptop CPU.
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
# 1. A base model and a new job
# Network: x (64) -> h = relu(W1 x + b1) (256) -> W2 h + b2 (16 outputs).
# We skip pretraining (lesson 024 did it the long way): the base model *is*
# the network that defines task A, so its error on A is zero by construction.
# Task B is the same network with W1 nudged by a change that lives in only 4
# directions. Task C gets a change of the same size spread over all of them.
# Targets in the training sets carry a little noise; test targets are clean.
# ---------------------------------------------------------------------------
rng = np.random.default_rng(38)
D_IN, H, K = 64, 256, 16
NOISE = 0.1

base0 = {"W1": rng.normal(0, np.sqrt(2 / D_IN), (H, D_IN)), "b1": np.zeros(H),
         "W2": rng.normal(0, 1 / np.sqrt(H), (K, H)), "b2": np.zeros(K)}
ALL = ["W1", "b1", "W2", "b2"]
n_params = sum(base0[k].size for k in ALL)


def outputs(W, X):
    h = np.maximum(X @ W["W1"].T + W["b1"], 0)
    return h, h @ W["W2"].T + W["b2"]


def changed(rank, size, r):
    """A copy of the base whose W1 moves by a change of the given rank."""
    delta = r.normal(size=(H, rank)) @ r.normal(size=(rank, D_IN))
    delta *= size * np.linalg.norm(base0["W1"]) / np.linalg.norm(delta)
    T = dict(base0)
    T["W1"] = base0["W1"] + delta
    return T, delta


T_B, true_dB = changed(rank=4, size=0.3, r=rng)
T_C, true_dC = changed(rank=D_IN, size=0.3, r=rng)


def data(T, n, r, noise=NOISE):
    X = r.normal(size=(n, D_IN))
    Y = outputs(T, X)[1]
    return X, Y + noise * r.normal(size=Y.shape)


X_test = rng.normal(size=(4000, D_IN))
YA_test, YB_test, YC_test = (outputs(T, X_test)[1] for T in (base0, T_B, T_C))
N_TRAIN = 1000
XB, YB = data(T_B, N_TRAIN, rng)
XC, YC = data(T_C, N_TRAIN, rng)


def effective(base, lora):
    """The weights the network actually uses: base plus any adapters."""
    W = dict(base)
    for name, (A, B, scale) in (lora or {}).items():
        W[name] = base[name] + scale * B @ A
    return W


def mse(base, Y, lora=None):
    return float(((outputs(effective(base, lora), X_test)[1] - Y) ** 2).mean())


BASE_ERR_B = mse(base0, YB_test)
BASE_ERR_C = mse(base0, YC_test)


def closed(base, lora=None, task="B"):
    """Share of the base model's error on the task that adaptation removed."""
    Y, e0 = (YB_test, BASE_ERR_B) if task == "B" else (YC_test, BASE_ERR_C)
    return 1 - mse(base, Y, lora) / e0


def grads(W, X, Y):
    """Mean-squared-error gradients for every weight of the network."""
    h, z = outputs(W, X)
    g = 2 * (z - Y) / z.size
    gh = (g @ W["W2"]) * (h > 0)
    return {"W2": g.T @ h, "b2": g.sum(0), "W1": gh.T @ X, "b1": gh.sum(0)}


def train(base, X, Y, trainable, lora=None, steps=600, lr=0.002):
    """Adam on the named parameters only. `trainable` names base weights
    ("W1", "b2", ...) or adapter factors ("W1.A", "W1.B")."""
    base = {k: v.copy() for k, v in base.items()}
    lora = {k: [a.copy(), b.copy(), s] for k, (a, b, s) in (lora or {}).items()}

    def get(name):
        if "." in name:
            w, f = name.split(".")
            return lora[w][0 if f == "A" else 1]
        return base[name]

    m = {n: np.zeros_like(get(n)) for n in trainable}
    v = {n: np.zeros_like(get(n)) for n in trainable}
    for t in range(1, steps + 1):
        g = grads(effective(base, lora), X, Y)
        for n in trainable:
            if "." in n:  # chain rule through W = W0 + s * B @ A
                w, f = n.split(".")
                A, B, s = lora[w]
                gn = s * B.T @ g[w] if f == "A" else s * g[w] @ A.T
            else:
                gn = g[n]
            m[n] = 0.9 * m[n] + 0.1 * gn
            v[n] = 0.999 * v[n] + 0.001 * gn ** 2
            get(n)[...] -= lr * (m[n] / (1 - 0.9 ** t)) / (np.sqrt(v[n] / (1 - 0.999 ** t)) + 1e-8)
    return base, lora


print("1. A base model and a new job")
show("network", f"{D_IN} -> {H} -> {K}, {n_params:,} weights ({base0['W1'].size:,} in W1)")
show("labelled examples for task B (noisy targets)", f"{N_TRAIN} x {K} outputs")
show("base model error on task A / task B", f"{mse(base0, YA_test):.3f} / {BASE_ERR_B:.3f}")
show("task B's change to W1: size relative to W1, rank", f"{np.linalg.norm(true_dB) / np.linalg.norm(base0['W1']):.0%}, "
     f"{np.linalg.matrix_rank(true_dB)}")

# ---------------------------------------------------------------------------
# 2. Full fine-tuning
# ---------------------------------------------------------------------------
print("\n2. Full fine-tuning")
full = train(base0, XB, YB, ALL)[0]
show("weights trained", f"{n_params:,} (100%)")
show("task B: share of the base model's error removed", f"{closed(full):.1%}")
show("task A error after (was 0)", f"{mse(full, YA_test):.3f}")
moved = {k: full[k] - base0[k] for k in ALL}
show("weights that changed by more than 0.001", f"{sum(int((np.abs(d) > 1e-3).sum()) for d in moved.values()):,} of {n_params:,}")
sv_full = np.linalg.svd(moved["W1"], compute_uv=False)
sv_true = np.linalg.svd(true_dB, compute_uv=False)
energy = np.cumsum(sv_full ** 2) / np.sum(sv_full ** 2)
show("its change to W1: top 8 singular values", " ".join(f"{s:.2f}" for s in sv_full[:8]))
show("the true change to W1: top 8 singular values", " ".join(f"{s:.2f}" for s in sv_true[:8]))
show("share of its W1 change in the top 4 / 8 directions", f"{energy[3]:.0%} / {energy[7]:.0%}")

# ---------------------------------------------------------------------------
# 3. LoRA
# An adapter on W1 only, the matrix that needs to change (real LoRA picks
# which matrices to adapt, most often the attention projections). A starts
# small and random, B starts at zero, so the adapted network is *exactly* the
# base model at step 0. The scale alpha / r keeps the size of the update
# comparable across ranks.
# ---------------------------------------------------------------------------
ALPHA = 8.0


def make_lora(rank, r):
    return {"W1": [r.normal(0, 1 / np.sqrt(D_IN), (rank, D_IN)), np.zeros((H, rank)), ALPHA / rank]}


def lora_size(rank):
    return rank * (D_IN + H)


print("\n3. LoRA")
probe = make_lora(4, rng)
gap0 = np.abs(outputs(effective(base0, probe), X_test)[1] - outputs(base0, X_test)[1]).max()
show("max output change at step 0 (B starts at zero)", f"{gap0:.1f}")
head = train(base0, XB, YB, ["W2", "b2"])[0]
print(f"    {'method':<22} {'trained':>8} {'share':>7} {'B error removed':>16} {'A error, on':>12} {'A error, off':>13}")
print(f"    {'full fine-tune':<22} {n_params:>8,} {1:>7.1%} {closed(full):>16.1%} {mse(full, YA_test):>12.3f} {'-':>13}")
print(f"    {'head only (W2, b2)':<22} {K * H + K:>8,} {(K * H + K) / n_params:>7.1%} "
      f"{closed(head):>16.1%} {mse(head, YA_test):>12.3f} {'-':>13}")
RANKS = [1, 2, 4, 8, 16, 32]
lora_B, adapters = [], {}
for rank in RANKS:
    _, ad = train(base0, XB, YB, ["W1.A", "W1.B"], lora=make_lora(rank, rng))
    adapters[rank] = ad
    lora_B.append(closed(base0, ad))
    print(f"    {f'LoRA rank {rank}':<22} {lora_size(rank):>8,} {lora_size(rank) / n_params:>7.1%} {lora_B[-1]:>16.1%} "
          f"{mse(base0, YA_test, ad):>12.3f} {mse(base0, YA_test):>13.3f}")

# ---------------------------------------------------------------------------
# 4. Counting what moved
# ---------------------------------------------------------------------------
print("\n4. Counting what moved")
ad = adapters[4]
A, B, s = ad["W1"]
dW_lora = s * B @ A
show("rank of the W1 change: LoRA rank 4 / full fine-tune", f"{np.linalg.matrix_rank(dW_lora)} / {np.linalg.matrix_rank(moved['W1'])}")


def cosine(a, b):
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))


show("cosine with the true change: LoRA 4 / full", f"{cosine(dW_lora, true_dB):.2f} / {cosine(moved['W1'], true_dB):.2f}")
merged = {k: v.copy() for k, v in base0.items()}
merged["W1"] += dW_lora
diff = np.abs(outputs(merged, X_test)[1] - outputs(effective(base0, ad), X_test)[1]).max()
show("merge W1 + s*B@A once: max output difference", f"{diff:.1e} (no extra cost at inference)")
tasks = 10
show(f"storage for {tasks} tasks: full copies (numbers)", f"{tasks * n_params:,}")
show(f"storage for {tasks} tasks: one base + rank-4 adapters", f"{n_params + tasks * lora_size(4):,}")
show("Adam state, 2 numbers per trained weight: full / LoRA 4", f"{2 * n_params:,} / {2 * lora_size(4):,}")
show("one 4096 x 4096 layer: full / rank-8 adapter", f"{4096 * 4096:,} / {8 * (4096 + 4096):,} ({8 * 8192 / 4096 ** 2:.2%})")

full_C = train(base0, XC, YC, ALL)[0]
show("full-rank task C: error removed by full fine-tune", f"{closed(full_C, task='C'):.1%}")
lora_C = []
for rank in RANKS:
    _, adc = train(base0, XC, YC, ["W1.A", "W1.B"], lora=make_lora(rank, rng))
    lora_C.append(closed(base0, adc, task="C"))
show("full-rank task C: LoRA rank 1/2/4/8/16/32", " / ".join(f"{a:.0%}" for a in lora_C))
sv_C = np.linalg.svd(true_dC, compute_uv=False)
eC = np.cumsum(sv_C ** 2) / np.sum(sv_C ** 2)
show("task C: share of the true change in top 4 / 8 / 32", f"{eC[3]:.0%} / {eC[7]:.0%} / {eC[31]:.0%}")

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
idx = np.arange(1, 17)
ax.plot(idx, sv_true[:16], ls=":", marker=".", color="grey", label="task B, the true change")
ax.plot(idx, sv_full[:16], marker="o", label="task B, full fine-tune's change")
ax.plot(idx, np.linalg.svd(dW_lora, compute_uv=False)[:16], marker="^", label="task B, LoRA rank 4's change")
ax.set_xlabel("direction (singular value index)")
ax.set_ylabel("singular value")
ax.set_title("What moved in W1")
ax.legend(fontsize=8)
ax = axes[1]
ax.plot(RANKS, lora_B, marker="o", label="task B (rank-4 change), LoRA")
ax.plot(RANKS, lora_C, marker="s", label="task C (full-rank change), LoRA")
ax.axhline(closed(full), color="tab:blue", ls="--", label="task B, full fine-tune")
ax.axhline(closed(full_C, task="C"), color="tab:orange", ls="--", label="task C, full fine-tune")
ax.set_xscale("log", base=2)
ax.set_xlabel("LoRA rank")
ax.set_ylabel("share of the error removed")
ax.set_title("Adapter rank against the shape of the change")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "lora.png", dpi=120)
print("\nSaved output/lora.png")
