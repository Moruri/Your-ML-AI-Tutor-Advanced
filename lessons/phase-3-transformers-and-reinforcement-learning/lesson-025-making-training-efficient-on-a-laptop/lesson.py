"""
Lesson 025 - Making training efficient on a laptop

Lesson 024's tiny language model trained in under half a minute. Make it bigger
and you hit two walls on a CPU: time and memory. This script measures where a
training step spends its time, then works through the standard tools for
getting more model out of the same laptop: bigger batches (and their limits),
gradient accumulation, activation checkpointing, batching that doesn't waste
work on padding, and saving a run so you can stop and resume it exactly.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It saves `output/efficient_training.png` and a small
checkpoint file `output/run.pt` next to this script (both ignored by git). It
takes about two minutes on a laptop CPU. Timings are your machine's own; the
memory numbers and the equal-or-not checks should match exactly.
"""

import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(24)            # same corpus as lesson 024
torch.manual_seed(25)
torch.set_num_threads(4)


def show(label, value):
    print(f"  {label:<52} -> {value}")


# ---------------------------------------------------------------------------
# 0. Lesson 024's corpus and model, unchanged
# ---------------------------------------------------------------------------
STATIONS = ["market", "hospital", "river", "college", "stadium", "harbour",
            "airport", "library", "bakery", "museum", "garden", "temple"]
HOURS = [f"{h}am" for h in range(6, 12)] + ["12pm"] + [f"{h}pm" for h in range(1, 10)]
CAP = 15


def bikes(k):
    return f"{k} bike" if k == 1 else f"{k} bikes"


def log_line(rng):
    s, hr, k = rng.choice(STATIONS), rng.choice(HOURS), int(rng.integers(0, CAP + 1))
    if rng.random() < 0.7:
        tail = "it is full." if k == CAP else f"send {bikes(CAP - k)} to {s}."
        return f"at {hr} {s} had {bikes(k)}, {tail}"
    return f"{s} checked in at {hr} with {bikes(k)}."


lines = sorted({log_line(rng) for _ in range(9000)})
rng.shuffle(lines)
n_val = len(lines) // 10
val_lines, train_lines = lines[:n_val], lines[n_val:]
train_text, val_text = "\n".join(train_lines) + "\n", "\n".join(val_lines) + "\n"
chars = sorted(set(train_text + val_text))
stoi = {c: i for i, c in enumerate(chars)}
V = len(chars)
encode = lambda s: torch.tensor([stoi[c] for c in s])
train_ids, val_ids = encode(train_text), encode(val_text)
CTX = 64


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, bias=False, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))

    def forward(self, x, future):
        a = self.ln1(x)
        x = x + self.attn(a, a, a, attn_mask=future, need_weights=False)[0]
        return x + self.ffn(self.ln2(x))


class TinyLM(nn.Module):
    """Lesson 024's model, with two switches: its size, and whether each block
    is run under activation checkpointing (section 3)."""

    def __init__(self, d=64, h=4, layers=3, ckpt=False):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(CTX, d)
        self.blocks = nn.ModuleList([Block(d, h) for _ in range(layers)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, V)
        self.ckpt = ckpt

    def forward(self, idx):
        n = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(n))
        future = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)
        for b in self.blocks:
            x = checkpoint(b, x, future, use_reentrant=False) if self.ckpt else b(x, future)
        return self.head(self.ln(x))


def windows(ids, size, g=None):
    start = torch.randint(0, len(ids) - CTX - 1, (size,), generator=g)
    x = torch.stack([ids[s:s + CTX] for s in start])
    y = torch.stack([ids[s + 1:s + CTX + 1] for s in start])
    return x, y


def lm_loss(model, x, y):
    return F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))


@torch.no_grad()
def evaluate(model, ids=val_ids, n_batches=20, size=64):
    g = torch.Generator().manual_seed(0)
    model.eval()
    out = float(np.mean([lm_loss(model, *windows(ids, size, g)).item() for _ in range(n_batches)]))
    model.train()
    return out


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------------------
# 1. Where does a training step spend its time?
# ---------------------------------------------------------------------------
print("\n1. Where the time goes")
model = TinyLM()
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
show("model (lesson 024's)", f"{n_params(model):,} parameters")


def timed_steps(model, opt, batch, n=12, warm=3):
    """Average seconds for forward, backward and optimiser over n steps."""
    parts = np.zeros(3)
    for i in range(n + warm):
        x, y = windows(train_ids, batch)
        t0 = time.perf_counter()
        loss = lm_loss(model, x, y)
        t1 = time.perf_counter()
        opt.zero_grad(); loss.backward()
        t2 = time.perf_counter()
        opt.step()
        t3 = time.perf_counter()
        if i >= warm:
            parts += [t1 - t0, t2 - t1, t3 - t2]
    return parts / n


f, b, o = timed_steps(model, opt, 32)
total = f + b + o
show("batch 32: forward / backward / optimiser", f"{f*1e3:.1f} / {b*1e3:.1f} / {o*1e3:.1f} ms")
show("share of the step: forward / backward / optimiser", f"{f/total:.0%} / {b/total:.0%} / {o/total:.0%}")
throughput = {}
for bs in [1, 4, 16, 64, 256]:
    t = timed_steps(model, opt, bs, n=8).sum()
    throughput[bs] = bs * CTX / t
    show(f"batch {bs:>3}: time per step / characters per second", f"{t*1e3:6.1f} ms / {throughput[bs]:>8,.0f}")
for threads in [1, 4]:
    torch.set_num_threads(threads)
    t = timed_steps(model, opt, 64, n=8).sum()
    show(f"batch 64 on {threads} thread(s): time per step", f"{t*1e3:.1f} ms")
torch.set_num_threads(4)

# ---------------------------------------------------------------------------
# 2. Gradient accumulation: a big batch, a bit at a time
# ---------------------------------------------------------------------------
print("\n2. Gradient accumulation")
PARAM_PTRS = set()


def activation_bytes(model, x, y):
    """Bytes autograd keeps alive between forward and backward: every tensor
    saved for the backward pass, counted once per storage, parameters excluded."""
    params = {p.untyped_storage().data_ptr() for p in model.parameters()}
    seen = {}

    def pack(t):
        s = t.untyped_storage()
        if s.data_ptr() not in params:
            seen[s.data_ptr()] = s.nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = lm_loss(model, x, y)
    loss.backward()
    model.zero_grad()
    return sum(seen.values())


def grads(model):
    return torch.cat([p.grad.flatten() for p in model.parameters()])


g = torch.Generator().manual_seed(1)
x64, y64 = windows(train_ids, 64, g)
model.zero_grad()
lm_loss(model, x64, y64).backward()
big = grads(model).clone()
for divide, name in [(True, "8 micro-batches of 8, each loss / 8"), (False, "same, forgetting the / 8")]:
    k = 8
    model.zero_grad()
    for i in range(k):
        part = lm_loss(model, x64[i::k], y64[i::k])
        (part / k if divide else part).backward()
    acc = grads(model)
    show(name, f"max |difference| {(acc - big).abs().max():.1e}, norm ratio {acc.norm() / big.norm():.2f}")
model.zero_grad()
mem = {bs: activation_bytes(model, x64[:bs], y64[:bs]) for bs in [8, 16, 64]}
for bs, m in mem.items():
    show(f"activation memory, batch {bs}", f"{m / 2**20:.1f} MB")
show("per window (it scales linearly)", f"{mem[64] / 64 / 2**10:.0f} KB")


def train(model, steps, micro, accum, lr, seed, log_every=0):
    """AdamW with warmup and cosine decay, gradient clipping, and `accum`
    micro-batches of `micro` windows per optimiser step."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warm = max(1, steps // 15)
    for step in range(steps):
        for grp in opt.param_groups:
            grp["lr"] = lr * min(1, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * step / steps))
        opt.zero_grad()
        for _ in range(accum):
            (lm_loss(model, *windows(train_ids, micro)) / accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return evaluate(model)


# same characters seen, same compute: 1,600 steps of 16, or 400 steps of 4 x 16
print("  -- same 102,400 windows seen, three ways --")
runs = {}
for label, steps, accum, lr in [("batch 16, 1600 steps, lr 3e-3", 1600, 1, 3e-3),
                                ("4 x 16 accumulated, 400 steps, lr 3e-3", 400, 4, 3e-3),
                                ("4 x 16 accumulated, 400 steps, lr 6e-3", 400, 4, 6e-3)]:
    t0 = time.time()
    torch.manual_seed(2)
    m = TinyLM()
    runs[label] = train(m, steps, 16, accum, lr, seed=3)
    show(label, f"validation {runs[label]:.3f}  ({time.time() - t0:.0f} s)")

# ---------------------------------------------------------------------------
# 3. Activation checkpointing: trade compute for memory
# ---------------------------------------------------------------------------
print("\n3. Activation checkpointing")
torch.manual_seed(4)
plain = TinyLM()
ckpt = TinyLM(ckpt=True)
ckpt.load_state_dict(plain.state_dict())
mem_plain = activation_bytes(plain, x64, y64)
mem_ckpt = activation_bytes(ckpt, x64, y64)
# checkpoint keeps each block's input alive (it needs it to recompute)
block_inputs = 3 * 64 * CTX * 64 * 4
show("activation memory, batch 64: plain", f"{mem_plain / 2**20:.1f} MB")
show("checkpointed: saved + block inputs kept", f"{mem_ckpt / 2**20:.1f} + {block_inputs / 2**20:.1f} = {(mem_ckpt + block_inputs) / 2**20:.1f} MB")
lm_loss(plain, x64, y64).backward()
lm_loss(ckpt, x64, y64).backward()
show("gradients: max |plain - checkpointed|", f"{(grads(plain) - grads(ckpt)).abs().max():.1e}")
for m, name in [(plain, "plain"), (ckpt, "checkpointed")]:
    o = torch.optim.AdamW(m.parameters(), lr=1e-3)
    show(f"time per step, batch 64: {name}", f"{timed_steps(m, o, 64, n=10).sum()*1e3:.1f} ms")

# ---------------------------------------------------------------------------
# 4. Careful batching: don't pay for padding
# ---------------------------------------------------------------------------
print("\n4. Padding, bucketing and packing")
lens = np.array([len(l) + 1 for l in train_lines])        # +1 for the newline
show("line lengths: shortest / median / longest", f"{lens.min()} / {int(np.median(lens))} / {lens.max()} characters")


def padding_waste(order, batch=32):
    """Share of the batch that is padding when each batch is padded to its longest line."""
    real = padded = 0
    for i in range(0, len(order), batch):
        b = lens[order[i:i + batch]]
        real += b.sum(); padded += len(b) * b.max()
    return 1 - real / padded


shuffled = np.random.default_rng(0).permutation(len(lens))
show("random batches of 32, padded", f"{padding_waste(shuffled):.1%} of the work is padding")
show("bucketed: sort by length, then batch", f"{padding_waste(np.argsort(lens, kind='stable')):.1%}")
# the trap: one long line in the data
lens_long = lens.copy(); lens_long[shuffled[5]] = 400
lens, keep = lens_long, lens
show("random batches, one 400-character line in the data", f"{padding_waste(shuffled):.1%}")
show("same, but padded to the dataset's longest line", f"{1 - keep.sum() / (len(keep) * 400):.1%}")
lens = keep
show("packed into 64-character windows (lesson 024)", "0.0% (every position is a real character)")
# padding is not just wasted time: if you forget to mask it, it's trained on
PAD = V
x_pad = torch.full((2, 8), PAD); x_pad[0, :5] = encode("at 9a")
y_pad = torch.full((2, 8), -100); y_pad[0, :5] = encode("t 9am")
show("pad targets set to -100: positions scored", f"{(y_pad != -100).sum().item()} of {y_pad.numel()} positions scored")

# ---------------------------------------------------------------------------
# 5. Save, stop, resume: and get exactly the same run
# ---------------------------------------------------------------------------
print("\n5. Saving and resuming a run")
STEPS = 300


def run_segment(model, opt, start, stop, total=2 * STEPS):
    out = []
    for step in range(start, stop):
        for grp in opt.param_groups:
            grp["lr"] = 3e-3 * min(1, (step + 1) / 20) * 0.5 * (1 + math.cos(math.pi * step / total))
        loss = lm_loss(model, *windows(train_ids, 32))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        out.append(loss.item())
    return out


def fresh(seed=5):
    torch.manual_seed(seed)
    m = TinyLM()
    return m, torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)


m, o = fresh()
torch.manual_seed(6)
first = run_segment(m, o, 0, STEPS)
torch.save({"model": m.state_dict(), "opt": o.state_dict(), "step": STEPS,
            "torch_rng": torch.get_rng_state()}, OUT / "run.pt")
straight = run_segment(m, o, STEPS, 2 * STEPS)
show("checkpoint file: model + optimiser + step + RNG", f"{(OUT / 'run.pt').stat().st_size / 2**20:.2f} MB (model alone {n_params(m) * 4 / 2**20:.2f} MB)")

state = torch.load(OUT / "run.pt")
m2, o2 = fresh(seed=99)                      # different start, to prove the load works
m2.load_state_dict(state["model"]); o2.load_state_dict(state["opt"])
torch.set_rng_state(state["torch_rng"])
resumed = run_segment(m2, o2, state["step"], 2 * STEPS)
show("uninterrupted vs resumed: max loss difference", f"{np.abs(np.array(straight) - resumed).max():.1e}")

m3, o3 = fresh(seed=99)
m3.load_state_dict(state["model"])           # forgot the optimiser and the RNG
torch.manual_seed(7)
lazy = run_segment(m3, o3, state["step"], 2 * STEPS)
show("first 10 steps: model only (fresh AdamW) vs exact", f"{np.mean(lazy[:10]):.3f} vs {np.mean(straight[:10]):.3f}")
show("validation: uninterrupted / resumed / model only", f"{evaluate(m):.3f} / {evaluate(m2):.3f} / {evaluate(m3):.3f}")

# ---------------------------------------------------------------------------
# 6. A memory budget for a bigger model
# ---------------------------------------------------------------------------
print("\n6. Budgeting a model five times the size")
torch.manual_seed(8)
bigm = TinyLM(d=128, h=4, layers=4)
bigc = TinyLM(d=128, h=4, layers=4, ckpt=True)
P = n_params(bigm)
show("parameters", f"{P:,} ({P / n_params(model):.1f}x lesson 024's)")
show("weights + gradients + AdamW's two moments", f"{4 * P * 4 / 2**20:.1f} MB (fixed, whatever the batch)")
budget = {}
for name, mdl, bs in [("batch 64, plain", bigm, 64), ("micro-batch 16, plain", bigm, 16),
                      ("micro-batch 16, checkpointed", bigc, 16)]:
    a = activation_bytes(mdl, x64[:bs], y64[:bs])
    if mdl.ckpt:
        a += 4 * bs * CTX * 128 * 4
    budget[name] = a
    show(f"activations: {name}", f"{a / 2**20:.1f} MB")
t0 = time.time()
torch.manual_seed(9)
bigc = TinyLM(d=128, h=4, layers=4, ckpt=True)
vl = train(bigc, 300, 16, 4, 2e-3, seed=10)
show("bigger model, 300 steps of 4 x 16, checkpointed", f"validation {vl:.3f} ({time.time() - t0:.0f} s)")
t0 = time.time()
torch.manual_seed(9)
vs = train(TinyLM(), 300, 16, 4, 2e-3, seed=10)
show("lesson 024's size, same 300 steps of 4 x 16", f"validation {vs:.3f} ({time.time() - t0:.0f} s)")

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
bs = list(throughput)
ax[0].plot(bs, [throughput[b] for b in bs], "o-")
ax[0].set_xscale("log", base=2); ax[0].set_xlabel("batch size (windows of 64)")
ax[0].set_ylabel("characters per second"); ax[0].set_title("1. Bigger batches, until the CPU is full")
ax[1].bar(["batch 8", "batch 16", "batch 64"], [mem[b] / 2**20 for b in [8, 16, 64]], color="C1")
ax[1].bar(["64, checkpointed"], [(mem_ckpt + block_inputs) / 2**20], color="C2")
ax[1].set_ylabel("MB kept for the backward pass"); ax[1].set_title("2-3. Activation memory")
ax[2].plot(straight, label="uninterrupted", lw=2)
ax[2].plot(resumed, "--", label="resumed from file")
ax[2].plot(lazy, alpha=0.6, label="model only, fresh optimiser")
ax[2].set_xlabel(f"step after the checkpoint at {STEPS}"); ax[2].set_ylabel("training loss")
ax[2].set_ylim(0.2, 0.6); ax[2].legend(); ax[2].set_title("5. Resuming exactly")
fig.tight_layout()
fig.savefig(OUT / "efficient_training.png", dpi=110)
print(f"\nSaved {OUT.relative_to(HERE)}/efficient_training.png")
