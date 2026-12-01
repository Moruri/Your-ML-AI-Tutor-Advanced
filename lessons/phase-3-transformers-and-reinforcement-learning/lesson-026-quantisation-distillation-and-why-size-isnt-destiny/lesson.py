"""
Lesson 026 - Quantisation, distillation and why size isn't destiny

Lesson 024's tiny language model stores every weight as a 32-bit float. Do it
need that? Does it even need that many weights? This script trains the model
(the teacher), then shrinks it two ways and measures what survives:

- quantisation: store each weight in 8, 4, 3 or 2 bits instead of 32;
- distillation: train a much smaller student to copy the teacher's
  probabilities instead of the raw data.

"What survives" is measured twice: validation loss, and the rule checks from
lesson 024 (spelling, agreement, arithmetic, copying) on sampled text.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It saves `output/shrinking.png` next to this script
(ignored by git). It takes about three minutes on a laptop CPU.
"""

import copy
import warnings
import math
import re
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(24)            # same corpus as lessons 024-025
torch.manual_seed(26)
torch.set_num_threads(4)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*quantize_per_tensor.*")


def show(label, value):
    print(f"  {label:<52} -> {value}")


# ---------------------------------------------------------------------------
# 0. Lesson 024's corpus, model and rule checks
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
join = lambda ls: "\n".join(ls) + "\n"
chars = sorted(set(join(lines)))
stoi = {c: i for i, c in enumerate(chars)}
V = len(chars)
encode = lambda s: torch.tensor([stoi[c] for c in s])
decode = lambda ids: "".join(chars[i] for i in ids)
train_ids, val_ids = encode(join(train_lines)), encode(join(val_lines))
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
    def __init__(self, d=64, h=4, layers=3):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(CTX, d)
        self.blocks = nn.ModuleList([Block(d, h) for _ in range(layers)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, V)

    def forward(self, idx):
        n = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(n))
        future = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)
        for b in self.blocks:
            x = b(x, future)
        return self.head(self.ln(x))


def windows(ids, size, g=None):
    start = torch.randint(0, len(ids) - CTX - 1, (size,), generator=g)
    return (torch.stack([ids[s:s + CTX] for s in start]),
            torch.stack([ids[s + 1:s + CTX + 1] for s in start]))


@torch.no_grad()
def evaluate(model, ids=val_ids, n_batches=20, size=64):
    g = torch.Generator().manual_seed(0)
    model.eval()
    out = []
    for _ in range(n_batches):
        x, y = windows(ids, size, g)
        out.append(F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1)).item())
    return float(np.mean(out))


NUM = r"(\d+) (bikes?)"
SEND = re.compile(rf"^at ({'|'.join(HOURS)}) ([a-z]+) had {NUM}, (?:send {NUM} to ([a-z]+)|it is full)\.$")
CHECK = re.compile(rf"^([a-z]+) checked in at ({'|'.join(HOURS)}) with {NUM}\.$")
agree = lambda k, w: (int(k) == 1) == (w == "bike")


def judge(line):
    """(well formed, agreement, arithmetic, copy); None = doesn't apply."""
    m = SEND.match(line)
    if m:
        hr, s, k, w, k2, w2, s2 = m.groups()
        known = s in STATIONS and int(k) <= CAP
        if k2 is None:
            return known, agree(k, w), int(k) == CAP, None
        return known and s2 in STATIONS, agree(k, w) and agree(k2, w2), int(k) + int(k2) == CAP, s == s2
    m = CHECK.match(line)
    if m:
        s, hr, k, w = m.groups()
        return s in STATIONS and int(k) <= CAP, agree(k, w), None, None
    return False, None, None, None


@torch.no_grad()
def rule_scores(model, n_streams=32, n_chars=500, seed=7):
    """Sample 32 streams in parallel at temperature 1, split into lines, and
    grade every complete line. Returns shares: well formed, arithmetic, copy."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    idx = torch.full((n_streams, 1), stoi["\n"])
    for _ in range(n_chars):
        p = F.softmax(model(idx[:, -CTX:])[:, -1], -1)
        idx = torch.cat([idx, torch.multinomial(p, 1, generator=g)], 1)
    samples = [l for row in idx.tolist() for l in decode(row).split("\n")[1:-1]]
    res = [judge(l) for l in samples]
    frac = lambda j: float(np.mean([r[j] for r in res if r[0] and r[j] is not None]))
    return float(np.mean([r[0] for r in res])), frac(2), frac(3), len(samples)


def train(model, steps=1500, batch=32, lr=3e-3, teacher=None, T=2.0, alpha=0.5, data=train_ids, seed=0):
    """Lesson 024's loop. With a teacher, the loss mixes the usual cross-entropy
    on the real next character with the KL divergence from the teacher's
    softened probabilities (Hinton et al.'s recipe): alpha * T^2 * KL + (1 - alpha) * CE."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    for step in range(steps):
        for grp in opt.param_groups:
            grp["lr"] = lr * min(1, (step + 1) / 100) * 0.5 * (1 + math.cos(math.pi * step / steps))
        x, y = windows(data, batch)
        logits = model(x).reshape(-1, V)
        loss = F.cross_entropy(logits, y.reshape(-1))
        if teacher is not None:
            with torch.no_grad():
                soft = F.softmax(teacher(x).reshape(-1, V) / T, -1)
            kl = F.kl_div(F.log_softmax(logits / T, -1), soft, reduction="batchmean")
            loss = alpha * T * T * kl + (1 - alpha) * loss
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model.eval()


n_params = lambda m: sum(p.numel() for p in m.parameters())
table = {}                                           # name -> (KB, val loss, rules)


def record(name, model, kb):
    vl = evaluate(model)
    ok, ar, cp, n = rule_scores(model)
    table[name] = (kb, vl, ok, ar, cp)
    show(name, f"{kb:6.0f} KB | loss {vl:.3f} | well formed {ok:.1%} | arithmetic {ar:.1%} | copy {cp:.1%}")


# ---------------------------------------------------------------------------
# 1. The teacher
# ---------------------------------------------------------------------------
print("\n1. The teacher: lesson 024's model, trained the same way")
t0 = time.time()
torch.manual_seed(24)
teacher = train(TinyLM(), seed=24)
show("parameters / size at 32 bits", f"{n_params(teacher):,} / {n_params(teacher) * 4 / 1024:.0f} KB")
show("training time", f"{time.time() - t0:.0f} s")
record("teacher, float32", teacher, n_params(teacher) * 4 / 1024)

# ---------------------------------------------------------------------------
# 2. Quantising one weight matrix by hand
# ---------------------------------------------------------------------------
print("\n2. Quantising one matrix by hand")
W = teacher.blocks[1].ffn[0].weight.detach()          # 256 x 64
show("matrix / values", f"blocks[1].ffn[0].weight {tuple(W.shape)} / {W.numel():,}")
show("range / std / share within 3 std", f"{W.min():.3f} to {W.max():.3f} / {W.std():.3f} / {(W.abs() < 3 * W.std()).float().mean():.1%}")


def quantise(w, bits, per_row):
    """Symmetric round-to-nearest. Each row (or the whole matrix) gets one scale
    s = max|w| / (2^(bits-1) - 1); store round(w / s) as a small integer.
    Returns the de-quantised weights and the integer codes."""
    levels = 2 ** (bits - 1) - 1
    m = w.abs().amax(dim=1, keepdim=True) if per_row else w.abs().max()
    s = m.clamp_min(1e-12) / levels
    q = torch.clamp(torch.round(w / s), -levels, levels)
    return q * s, q


w8, q8 = quantise(W, 8, per_row=False)
i = int(W.flatten().abs().argmin() + 7)
show("one weight: float / int8 code / back to float", f"{W.flatten()[i]:.5f} / {int(q8.flatten()[i])} / {w8.flatten()[i]:.5f}")
for bits in [8, 4, 3, 2]:
    for per_row in [False, True]:
        wq, q = quantise(W, bits, per_row)
        err = (wq - W).norm() / W.norm()
        zero = (q == 0).float().mean()
        show(f"{bits}-bit, {'one scale per row' if per_row else 'one scale per matrix'}",
             f"relative error {err:.1%}, {zero:.0%} of weights rounded to 0")

# ---------------------------------------------------------------------------
# 3. Quantising the whole model
# ---------------------------------------------------------------------------
print("\n3. Post-training quantisation of the whole model (weights only)")


def matrices(model):
    """Every 2-D weight: embeddings, attention projections, feed-forward, head.
    Biases and layer-norm parameters (a few %) stay in float32."""
    return [(n, p) for n, p in model.named_parameters() if p.dim() == 2]


def quantised_copy(model, bits, per_row):
    m = copy.deepcopy(model)
    kb = 0.0
    with torch.no_grad():
        for n, p in matrices(m):
            p.copy_(quantise(p, bits, per_row)[0])
            kb += p.numel() * bits / 8 + (p.shape[0] if per_row else 1) * 2   # float16 scales
        kb += sum(p.numel() * 4 for n, p in m.named_parameters() if p.dim() != 2)
    return m, kb / 1024


share = sum(p.numel() for _, p in matrices(teacher)) / n_params(teacher)
show("share of parameters in 2-D matrices", f"{share:.1%}")
sweep = {}
for per_row in [False, True]:
    for bits in [8, 6, 4, 3, 2]:
        m, kb = quantised_copy(teacher, bits, per_row)
        sweep[(per_row, bits)] = (kb, evaluate(m))
        show(f"{bits}-bit, {'per row' if per_row else 'per matrix'}", f"{kb:4.0f} KB, validation loss {sweep[(per_row, bits)][1]:.3f}")
for bits in [8, 4]:
    m, kb = quantised_copy(teacher, bits, True)
    record(f"teacher, {bits}-bit per row", m, kb)

# the real thing: PyTorch's int8 kernels for the feed-forward and head layers
try:
    from torch.ao.quantization import quantize_dynamic
    int8 = quantize_dynamic(copy.deepcopy(teacher), {nn.Linear}, dtype=torch.qint8)
    x, _ = windows(val_ids, 64, torch.Generator().manual_seed(1))
    with torch.no_grad():
        for mdl in (teacher, int8):
            mdl(x)
        t = []
        for mdl in (teacher, int8):
            t0 = time.perf_counter()
            for _ in range(20):
                mdl(x)
            t.append((time.perf_counter() - t0) / 20)
    show("torch int8 kernels (Linear layers): loss", f"{evaluate(int8):.3f}")
    show("forward pass, batch 64: float32 / int8", f"{t[0]*1e3:.1f} / {t[1]*1e3:.1f} ms")
except Exception as e:                      # not every build ships the int8 kernels
    show("torch int8 kernels", f"not available here ({type(e).__name__})")

# ---------------------------------------------------------------------------
# 4. Distillation: a student a fifth of the size
# ---------------------------------------------------------------------------
print("\n4. Distillation")
make_student = lambda: TinyLM(d=32, h=4, layers=2)
show("student: layers / width / parameters", f"2 / 32 / {n_params(make_student()):,} ({n_params(make_student()) / n_params(teacher):.0%} of the teacher)")
with torch.no_grad():
    x, y = windows(val_ids, 1, torch.Generator().manual_seed(3))
    p = F.softmax(teacher(x)[0, -1], -1)
    for T in [1.0, 2.0]:
        pT = F.softmax(teacher(x)[0, -1] / T, -1)
        top = torch.topk(pT, 3)
        show(f"teacher's next-char probabilities at T={T}",
             ", ".join(f"{decode([int(i)])!r} {v:.2f}" for v, i in zip(top.values, top.indices)))
sk = n_params(make_student()) * 4 / 1024
students = {}
for short, name, steps, lr, tch in [
        ("short budget", "student, short budget (1500 steps, lr 3e-3)", 1500, 3e-3, None),
        ("from the data", "student from the data (3000 steps, lr 1e-2)", 3000, 1e-2, None),
        ("distilled", "student distilled (3000 steps, lr 1e-2)", 3000, 1e-2, teacher)]:
    t0 = time.time()
    torch.manual_seed(5)
    students[name] = train(make_student(), steps=steps, lr=lr, teacher=tch, seed=6)
    show(f"training time: {short}", f"{time.time() - t0:.0f} s")
for name, s in students.items():
    record(name, s, sk)

# ---------------------------------------------------------------------------
# 5. When distillation pays: little data
# ---------------------------------------------------------------------------
print("\n5. Only 300 training lines")
few = encode(join(train_lines[:300]))
show("characters in 300 lines", f"{len(few):,} (the teacher saw {len(train_ids):,})")
for how, tch in [("from the data", None), ("distilled", teacher)]:
    torch.manual_seed(5)
    s = train(make_student(), steps=3000, lr=1e-2, teacher=tch, data=few, seed=6)
    show(f"300 lines, {how}: train / validation loss", f"{evaluate(s, few):.3f} / {evaluate(s):.3f}")
    record(f"student {how}, 300 lines", s, sk)

# ---------------------------------------------------------------------------
# 6. Both at once
# ---------------------------------------------------------------------------
print("\n6. Small and quantised")
best = students["student from the data (3000 steps, lr 1e-2)"]
for bits in [8, 4]:
    m, kb = quantised_copy(best, bits, True)
    record(f"student, {bits}-bit per row", m, kb)
show("teacher float32 -> student 8-bit", f"{table['teacher, float32'][0] / table['student, 8-bit per row'][0]:.0f}x smaller, loss {table['teacher, float32'][1]:.3f} -> {table['student, 8-bit per row'][1]:.3f}")
show("floor from lesson 024 (no model can beat it)", "0.185")

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
for per_row, c in [(False, "C0"), (True, "C1")]:
    bits = [8, 6, 4, 3, 2]
    ax[0].plot(bits, [sweep[(per_row, b)][1] for b in bits], "o-", color=c,
               label="one scale per row" if per_row else "one scale per matrix")
ax[0].axhline(table["teacher, float32"][1], ls="--", color="k", label="float32 teacher")
ax[0].set_yscale("log"); ax[0].invert_xaxis()
ax[0].set_xlabel("bits per weight"); ax[0].set_ylabel("validation loss (log scale)")
ax[0].legend(); ax[0].set_title("3. Quantising the teacher")
for name, (kb, vl, ok, ar, cp) in table.items():
    ax[1].scatter(kb, vl, s=50)
    ax[1].annotate(name, (kb, vl), fontsize=7, xytext=(4, 3), textcoords="offset points")
ax[1].set_xscale("log"); ax[1].set_xlabel("size (KB, log scale)"); ax[1].set_ylabel("validation loss")
ax[1].set_title("4-6. Size against quality")
fig.tight_layout()
fig.savefig(OUT / "shrinking.png", dpi=110)
print(f"\nSaved {OUT.relative_to(HERE)}/shrinking.png")
