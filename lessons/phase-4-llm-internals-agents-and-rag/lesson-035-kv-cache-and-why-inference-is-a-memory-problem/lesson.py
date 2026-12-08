"""
Lesson 035 - KV cache and why inference is a memory problem

Lesson 034's decoding loop asked the model for one distribution per step.
For a Transformer, the obvious way to do that recomputes attention over the
whole prefix every time. Today we stop doing that, and then find out what
the fix costs us.

  1. The wasteful loop: a tiny two-layer Transformer (random weights, numpy)
     generating with and without a key-value cache. Same tokens, same logits,
     very different amounts of work.
  2. Prefill versus decode: why reading a prompt is fast and writing an
     answer one token at a time is slow, and a quick measurement of your own
     machine's memory bandwidth.
  3. How big the cache gets: the formula, our tiny model, and a 7B-class
     model shape at different context lengths and batch sizes.
  4. Shrinking the cache: grouped-query attention, an int8 cache, and a
     sliding window, each checked against the exact answer.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It saves `output/kv_cache.png` next to this script
(ignored by git). It needs only numpy and matplotlib, downloads nothing, and
takes about fifteen seconds on a laptop CPU.
"""

import time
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
# A tiny decoder-only Transformer, the lesson 023 block in numpy.
# Pre-norm, causal multi-head attention, a GELU MLP, sinusoidal positions
# added to the embeddings. Random weights: we care about the arithmetic,
# not the text, so nothing here is trained.
# ---------------------------------------------------------------------------
VOCAB, D, HEADS, LAYERS, MAXLEN = 96, 64, 4, 2, 512
HD = D // HEADS
FLOPS = [0]  # multiply-adds, counted in every matmul below


def mm(a, b):
    FLOPS[0] += a.size // a.shape[-1] * a.shape[-1] * b.shape[-1]
    return a @ b


rng = np.random.default_rng(35)
W = {
    "emb": rng.normal(0, 1.0, (VOCAB, D)),
    "out": rng.normal(0, 1 / np.sqrt(D), (D, VOCAB)),
}
for l in range(LAYERS):
    for name, shape in [("q", (D, D)), ("k", (D, D)), ("v", (D, D)), ("o", (D, D)),
                        ("up", (D, 4 * D)), ("down", (4 * D, D))]:
        W[f"{name}{l}"] = rng.normal(0, 1 / np.sqrt(shape[0]), shape)
pos = np.arange(MAXLEN)[:, None]
freq = 1 / 10000 ** (np.arange(0, D, 2) / D)
PE = np.zeros((MAXLEN, D))
PE[:, 0::2], PE[:, 1::2] = np.sin(pos * freq), np.cos(pos * freq)


def norm(x):
    return (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)


def gelu(x):
    return 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))


def split(x):  # (t, D) -> (heads, t, hd)
    return x.reshape(x.shape[0], HEADS, HD).transpose(1, 0, 2)


def attend(q, k, v, causal_offset):
    """q: (h, tq, hd); k, v: (h, tk, hd). Query i sits at position offset + i."""
    s = mm(q, k.transpose(0, 2, 1)) / np.sqrt(HD)
    tq, tk = q.shape[1], k.shape[1]
    mask = np.arange(tk)[None, :] > (causal_offset + np.arange(tq))[:, None]
    s = np.where(mask, -1e30, s)
    s = np.exp(s - s.max(-1, keepdims=True))
    s /= s.sum(-1, keepdims=True)
    return mm(s, v)


def forward(ids, start=0, cache=None):
    """Run tokens `ids` sitting at positions start.. start+len-1.
    With cache=None, attend only within ids (the no-cache way: pass the whole
    sequence every time). With a cache (a list of [K, V] per layer), append
    this call's keys and values and attend over everything stored so far."""
    x = W["emb"][ids] + PE[start:start + len(ids)]
    for l in range(LAYERS):
        h = norm(x)
        q, k, v = split(mm(h, W[f"q{l}"])), split(mm(h, W[f"k{l}"])), split(mm(h, W[f"v{l}"]))
        if cache is not None:
            K, V = cache[l]
            k = np.concatenate([K, k], axis=1) if K is not None else k
            v = np.concatenate([V, v], axis=1) if V is not None else v
            cache[l] = [k, v]
        a = attend(q, k, v, causal_offset=k.shape[1] - len(ids))
        x = x + mm(a.transpose(1, 0, 2).reshape(len(ids), D), W[f"o{l}"])
        x = x + mm(gelu(mm(norm(x), W[f"up{l}"])), W[f"down{l}"])
    return mm(norm(x), W["out"])


def new_cache():
    return [[None, None] for _ in range(LAYERS)]


# ---------------------------------------------------------------------------
# 1. The wasteful loop
# ---------------------------------------------------------------------------
print("1. The wasteful loop")
PROMPT = list(rng.integers(0, VOCAB, 16))
NEW = 240


def generate_naive(prompt, n):
    ids, logs, per_step = list(prompt), [], []
    for _ in range(n):
        f0, t0 = FLOPS[0], time.perf_counter()
        z = forward(np.array(ids))[-1]
        per_step.append((time.perf_counter() - t0, FLOPS[0] - f0))
        logs.append(z)
        ids.append(int(np.argmax(z)))
    return ids, np.array(logs), per_step


def generate_cached(prompt, n):
    cache, logs, per_step = new_cache(), [], []
    f0, t0 = FLOPS[0], time.perf_counter()
    z = forward(np.array(prompt), 0, cache)[-1]   # prefill: the whole prompt at once
    prefill = (time.perf_counter() - t0, FLOPS[0] - f0)
    ids = list(prompt)
    for step in range(n):
        logs.append(z)
        ids.append(int(np.argmax(z)))
        if step == n - 1:
            break
        f0, t0 = FLOPS[0], time.perf_counter()
        z = forward(np.array([ids[-1]]), len(ids) - 1, cache)[-1]  # decode: one token
        per_step.append((time.perf_counter() - t0, FLOPS[0] - f0))
    return ids, np.array(logs), per_step, prefill, cache


forward(np.array(PROMPT))  # warm up numpy once so the first timing is fair
FLOPS[0] = 0
t0 = time.perf_counter()
ids_a, log_a, naive_steps = generate_naive(PROMPT, NEW)
t_naive = time.perf_counter() - t0
f_naive = sum(s[1] for s in naive_steps)
t0 = time.perf_counter()
ids_b, log_b, cached_steps, prefill, cache = generate_cached(PROMPT, NEW)
t_cached = time.perf_counter() - t0
f_cached = prefill[1] + sum(s[1] for s in cached_steps)
show(f"generate {NEW} tokens after a {len(PROMPT)}-token prompt", "greedy, both ways")
show("same tokens?", ids_a == ids_b)
show("largest logit difference", f"{np.abs(log_a - log_b).max():.1e}")
show("multiply-adds: no cache / cache", f"{f_naive / 1e6:,.1f} M / {f_cached / 1e6:,.1f} M ({f_naive / f_cached:.0f}x)")
show("wall time: no cache / cache", f"{t_naive:.2f} s / {t_cached:.2f} s ({t_naive / t_cached:.0f}x)")
show("multiply-adds for step 1 / step 240, no cache", f"{naive_steps[0][1] / 1e3:,.0f} k / {naive_steps[-1][1] / 1e3:,.0f} k")
show("multiply-adds for step 2 / step 240, cache", f"{cached_steps[0][1] / 1e3:,.0f} k / {cached_steps[-1][1] / 1e3:,.0f} k")
show("what the cache holds now (layers, K/V, heads, tokens, hd)",
     f"{LAYERS} x 2 x {cache[0][0].shape} = {sum(K.size + V.size for K, V in cache):,} numbers")

# ---------------------------------------------------------------------------
# 2. Prefill versus decode
# ---------------------------------------------------------------------------
print("\n2. Prefill versus decode")
long_prompt = np.array(rng.integers(0, VOCAB, 256))
reps = 5
t0 = time.perf_counter()
for _ in range(reps):
    forward(long_prompt, 0, new_cache())
t_pre = (time.perf_counter() - t0) / reps
t0 = time.perf_counter()
c = new_cache()
for i, tok in enumerate(long_prompt):
    forward(np.array([tok]), i, c)
t_dec = time.perf_counter() - t0
show("256 tokens as one prefill pass", f"{t_pre * 1e3:.1f} ms ({t_pre / 256 * 1e6:.0f} us per token)")
show("256 tokens one at a time with the cache", f"{t_dec * 1e3:.1f} ms ({t_dec / 256 * 1e6:.0f} us per token)")
show("same work, decode slower by", f"{t_dec / t_pre:.0f}x")

# Bandwidth: one weight matrix, multiplied by 1 vector or by a batch of them.
Big = rng.standard_normal((8192, 8192), dtype=np.float32)  # 256 MiB: too big for CPU caches
xb = rng.standard_normal((64, 8192), dtype=np.float32)
nbytes = Big.nbytes
print(f"  an 8192 x 8192 float32 weight matrix ({nbytes / 2**20:.0f} MiB), times a batch of B vectors:")
timing = {}
for B in [1, 8, 64]:
    x = xb[:B]
    runs = []
    for _ in range(11):
        t0 = time.perf_counter()
        x @ Big
        runs.append(time.perf_counter() - t0)
    best = float(np.median(runs[1:]))  # skip the warm-up run; the median ignores hiccups
    timing[B] = best
    print(f"    B = {B:<3} {best * 1e3:7.2f} ms in total   {best / B * 1e3:6.3f} ms per vector")
bw = nbytes / timing[1] / 1e9
show("B = 64 costs, compared with B = 1", f"{timing[64] / timing[1]:.1f}x the time for 64x the work")
show("this machine's weight-streaming rate (B = 1)", f"{bw:.1f} GB/s")
for label, gb in [("7B parameters in fp16 (14 GB)", 14.0), ("7B parameters in 4-bit (3.5 GB)", 3.5)]:
    show(f"ceiling for {label}", f"{bw / gb:.1f} tokens/s at batch 1")

# ---------------------------------------------------------------------------
# 3. How big the cache gets
# ---------------------------------------------------------------------------
print("\n3. How big the cache gets")


def kv_bytes(layers, kv_heads, head_dim, tokens, batch=1, bytes_per=2):
    return 2 * layers * kv_heads * head_dim * tokens * batch * bytes_per


GiB = 2 ** 30
show("our tiny model, per token (float64)", f"{kv_bytes(LAYERS, HEADS, HD, 1, bytes_per=8):,} bytes")
show("7B-class shape (32 layers, 32 heads x 128), fp16, per token", f"{kv_bytes(32, 32, 128, 1) / 2**20:.2f} MiB")
weights_gib = 7e9 * 2 / GiB
print(f"  7B-class shape, fp16 cache in GiB (the weights themselves are {weights_gib:.1f} GiB):")
print(f"    {'context':>8}" + "".join(f"{'batch ' + str(b):>11}" for b in [1, 8, 32]))
for T in [2048, 8192, 32768, 131072]:
    print(f"    {T:>8}" + "".join(f"{kv_bytes(32, 32, 128, T, b) / GiB:11.1f}" for b in [1, 8, 32]))
T_eq = weights_gib * GiB / kv_bytes(32, 32, 128, 1)
show("tokens in flight where the cache outweighs the model", f"{T_eq:,.0f} (e.g. batch 8 at {T_eq / 8:,.0f})")

# ---------------------------------------------------------------------------
# 4. Shrinking the cache
# ---------------------------------------------------------------------------
print("\n4. Shrinking the cache")
for kvh, name in [(32, "multi-head (32 KV heads)"), (8, "grouped-query (8 KV heads)"), (1, "multi-query (1 KV head)")]:
    show(f"{name}, 8192 tokens, batch 8", f"{kv_bytes(32, kvh, 128, 8192, 8) / GiB:.1f} GiB")


# int8 cache: store K and V as int8 with one scale per (head, token) row.
def q8(x):
    s = np.abs(x).max(-1, keepdims=True) / 127 + 1e-12
    return np.round(x / s).astype(np.int8), s


def generate_with(prompt, n, store):
    """Cached greedy decoding where `store(K, V)` decides what the cache keeps."""
    cache, logs, ids = new_cache(), [], list(prompt)
    z = forward(np.array(prompt), 0, cache)[-1]
    for step in range(n):
        logs.append(z)
        ids.append(int(np.argmax(z)))
        cache = [store(K, V) for K, V in cache]
        # a window can drop old tokens, so track the true position separately
        z = forward_at(np.array([ids[-1]]), len(ids) - 1, cache)[-1]
    return ids, np.array(logs)


def forward_at(ids, position, cache):
    """forward() for one token whose position may exceed what the cache holds."""
    x = W["emb"][ids] + PE[position:position + 1]
    for l in range(LAYERS):
        h = norm(x)
        q, k, v = split(mm(h, W[f"q{l}"])), split(mm(h, W[f"k{l}"])), split(mm(h, W[f"v{l}"]))
        K, V = cache[l]
        k, v = np.concatenate([K, k], 1), np.concatenate([V, v], 1)
        cache[l] = [k, v]
        a = attend(q, k, v, causal_offset=k.shape[1] - 1)
        x = x + mm(a.transpose(1, 0, 2).reshape(1, D), W[f"o{l}"])
        x = x + mm(gelu(mm(norm(x), W[f"up{l}"])), W[f"down{l}"])
    return mm(norm(x), W["out"])


def int8_store(K, V):
    (kq, ks), (vq, vs) = q8(K), q8(V)
    return [kq * ks, vq * vs]   # what the model reads back after a round trip through int8


def window_store(w):
    return lambda K, V: [K[:, -w:], V[:, -w:]]


exact_ids, exact_logs = generate_with(PROMPT, NEW, lambda K, V: [K, V])
show("exact cache (check: matches section 1)", exact_ids == ids_b)
for name, store in [("int8 cache", int8_store), ("window of 128 tokens", window_store(128)),
                    ("window of 32 tokens", window_store(32)), ("window of 8 tokens", window_store(8))]:
    ids_s, logs_s = generate_with(PROMPT, NEW, store)
    same = sum(a == b for a, b in zip(ids_s[len(PROMPT):], exact_ids[len(PROMPT):]))
    first = next((i for i, (a, b) in enumerate(zip(ids_s[len(PROMPT):], exact_ids[len(PROMPT):])) if a != b), None)
    err = np.abs(logs_s - exact_logs).max(1)
    print(f"    {name:<22} tokens matching exact {same:>3}/{NEW}   first difference at step "
          f"{'none' if first is None else first + 1:>4}   largest logit error (first 20 steps) {err[:20].max():.3f}")

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axes[0]
ax.plot(np.arange(1, NEW + 1), [s[1] / 1e3 for s in naive_steps], label="no cache")
ax.plot(np.arange(2, NEW + 1), [s[1] / 1e3 for s in cached_steps], label="KV cache")
ax.set_xlabel("generation step")
ax.set_ylabel("thousand multiply-adds")
ax.set_title("Work per generated token")
ax.legend()
ax = axes[1]
Bs = sorted(timing)
ax.bar([str(b) for b in Bs], [timing[b] / b * 1e3 for b in Bs])
ax.set_xlabel("batch size B")
ax.set_ylabel("ms per vector for x @ W (8192 x 8192)")
ax.set_title("Batching shares each weight fetch")
ax = axes[2]
Ts = np.array([1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072])
for kvh, name in [(32, "32 KV heads"), (8, "8 KV heads (GQA)"), (1, "1 KV head (MQA)")]:
    ax.plot(Ts, kv_bytes(32, kvh, 128, Ts) / GiB, marker="o", label=name)
ax.axhline(weights_gib, color="grey", ls=":", label="7B weights, fp16")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xlabel("context length (tokens), batch 1")
ax.set_ylabel("KV cache, GiB")
ax.set_title("Cache size for a 7B-class shape")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "kv_cache.png", dpi=120)
print("\nSaved output/kv_cache.png")
