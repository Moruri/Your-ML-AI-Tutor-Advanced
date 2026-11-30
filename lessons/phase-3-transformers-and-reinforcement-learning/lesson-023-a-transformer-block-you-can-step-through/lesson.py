"""
Lesson 023 - A Transformer block you can step through

Lessons 021 and 022 built attention and gave it heads and positions. Today we
put it inside the unit that every Transformer is a stack of: the block.

    x -> x + Attention(LayerNorm(x)) -> x + FeedForward(LayerNorm(x))

We build it in NumPy one piece at a time and print what each piece does to the
numbers: layer norm, the residual stream, the feed-forward layer, and the
causal mask surviving the whole block. Then we stack blocks to see why the
residuals and norms are there at all, and finally rebuild the same block out
of PyTorch parts, copy our weights in, and check that both agree. From lesson
024 on, PyTorch does the gradients for us.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It saves one figure, `output/block.png`, next to
this script (ignored by git), and runs in well under a minute on a laptop.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(23)
torch.manual_seed(23)


def show(label, value):
    print(f"  {label:<52} -> {value}")


def softmax(s, axis=-1):
    s = s - s.max(axis=axis, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=axis, keepdims=True)


def attention(Q, K, V, mask=None):
    """Lesson 021's scaled dot-product attention, batched over leading axes."""
    S = Q @ np.swapaxes(K, -1, -2) / np.sqrt(Q.shape[-1])
    if mask is not None:
        S = np.where(mask, S, -np.inf)
    A = softmax(S)
    return A @ V, A


def multi_head(X, Wq, Wk, Wv, Wo, h, mask=None):
    """Lesson 022's multi-head attention: split d into h heads, attend, glue, mix."""
    n, d = X.shape
    split = lambda Z: Z.reshape(n, h, d // h).transpose(1, 0, 2)
    O, A = attention(split(X @ Wq), split(X @ Wk), split(X @ Wv), mask)
    return O.transpose(1, 0, 2).reshape(n, d) @ Wo, A


def layer_norm(x, g, b, eps=1e-5):
    """Per token: subtract its own mean, divide by its own std, then scale and shift."""
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return g * (x - mu) / np.sqrt(var + eps) + b


def gelu(x):
    """The smooth ReLU most Transformers use (tanh form, as in GPT-2)."""
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


def make_block(d, rng, scale=1.0):
    """All the weights of one block. The feed-forward layer is 4x wider than d."""
    w = lambda a, b_: rng.normal(0, scale / np.sqrt(a), (a, b_))
    return dict(
        g1=np.ones(d), b1=np.zeros(d),
        Wq=w(d, d), Wk=w(d, d), Wv=w(d, d), Wo=w(d, d),
        g2=np.ones(d), b2=np.zeros(d),
        W1=w(d, 4 * d), c1=np.zeros(4 * d), W2=w(4 * d, d), c2=np.zeros(d),
    )


def block(x, p, h, mask, trace=None):
    """One pre-norm Transformer block. If trace is a dict, every step is kept."""
    a_in = layer_norm(x, p["g1"], p["b1"])
    a_out, A = multi_head(a_in, p["Wq"], p["Wk"], p["Wv"], p["Wo"], h, mask)
    x1 = x + a_out                                   # residual 1
    f_in = layer_norm(x1, p["g2"], p["b2"])
    hidden = gelu(f_in @ p["W1"] + p["c1"])
    f_out = hidden @ p["W2"] + p["c2"]
    x2 = x1 + f_out                                  # residual 2
    if trace is not None:
        trace.update(x=x, a_in=a_in, a_out=a_out, A=A, x1=x1, f_in=f_in,
                     hidden=hidden, f_out=f_out, x2=x2)
    return x2


# ---------------------------------------------------------------------------
# 1. One block, one step at a time
# ---------------------------------------------------------------------------
print("\n1. Stepping through one block")
words = "van two leaves the market at nine".split()
n, d, h = len(words), 16, 4
emb = {w: rng.normal(0, 1, d) for w in words}
pos = np.stack([np.sin(np.arange(n) / 100 ** (i / d)) if i % 2 == 0 else
                np.cos(np.arange(n) / 100 ** ((i - 1) / d)) for i in range(d)], 1)
X = np.stack([emb[w] for w in words]) + pos
causal = np.tril(np.ones((n, n), dtype=bool))
P = make_block(d, rng)
T = {}
Y = block(X, P, h, causal, T)
for name in ["x", "a_in", "a_out", "x1", "f_in", "hidden", "f_out", "x2"]:
    v = T[name]
    show(f"{name:<7} shape / mean / std", f"{str(v.shape):<8} / {v.mean():+.3f} / {v.std():.3f}")
show("attention weights shape (heads, n, n)", T["A"].shape)
n_attn = 4 * d * d
n_ffn = d * 4 * d + 4 * d + 4 * d * d + d
n_ln = 4 * d
show("params: attention / feed-forward / layer norms", f"{n_attn} / {n_ffn} / {n_ln}")
show("params in one block, and 12 d^2 for comparison", f"{n_attn + n_ffn + n_ln} / {12 * d * d}")

# ---------------------------------------------------------------------------
# 2. Layer norm: every token gets the same scale
# ---------------------------------------------------------------------------
print("\n2. Layer norm")
raw = X * np.array([[0.2], [1], [5], [1], [1], [30], [1]])     # some tokens loud, some quiet
normed = layer_norm(raw, np.ones(d), np.zeros(d))
show("token norms before layer norm", np.linalg.norm(raw, axis=1))
show("token norms after layer norm", np.linalg.norm(normed, axis=1))
show("per-token mean / std after (max |mean|, std range)",
     f"{np.abs(normed.mean(1)).max():.1e}, {normed.std(1).min():.4f}-{normed.std(1).max():.4f}")
show("max |LN(x) - LN(30 x)| (scale is thrown away)", f"{np.abs(layer_norm(X, 1, 0) - layer_norm(30 * X, 1, 0)).max():.1e}")

# ---------------------------------------------------------------------------
# 3. The residual stream
# ---------------------------------------------------------------------------
print("\n3. The residual stream")
show("|attention update| / |x|, per token", np.linalg.norm(T["a_out"], axis=1) / np.linalg.norm(T["x"], axis=1))
show("|feed-forward update| / |x1|, per token", np.linalg.norm(T["f_out"], axis=1) / np.linalg.norm(T["x1"], axis=1))
show("cosine(x, block output), per token",
     np.sum(T["x"] * T["x2"], 1) / np.linalg.norm(T["x"], axis=1) / np.linalg.norm(T["x2"], axis=1))
Pz = dict(P, Wo=np.zeros((d, d)), W2=np.zeros((4 * d, d)))
show("max |block(x) - x| with Wo = W2 = 0", f"{np.abs(block(X, Pz, h, causal) - X).max():.1e}")
show("hidden units below zero (GELU lets a little through)", f"{(T['hidden'] < 0).mean():.2f}, smallest {T['hidden'].min():.3f}")

# ---------------------------------------------------------------------------
# 4. The causal mask survives the whole block
# ---------------------------------------------------------------------------
print("\n4. Does the future leak?")
X2 = X.copy()
X2[4] = rng.normal(0, 1, d) + pos[4]                  # swap 'market' for a random word
diff = np.abs(block(X2, P, h, causal) - Y).max(1)
show("max change in output, token by token", diff)
diff_nomask = np.abs(block(X2, P, h, None) - block(X, P, h, None)).max(1)
show("same, without the mask", diff_nomask)

# ---------------------------------------------------------------------------
# 5. Why the residuals and the norms: stack 24 blocks
# ---------------------------------------------------------------------------
print("\n5. Deep stacks: what residuals and layer norm are for")


def stack(x, blocks, kind):
    """Run x through a stack; return the mean pairwise cosine of tokens and the
    mean token norm after every layer. kind: 'pre-norm', 'post-norm', 'no residual'."""
    cos, norm = [], []
    for p in blocks:
        if kind == "pre-norm":
            x = block(x, p, h, causal)
        else:
            a, _ = multi_head(x, p["Wq"], p["Wk"], p["Wv"], p["Wo"], h, causal)
            if kind == "post-norm":
                x = layer_norm(x + a, p["g1"], p["b1"])
                x = layer_norm(x + gelu(x @ p["W1"] + p["c1"]) @ p["W2"] + p["c2"], p["g2"], p["b2"])
            else:
                x = gelu(a @ p["W1"] + p["c1"]) @ p["W2"] + p["c2"]
        u = x / np.linalg.norm(x, axis=1, keepdims=True)
        C = u @ u.T
        cos.append(C[np.triu_indices(n, 1)].mean())
        norm.append(np.linalg.norm(x, axis=1).mean())
    return np.array(cos), np.array(norm)


blocks = [make_block(d, rng) for _ in range(24)]
u0 = X / np.linalg.norm(X, axis=1, keepdims=True)
show("mean cosine between tokens, at the input", f"{(u0 @ u0.T)[np.triu_indices(n, 1)].mean():.3f}")
deep = {}
for kind in ["no residual", "post-norm", "pre-norm"]:
    cos, norm = stack(X, blocks, kind)
    deep[kind] = (cos, norm)
    show(f"{kind}: cosine after 1 / 6 / 24 layers", f"{cos[0]:.3f} / {cos[5]:.3f} / {cos[23]:.3f}")
    show(f"{kind}: mean token norm after 1 / 24", f"{norm[0]:.2f} / {norm[23]:.2e}")

# ---------------------------------------------------------------------------
# 6. The same block, from PyTorch parts
# ---------------------------------------------------------------------------
print("\n6. The same block in PyTorch")


class Block(nn.Module):
    """Pre-norm block from stock PyTorch parts. Lesson 024 trains a stack of these."""

    def __init__(self, d, h):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, bias=False, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))

    def forward(self, x, future):
        a = self.ln1(x)
        x = x + self.attn(a, a, a, attn_mask=future, need_weights=False)[0]
        return x + self.ffn(self.ln2(x))


tb = Block(d, h).double()
t = lambda a: torch.tensor(a)
with torch.no_grad():                      # PyTorch stores weights as (out, in): transpose
    tb.attn.in_proj_weight.copy_(t(np.concatenate([P["Wq"].T, P["Wk"].T, P["Wv"].T])))
    tb.attn.out_proj.weight.copy_(t(P["Wo"].T))
    tb.ffn[0].weight.copy_(t(P["W1"].T)); tb.ffn[0].bias.copy_(t(P["c1"]))
    tb.ffn[2].weight.copy_(t(P["W2"].T)); tb.ffn[2].bias.copy_(t(P["c2"]))
future = t(~causal)                        # PyTorch's mask marks what is NOT allowed
y_torch = tb(t(X)[None], future)[0].detach().numpy()
show("max |NumPy block - PyTorch block|", f"{np.abs(y_torch - Y).max():.1e}")
show("PyTorch parameter count", sum(p.numel() for p in tb.parameters()))

# autograd: how much gradient reaches the input of a 24-block stack?
grads = {}
probe = t(rng.normal(size=d))               # a fixed direction to read the output along
for kind in ["no residual", "pre-norm"]:
    torch.manual_seed(0)
    layers = [Block(d, h).double() for _ in range(24)]
    x_in = t(X)[None].clone().requires_grad_(True)
    z = x_in
    for L in layers:
        if kind == "pre-norm":
            z = L(z, future)
        else:
            z = L.ffn(L.attn(z, z, z, attn_mask=future, need_weights=False)[0])
    (z[0, -1] @ probe).backward()            # one number read from the last token, as a loss would
    grads[kind] = x_in.grad[0].norm(dim=1).numpy()
    show(f"{kind}: grad norm at tokens 1 / 4 / 7",
         " / ".join(f"{v:.1e}" for v in grads[kind][[0, 3, -1]]))

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(11, 8))
steps = ["x", "a_in", "x1", "f_in", "x2"]
ax[0, 0].imshow(np.concatenate([T[s] for s in steps], 1), aspect="auto", cmap="RdBu", vmin=-3, vmax=3)
ax[0, 0].set_xticks([d * i + d / 2 for i in range(len(steps))], steps)
ax[0, 0].set_yticks(range(n), words)
ax[0, 0].set_title("1. One block: x, LN, +attn, LN, +ffn")
img = np.concatenate([T["A"][i] for i in range(h)], 1)
ax[0, 1].imshow(img, cmap="Blues", vmin=0, vmax=1)
ax[0, 1].set_yticks(range(n), words)
ax[0, 1].set_title("1. Attention weights, four heads (causal)")
for kind, (cos, _) in deep.items():
    ax[1, 0].plot(np.arange(1, 25), cos, label=kind)
ax[1, 0].set_xlabel("layer"); ax[1, 0].set_ylabel("mean cosine between tokens")
ax[1, 0].set_title("5. Without residuals, tokens blur together"); ax[1, 0].legend()
for kind, g in grads.items():
    ax[1, 1].semilogy(range(n), g, "o-", label=kind)
ax[1, 1].set_xticks(range(n), words, rotation=30)
ax[1, 1].set_ylabel("gradient norm at the input")
ax[1, 1].set_title("6. Gradient reaching the input, 24 blocks"); ax[1, 1].legend()
fig.tight_layout()
fig.savefig(OUT / "block.png", dpi=110)
print(f"\nSaved {OUT.relative_to(HERE)}/block.png")
