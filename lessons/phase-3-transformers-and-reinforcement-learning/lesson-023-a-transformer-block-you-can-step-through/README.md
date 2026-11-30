# Lesson 023 - A Transformer block you can step through

**Phase 3 - Transformers, efficient training and reinforcement learning** | Week 3, Day 2 | Monday 2026-11-30

> **Goal:** Assemble attention, residual connections, layer norm and a
> feed-forward layer into one working block.

Time: about 75 minutes to read and run, plus the exercises. This is the
lesson where `torch` arrives (CPU is fine): if `python -c "import torch"`
fails in your venv, run `pip install torch` first. Everything up to
section 6 is still NumPy.

---

You now have attention (lesson 021), with heads and positions (lesson
022). On its own it's a clever lookup, not a model. A Transformer is a
**stack of identical blocks**, and each block wraps attention with
three plain-looking pieces: a **layer norm** before each step, a
**feed-forward layer** after attention, and two **residual
connections** that add each step's result back onto its input. In a
picture, for every token:

    x  ->  x + Attention(LayerNorm(x))  ->  x + FeedForward(LayerNorm(x))

That's the whole block. GPT-2, Llama and most models you'll meet use
this "pre-norm" arrangement; the original 2017 Transformer put the
norm after the addition instead ("post-norm"), and we'll compare the
two.

Today we build one block in NumPy and step through it with a seven-word
sentence, printing what every stage does to the numbers. Then we test
the two promises the block has to keep (it doesn't peek at the future,
and it can be stacked deep), and finally we rebuild it from PyTorch
parts and check that both versions give the same answer. Lesson 024
then trains a stack of these blocks.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-3-transformers-and-reinforcement-learning/lesson-023-a-transformer-block-you-can-step-through/lesson.py
```

It takes a few seconds and saves `output/block.png`: the sentence's
numbers at each stage of the block, the four heads' attention weights,
what happens to tokens in deep stacks, and how much gradient reaches
the input.

## 1. One block, one step at a time

The sentence is "van two leaves the market at nine": 7 tokens, each a
random 16-number embedding plus lesson 022's sinusoidal position code.
The block has 4 heads and random weights (nothing is trained today).
`block()` in `lesson.py` is twelve lines; here's what each line does to
the shape and scale of the numbers:

```
  x       shape / mean / std                           -> (7, 16)  / +0.286 / 1.188
  a_in    shape / mean / std                           -> (7, 16)  / +0.000 / 1.000
  a_out   shape / mean / std                           -> (7, 16)  / -0.195 / 0.552
  x1      shape / mean / std                           -> (7, 16)  / +0.091 / 1.337
  f_in    shape / mean / std                           -> (7, 16)  / +0.000 / 1.000
  hidden  shape / mean / std                           -> (7, 64)  / +0.262 / 0.543
  f_out   shape / mean / std                           -> (7, 16)  / +0.011 / 0.572
  x2      shape / mean / std                           -> (7, 16)  / +0.102 / 1.537
  attention weights shape (heads, n, n)                -> (4, 7, 7)
  params: attention / feed-forward / layer norms       -> 1024 / 2128 / 64
  params in one block, and 12 d^2 for comparison       -> 3216 / 3072
```

Read it top to bottom:

- **`a_in`**: layer norm makes every token mean 0, std 1 before
  attention sees it (section 2).
- **`a_out`**: lesson 022's multi-head attention, with the causal
  mask. This is the only step where tokens talk to each other.
- **`x1 = x + a_out`**: the first residual connection. Attention's
  output is *added* to the input, not substituted for it.
- **`f_in`, `hidden`, `f_out`**: a second layer norm, then the
  **feed-forward layer**: widen each token to 4 x 16 = 64 numbers,
  apply GELU (a smooth ReLU), and project back to 16. It works on each
  token *separately*, with the same weights for every token. If
  attention is where tokens gather information, the feed-forward
  layer is where each token thinks about what it gathered.
- **`x2 = x1 + f_out`**: the second residual. Same shape as `x`, which
  is exactly what lets the next block take it as input.

The shape never changes from block to block: (tokens, d) in, (tokens,
d) out. That's why you can stack 3 of them or 96.

The parameter count is worth knowing by heart. Attention has 4 d x d
matrices (4d^2), the feed-forward layer has two d x 4d matrices (8d^2)
plus biases, the two norms a gain and a bias each. So a block is about
**12 d^2**: 3,072 here against an exact 3,216, the difference being
biases and norms. Two thirds of it is the feed-forward layer, not
attention. GPT-2 small (d = 768, 12 blocks) has 12 x 12 x 768^2 = 85
million parameters in its blocks; the rest of its 124 million is the
token embedding table.

## 2. Layer norm: every token gets the same scale

Layer norm works on **one token at a time**: subtract that token's own
mean over its d numbers, divide by its own standard deviation, then
multiply by a learned gain and add a learned bias (1 and 0 at the
start). We make some tokens quiet and some very loud and watch:

```
  token norms before layer norm                        -> [  0.895   4.843  26.262   4.49    5.708 156.819   3.998]
  token norms after layer norm                         -> [4. 4. 4. 4. 4. 4. 4.]
  per-token mean / std after (max |mean|, std range)   -> 2.8e-17, 0.9999-1.0000
  max |LN(x) - LN(30 x)| (scale is thrown away)        -> 1.1e-05
```

- **Every token comes out the same size**, sqrt(d) = 4, whether it
  went in at 0.9 or at 157. Attention scores are dot products, so
  without this a loud token would dominate every softmax (lesson 021,
  section 2).
- **It forgets the overall scale**: x and 30x give the same output (to
  1e-5, the small `eps` that stops a division by zero).
- Unlike batch norm from the first course, it never looks at other
  examples or other tokens, so it behaves the same in training and in
  generation, one token at a time. (Llama uses RMSNorm, the same idea
  without subtracting the mean.)

## 3. The residual stream

The way to think about a Transformer is a **residual stream**: each
token carries a vector down through the stack, and every attention and
feed-forward step reads from it (through a layer norm) and *writes a
correction back into it*. How big are the corrections?

```
  |attention update| / |x|, per token                  -> [0.676 0.576 0.461 0.429 0.369 0.368 0.485]
  |feed-forward update| / |x1|, per token              -> [0.355 0.543 0.465 0.467 0.401 0.37  0.324]
  cosine(x, block output), per token                   -> [0.729 0.71  0.811 0.806 0.901 0.891 0.898]
  max |block(x) - x| with Wo = W2 = 0                  -> 0.0e+00
  hidden units below zero (GELU lets a little through) -> 0.51, smallest -0.170
```

- **Each step nudges, it doesn't replace.** Updates are 0.3 to 0.7 of
  the size of the stream, and after the whole block each token still
  points mostly where it did (cosine 0.71 to 0.90 with its input).
- **A block can do nothing.** Set the two output matrices Wo and W2 to
  zero and the block is exactly the identity. So adding a block can
  never make the model *worse* in principle: in the worst case it
  learns to write nothing. That's the residual trick from ResNets, and
  it's why deep stacks train at all (section 5).
- About half the hidden units come out negative, but only slightly
  (no lower than -0.17): GELU is ReLU with the corner rounded off, so
  small negative inputs still pass a little gradient.

## 4. The causal mask survives the whole block

A language model predicts each token from the ones before it, so no
output may depend on anything later. The mask lives inside attention,
but does the *block* keep the promise, with its norms and feed-forward
layer in the way? Swap word 5 ("market") for a random vector and see
which outputs move:

```
  max change in output, token by token                 -> [0.    0.    0.    0.    2.827 0.279 0.267]
  same, without the mask                               -> [0.426 0.575 0.175 0.427 3.077 0.247 0.267]
```

With the mask, the first four tokens are **exactly** unchanged; only
"market" and the two words after it move. It holds because the only
step that mixes tokens is attention, and layer norm and the
feed-forward layer work on each token alone. Without the mask, every
token changes: the earlier words "saw" the future. Train a model like
that and it learns to cheat by reading the answer, then has nothing to
read when it generates. This test is a good one to keep around: it
catches most masking bugs in a line.

## 5. Why the residuals and the norms: stack 24 blocks

Now stack 24 random blocks and track two things per layer: the mean
cosine similarity between the 7 tokens (1.0 means they've all become
the same vector) and the mean token size. Three versions: attention
and feed-forward with **no residuals or norms**, the original
**post-norm** (x = LN(x + step(x))), and **pre-norm** as above:

```
  mean cosine between tokens, at the input             -> 0.241
  no residual: cosine after 1 / 6 / 24 layers          -> 0.879 / 0.999 / 1.000
  no residual: mean token norm after 1 / 24            -> 2.49 / 2.78e-08
  post-norm: cosine after 1 / 6 / 24 layers            -> 0.268 / 0.883 / 1.000
  post-norm: mean token norm after 1 / 24              -> 4.00 / 4.00e+00
  pre-norm: cosine after 1 / 6 / 24 layers             -> 0.248 / 0.533 / 0.894
  pre-norm: mean token norm after 1 / 24               -> 6.22 / 2.78e+01
```

- **No residuals: the tokens blur into one.** Attention is a weighted
  *average*, and averaging averages makes everything alike: cosine
  0.88 after one layer, 0.999 after six. The signal also shrinks to
  3e-8. Whatever the input sentence was, the output no longer knows.
- **Post-norm keeps the size fixed** (4.00 every layer, the norm sees
  to that) but still blurs, slower: 0.88 at layer 6, 1.000 at 24. In
  practice post-norm models train, but they need a careful learning
  rate warmup and get fragile as they get deep.
- **Pre-norm keeps the tokens distinct** longest (0.89 after 24
  random layers), because the input travels down an untouched path
  and every block only adds to it. The price is that the stream grows
  (6.2 to 27.8), which is why pre-norm models put one **final layer
  norm** after the last block. You'll see it in lesson 024.

The bottom-left panel of the figure shows the three curves.

## 6. The same block, from PyTorch parts

From lesson 024 on, we want PyTorch to work out the gradients. So we
rebuild the block from stock parts, `nn.LayerNorm`,
`nn.MultiheadAttention` and two `nn.Linear` layers, copy our NumPy
weights in, and compare:

```
  max |NumPy block - PyTorch block|                    -> 1.8e-15
  PyTorch parameter count                              -> 3216
  no residual: grad norm at tokens 1 / 4 / 7           -> 1.9e-29 / 1.2e-42 / 1.1e-49
  pre-norm: grad norm at tokens 1 / 4 / 7              -> 7.8e-01 / 5.7e-01 / 3.3e+00
```

- **They agree to 1e-15**, rounding error in double precision, and
  have the same 3,216 parameters. So the short `Block` class is the
  thing you just stepped through. Two details that trip everyone up:
  PyTorch stores a weight as (out, in), so ours are transposed when
  copied, and its attention mask marks what is **not** allowed, the
  opposite of ours.
- **Gradients, through autograd.** Read one number off the last
  token's output after 24 blocks and ask how much gradient flows back
  to each input token. Without residuals: 1e-29 to 1e-49, which is
  zero for any optimiser. Nothing below the top layers could ever
  learn. With pre-norm residuals: around 1, for every token, all the
  way down. That is the real reason the block looks the way it does:
  the residual path is a gradient highway.

## What to remember

- A **Transformer block** = x + Attention(LN(x)), then x + FFN(LN(x)).
  Same shape in and out, so blocks stack.
- **Attention** moves information between tokens; the **feed-forward
  layer** (d -> 4d -> d, GELU) works on each token alone and holds
  about two thirds of the parameters. A block is about **12 d^2**.
- **Layer norm** rescales each token to mean 0, std 1, on its own,
  so no token dominates the softmax.
- **Residuals** make each step a correction to a running stream,
  allow a block to be the identity, and keep gradients alive through
  depth. Without them, deep stacks blur tokens together and gradients
  vanish.
- **Pre-norm** (norm inside the branch) is the modern default; add a
  final norm at the top.
- **Test the mask**: change a later token and check that earlier
  outputs don't move.

## What to do now

1. Run `lesson.py` and look at `output/block.png`.
2. Do the exercises in [`exercises.md`](exercises.md).
3. Then go straight on to lesson 024, where a stack of three of these
   blocks learns to write the depot's radio logs, one character at a
   time.
