# Lesson 023 - Exercises

Three quick checks, two hands-on experiments, and an optional puzzle.
Predict first, then run.

Activate your venv. For the hands-on tasks, copy `lesson.py` somewhere
of your own and edit the copy. From the repo root:

```bash
mkdir -p my_work_023
cp lessons/phase-3-transformers-and-reinforcement-learning/lesson-023-a-transformer-block-you-can-step-through/lesson.py my_work_023/
cd my_work_023
python lesson.py
```

---

## 1. Count a real block

GPT-2 small has d = 768, 12 heads and 12 blocks, with the usual 4x
feed-forward layer.

a) Using 12 d^2, roughly how many parameters are in one block? In all
   twelve?
b) How many of one block's parameters are in the feed-forward layer?
c) Does the number of heads change any of this?

<details>
<summary>Check yourself</summary>

a) 12 x 768^2 = 7.08 million per block, 85 million for twelve. (The
exact figure is a little higher because of biases and norms: 3,216
against 3,072 in the lesson's small block.)

b) Two thirds: 8 d^2 = 4.7 million, against 4 d^2 = 2.4 million for
attention. When people say a model "stores facts in its MLPs", this
is the part they mean, and it's most of the weight.

c) No. Lesson 022: more heads means narrower heads, same four d x d
matrices.

</details>

## 2. Why sqrt(d)?

Section 2 shows every token leaving layer norm with length exactly 4
when d = 16.

a) Explain why. (Hint: what is the mean of the squares of a vector
   with mean 0 and standard deviation 1?)
b) What would the length be for d = 768?
c) After training, the gain g is no longer all ones. Is the output
   still the same length for every token?

<details>
<summary>Check yourself</summary>

a) With mean 0 and std 1, the average of the squared entries is the
variance, 1. So the sum of the d squares is d and the length is
sqrt(d) = 4.

b) sqrt(768) = 27.7.

c) Not exactly: each dimension is scaled by its own g_i, and the bias
shifts it. But the gain is shared by all tokens, so the norm still
puts every token on the same footing; it just learns which
dimensions should be loud.

</details>

## 3. Where could the future leak in?

Section 4 shows the block keeps the causal promise because only
attention mixes tokens.

a) Someone replaces layer norm with a norm that averages over the
   *sequence* (each dimension normalised across the 7 tokens). Does
   the mask still hold?
b) Someone forgets the mask in block 2 of a 3-block model, but not in
   blocks 1 and 3. Which outputs can now depend on the future?
c) Why does a model trained with a leak look *better* in training
   than one without?

<details>
<summary>Check yourself</summary>

a) No. Token 1's output now depends on the mean and variance of all
7 tokens, including later ones. With such a norm in section 4,
the first four entries are no longer 0. It's the same reason batch norm
is awkward in a language model.

b) All of them except possibly the last token. Block 2 lets every
token read every other, and blocks 3 and above carry that forward.
One missing mask anywhere is enough.

c) It can read the answer: the token it's supposed to predict is
sitting in its input. Training loss falls towards zero, then
generation is gibberish, because at generation time the future isn't
there to copy. A suspiciously low training loss in a language model
is the first sign of a leak.

</details>

## 4. Hands-on: post-norm gradients

Section 6 compares gradients for no residuals and pre-norm. Add the
post-norm version (x = LN1(x + attn(x)), then x = LN2(x + ffn(x)),
using the block's own `ln1` and `ln2`) to the loop.

**Predict**: will gradients at the input be closer to the no-residual
case or the pre-norm case?

<details>
<summary>What you should see</summary>

The same probe and seed give:

```
  no residual: grad norm at tokens 1 / 4 / 7           -> 1.9e-29 / 1.2e-42 / 1.1e-49
  post-norm: grad norm at tokens 1 / 4 / 7             -> 2.0e+00 / 3.3e-01 / 9.3e-01
  pre-norm: grad norm at tokens 1 / 4 / 7              -> 7.8e-01 / 5.7e-01 / 3.3e+00
```

Close to pre-norm. The residual path is what saves the gradients, and
post-norm has one too. At this size and at initialisation, post-norm
is fine. Its trouble appears in training big, deep models: the
gradient sizes differ a lot from layer to layer, so a learning rate
that suits one layer is too big for another, hence the long warmups
in the 2017 paper. Pre-norm keeps every block's gradient on the same
clean path and is less fussy.

One trap if you try this yourself: don't read the output with
`z[0, -1].sum()`. After a layer norm with bias 0, a token's entries
always sum to 0, so the gradient is exactly zero for a dull reason.
That's why the lesson reads the output along a random direction,
`probe`.

</details>

## 5. Hands-on: residuals without layer norm

In section 5, make `layer_norm` return its input unchanged (just for
the deep-stack experiment), and rerun.

**Predict**: what happens to the pre-norm stack's token norm after 24
layers? And to the cosine?

<details>
<summary>What you should see</summary>

```
  pre-norm: cosine after 1 / 6 / 24 layers             -> 0.277 / 0.676 / 0.999
  pre-norm: mean token norm after 1 / 24               -> 7.00 / 3.93e+05
```

(Post-norm becomes the same model once the norms are gone, so its
numbers match.) The stream grows from 7 to 393,000, and the tokens
blur together almost as badly as without residuals. Each block adds
an update proportional to its input, so the sizes compound, and once
one direction is huge, every attention softmax is saturated by it.
Residuals keep gradients alive; norms keep the scale sane. A block
needs both.

</details>

## 6. Optional puzzle: why averaging blurs

Without residuals, attention-only stacks send every token to the same
vector. Ignore the value and output matrices (set them to the
identity) and the feed-forward layer.

a) Each output token is a weighted average of the input tokens, with
   positive weights that add to 1. Show that the spread of the outputs
   (say, the largest distance between any two) can't be bigger than
   the spread of the inputs.
b) If every weight is at least some small epsilon > 0, show the
   spread shrinks by a fixed factor each layer.
c) What does the residual connection change about this argument?

<details>
<summary>Check yourself</summary>

a) Every output is a convex combination of the inputs, so it lies
inside their convex hull. All outputs are inside the hull, so no two
of them can be further apart than the furthest two inputs.

b) With every weight at least epsilon, each output is at least
epsilon of every input, so any two outputs share at least
n x epsilon of the same mixture. A standard argument (the same one
behind Markov chains converging) shows the spread shrinks by a
factor of at most (1 - n epsilon) per layer, so it decays
geometrically, like the 0.88, 0.999, 1.000 in section 5. (Under a
causal mask the first token attends only to itself, and the others
still collapse towards it.)

c) The output is now x + average, not just the average. The original
x is kept, so tokens can only be pulled together partially, and a
block can learn to write almost nothing. The argument no longer
applies, and the measured cosine stays at 0.89 after 24 layers.

</details>
