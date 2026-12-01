# Lesson 025 - Exercises

Three quick checks, two hands-on experiments, and an optional puzzle.
Predict first, then run.

Activate your venv. For the hands-on tasks, copy `lesson.py` somewhere
of your own and edit the copy. From the repo root:

```bash
mkdir -p my_work_025
cp lessons/phase-3-transformers-and-reinforcement-learning/lesson-025-making-training-efficient-on-a-laptop/lesson.py my_work_025/
cd my_work_025
python lesson.py
```

Each full run takes about two minutes. Timings will differ on your
machine; losses should be close to the ones below.

---

## 1. Memory on the back of an envelope

Section 6 says weights, gradients and AdamW's two moments cost 16
bytes per parameter.

a) Where do the four copies come from, and why 4 bytes each?
b) How much memory would that be for a 7-billion-parameter model,
   before a single activation?
c) Which of the four could you avoid if you only wanted to *use* the
   model, not train it?

<details>
<summary>Check yourself</summary>

a) The weights themselves, one gradient per weight, and AdamW's two
running averages (of the gradient and of its square) per weight.
Each is a float32, 4 bytes.

b) 7e9 x 16 bytes = 112 GB. That's why nobody fine-tunes every weight
of a 7B model on a laptop, and why phase 4 will use methods that
train only a small number of extra weights.

c) All but the weights: inference needs no gradients and no
optimiser. 7e9 x 4 bytes = 28 GB in float32, and lesson 026 shows how
to cut that further with fewer bits per weight.

</details>

## 2. Is accumulation always exact?

Section 2 found the accumulated gradient equal to the big batch's, to
5.6e-09.

a) Our model uses layer norm. Would it still be exact with **batch
   norm**, which normalises each feature using the mean and variance
   over the batch?
b) What about **dropout**?
c) What if the micro-batches had different numbers of real (unpadded)
   tokens and you divided each loss by the number of micro-batches?

<details>
<summary>Check yourself</summary>

a) No. Batch norm's statistics come from the batch, so 8 windows give
different means and variances from 64. Layer norm works within each
token, so it doesn't care how the batch is split. This is one reason
Transformers use layer norm.

b) The gradient is exact for whatever masks were drawn, but the masks
themselves are random, so you'd compare equal only with the same
random seeds in the same order.

c) Then it isn't the mean over all tokens any more: tokens in short
micro-batches count for more. To be exact, sum each micro-batch's
loss and divide by the total number of real tokens in the whole
accumulated batch.

</details>

## 3. Longer context

The activation memory was 817 KB per 64-character window.

a) If you doubled the context to 128 characters, would the memory per
   window double?
b) Which saved tensors grow faster than the rest, and why?
c) Which section's tool helps most if context is the problem?

<details>
<summary>Check yourself</summary>

a) More than double. Most activations are one vector per position, so
they double; but the attention scores and weights are one number per
*pair* of positions, per head, per layer, so they quadruple.

b) The n x n attention tensors (the scores, the softmax output, the
mask). At long context they dominate everything else.

c) Checkpointing: it drops everything inside each block, n x n
tensors included, and keeps only one n x d input per block. (Real
systems also use attention kernels that never store the full n x n
matrix at all.)

</details>

## 4. Hands-on: the bigger model, the plain way

In section 6, replace the training of `bigc` with a plain model and
one big batch:

```python
bigc = TinyLM(d=128, h=4, layers=4)                # no ckpt=True
vl = train(bigc, 300, 64, 1, 2e-3, seed=10)        # batch 64, no accumulation
```

**Predict**: better, worse, or the same validation loss as the
checkpointed 4 x 16 run (0.281)? Faster or slower?

<details>
<summary>What you should see</summary>

```
  bigger model, 300 steps of 4 x 16, checkpointed      -> validation 0.281 (30 s)
```

(that's the line you edited, now with the plain model). Exactly the
same loss, 0.281. Accumulation gives the same gradient as the big
batch, and checkpointing gives the same gradient as not
checkpointing, so as long as the same windows are drawn the two runs
are the same run. They are here: one draw of 64 random starts uses the
random number generator exactly like four draws of 16. The time
should be a little lower per step without checkpointing; how much
depends on your machine. The lesson: these tools change memory and
time, never the maths. If switching them on changes your loss by more
than float rounding, you have a bug.

</details>

## 5. Hands-on: forget the division

In `train`, change

```python
(lm_loss(model, *windows(train_ids, micro)) / accum).backward()
```

to drop the `/ accum`. Look at the line
`4 x 16 accumulated, 400 steps, lr 3e-3`.

**Predict**: the gradient is now 4x too big. Does training blow up?

<details>
<summary>What you should see</summary>

```
  4 x 16 accumulated, 400 steps, lr 3e-3               -> validation 0.285
```

Against 0.292 done correctly: no explosion, barely a difference. AdamW
divides each gradient by the running size of that same gradient, so
multiplying every gradient by 4 cancels out. That's why this bug
survives in real code. The small difference comes from **gradient
clipping**: with gradients 4x bigger, the norm-1.0 clip kicks in on
more steps, which changes the run slightly (it's not a better recipe,
just a different one). With plain SGD there is no such cancelling: the
bug is a 4x larger learning rate, and it can easily diverge. Divide
anyway, so your gradient norms, clipping thresholds and learning rates
mean what you think they mean.

</details>

## 6. Optional puzzle: what can break a bit-for-bit resume?

Section 5 resumed with a maximum loss difference of exactly 0.

a) Name three things in a bigger project that the checkpoint would
   also need to save to keep that.
b) The resume ran on the same machine with the same thread count. Why
   might the same file, resumed on a machine with 8 threads, give
   slightly different losses?
c) Is "slightly different" a problem?

<details>
<summary>Check yourself</summary>

a) Any of: the data loader's position and shuffle order, NumPy's and
Python's random states (if they pick data or augmentations), the
learning-rate scheduler object, a gradient scaler for mixed
precision, and the exact code and library versions.

b) Floating-point addition isn't associative: (a + b) + c can differ
from a + (b + c) in the last bit. Different thread counts split sums
differently, so tiny differences appear and then grow over steps.

c) Usually not for the result: the run is statistically the same. It
is a problem for debugging, when you want to replay exactly the step
where something went wrong. That's when you pin threads and seeds.

</details>
