# Lesson 026 - Exercises

Three quick checks, two hands-on experiments, and an optional puzzle.
Predict first, then run.

Activate your venv. For the hands-on tasks, copy `lesson.py` somewhere
of your own and edit the copy. From the repo root:

```bash
mkdir -p my_work_026
cp lessons/phase-3-transformers-and-reinforcement-learning/lesson-026-quantisation-distillation-and-why-size-isnt-destiny/lesson.py my_work_026/
cd my_work_026
python lesson.py
```

A full run takes about three minutes. For exercise 5 you can delete
sections 4 and 6 of your copy to save time.

---

## 1. Quantise four numbers by hand

A row of weights is `[0.5, -0.12, 0.03, -0.31]`.

a) Quantise it to 4 bits with one scale for the row. What's the scale,
   what are the integer codes, and what comes back?
b) Which weight lost the most, relative to its size?
c) Now suppose the first weight were 5.0 instead of 0.5. What happens
   to the other three?

<details>
<summary>Check yourself</summary>

a) 4 bits gives levels -7 to 7, so s = 0.5 / 7 = 0.0714. Codes:
round(7.0) = 7, round(-1.68) = -2, round(0.42) = 0, round(-4.34) = -4.
Back: 0.5, -0.143, 0.0, -0.286.

b) 0.03 became 0: it lost all of itself. Small weights suffer most,
which is why so many weights round to zero at low bit widths.

c) s becomes 5.0 / 7 = 0.714, and all three others round to 0. One
outlier destroys the rest of its group. That's why one scale per row
beats one per matrix, and why serious low-bit methods treat outliers
specially.

</details>

## 2. Where does 160 KB come from?

The 8-bit per-matrix teacher is 160 KB, not 617 / 4 = 154 KB.

a) Account for the difference.
b) Why do the per-row versions come out 3-4 KB bigger than the
   per-matrix ones?
c) At 2 bits per row (49 KB), what share of the file is *not*
   quantised weights?

<details>
<summary>Check yourself</summary>

a) 98.8% of the 158,052 parameters are in matrices: about 156,000
bytes at 8 bits, or 152.5 KB. The other 1.2%, about 1,900 biases and
layer-norm parameters, stay at 4 bytes each: 7.4 KB. Total 160 KB.

b) One 2-byte scale per row instead of one per matrix. The matrices
have 1,864 rows between them: about 3.6 KB.

c) The matrix weights are about 156,000 x 2 bits = 38 KB, so the
float32 leftovers and scales (about 11 KB) are over a fifth of the
file. At very low bit widths, the "small" parts stop being small.

</details>

## 3. The temperature in distillation

a) What do the teacher's soft targets become as T goes to infinity?
   And at T = 1?
b) Why multiply the KL term by T^2?
c) The teacher at T = 1 gave 't' a probability of 1.00. What would
   distillation at T = 1 teach the student at that position, compared
   with the real label?

<details>
<summary>Check yourself</summary>

a) As T grows, every distribution flattens to uniform, which teaches
nothing. At T = 1 they're the teacher's real probabilities.

b) Dividing the logits by T shrinks the gradients of the soft loss by
about 1 / T^2. Multiplying by T^2 puts them back on the same scale as
the hard loss, so alpha means the same thing whatever T you pick.

c) Almost exactly what the label teaches. Where the teacher is
certain, soft targets add nothing; they only carry information where
the teacher spreads its probability: the station, the hour, the
count. Raising T makes more of that spread visible.

</details>

## 4. Hands-on: spend the bits where they matter

3-bit per row broke the teacher (loss 0.408). Keep the token and
position embeddings and the head at 8 bits, and quantise everything
else to 3. Add this after section 3:

```python
m = copy.deepcopy(teacher); kb = 0
with torch.no_grad():
    for n, p in matrices(m):
        bits = 8 if n.split(".")[0] in ("tok", "pos", "head") else 3
        p.copy_(quantise(p, bits, True)[0]); kb += p.numel() * bits / 8 + p.shape[0] * 2
    kb += sum(p.numel() * 4 for n, p in m.named_parameters() if p.dim() != 2)
show("3-bit body, 8-bit embeddings and head", f"{kb / 1024:.0f} KB, validation loss {evaluate(m):.3f}")
```

**Predict**: how much bigger than 68 KB, and how much better than
0.408?

<details>
<summary>What you should see</summary>

```
  3-bit body, 8-bit embeddings and head                -> 74 KB, validation loss 0.269
```

6 KB more, and the loss drops from 0.408 to 0.269, about what 4-bit
per matrix gave at 84 KB. The embeddings and head are only 5.6% of
the matrix weights, but every character passes through them, and the
head's errors land directly on the output probabilities. **Mixed
precision**, more bits for the sensitive layers, is the standard
trick in practice: the first and last layers are usually kept at
higher precision.

</details>

## 5. Hands-on: tune the distillation

In section 5 (the 300-line students), try the distilled student with
different settings: add `T=1.0`, then `T=4.0`, then `alpha=1.0` (pure
distillation, no labels at all, with the default T = 2) to the
`train(...)` call for the distilled run.

**Predict**: which one gives the lowest validation loss, and which
the smallest gap between train and validation?

<details>
<summary>What you should see</summary>

```
  T=1.0:        train / validation loss -> 0.219 / 0.252
  T=2.0 (lesson):                       -> 0.235 / 0.252
  T=4.0:                                -> 0.238 / 0.247
  alpha=1.0, T=2.0:                     -> 0.244 / 0.245
```

All four are far better than the 0.387 from the data alone, and they
differ by less than the noise between runs. The pattern is the one to
notice: the more weight on the teacher (higher T, or no labels), the
smaller the gap between train and validation. With no labels at all,
the student can't memorise its 300 lines, because it never sees which
character came next, only the teacher's view of what *could* come
next. With a good teacher and little data, the labels are the part
that overfits.

</details>

## 6. Optional puzzle: below the floor

Section 5's data-only student had a *training* loss of 0.165, below
lesson 024's floor of 0.185.

a) How can it beat a floor that "no model can beat"?
b) Could the distilled student's training loss go below the floor?
c) What single number from the lesson would have warned you, without
   looking at the validation loss?

<details>
<summary>Check yourself</summary>

a) The floor is for lines from the generator, which the model has
never seen. On 300 lines it has seen hundreds of times, it can learn
the station, hour and count of each one: it isn't predicting any
more, it's remembering.

b) Much less easily: with alpha = 0.5, half of its training signal
says "this station is about as likely as any other", which pulls it
away from memorising. In the run it stayed at 0.235.

c) The training loss itself. Any loss below the known floor on
training data is memorisation. You rarely know the floor on real
data, which is why the train/validation gap is the number to watch.

</details>
