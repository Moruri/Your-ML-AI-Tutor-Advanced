# Lesson 038 - Exercises

Three quick checks, two hands-on experiments, and an optional puzzle.
Predict first, then run.

Activate your venv. For the hands-on tasks, copy `lesson.py` somewhere
of your own and edit the copy. From the repo root:

```bash
mkdir -p my_work_038
cp lessons/phase-4-llm-internals-agents-and-rag/lesson-038-lora-and-parameter-efficient-fine-tuning-by-intuition/lesson.py my_work_038/
cd my_work_038
python lesson.py
```

A full run takes about twenty seconds. The useful pieces: `base0` is
the frozen base model, `XB, YB` are task B's training data and
`N_TRAIN` its size, `train(base, X, Y, trainable, lora)` runs Adam on
the named weights (`"W1"`, `"W2"`, ... or adapter factors `"W1.A"`,
`"W1.B"`), `make_lora(rank, rng)` builds an adapter on W1, `closed(base,
lora)` is the share of task B's error removed, and `mse(base, YA_test,
lora)` is the error on task A.

---

## 1. Count it by hand

A model has 32 layers, each with four 4,096 x 4,096 attention
matrices (query, key, value, output). You add rank-16 LoRA adapters to
the query and value matrices only.

a) How many weights does one adapter have?
b) How many trainable weights in total, and what share of the 32 x 4
   attention matrices is that?
c) Adam keeps two 4-byte numbers per trained weight. How much optimiser memory do you need, against
   full fine-tuning of the attention matrices?

<details>
<summary>Check yourself</summary>

a) 16 x (4,096 + 4,096) = **131,072**.

b) 2 matrices x 32 layers x 131,072 = **8,388,608, about 8.4 million**.
The attention matrices hold 4 x 32 x 4,096² = 2,147,483,648, so the
adapters are **0.39%** of them.

c) LoRA: 8.4 M x 8 bytes = **about 67 MB**. Full: 2.15 billion x 8
bytes = **about 17 GB**, on top of the gradients. The frozen weights
still have to be in memory, but they need no optimiser state, which is
why a big model can be adapted on one modest GPU.

</details>

---

## 2. Why start B at zero?

a) What does the adapted network compute at step 0 if B = 0?
b) What would go wrong if A and B **both** started at zero?
c) And if both started random?

<details>
<summary>Check yourself</summary>

a) B @ A = 0, so W = W0: **exactly the base model**, as section 3's
"max output change at step 0: 0.0" shows.

b) **Nothing would ever train.** The gradient for B is (alpha / r) G Aᵀ
and for A it's (alpha / r) Bᵀ G. With A = 0 and B = 0 both are zero, so
neither ever moves. One of the two has to start non-zero to break the
tie; LoRA picks A.

c) The model would start as the base plus a **random change** to W1:
worse than the base at its old job before training even starts, and
training would spend its first steps undoing the damage.

</details>

---

## 3. Diagnose it

Say what's most likely going on, and what you'd try.

a) A rank-8 adapter matches full fine-tuning for answering in the
   company's tone of voice, but does badly when the same team uses it
   to teach the model a new language.
b) A team serves a LoRA model and finds it slower per request than the
   base model.
c) After full fine-tuning on legal contracts, the model is worse at
   ordinary conversation than before.
d) On 500 examples, rank 64 scores worse on the validation set than
   rank 8.

<details>
<summary>Check yourself</summary>

a) **The change isn't low-rank** (task C). Tone mostly recombines what
the model can already do; a new language needs a lot more of it to
change. Try a higher rank, adapters on more matrices (including the
feed-forward layers), or full fine-tuning.

b) **The adapter isn't merged**, so every request does the extra
B @ (A @ x) work. Merge W0 + (alpha / r) B A once if you serve one
task; keep them separate only if you swap adapters per request.

c) **Forgetting**: every weight moved towards contracts. A LoRA adapter
leaves the base intact (switch it off and conversation is back); or
mix some general data into the fine-tune.

d) **Too much room for noise**, section 3's rank 32 row in miniature.
With 500 examples, rank 64 can fit quirks of the training set. Keep
the smaller rank, or get more data.

</details>

---

## 4. Hands-on: does the winner depend on data?

1. Set `N_TRAIN = 200` and rerun. Predict first: what happens to full
   fine-tuning and to LoRA rank 4 on task B?
2. Now `N_TRAIN = 4000`.
3. What does that tell you about *why* LoRA won in section 3?

<details>
<summary>What you should see</summary>

```
  examples   full fine-tune   LoRA rank 4
       200            36.5%         88.0%
      1000            52.4%         98.9%
      4000            93.9%         99.8%
```

With little data the gap is huge, and with plenty it nearly closes.
Full fine-tuning isn't worse at *representing* task B (it can
represent anything LoRA can, and more). It's worse at **finding** it
from noisy examples, because it has 16 times as many ways to be wrong.
LoRA's advantage on task B is a **regularisation** advantage: the low
rank is a strong, correct assumption, and correct assumptions are
worth a lot of data. On task C the assumption is wrong, and more data
would help full fine-tuning even more.

</details>

---

## 5. Hands-on: the adapter in the wrong place

Section 3 put the adapter on W1. Build one on W2 instead (16 x 256):
A has shape (r, 256), B has shape (16, r), and you train `"W2.A"` and
`"W2.B"`. Try ranks 4 and 16.

1. How many weights does each have?
2. Predict, then measure the share of task B's error removed.

<details>
<summary>What you should see</summary>

```
  adapter          weights   B error removed
  W1, rank 4         1,280             98.9%
  W2, rank 4         1,088             40.5%
  W2, rank 16        4,352             29.9%
```

About the same number of weights, a fraction of the effect. Task B
changed what the **first** layer computes, so the hidden features are
different, and no adjustment of how the second layer combines them
can recreate the new ones. More rank in the wrong place even makes it
worse, because the extra room goes to the noise. In a real model you
don't know where the change lives, which is why adapting several
kinds of matrix, and checking, is common.

</details>

---

## 6. Optional puzzle: two adapters at once

You trained one rank-4 adapter for task B (B1 A1) and another for a
different task D (B2 A2), both on W1.

a) What is the rank of B1 A1 + B2 A2, at most?
b) If you add both to W0, do you get a model that does both tasks?
c) When would it work well, and when badly?

<details>
<summary>One answer</summary>

a) **At most 8**: each term has rank at most 4, and the rank of a sum
is at most the sum of the ranks.

b) Not necessarily. Each adapter was trained assuming the *base*
weights underneath it. Together, each one sees the base **plus the
other's change**, which it never saw in training.

c) It works best when the two changes live in **different
directions** (their column spaces barely overlap), so they hardly
interfere; the cosine between the two changes is a quick first check.
It works badly when they push the same directions different ways.
That's the idea behind methods that merge several adapters, and why
they usually need checking, or a short joint fine-tune, rather than
just adding.

</details>
