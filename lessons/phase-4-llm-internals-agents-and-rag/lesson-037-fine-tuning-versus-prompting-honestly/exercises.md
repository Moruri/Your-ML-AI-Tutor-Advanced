# Lesson 037 - Exercises

Three quick checks, two hands-on experiments, and an optional puzzle.
Predict first, then run.

Activate your venv. For the hands-on tasks, copy `lesson.py` somewhere
of your own and edit the copy. From the repo root:

```bash
mkdir -p my_work_037
cp lessons/phase-4-llm-internals-agents-and-rag/lesson-037-fine-tuning-versus-prompting-honestly/lesson.py my_work_037/
cd my_work_037
python lesson.py
```

A full run takes a few seconds. The useful pieces: `make_messages(n,
r)` writes n labelled messages, `NOISE` is the share of wrong labels,
`X_test` and `y_test` are the held-out set, `protos(descs)` turns team
descriptions into a prompt, `predict_prompt(P, X, rules)` routes with
it, `HOUSE_RULES` holds the written rules, `balanced_sample(n, r)`
draws n labelled messages per team, `finetune(X, y, steps, lr)` trains
a model, and `predict_ft(model, X)` and `acc(pred, y)` score it.

---

## 1. The bill, by hand

A prompt is 900 tokens; the messages average 60. Calls cost 0.2
shillings per 1,000 tokens. Fine-tuning needs 2,000 labelled examples
at 50 shillings each, plus a 30,000-shilling training run.

a) What does each message cost with the prompt, and with the
   fine-tuned model (which needs no prompt)?
b) After how many messages does the fine-tune pay for itself?
c) The team expects to change the routing rules every quarter, and
   each change needs 500 new labels and another training run. Does
   that change the answer for a service handling 50,000 messages a
   month?

<details>
<summary>Check yourself</summary>

a) Prompt: 960 tokens = **0.192 shillings**. Fine-tuned: 60 tokens =
**0.012 shillings**. The saving is 0.18 shillings per message.

b) One-off cost: 2,000 x 50 + 30,000 = 130,000 shillings. 130,000 /
0.18 = **about 722,000 messages**.

c) Yes. Each quarter costs 500 x 50 + 30,000 = 55,000 shillings to
retrain, while 150,000 messages a quarter save only 27,000. **The
fine-tune never pays for itself**: the prompt is cheaper as long as the
task keeps changing this often. Changing a prompt costs an afternoon.

</details>

---

## 2. Reading the tables

a) In section 2, careful descriptions scored 84.2%, against 83.9% for
   plain ones. Why didn't more words help?
b) Why did the fine-tune learn the dock rule much faster than the pass
   rule?
c) Someone reports "our fine-tune reached 100% accuracy with only two
   examples per team." What two questions do you ask?

<details>
<summary>Check yourself</summary>

a) The errors were **not about vocabulary**. Ordinary messages were
already routed well; the misses were house-rule messages, where the
words point to the wrong team. More words about each team describe
the world the way general text does, which is exactly the wrong view
of a dock fault or a pass.

b) In the word vectors, "dock" already sits with "brake" and "seat",
next to repair, so a few examples only have to tip the balance. "Pass"
sits with "price" and "charge", deep in billing territory, so the
fine-tune has to **move it against what the base model believes**,
and that takes more evidence.

c) **On which data?** (Section 3 shows 100% *training* accuracy at two
per team, with 85% on held-out messages.) And **over how many runs?**
At that size one lucky training set can swing the result by several
points.

</details>

---

## 3. Prompt, fine-tune, or neither?

For each, say which you'd try first and why.

a) Tagging support tickets for a hospital into 40 categories, defined
   in a 30-page policy that changes twice a year. 2 million tickets a
   year, and 20,000 already labelled.
b) A one-off clean-up: classify 3,000 old survey answers into five
   themes for a report next week.
c) Extracting dates and amounts from invoices in a fixed format, a
   million a month, never changing.
d) A chat assistant whose rules change every week as the product
   team experiments.

<details>
<summary>Check yourself</summary>

a) **Fine-tune, probably**, but start with a prompt as the baseline.
High volume, lots of existing labels, rules too long to put in every
prompt. The twice-yearly changes mean planning for relabelling and
retraining, so keep the labelling pipeline alive.

b) **Prompt.** 3,000 items, once. Labelling enough to fine-tune would
cost more than the whole job. Check a random 100 by hand.

c) **Fine-tune** (or even no model: a fixed format may be handled by
a parser). Stable task, huge volume, and every word of prompt is paid
a million times a month.

d) **Prompt.** A fine-tune would be out of date before it finished
training, which is section 4's new-label problem every week.

</details>

---

## 4. Hands-on: how much does label noise matter?

1. Set `NOISE = 0.0` and rerun. Predict first: what happens to the best
   prompt, and to the fine-tune at 16, 64 and 256 per team?
2. Now set `NOISE = 0.1`. Same questions.
3. Which method is hurt more by noise, and why?

<details>
<summary>What you should see</summary>

```
  noise   best prompt   ft 16   ft 64   ft 256
   0.00         99.1%   97.9%  100.0%   100.0%
   0.04         95.4%   92.0%   95.9%    96.2%
   0.10         89.2%   83.5%   89.1%    90.1%
```

Both drop by about the noise rate, because wrong test labels count
against everyone equally. The fine-tune drops a little more at small
sizes (97.9% to 83.5% at 16 per team, against 99.1% to 89.2% for the
prompt), because it **also learns from** the wrong training labels:
with 16 per team, a few mislabelled messages are a large share of the
evidence. The prompt never sees training labels, so noise only
affects how it is scored. With clean labels the fine-tune reaches
100%, which tells you the remaining 0.9% of prompt errors are messages
the written rules and descriptions don't cover.

</details>

---

## 5. Hands-on: how hard should you train?

Section 3 used `steps=60, lr=0.002`. Using three training sets
(`balanced_sample(n, np.random.default_rng(1000 * n + seed))` for
seed 0, 1 and 2), compute test accuracy at 16, 64 and 256 per team
for:

1. `steps=60, lr=0.002` (the lesson's setting)
2. `steps=300, lr=0.002`
3. `steps=150, lr=0.02`

Predict first: which setting wins at small sizes, and which at large?

<details>
<summary>What you should see</summary>

```
  setting                16 per team   64 per team   256 per team
  60 steps, lr 0.002           93.5%         95.9%          96.2%
  300 steps, lr 0.002          93.1%         92.3%          94.1%
  150 steps, lr 0.02           93.1%         90.8%          92.4%
```

The gentle setting wins everywhere, and the gap is **largest in the
middle**, at 64 per team, not at the smallest size. With 16 per team
every setting fits the training set completely and the model is
limited by how little it has seen. With 64, the gentle run stops near
the right answer while the harder ones carry on into the wrong labels.
At 256 there is more clean signal to hold them back, so they recover a
little. Real fine-tuning recipes use few epochs, small learning rates
and a held-out set to stop early for exactly this reason.

</details>

---

## 6. Optional puzzle: why start from the prompt?

The fine-tune's output layer started from the team descriptions,
not from random numbers.

a) What does that buy at very small sizes?
b) Could starting from the prompt ever hurt?
c) Real fine-tuning of a language model usually keeps the prompt (or
   a short version of it) in every training example. Why might that
   help?

<details>
<summary>One answer</summary>

a) At zero examples the model is already the 84% prompt, so a few
examples only need to **correct** it, not build a classifier from
nothing. That's why two examples per team already score 85%; a random
start would have to learn every team from eight messages.

b) Yes, when the description is **confidently wrong**. The pass
messages start firmly in billing, and the fine-tune needs more data to
pull them out than it would to learn a team it knew nothing about.
A bad starting point can cost more than no starting point.

c) The same reason as (a), at a larger scale: the prompt puts the
model in a state where it's nearly doing the task, so fine-tuning
nudges instead of rebuilds, and less of what it already knew gets
overwritten. It also means you can fall back to the prompted model if
the fine-tune goes wrong.

</details>
