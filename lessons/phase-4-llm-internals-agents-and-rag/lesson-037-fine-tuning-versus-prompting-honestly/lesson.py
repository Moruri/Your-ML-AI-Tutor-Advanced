"""
Lesson 037 - Fine-tuning versus prompting, honestly

Until now we've looked inside models. Today we start changing one, and the
first honest question is whether we need to. Our task is narrow and real:
route rider messages for the bike-share service to the right team. A small
model that has read a lot of general text can be *told* what the teams do (a
prompt), or *trained* on labelled messages (a fine-tune). We compare them
fairly: same base model, same held-out test set, and the same effort spent
on the baseline as on the challenger.

  1. The base model and the task: word vectors learned from general text,
     four teams, and one house rule nobody wrote down.
  2. Prompting carefully: a plain description of each team, a careful one,
     and a few worked examples, with what each costs per message.
  3. Fine-tuning: start from the prompt, train on n labelled messages, and
     watch train and test accuracy as n grows, over several seeds.
  4. The honest bill: cost per message, when fine-tuning pays for itself,
     and what happens when a fifth team appears next month.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It saves `output/finetune_vs_prompt.png` next to
this script (ignored by git). It needs only numpy and matplotlib, downloads
nothing, and takes a few seconds on a laptop CPU. Words stand in for tokens
throughout, as in lessons 034 and 036.
"""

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
# 1. The base model and the task
# The "pretrained model" is a set of word vectors learned from general text
# (co-occurrence counts, PPMI, then an SVD: lesson 016's factorisation idea
# applied to words). It has never seen a support message, but it knows that
# "refund" and "charged" live near each other, and "brake" near "chain".
# ---------------------------------------------------------------------------
rng = np.random.default_rng(37)
TOPICS = {
    "money": ["refund", "charged", "charge", "deposit", "fee", "payment", "card", "money",
              "price", "bill", "paid", "receipt", "shillings", "twice", "extra", "pay",
              "pass", "weekend", "student", "monthly", "cancel"],
    "mechanics": ["brake", "brakes", "chain", "tyre", "flat", "pedal", "seat", "broken",
                  "wheel", "gears", "bell", "loose", "dock", "lock", "stuck", "release", "work"],
    "tech": ["app", "login", "password", "account", "crash", "screen", "update", "code",
             "email", "phone", "error", "verify", "notification", "scan", "crashes", "freezes"],
    "lost": ["lost", "left", "forgot", "bag", "keys", "wallet", "found", "jacket",
             "umbrella", "basket", "missing", "find", "anyone"],
    "safety": ["accident", "injured", "hurt", "fell", "car", "hospital", "bleeding",
               "collision", "dangerous", "police", "hit"],
}
COMMON = ["the", "a", "i", "my", "is", "was", "it", "and", "to", "at", "on", "please",
          "help", "bike", "ride", "today", "yesterday", "near", "station", "for", "in",
          "not", "can", "you", "me", "of", "after", "will", "would", "when", "this"]
PLACES = ["market", "hospital", "university", "stadium", "library", "river", "museum", "harbour"]
# The routing task. Four teams; messages come from templates with slots,
# filled from the topic words, plus a little chatter. Two house rules that
# general text knows nothing about:
#   - a dock that won't lock or release goes to REPAIR, even though the
#     rider is complaining about a charge (repair fixes the dock and refunds);
#   - anything about a pass (weekend, student, monthly) goes to ACCOUNT,
#     even when it's about money (passes live on the rider's account).
TEAMS = ["billing", "repair", "account", "lost property"]
SLOTS = {
    "moneyn": ["fee", "payment", "deposit", "charge", "money"],
    "cardn": ["card", "receipt", "bill"],
    "part": ["brake", "brakes", "chain", "pedal", "seat", "wheel", "gears", "bell"],
    "fault": ["broken", "loose", "stuck"],
    "crash": ["crashes", "freezes"],
    "techv": ["login", "pay", "scan"],
    "msgn": ["email", "notification"],
    "item": ["bag", "keys", "wallet", "jacket", "umbrella", "phone"],
    "lostv": ["lost", "left", "forgot"],
    "place": PLACES,
    "dockv": ["lock", "release"],
    "passn": ["weekend", "student", "monthly"],
    "acc": ["accident", "collision"],
    "hurt": ["hurt", "injured", "bleeding"],
}
TEMPLATES = {
    0: ["i was charged twice for my ride at the {place} station",
        "please refund the {moneyn} for my ride yesterday",
        "the {moneyn} for a short ride was too high",
        "can i get a refund for the {moneyn} on my {cardn}",
        "my {cardn} shows a {moneyn} i did not make"],
    1: ["the {part} on my bike is {fault}",
        "my bike had a flat tyre near the {place} station",
        "the {part} was {fault} after my ride today",
        "please help the {part} is {fault} and the bell does not work"],
    2: ["the app {crash} when i try to {techv}",
        "i can not login to my account please help",
        "my password does not work after the update",
        "the code in the {msgn} never arrives on my phone",
        "i forgot my password and the {msgn} never came"],
    3: ["i {lostv} my {item} on a bike at the {place} station",
        "my {item} was missing from the basket after my ride",
        "i left my {item} and my {item} near the {place}",
        "please help i lost my {item} today",
        "did anyone find a {item} at the {place} station"],
}
PASS_TEMPLATES = ["the deposit for my {passn} pass was not returned",
                  "how much is the {passn} pass and can i pay by card",
                  "my {passn} pass was charged but it does not show",
                  "i want to cancel my {passn} pass and get my money back"]
CHATTER = ["thanks", "the app said", "on my phone", "this morning", "near the {place}",
           "it was raining", "again", "my card"]
DOCK_TEMPLATES = ["the dock at the {place} station would not {dockv} and i was charged extra",
                  "the dock would not {dockv} my bike so the {moneyn} kept going",
                  "i was charged a fee because the dock did not {dockv}",
                  "please refund the {moneyn} the dock would not {dockv}"]
SAFETY_TEMPLATES = ["i had an {acc} with a car near the {place} station",
                    "i fell off the bike and i am {hurt}",
                    "a car hit me and i am {hurt} please help",
                    "there was an {acc} at the {place} station and someone is {hurt}"]

_known = set(PLACES + [w for ws in TOPICS.values() for w in ws])
_all_t = [t for ts in TEMPLATES.values() for t in ts] + DOCK_TEMPLATES + SAFETY_TEMPLATES + PASS_TEMPLATES + CHATTER
COMMON = sorted(set(COMMON) | {w for t in _all_t for w in t.split()
                               if not w.startswith("{") and w not in _known})
VOCAB = sorted(set(COMMON + PLACES + [w for ws in TOPICS.values() for w in ws]))
IDX = {w: i for i, w in enumerate(VOCAB)}
V, D = len(VOCAB), 24

# General text: each sentence is mostly about one topic, with common words
# and the odd word from another topic, the way real text drifts.
names = list(TOPICS)
corpus = []
for _ in range(6000):
    t = names[rng.integers(len(names))]
    s = list(rng.choice(TOPICS[t], size=4)) + list(rng.choice(COMMON, size=4))
    if rng.random() < 0.3:
        s.append(rng.choice(TOPICS[names[rng.integers(len(names))]]))
    if rng.random() < 0.3:
        s.append(rng.choice(PLACES))
    rng.shuffle(s)
    corpus.append(s)

C = np.zeros((V, V))
for s in corpus:
    ids = [IDX[w] for w in s]
    for i, a in enumerate(ids):
        for b in ids[max(0, i - 3):i] + ids[i + 1:i + 4]:
            C[a, b] += 1
total = C.sum()
pmi = np.log(np.maximum(C * total, 1e-12) / (C.sum(1, keepdims=True) * C.sum(0, keepdims=True)))
ppmi = np.maximum(pmi, 0)
U, S, _ = np.linalg.svd(ppmi)
E0 = U[:, :D] * np.sqrt(S[:D])  # the pretrained word vectors


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def nearest(word, k=4):
    sims = unit(E0) @ unit(E0[IDX[word]])
    return [VOCAB[i] for i in np.argsort(-sims)[1:k + 1]]


def fill(template, r):
    out = []
    for tok in template.split():
        if tok.startswith("{"):
            out.append(r.choice(SLOTS[tok[1:-1]]))
        else:
            out.append(tok)
    return out


NOISE = 0.04  # share of labels a tired human gets wrong, in training and test alike


def make_messages(n, r, rule_share=0.3, with_safety=False):
    X, y = [], []
    for _ in range(n):
        c = int(r.integers(5 if with_safety else 4))
        if c == 4:
            t = SAFETY_TEMPLATES[r.integers(len(SAFETY_TEMPLATES))]
        elif c == 1 and r.random() < rule_share:
            t = DOCK_TEMPLATES[r.integers(len(DOCK_TEMPLATES))]
        elif c == 2 and r.random() < rule_share:
            t = PASS_TEMPLATES[r.integers(len(PASS_TEMPLATES))]
        else:
            t = TEMPLATES[c][r.integers(len(TEMPLATES[c]))]
        msg = fill(t, r)
        if r.random() < 0.5:  # riders add chatter, before or after
            extra = fill(CHATTER[r.integers(len(CHATTER))], r)
            msg = extra + msg if r.random() < 0.5 else msg + extra
        if r.random() < NOISE:
            c = int((c + r.integers(1, 4)) % 4) if c < 4 else c
        X.append(msg)
        y.append(c)
    return X, np.array(y)


def rule_of(msg):
    return "dock" if "dock" in msg else "pass" if "pass" in msg else "plain"


def bag(X):
    """Rows of word shares: bag(X) @ E averages each message's word vectors."""
    M = np.zeros((len(X), V))
    for i, m in enumerate(X):
        for w in m:
            M[i, IDX[w]] += 1 / len(m)
    return M


def pooled(E, X):
    return bag(X) @ E


print("1. The base model and the task")
show("vocabulary / vector size", f"{V} words / {D} dimensions")
for w in ["refund", "brake", "password", "wallet", "dock", "pass"]:
    show(f"nearest words to '{w}'", " ".join(nearest(w)))
X_test, y_test = make_messages(2000, np.random.default_rng(1037))
rule_test = np.array([rule_of(m) for m in X_test])
DOCK, PASS = rule_test == "dock", rule_test == "pass"
show("test messages (held out, never trained on)", f"{len(X_test)}: {DOCK.sum()} dock faults, {PASS.sum()} about passes")
for c in range(4):
    i = int(np.flatnonzero((y_test == c) & (rule_test == "plain") & (np.array([len(m) for m in X_test]) <= 11))[0])
    show(f"  example for {TEAMS[c]}", " ".join(X_test[i]))
show("  house rule 1 (team: repair)", " ".join(X_test[int(np.flatnonzero(DOCK)[0])]))
show("  house rule 2 (team: account)", " ".join(X_test[int(np.flatnonzero(PASS)[0])]))

# ---------------------------------------------------------------------------
# 2. Prompting carefully
# A prompt here is a description of each team. The model reads the message
# and the descriptions and picks the closest team (cosine similarity of the
# averaged word vectors). Few-shot prompting adds worked examples, which pull
# each team's description toward real messages.
# ---------------------------------------------------------------------------
PLAIN = {0: "charged refund payment money",
         1: "broken bike brake chain tyre",
         2: "app login password account",
         3: "lost bag keys wallet"}
CAREFUL = {0: "charged twice refund payment fee card receipt money price bill",
           1: "broken bike brake chain tyre pedal seat wheel gears loose flat stuck",
           2: "app login password account email code error crashes update screen phone",
           3: "lost left forgot missing bag keys wallet jacket umbrella phone basket"}
# Written rules: "if the message is about a dock, send it to repair; if it's
# about a pass, send it to account." A model that follows instructions obeys
# them when the trigger word is there, and falls back to the descriptions.
HOUSE_RULES = {"dock": 1, "pass": 2}
INSTRUCTIONS = 25  # words of "you route messages for a bike-share service..." boilerplate
RULE_WORDS = 30  # words to explain the two house rules in a real prompt


def protos(descs, examples=None):
    P = []
    for c in sorted(descs):
        v = unit(pooled(E0, [descs[c].split()])[0])
        if examples is not None and len(examples[c]):
            v = unit(v + unit(pooled(E0, examples[c])).sum(0))
        P.append(unit(v))
    return np.stack(P)


def predict_prompt(P, X, rules=None):
    pred = np.argmax(unit(pooled(E0, X)) @ P.T, axis=1)
    for i, m in enumerate(X):
        for word, team in (rules or {}).items():
            if word in m:
                pred[i] = team
    return pred


def acc(pred, y, mask=None):
    m = np.ones(len(y), bool) if mask is None else mask
    return float((pred[m] == y[m]).mean())


def prompt_words(descs, shots, rules=False):
    return INSTRUCTIONS + sum(len(d.split()) + 2 for d in descs.values()) + shots * 4 * 12 + RULE_WORDS * rules


def row(name, words, accs):
    a = np.array(accs)  # columns: all, dock, pass
    print(f"    {name:<34} {words:>9} {a[:, 0].mean():>9.1%} {a[:, 1].mean():>7.1%} {a[:, 2].mean():>7.1%}")


def scores(pred):
    return [acc(pred, y_test), acc(pred, y_test, DOCK), acc(pred, y_test, PASS)]


print("\n2. Prompting carefully")
print(f"    {'prompt':<34} {'words/msg':>9} {'test acc':>9} {'dock':>7} {'pass':>7}")
results = {}
for name, descs, rules in [("plain descriptions", PLAIN, None), ("careful descriptions", CAREFUL, None),
                           ("careful + both house rules", CAREFUL, HOUSE_RULES)]:
    s = scores(predict_prompt(protos(descs), X_test, rules))
    results[name] = s[0]
    row(name, prompt_words(descs, 0, rules is not None), [s])
for k in [1, 4, 8]:
    runs = []
    for seed in range(5):
        Xs, ys = make_messages(400, np.random.default_rng(500 + seed))
        ex = {c: [Xs[i] for i in np.flatnonzero(ys == c)[:k]] for c in range(4)}
        runs.append(scores(predict_prompt(protos(CAREFUL, ex), X_test, HOUSE_RULES)))
    results[f"rules + {k} shots"] = float(np.mean([r[0] for r in runs]))
    row(f"rules + {k} example{'s' if k > 1 else ''} per team", prompt_words(CAREFUL, k, True), runs)
best_name = max(results, key=results.get)
best_prompt = results[best_name]
show("best prompted accuracy (the baseline to beat)", f"{best_prompt:.1%} ({best_name})")

# ---------------------------------------------------------------------------
# 3. Fine-tuning
# Start from the *careful* prompt without the rules (team vectors as the
# output layer), then train both the word vectors and the output layer on n
# labelled messages per team with softmax cross-entropy and Adam. At n = 0 it
# *is* that prompt; nobody told it the house rules.
# ---------------------------------------------------------------------------
SCALE = 10.0


def forward(E, W, b, X):
    m = (X if isinstance(X, np.ndarray) else bag(X)) @ E
    nrm = np.linalg.norm(m, axis=1, keepdims=True) + 1e-12
    u = m / nrm
    return u, nrm, SCALE * u @ W.T + b


def finetune(X, y, steps=60, lr=0.002):
    E = E0.copy()
    W = protos(CAREFUL)
    b = np.zeros(len(W))
    params = [E, W, b]
    mom = [np.zeros_like(p) for p in params]
    vel = [np.zeros_like(p) for p in params]
    M = bag(X)
    for t in range(1, steps + 1):
        u, nrm, logits = forward(E, W, b, M)
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        g = p.copy()
        g[np.arange(len(y)), y] -= 1
        g /= len(y)
        gW = SCALE * g.T @ u
        gb = g.sum(0)
        gu = SCALE * g @ W
        gm = (gu - u * (u * gu).sum(1, keepdims=True)) / nrm
        gE = M.T @ gm
        for j, gr in enumerate([gE, gW, gb]):
            mom[j] = 0.9 * mom[j] + 0.1 * gr
            vel[j] = 0.999 * vel[j] + 0.001 * gr ** 2
            params[j] -= lr * (mom[j] / (1 - 0.9 ** t)) / (np.sqrt(vel[j] / (1 - 0.999 ** t)) + 1e-8)
    return E, W, b


def predict_ft(model, X):
    return np.argmax(forward(*model, X)[2], axis=1)


def balanced_sample(n_per, r):
    Xs, ys = make_messages(n_per * 12, r)
    keep = np.concatenate([np.flatnonzero(ys == c)[:n_per] for c in range(4)])
    return [Xs[i] for i in keep], ys[keep]


print("\n3. Fine-tuning")
print(f"    {'labelled per team':>17} {'train acc':>10} {'test acc':>9} {'sd (5 seeds)':>13} {'dock':>7} {'pass':>7}")
SIZES = [2, 4, 8, 16, 32, 64, 128, 256]
curve, curve_sd, train_curve = [], [], []
for n in SIZES:
    tr, te = [], []
    for seed in range(5):
        Xtr, ytr = balanced_sample(n, np.random.default_rng(1000 * n + seed))
        model = finetune(Xtr, ytr)
        tr.append(acc(predict_ft(model, Xtr), ytr))
        te.append(scores(predict_ft(model, X_test)))
    te = np.array(te)
    curve.append(te[:, 0].mean())
    curve_sd.append(te[:, 0].std())
    train_curve.append(np.mean(tr))
    print(f"    {n:>17} {np.mean(tr):>10.1%} {te[:, 0].mean():>9.1%} {te[:, 0].std():>13.1%} "
          f"{te[:, 1].mean():>7.1%} {te[:, 2].mean():>7.1%}")
eager = []
for seed in range(5):
    Xtr, ytr = balanced_sample(64, np.random.default_rng(64000 + seed))
    model = finetune(Xtr, ytr, steps=300, lr=0.02)
    eager.append((acc(predict_ft(model, Xtr), ytr), acc(predict_ft(model, X_test), y_test)))
show("64 per team, 5x steps at 10x rate: train / test acc", f"{np.mean([e[0] for e in eager]):.1%} / {np.mean([e[1] for e in eager]):.1%}")
show("ceiling: test labels that are themselves wrong", f"about {NOISE:.0%}, so about {1 - NOISE:.0%} is the best anyone can score")
beats = [n for n, a in zip(SIZES, curve) if a > best_prompt]
show("smallest n per team that beats the best prompt", f"{beats[0]} ({4 * beats[0]} labelled messages)" if beats else "none in range")

# ---------------------------------------------------------------------------
# 4. The honest bill
# ---------------------------------------------------------------------------
print("\n4. The honest bill")
msg_words = float(np.mean([len(m) for m in X_test]))
pw = prompt_words(CAREFUL, 0, True)  # the best prompt: careful + rules
show("words per message: best prompt / fine-tuned", f"{pw + msg_words:.0f} / {msg_words:.0f}")
label_cost, n_lab = 40, 4 * 64  # shillings to label one message, messages labelled
saving = pw / 1e3 * 0.5  # shillings saved per message at 0.5 shillings per 1,000 words
show("labelling 256 messages at 40 shillings each", f"{label_cost * n_lab:,} shillings")
show("saving per message at 0.5 shillings per 1,000 words", f"{saving:.3f} shillings")
show("messages before the fine-tune pays for its labels", f"{label_cost * n_lab / saving:,.0f}")

# Next month a fifth team appears: safety (accidents and injuries).
X_new, y_new = make_messages(2000, np.random.default_rng(2037), with_safety=True)
safety = y_new == 4
descs5 = dict(CAREFUL)
descs5[4] = "accident injured hurt fell car collision bleeding hospital police dangerous"
pred5 = predict_prompt(protos(descs5), X_new, HOUSE_RULES)
show("new safety team: prompt with one new line, safety acc", f"{acc(pred5, y_new, safety):.1%}")
show("new safety team: prompt, all five teams", f"{acc(pred5, y_new):.1%}")
big = finetune(*balanced_sample(64, np.random.default_rng(64000)))  # same recipe as section 3
pred_old = predict_ft(big, [X_new[i] for i in np.flatnonzero(safety)])
where = {TEAMS[c]: int((pred_old == c).sum()) for c in range(4)}
show("fine-tuned (64/team): where safety messages go", ", ".join(f"{k} {v}" for k, v in where.items()))

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
ax.errorbar(SIZES, curve, yerr=curve_sd, marker="o", capsize=3, label="fine-tuned, test")
ax.plot(SIZES, train_curve, marker=".", ls=":", label="fine-tuned, train")
ax.axhline(results["plain descriptions"], color="grey", ls="--", label="plain prompt")
ax.axhline(best_prompt, color="tab:red", ls="--", label="best prompt")
ax.set_xscale("log", base=2)
ax.set_xlabel("labelled messages per team")
ax.set_ylabel("accuracy")
ax.set_title("Fine-tuning against an honest baseline")
ax.legend(fontsize=8)
ax = axes[1]
calls = np.logspace(2, 7, 60)
ax.plot(calls, calls * (pw + msg_words) / 1e3 * 0.5, label="careful prompt + rules")
ax.plot(calls, label_cost * n_lab + calls * msg_words / 1e3 * 0.5, label="fine-tuned (labels + calls)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("messages routed")
ax.set_ylabel("total cost (shillings)")
ax.set_title("When does the fine-tune pay for itself?")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "finetune_vs_prompt.png", dpi=120)
print("\nSaved output/finetune_vs_prompt.png")
