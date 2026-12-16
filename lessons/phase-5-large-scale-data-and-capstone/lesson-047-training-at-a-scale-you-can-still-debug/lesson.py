"""
Lesson 047 - Training at a scale you can still debug

Lessons 045 and 046 were about reading data that doesn't fit in one go. Today
we train on it. A training run that takes hours has a new set of problems: one
bad row can poison every weight, a crash at hour three throws away hours one
and two, and a loss spike at step 3,000 is useless if the only way to see it
again is to start from step 0. Today we train a small classifier on eight
weeks of Mji Bikes rides ("will this ride be a long one?"), stored as shards,
and make every one of those problems small:

  1. Shard the data: one file per week, a stable train/validation split by
     ride id, and a manifest that says exactly what is in each shard.
  2. Check every shard before training: per-shard statistics in one pass,
     and what one unchecked NaN does to a model.
  3. Train in stages: a gradient check, overfit one batch, one shard, then
     everything, streaming one shard at a time.
  4. Checkpoints: save everything a run needs to continue (weights,
     optimiser state, position in the data, the seeds), crash on purpose,
     resume, and get bit-for-bit the same model. Then the resumes that
     quietly don't.
  5. Replay: jump to the step where something odd happened and run it again
     from the nearest checkpoint, without retraining from the start.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It writes the shards, checkpoints, a manifest and
`output/training.png` into `output/` (ignored by git). It needs only the
standard library, numpy and matplotlib, downloads nothing, and runs in under
ten seconds on a laptop CPU.
"""

import hashlib
import json
import os
import shutil
import time
import zlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
SHARD_DIR = OUT / "shards"
CKPT_DIR = OUT / "checkpoints"
for d in (SHARD_DIR, CKPT_DIR):
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
SEED = 47


def show(label, value):
    print(f"  {label:<54} -> {value}")


# ---------------------------------------------------------------------------
# 1. Shard the data
# Eight weeks of rides, one shard per week. Each ride: hour, weekday, rain,
# temperature, member or casual, and the dock it started from. The label is
# whether the ride lasted more than 20 minutes. Week 6 has a problem: the
# weather feed went down for an afternoon and wrote NaN temperatures.
# ---------------------------------------------------------------------------
DOCKS = ["Kenyatta Ave", "Moi Ave", "Uhuru Park", "Railways", "Westlands", "Kilimani",
         "Ngara", "Upper Hill", "Parklands", "Hurlingham", "Yaya Centre", "Museum Hill"]
WEEKS, PER_WEEK = 8, 50_000
FEATURES = ["hour_sin", "hour_cos", "weekend", "rain", "temp", "member"] + [f"dock={d}" for d in DOCKS]
TEMP = FEATURES.index("temp")


def make_week(week, rng):
    n = PER_WEEK
    day = rng.integers(0, 7, n)
    hour = np.clip(rng.normal(np.where(rng.random(n) < 0.5, 8.5, 17.0), 2.5), 6, 21.99)
    weekend = (day >= 5).astype(float)
    rain = (rng.random(n) < 0.25).astype(float)
    temp = 22 + 5 * np.sin((hour - 9) / 24 * 2 * np.pi) - 3 * rain + rng.normal(0, 1.5, n)
    member = (rng.random(n) < np.where(weekend == 1, 0.35, 0.65)).astype(float)
    dock = rng.integers(0, len(DOCKS), n)
    dock_effect = np.linspace(-0.6, 0.6, len(DOCKS))[dock]
    leisure = weekend * np.exp(-((hour - 14) / 2.5) ** 2)  # weekend afternoons: long, slow rides
    logit = (-0.9 + 1.8 * leisure - 1.1 * member - 0.9 * rain + 0.06 * (temp - 22)
             + dock_effect + 0.7 * rain * (hour > 16))
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int8)
    X = np.column_stack([np.sin(hour / 24 * 2 * np.pi), np.cos(hour / 24 * 2 * np.pi), weekend,
                         rain, temp, member, np.eye(len(DOCKS))[dock]])
    if week == 5:  # the weather feed outage: Saturday 13:00-16:00
        X[(day == 5) & (hour >= 13) & (hour < 16), TEMP] = np.nan
    ride_id = week * PER_WEEK + np.arange(n)
    return X, y, ride_id, 1 / (1 + np.exp(-logit))


def is_val(ride_id):
    # A stable split: the same ride is in validation on every run and every machine.
    return np.array([zlib.crc32(int(r).to_bytes(8, "little")) % 10 == 0 for r in ride_id])


def content_hash(*arrays):
    # Hash the numbers, not the file: a .npz is a zip, and zips record the time
    # they were written, so the same data saved twice has different file bytes.
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


rng = np.random.default_rng(SEED)
manifest = {"seed": SEED, "features": FEATURES, "label": "ride longer than 20 minutes", "shards": []}
for w in range(WEEKS):
    X, y, ids, p_true = make_week(w, rng)
    path = SHARD_DIR / f"week-{w + 1:02d}.npz"
    # p_true is the real probability of a long ride. Only a simulation has it;
    # it is never a feature, and we use it once, to see how good "best" is.
    np.savez(path, X=X, y=y, ride_id=ids, val=is_val(ids), p_true=p_true)
    manifest["shards"].append({"file": path.name, "rows": len(y), "sha256": content_hash(X, y, ids)})
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
MANIFEST_HASH = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:12]
SHARDS = [SHARD_DIR / s["file"] for s in manifest["shards"]]

print("1. Shard the data")
show("shards (one per week)", f"{len(SHARDS)} x {PER_WEEK:,} rows")
show("size of one shard on disk", f"{SHARDS[0].stat().st_size / 1e6:.1f} MB")
show("features per ride", len(FEATURES))
first = np.load(SHARDS[0])
show("validation share (crc32 of ride id, 1 in 10)", f"{first['val'].mean():.1%}")
show("manifest fingerprint", MANIFEST_HASH)

# ---------------------------------------------------------------------------
# 2. Check every shard before training
# One pass, one shard in memory at a time: row counts, label rate, the
# temperature's mean, and anything that isn't a finite number. The sums merge
# across shards (lesson 045), so the normalisation statistics come out of the
# same pass.
# ---------------------------------------------------------------------------
print("\n2. Check every shard before training")
print(f"    {'shard':<12} {'rows':>7} {'long rides':>11} {'mean temp':>10} {'non-finite':>11}")
n_tot, s1, s2, bad = 0, 0.0, 0.0, {}
for path in SHARDS:
    d = np.load(path)
    X, y = d["X"], d["y"]
    finite = np.isfinite(X).all(axis=1)
    t = X[finite & ~d["val"], TEMP]
    n_tot, s1, s2 = n_tot + len(t), s1 + t.sum(), s2 + (t ** 2).sum()
    if (~finite).any():
        bad[path.name] = d["ride_id"][~finite].tolist()
    print(f"    {path.name:<12} {len(y):>7,} {y.mean():>11.1%} {np.nanmean(X[:, TEMP]):>10.2f} {(~finite).sum():>11,}")
T_MEAN = s1 / n_tot
T_STD = np.sqrt(s2 / n_tot - T_MEAN ** 2)
show("temperature mean and std, merged from sums", f"{T_MEAN:.3f}  {T_STD:.3f}")
n_bad = sum(len(v) for v in bad.values())
(OUT / "quarantine.json").write_text(json.dumps(bad))
show("rows quarantined (ids in output/quarantine.json)", f"{n_bad:,} in {', '.join(bad)}")


def load_shard(path, split, clean=True):
    d = np.load(path)
    keep = d["val"] if split == "val" else ~d["val"]
    if clean:
        keep &= np.isfinite(d["X"]).all(axis=1)
    X = d["X"][keep].copy()
    X[:, TEMP] = (X[:, TEMP] - T_MEAN) / T_STD
    return X, d["y"][keep].astype(float), d["ride_id"][keep]


# The validation set is small enough to hold in memory. If it weren't, it would
# be shards too, and we'd evaluate shard by shard and merge sums.
VAL = [load_shard(p, "val") for p in SHARDS]
XV = np.concatenate([v[0] for v in VAL])
YV = np.concatenate([v[1] for v in VAL])
PV = np.concatenate([np.load(p)["p_true"][np.load(p)["val"] & np.isfinite(np.load(p)["X"]).all(axis=1)]
                     for p in SHARDS])


# ---------------------------------------------------------------------------
# The model: a small MLP (18 inputs, 32 tanh units, one logit), written out in
# numpy so every number in it is visible. Momentum SGD.
# ---------------------------------------------------------------------------
HIDDEN, LR, MOMENTUM, BATCH, EPOCHS = 32, 0.05, 0.9, 256, 2


def init_params(seed):
    r = np.random.default_rng(seed)
    d = len(FEATURES)
    return {"W1": r.normal(0, 1 / np.sqrt(d), (d, HIDDEN)), "b1": np.zeros(HIDDEN),
            "W2": r.normal(0, 1 / np.sqrt(HIDDEN), HIDDEN), "b2": np.zeros(1)}


def loss_and_grads(p, X, y):
    h = np.tanh(X @ p["W1"] + p["b1"])
    z = h @ p["W2"] + p["b2"]
    # log loss, written to be stable for large |z|
    with np.errstate(invalid="ignore"):
        loss = np.mean(np.logaddexp(0, z) - y * z)
    dz = (1 / (1 + np.exp(-z)) - y) / len(y)
    dh = np.outer(dz, p["W2"]) * (1 - h ** 2)
    return loss, {"W1": X.T @ dh, "b1": dh.sum(0), "W2": h.T @ dz, "b2": np.array([dz.sum()])}


def val_loss(p):
    return loss_and_grads(p, XV, YV)[0]


base_rate = YV.mean()
BASELINE = -np.mean(YV * np.log(base_rate) + (1 - YV) * np.log(1 - base_rate))
BEST = -np.mean(YV * np.log(PV) + (1 - YV) * np.log(1 - PV))

# What one unchecked NaN does: train on the raw shards and watch.
p, v = init_params(SEED), None
X0, y0, _ = load_shard(SHARDS[5], "train", clean=False)
order = np.random.default_rng(SEED).permutation(len(y0))
for b in range(len(y0) // BATCH):
    idx = order[b * BATCH:(b + 1) * BATCH]
    loss, g = loss_and_grads(p, X0[idx], y0[idx])
    if not np.isfinite(loss):
        nan_rows = int((~np.isfinite(X0[idx]).all(axis=1)).sum())
        p = {k: p[k] - LR * g[k] for k in p}
        break
    p = {k: p[k] - LR * g[k] for k in p}
show("without the check: first NaN loss, week-06 batch", f"{b} ({nan_rows} bad rows of {BATCH})")
show("weights that are NaN one step later", f"{np.mean([np.isnan(p[k]).mean() for k in p]):.0%}")

# ---------------------------------------------------------------------------
# 3. Train in stages
# Never start with the eight-hour run. First prove the gradients, then prove
# the model can learn anything at all, then one shard, then everything.
# ---------------------------------------------------------------------------
print("\n3. Train in stages")
print(f"  validation rows {len(YV):,}, long rides {base_rate:.1%}")
show("validation log loss: predict the base rate", f"{BASELINE:.4f}")
show("validation log loss: the true probabilities", f"{BEST:.4f} (the floor)")

# a) gradient check: analytic gradients against finite differences
p = init_params(SEED)
Xs, ys = XV[:16], YV[:16]
_, g = loss_and_grads(p, Xs, ys)
worst, eps = 0.0, 1e-6
for k in p:
    for i in np.random.default_rng(0).choice(p[k].size, min(5, p[k].size), replace=False):
        old = p[k].flat[i]
        p[k].flat[i] = old + eps
        up = loss_and_grads(p, Xs, ys)[0]
        p[k].flat[i] = old - eps
        down = loss_and_grads(p, Xs, ys)[0]
        p[k].flat[i] = old
        num = (up - down) / (2 * eps)
        worst = max(worst, abs(num - g[k].flat[i]) / max(1e-8, abs(num) + abs(g[k].flat[i])))
show("a) gradient check, worst relative error", f"{worst:.1e}")

# b) overfit one batch: if this fails, nothing bigger will work
p = init_params(SEED)
vel = {k: np.zeros_like(p[k]) for k in p}
Xb, yb, _ = load_shard(SHARDS[0], "train")
Xb, yb = Xb[:64], yb[:64]
for step in range(1500):
    loss, g = loss_and_grads(p, Xb, yb)
    for k in p:
        vel[k] = MOMENTUM * vel[k] - 0.2 * g[k]
        p[k] += vel[k]
    if step == 0:
        start_loss = loss
acc = np.mean(((np.tanh(Xb @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]) > 0) == yb)
show("b) overfit 64 rows: loss at step 0 -> 1,500", f"{start_loss:.3f} -> {loss:.3f} ({acc:.0%} right)")


# c) and d) the real loop: stream shards, one in memory at a time. Every bit of
# randomness is derived from (seed, epoch, shard), not drawn from one running
# generator, so the position in the data is all you need to know to continue.
class Crash(Exception):
    pass


def save_checkpoint(state, step):
    path = CKPT_DIR / f"step-{step:06d}.npz"
    tmp = path.with_suffix(".tmp.npz")
    meta = {k: state[k] for k in ("epoch", "pos", "batch", "step", "seed")}
    meta["manifest"] = MANIFEST_HASH
    np.savez(tmp, **{f"p_{k}": a for k, a in state["p"].items()},
             **{f"v_{k}": a for k, a in state["vel"].items()}, meta=json.dumps(meta))
    os.replace(tmp, path)  # atomic: a crash mid-write never leaves half a checkpoint
    for old in sorted(CKPT_DIR.glob("step-*.npz"))[:-3]:  # keep the last three
        old.unlink()
    return path


def load_checkpoint(path):
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    if meta["manifest"] != MANIFEST_HASH:
        raise ValueError("this checkpoint was trained on different data")
    p = {k[2:]: d[k].copy() for k in d.files if k.startswith("p_")}
    vel = {k[2:]: d[k].copy() for k in d.files if k.startswith("v_")}
    return {"p": p, "vel": vel, **meta}


def train(shards, epochs, state=None, ckpt_every=None, crash_at=None, stop_at=None, shuffle_seed=SEED):
    if state is None:
        p = init_params(SEED)
        state = {"p": p, "vel": {k: np.zeros_like(p[k]) for k in p},
                 "epoch": 0, "pos": 0, "batch": 0, "step": 0, "seed": SEED}
    p, vel = state["p"], state["vel"]
    log = {"step": [], "loss": [], "where": [], "val": [], "ckpt_time": []}
    for epoch in range(state["epoch"], epochs):
        order = np.random.default_rng([shuffle_seed, epoch]).permutation(len(shards))
        for pos in range(state["pos"] if epoch == state["epoch"] else 0, len(shards)):
            X, y, ids = load_shard(shards[order[pos]], "train")
            perm = np.random.default_rng([shuffle_seed, epoch, int(order[pos])]).permutation(len(y))
            n_batches = int(np.ceil(len(y) / BATCH))
            first_b = state["batch"] if (epoch, pos) == (state["epoch"], state["pos"]) else 0
            for b in range(first_b, n_batches):
                if state["step"] == crash_at:
                    raise Crash(state["step"])
                if state["step"] == stop_at:
                    return state, log
                idx = perm[b * BATCH:(b + 1) * BATCH]
                loss, g = loss_and_grads(p, X[idx], y[idx])
                if not np.isfinite(loss):  # the guard: stop loudly, and say where
                    raise FloatingPointError(f"non-finite loss in {shards[order[pos]].name}, batch {b}")
                for k in p:
                    vel[k] = MOMENTUM * vel[k] - LR * g[k]
                    p[k] += vel[k]
                state.update(epoch=epoch, pos=pos, batch=b + 1, step=state["step"] + 1)
                log["step"].append(state["step"])
                log["loss"].append(loss)
                log["where"].append((epoch, shards[order[pos]].name, b, ids[idx]))
                if ckpt_every and state["step"] % ckpt_every == 0:
                    t0 = time.perf_counter()
                    save_checkpoint(state, state["step"])
                    log["ckpt_time"].append(time.perf_counter() - t0)
        log["val"].append(val_loss(p))
    state.update(epoch=epochs, pos=0, batch=0)
    return state, log


t0 = time.perf_counter()
one, log1 = train(SHARDS[:1], 1)
show("c) one shard, one epoch: validation log loss", f"{log1['val'][-1]:.4f} ({log1['step'][-1]:,} steps)")
full, logf = train(SHARDS, EPOCHS, ckpt_every=500)
t_full = time.perf_counter() - t0
TOTAL = logf["step"][-1]
for e, vl in enumerate(logf["val"]):
    show(f"d) all {len(SHARDS)} shards, after epoch {e + 1}: validation log loss", f"{vl:.4f}")
show("   steps in the full run", f"{TOTAL:,} ({t_full:.1f} s)")
show("   share of the gap from base rate to floor closed", f"{(BASELINE - logf['val'][-1]) / (BASELINE - BEST):.0%}")

# ---------------------------------------------------------------------------
# 4. Checkpoints
# Run the same training again, crash it on purpose, and resume from the latest
# checkpoint on disk. Then three resumes that each forget something.
# ---------------------------------------------------------------------------
print("\n4. Checkpoints")
for f in CKPT_DIR.glob("*"):
    f.unlink()
CRASH = 2345
try:
    train(SHARDS, EPOCHS, ckpt_every=500, crash_at=CRASH)
except Crash:
    pass
latest = sorted(CKPT_DIR.glob("step-*.npz"))[-1]
kept = [f.name for f in sorted(CKPT_DIR.glob("step-*.npz"))]
show("crashed at step", f"{CRASH:,}")
show("checkpoints on disk (keep the last three)", ", ".join(kept))
show("size of one checkpoint", f"{latest.stat().st_size / 1e3:.1f} kB")
show("mean time to write one", f"{1e3 * np.mean(logf['ckpt_time']):.1f} ms")


def max_diff(a, b):
    return max(float(np.abs(a["p"][k] - b["p"][k]).max()) for k in a["p"])


resumed = load_checkpoint(latest)
redo = CRASH - resumed["step"]
resumed, _ = train(SHARDS, EPOCHS, state=resumed)
print(f"    {'resume that restores':<42} {'max |weight diff|':>17} {'val log loss':>13}")
print(f"    {'(no crash: the reference run)':<42} {0.0:>17.1e} {val_loss(full['p']):>13.4f}")
print(f"    {'everything':<42} {max_diff(resumed, full):>17.1e} {val_loss(resumed['p']):>13.4f}")

s = load_checkpoint(latest)
s["vel"] = {k: np.zeros_like(a) for k, a in s["vel"].items()}
r, _ = train(SHARDS, EPOCHS, state=s)
print(f"    {'weights and position, not momentum':<42} {max_diff(r, full):>17.1e} {val_loss(r['p']):>13.4f}")
s = load_checkpoint(latest)
r, _ = train(SHARDS, EPOCHS, state=s, shuffle_seed=SEED + 1000)  # as if seeded from the clock
print(f"    {'weights and momentum, a fresh shuffle':<42} {max_diff(r, full):>17.1e} {val_loss(r['p']):>13.4f}")
s = load_checkpoint(latest)
s.update(epoch=0, pos=0, batch=0)
s["vel"] = {k: np.zeros_like(a) for k, a in s["vel"].items()}
r, _ = train(SHARDS, EPOCHS, state=s)
print(f"    {'weights only, restart the epoch list':<42} {max_diff(r, full):>17.1e} {val_loss(r['p']):>13.4f}")
show("steps redone after the crash", f"{redo} (of {CRASH:,})")
show("steps redone with no checkpoints at all", f"{CRASH:,}")

print("\n    checkpoint every   checkpoints written   disk written   worst-case steps redone")
size = latest.stat().st_size
for every in (50, 500, 5000):
    n = TOTAL // every
    print(f"    {every:>15,} {n:>21,} {n * size / 1e6:>12.1f} MB {min(every, TOTAL) - 1:>25,}")

# ---------------------------------------------------------------------------
# 5. Replay
# Something odd happened at one step: here, the biggest batch loss in the second
# epoch. Find the checkpoint before it, run forward to that step, and look.
# ---------------------------------------------------------------------------
print("\n5. Replay")
steps = np.array(logf["step"])
losses = np.array(logf["loss"])
second = steps > TOTAL // 2
spike = int(steps[second][np.argmax(losses[second])])
for f in CKPT_DIR.glob("*"):
    f.unlink()
train(SHARDS, EPOCHS, ckpt_every=500, stop_at=spike + 1)  # in real life these files already exist
before = max(int(f.stem.split("-")[1]) for f in CKPT_DIR.glob("step-*.npz") if int(f.stem.split("-")[1]) < spike)
t0 = time.perf_counter()
train(SHARDS, EPOCHS, stop_at=spike)
from_zero_s = time.perf_counter() - t0
t0 = time.perf_counter()
_, rlog = train(SHARDS, EPOCHS, state=load_checkpoint(CKPT_DIR / f"step-{before:06d}.npz"), stop_at=spike)
replay_s = time.perf_counter() - t0
epoch, shard, b, ids = logf["where"][spike - 1]
show("biggest batch loss in epoch 2", f"step {spike:,}: {losses[spike - 1]:.6f}")
show("replayed from checkpoint", f"step {before:,}: {rlog['loss'][-1]:.6f} (same: {rlog['loss'][-1] == losses[spike - 1]})")
show("replay took", f"{spike - before} steps, {replay_s:.2f} s (from step 0: {spike:,} steps, {from_zero_s:.2f} s)")
show("where that batch came from", f"{shard}, batch {b}, ride ids {ids.min():,}-{ids.max():,}")
Xa, ya, ida = load_shard(SHARD_DIR / shard, "train")
in_batch = np.isin(ida, ids)
show("long rides in that batch vs its shard", f"{ya[in_batch].mean():.1%} vs {ya.mean():.1%}")

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
ema, smooth = losses[0], []
for x in losses:
    ema = 0.98 * ema + 0.02 * x
    smooth.append(ema)
ax1.plot(steps, losses, color="0.8", lw=0.5, label="batch loss")
ax1.plot(steps, smooth, color="tab:blue", label="moving average")
ax1.axhline(BASELINE, color="k", ls=":", label="base rate")
ax1.axhline(BEST, color="tab:purple", ls=":", label="floor (true probabilities)")
ax1.axvline(CRASH, color="tab:red", ls="--", label=f"crash at step {CRASH:,}")
ax1.axvline(CRASH - redo, color="tab:green", ls="--", label=f"resumed from step {CRASH - redo:,}")
ax1.scatter([spike], [losses[spike - 1]], color="tab:orange", zorder=3, label="replayed step")
ax1.set_xlabel("step")
ax1.set_ylabel("log loss")
ax1.set_ylim(0.35, 0.9)
ax1.set_title("Training, shard by shard")
ax1.legend(fontsize=7)
names = ["base rate", "one shard", "epoch 1", "epoch 2"]
vals = [BASELINE, log1["val"][-1]] + logf["val"]
ax2.bar(names, vals, color=["0.6", "tab:blue", "tab:blue", "tab:blue"])
for i, x in enumerate(vals):
    ax2.text(i, x + 0.003, f"{x:.4f}", ha="center", fontsize=8)
ax2.axhline(BEST, color="tab:purple", ls=":", label="floor (true probabilities)")
ax2.legend(fontsize=7)
ax2.set_ylim(BEST - 0.03, BASELINE + 0.03)
ax2.set_ylabel("validation log loss")
ax2.set_title("Each stage earns the next")
fig.tight_layout()
fig.savefig(OUT / "training.png", dpi=120)
print("\nSaved output/training.png")
