"""Board side of the checks (system python on the S600): bt.Trainer against the PyTorch numbers in ref.npz.

  PYTHONPATH=. python3 tests/check_models.py <model dir>...
Fails if a gradient has cos < 0.96 to autograd (rounding activations to int8 already moves the first layer of a CNN to
0.968-0.989, depending on the random numbers), if 40 training steps move a weight elsewhere or 12% less or more than in
PyTorch (int8 alone: cos down to 0.978 in the windows model, again depending on the random numbers), if a reloaded checkpoint
predicts something else, if prefetch with the trainer or a second trainer changes a number, if bad input is accepted, or if
running statistics are off by 0.3% (means: of the standard deviation) after the first step, or long after a few batches of
huge inputs. With batch normalization, int8 alone moves small gradients to 0.95 and weights to 0.94 and 12%.
A bias in front of it has no gradient; it must stay within 1% of where it was. Where a gradient is 0, weights may move
in any way.
"""

import os
import subprocess
import sys
import tempfile

import numpy as np

import bputrain as bt

f8 = lambda a: np.asarray(a, np.float64).ravel()
norm = lambda a: np.linalg.norm(f8(a))


def cos(a, b):
    a, b = f8(a), f8(b)
    return a @ b / norm(a) / norm(b)


def raises(f, *a, **k):
    try:
        f(*a, **k)
    except (ValueError, RuntimeError):
        return True
    return False


def go_on(d, state, out):
    """Steps 5 to 9 after what is in the file state."""
    t, ref = bt.Trainer(d, seed=5), np.load(os.path.join(d, "ref.npz"))
    t.load(state)
    ys = [ref[f"y{i}"] for i in range(len(t.meta["y"])) if f"y{i}" in ref]  # not the one Trainer makes
    for i in range(5, 10):
        i %= len(ref["x"])
        t.step(ref["x"][i], ys[0][i] if t.meta["single"]["y"] else [v[i] for v in ys], lr=float(ref["lr"]))
    t.save(out, resume=True)


def check(d):
    t, ref = bt.Trainer(d), np.load(os.path.join(d, "ref.npz"))
    x, lr = ref["x"], float(ref["lr"])
    ys = [ref[f"y{i}"] for i in range(len(t.meta["y"])) if f"y{i}" in ref]  # not the one Trainer makes
    y = lambda i, cut=None: ys[0][i][:cut] if t.meta["single"]["y"] else [v[i][:cut] for v in ys]
    predict = lambda t, x: [t.predict(x)] if t.meta["single"]["outs"] else t.predict(x)
    names = [p[0] for p in t.meta["params"]]
    weights = lambda: [t.state_dict()[n] for n in names]
    w0 = weights()
    outs = max(norm(v - ref[f"out{i}"]) / norm(ref[f"out{i}"]) for i, v in enumerate(predict(t, x[0])))
    losses, stats = [], [n for n, _ in t.meta["stats"]]
    wd = np.broadcast_to(ref["wd"], len(names)) / t.meta["scale"]  # one for each parameter, or for all
    apart = lambda a, b: np.max([norm(a[k] - b[k]) / norm(np.sqrt(b[k[:-4] + "var"]) if k.endswith("mean") else b[k])
                                 for k in stats] or 0)
    norms = []  # of the gradients, with clip_grad_norm
    for i in range(len(ref["losses"])):
        losses.append(t.step(x[i % len(x)], y(i % len(x)), lr=lr))
        norms.append(t.grad_norm)
        if i == 0:  # slots started at 0: v is now the gradient, m a part of it, s its size; without slots use the update
            slot = next(iter(t.meta["slots"]), None)
            g = []
            for j, w in enumerate(weights()):
                v = w0[j] - w if slot is None else t._session.read(f"{slot}{j}", w.shape).astype(np.float64)
                v = v * np.sign(w0[j] - w) if slot == "s" else v / (1 - t.meta["betas"][0]) if slot == "m" else v
                g.append(cos(v - wd[j] * w0[j] if slot else v, ref[f"g{j}"]))
            off = apart(t.state_dict(), ref)
    w1 = weights()
    frozen = all(np.array_equal(w1[j], w0[j]) for j in ref["frozen"]) if "frozen" in ref.files else None  # lr_scale 0
    # Where the gradient is 0, as for the bias of the keys in attention, PyTorch has rounding errors, and Adam makes steps
    # of them as large as any other: those numbers do not count
    live = [np.abs(ref[f"g{j}"]) >= 1e-6 * np.abs(ref[f"g{j}"]).max() for j in range(len(names))]
    move = [cos((w1[j] - w0[j])[k], (ref[f"w{j}"] - w0[j])[k]) for j, k in enumerate(live)]
    size = [norm((w1[j] - w0[j])[k]) / max(norm((ref[f"w{j}"] - w0[j])[k]), 1e-30) for j, k in enumerate(live)]
    err = np.abs(np.array(losses) - ref["losses"])
    # of grad_norm, in the first step, where the weights are the same, and in all, where they drift apart as the losses do
    clip = np.abs(np.array(norms) / ref["norms"] - 1) if "norms" in ref.files else None
    idle = [norm(ref[f"w{j}"] - w0[j]) < 1e-4 * norm(w0[j]) for j in range(len(names))]
    still = all(norm(w1[j] - w0[j]) < 0.01 * norm(w0[j]) for j in range(len(names)) if idle[j])
    g, move, size = ([v for v, i in zip(a, idle) if not i] for a in (g, move, size))
    names = [n for n, i in zip(names, idle) if not i]
    print(f"{os.path.basename(d.rstrip('/'))}: predict rel err {outs:.4f} | loss {losses[0]:.4f} -> {losses[-1]:.4f}, "
          f"torch {ref['losses'][0]:.4f} -> {ref['losses'][-1]:.4f}, max diff {err.max():.4f}")
    for n, a, b, c in zip(names, g, move, size):
        print(f"    {n:12s} gradient cos {a:.4f} | movement after {len(losses)} steps cos {b:.4f}, size {c:.4f}")

    with tempfile.TemporaryDirectory() as tmp:  # a fresh trainer must continue from the checkpoint
        f = os.path.join(tmp, "w.npz")
        t.save(f)
        u = bt.Trainer(d)
        u.load(f)
        n = len(x[0]) + 3  # not a multiple of the batch
        z = np.concatenate([x[0], x[1]])[:n]
        same = all(np.array_equal(a, b) and len(a) == n for a, b in zip(predict(u, z), predict(t, z)))
        runs = []
        for trainer in None, t:
            t.load(f)
            batches = [(x[i % len(x)], y(i % len(x))) for i in range(6)]
            runs.append([*(t.step(*b, lr=lr) for b in bt.prefetch(batches, trainer)), *t.state_dict().values()])
        ahead = all(np.array_equal(a, b) for a, b in zip(*runs))
        t.load(f), u.load(f)
        runs = [], []
        for b in batches:  # two trainers in one process take turns
            for trainer, run in zip((t, u), runs):
                run += [trainer.step(*b, lr=lr), *predict(trainer, z)]
        turns = all(np.array_equal(a, b) for a, b in zip(*runs))
    if stats:
        for i in range(600):
            if i == 300:
                before = t.state_dict()
            t.step(x[0] * (2000 if 300 <= i < 303 else 1), y(0), lr=0)
        late = apart(t.state_dict(), before)
        print(f"    {len(stats)} running statistics, off by {off:.5f} after the first step, {late:.5f} long after huge inputs")
        off = np.max([off, late])
    bad = np.full(ys[0][0].shape, t.meta["classes"] or 5000)
    strict = raises(t.step, x[0], bad if t.meta["single"]["y"] else [bad, *y(0)[1:]], lr=lr)
    strict = strict and raises(t.step, x[0][:-1], y(0, -1), lr=lr)
    if not t.meta["single"]["y"]:
        strict = strict and raises(t.step, x[0], y(0)[:-1], lr=lr)
    if "ids" in t.meta:
        strict = strict and all(raises(t.step, z, y(0), lr=lr) for z in (x[0] * 0 + t.meta["words"], x[0] - 9, x[0] * 1.0))
    with tempfile.TemporaryDirectory() as tmp:  # 5 steps, and 5 more in a new process, must be the same as 10
        mid, end, new = (os.path.join(tmp, f) for f in ("mid.npz", "end.npz", "new.npz"))
        for i in range(10):
            if i == 5:
                t.save(mid, resume=True)
            t.step(x[i % len(x)], y(i % len(x)), lr=lr)
        t.save(end, resume=True)
        with np.load(mid) as f:
            np.savez(new, **{**f, "resume": str(f["resume"]).replace('"scale": ', '"scale": 1')})
        strict = strict and raises(t.load, new)
        t.close()  # tasks of two trainers at once may be too many for the BPU
        subprocess.run([sys.executable, __file__, "-", d, mid, new], check=True)
        with np.load(end) as a, np.load(new) as b:
            exact = a.files == b.files and all(np.array_equal(a[k], b[k]) for k in a.files)
    if "noise" in t.meta:  # the seed and the steps since the weights were loaded decide what is random, nothing else
        runs = []
        for seed, before in (0, 0), (0, 0), (0, 2), (1, 0):
            u = bt.Trainer(d, seed)
            with tempfile.TemporaryDirectory() as tmp:
                u.save(f := os.path.join(tmp, "w.npz"))
                for i in range(before):
                    u.step(x[i], y(i), lr=lr)
                u.load(f)  # always: where r is half a step of p, p and r may come back split in the other way
            for i in range(3):
                u.step(x[i], y(i), lr=lr)
            runs.append(np.concatenate([v.ravel() for v in u.state_dict().values()]))
            u.close()
        equal = [np.array_equal(runs[0], r) for r in runs[1:]]
        print(f"    same as the first run: a second {equal[0]}, after other steps {equal[1]}, with seed 1 {equal[2]}")
        same = same and equal == [True, True, False]
    twin = None
    if os.path.isdir(plain := os.path.join(d, "plain")):  # clip_grad_norm that never clips changes nothing
        runs = []
        for path in d, plain:
            u = bt.Trainer(path)
            runs.append([u.step(x[i % len(x)], y(i % len(x)), lr=lr) for i in range(10)] + list(u.state_dict().values()))
            u.close()
        twin = all(np.array_equal(a, b) for a, b in zip(*runs))
    low_g, low_move, most = (0.93, 0.9, 0.15) if stats else (0.96, 0.97, 0.12)
    ok = min(g) > low_g and min(move) > low_move and max(abs(s - 1) for s in size) < most and err.max() < 0.05
    ok = ok and same and ahead and turns and exact and strict and still and frozen is not False and off < 0.003
    ok = ok and (clip is None or clip[0] < 0.005 and clip.max() < 0.02) and twin is not False
    print(f"    {'PASS' if ok else 'FAIL'} (checkpoint {same}, prefetch {ahead}, two at once {turns}, resumed {exact}, "
          f"bad input rejected {strict}{'' if frozen is None else f', lr_scale 0 unchanged {frozen}'}"
          f"{'' if clip is None else f', grad_norm off by {clip[0]:.4f} at first, {clip.max():.4f} at most'}"
          f"{'' if twin is None else f', same as without clipping {twin}'})", flush=True)
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "-":  # see check
        sys.exit(go_on(*sys.argv[2:]))
    ok = [check(d) for d in sys.argv[1:]]
    sys.exit(not all(ok))
