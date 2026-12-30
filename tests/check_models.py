"""Board side of the checks (system python on the S600): bt.Trainer against the PyTorch numbers in ref.npz.

  PYTHONPATH=. python3 tests/check_models.py <model dir>...
Fails if a gradient has cos < 0.96 to autograd (rounding activations to int8 already moves the first layer of a CNN to
0.968-0.989, depending on the random numbers), if 40 training steps move a weight elsewhere or 12% less or more than in
PyTorch (int8 alone: cos down to 0.978 in the windows model, again depending on the random numbers), if a reloaded checkpoint
predicts something else, if prefetch with the trainer changes a number, if bad input is accepted, or if running statistics
are off by 0.3% (means: of the standard deviation) after the first step, or long after a few batches of huge inputs. With
batch normalization, int8 alone moves small gradients to 0.95 and weights to 0.94 and 12%.
A bias in front of it has no gradient; it must stay within 1% of where it was.
"""

import os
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


def check(d):
    t, ref = bt.Trainer(d), np.load(os.path.join(d, "ref.npz"))
    x, lr = ref["x"], float(ref["lr"])
    ys = [ref[f"y{i}"] for i in range(len(t.meta["y"]))]
    y = lambda i, cut=None: ys[0][i][:cut] if t.meta["single"]["y"] else [v[i][:cut] for v in ys]
    predict = lambda t, x: [t.predict(x)] if t.meta["single"]["outs"] else t.predict(x)
    names = [p[0] for p in t.meta["params"]]
    weights = lambda: [t.state_dict()[n] for n in names]
    w0 = weights()
    outs = max(norm(v - ref[f"out{i}"]) / norm(ref[f"out{i}"]) for i, v in enumerate(predict(t, x[0])))
    losses, stats, wd = [], [n for n, _ in t.meta["stats"]], float(ref["wd"]) / t.meta["scale"]
    apart = lambda a, b: np.max([norm(a[k] - b[k]) / norm(np.sqrt(b[k[:-4] + "var"]) if k.endswith("mean") else b[k])
                                 for k in stats] or 0)
    for i in range(len(ref["losses"])):
        losses.append(t.step(x[i % len(x)], y(i % len(x)), lr=lr))
        if i == 0:  # slots started at 0: v is now the gradient, m a part of it, s its size; without slots use the update
            slot = next(iter(t.meta["slots"]), None)
            g = []
            for j, w in enumerate(weights()):
                v = w0[j] - w if slot is None else t._session.read(f"{slot}{j}", w.shape).astype(np.float64)
                v = v * np.sign(w0[j] - w) if slot == "s" else v / (1 - t.meta["betas"][0]) if slot == "m" else v
                g.append(cos(v - wd * w0[j] if slot else v, ref[f"g{j}"]))
            off = apart(t.state_dict(), ref)
    w1 = weights()
    move = [cos(w1[j] - w0[j], ref[f"w{j}"] - w0[j]) for j in range(len(names))]
    size = [norm(w1[j] - w0[j]) / max(norm(ref[f"w{j}"] - w0[j]), 1e-30) for j in range(len(names))]
    err = np.abs(np.array(losses) - ref["losses"])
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
    if "ids" in t.meta:
        strict = strict and all(raises(t.step, z, y(0), lr=lr) for z in (x[0] * 0 + t.meta["words"], x[0] - 9, x[0] * 1.0))
    low_g, low_move, most = (0.93, 0.9, 0.15) if stats else (0.96, 0.97, 0.12)
    ok = min(g) > low_g and min(move) > low_move and max(abs(s - 1) for s in size) < most and err.max() < 0.05
    ok = ok and same and ahead and strict and still and off < 0.003
    print(f"    {'PASS' if ok else 'FAIL'} (checkpoint {same}, prefetch {ahead}, bad input rejected {strict})", flush=True)
    return ok


if __name__ == "__main__":
    ok = [check(d) for d in sys.argv[1:]]
    sys.exit(not all(ok))
