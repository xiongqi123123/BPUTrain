"""Board side of the checks (system python on the S600): bt.Trainer against the PyTorch numbers in ref.npz.

  PYTHONPATH=. python3 tests/check_models.py <model dir>...
Fails if a gradient has cos < 0.96 to autograd (rounding activations to int8 already moves the first layer of a CNN to
0.968-0.989, depending on the random numbers), if 40 training steps move a weight elsewhere or 12% less or more than in
PyTorch (int8 alone: up to 10% in the windows model, again depending on the random numbers), if a reloaded checkpoint
predicts something else, or if bad input is accepted.
"""

import os
import sys
import tempfile

import numpy as np

import bputrain as bt

f8 = lambda a: np.asarray(a, np.float64).ravel()


def cos(a, b):
    a, b = f8(a), f8(b)
    return a @ b / np.linalg.norm(a) / np.linalg.norm(b)


def raises(f, *a, **k):
    try:
        f(*a, **k)
    except (ValueError, RuntimeError):
        return True
    return False


def check(d):
    t, ref = bt.Trainer(d), np.load(os.path.join(d, "ref.npz"))
    x, y, lr = ref["x"], ref["y"], float(ref["lr"])
    names, w0 = [p[0] for p in t.meta["params"]], list(t.state_dict().values())
    out = t.predict(x[0])
    logit = np.linalg.norm(out - ref["logits"]) / np.linalg.norm(ref["logits"])
    losses, g = [], None
    for i in range(len(ref["losses"])):
        losses.append(t.step(x[i % len(x)], y[i % len(x)], lr=lr))
        if i == 0:  # the first slot, v or m, starts at 0 and is now a multiple of the gradient; without slots use the update
            g = [cos(t._session.read(f"{t.meta['slots'][0]}{j}", w.shape) if t.meta["slots"] else w0[j] - w, ref[f"g{j}"])
                 for j, w in enumerate(t.state_dict().values())]
    w1 = list(t.state_dict().values())
    move = [cos(w1[j] - w0[j], ref[f"w{j}"] - w0[j]) for j in range(len(names))]
    size = [np.linalg.norm(f8(w1[j] - w0[j])) / np.linalg.norm(f8(ref[f"w{j}"] - w0[j])) for j in range(len(names))]
    err = np.abs(np.array(losses) - ref["losses"])
    print(f"{os.path.basename(d.rstrip('/'))}: predict rel err {logit:.4f} | loss {losses[0]:.4f} -> {losses[-1]:.4f}, "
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
        same = np.array_equal(u.predict(z), t.predict(z)) and len(u.predict(z)) == n
    bad = y[0].copy()
    bad[0] = t.meta["classes"]
    strict = raises(t.step, x[0], bad, lr=lr) and raises(t.step, x[0][:-1], y[0][:-1], lr=lr)
    ok = min(g) > 0.96 and min(move) > 0.98 and max(abs(s - 1) for s in size) < 0.12 and err.max() < 0.05 and same and strict
    print(f"    {'PASS' if ok else 'FAIL'} (checkpoint {same}, bad input rejected {strict})", flush=True)
    return ok


if __name__ == "__main__":
    ok = [check(d) for d in sys.argv[1:]]
    sys.exit(not all(ok))
