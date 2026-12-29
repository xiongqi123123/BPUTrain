"""Time to 97% on MNIST, BPU against CPU or GPU: same random weights, same batches.

  export PYTHONPATH=.:examples
  python tests/bench_mnist.py bpu <mnist dir> <compiled dir> [seeds]
  OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=1 python tests/bench_mnist.py cpu <mnist dir> - [seeds]
  python tests/bench_mnist.py cuda <mnist dir> - [seeds]          any machine with an NVIDIA GPU, data already on it
Times cover batch preparation and training, not the test after each epoch. "cores" is CPU time / wall time.
"""

import os
import sys
import tempfile
import time

import numpy as np
import torch
from mnist_compile import build
from mnist_train import load_mnist

import bputrain as bt

LR, MOMENTUM, BATCH, EPOCHS, GOAL = 0.1, 0.9, 512, 5, 0.97


def pytorch(model, _):
    opt, ce = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM), torch.nn.CrossEntropyLoss()

    def step(x, y):
        opt.zero_grad()
        ce(model(torch.as_tensor(x)), torch.as_tensor(y)).backward()
        opt.step()

    def predict(x):
        with torch.no_grad():
            return model(torch.as_tensor(x)).cpu().numpy()

    return step, predict


def bpu(model, trainer):
    with tempfile.TemporaryDirectory() as d:
        np.savez(os.path.join(d, "w.npz"), **{k: v.numpy() for k, v in model.state_dict().items()})
        trainer.load(os.path.join(d, "w.npz"))
    return lambda x, y: trainer.step(x, y, lr=LR), trainer.predict


if __name__ == "__main__":
    kind, data, compiled = sys.argv[1:4]
    x, y, xt, yt = load_mnist(data)
    sync = torch.cuda.synchronize if kind == "cuda" else lambda: None
    if kind == "cuda":
        x, y, xt = (torch.from_numpy(a).cuda() for a in (x, y, xt))
        print(torch.cuda.get_device_name(), "torch", torch.__version__)
    trainer = bt.Trainer(compiled) if kind == "bpu" else None
    rows = []
    for seed in range(int(sys.argv[4]) if len(sys.argv) > 4 else 5):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = build().cuda() if kind == "cuda" else build()
        step, predict = (bpu if kind == "bpu" else pytorch)(model, trainer)
        accuracy = lambda: (predict(xt).argmax(-1) == yt).mean()
        before, wall, busy, goal = accuracy(), 0.0, 0.0, None
        for epoch in range(EPOCHS):
            t, c = time.perf_counter(), time.process_time()
            order = rng.permutation(len(x))
            if kind == "cuda":
                order = torch.from_numpy(order).cuda()
            for i in range(0, len(x) - BATCH + 1, BATCH):
                b = order[i:i + BATCH]
                step(x[b], y[b])
            sync()
            wall, busy = wall + time.perf_counter() - t, busy + time.process_time() - c
            acc = accuracy()
            if goal is None and acc >= GOAL:
                goal = (wall, epoch + 1)
        steps = EPOCHS * (len(x) // BATCH)
        rows.append((goal[0] if goal else np.nan, wall, acc, wall / steps * 1e3, busy / wall))
        print(f"{kind} seed {seed}: {100 * before:.1f}% before, 97% after {goal and f'{goal[0]:.2f} s (epoch {goal[1]})'}, "
              f"{EPOCHS} epochs {wall:.2f} s, {100 * acc:.2f}%", flush=True)
    m = np.mean(rows, 0)
    print(f"{kind} mean: 97% after {m[0]:.2f} s, {EPOCHS} epochs {m[1]:.2f} s, {100 * m[2]:.2f}%, "
          f"{m[3]:.2f} ms per step with batch preparation, {m[4]:.1f} CPU cores", flush=True)
