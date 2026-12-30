"""Training time of the ViT on CIFAR-10, BPU against CPU or GPU: same random weights, same batches.

  python3 bench.py bpu <cifar-10-python.tar.gz> <compiled dir> [epochs] [seconds] [seed]
  OPENBLAS_NUM_THREADS=12 OMP_NUM_THREADS=6 python3 bench.py cpu <cifar-10-python.tar.gz> - [epochs] [seconds] [seed]
  python3 bench.py cuda <cifar-10-python.tar.gz> - [epochs] [seconds] [seed]
Times cover batch preparation and training, not the test after each epoch. With seconds, only the time per step is
measured, for that long. "cores" is CPU time / wall time. seed: of the weights and the batches, 0 by default.
"""

import os
import sys
import tempfile
import time

import numpy as np
import torch
from compile import BATCH, DECAY, groups
from model import build
from train import EPOCHS, images, load_cifar10, rate

import bputrain as bt


def pytorch(model, device):
    model, ce = model.to(device), torch.nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(groups(model), weight_decay=DECAY)

    def step(x, y, lr):
        model.train()
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad()
        ce(model(torch.from_numpy(x).to(device)), torch.from_numpy(y).to(device)).backward()
        opt.step()

    def predict(x):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(torch.from_numpy(p).to(device)).cpu() for p in np.split(x, 10)]).numpy()

    return step, predict


def bpu(model, trainer):
    with tempfile.TemporaryDirectory() as d:
        np.savez(os.path.join(d, "w.npz"), **{k: v.numpy() for k, v in model.state_dict().items()})
        trainer.load(os.path.join(d, "w.npz"))
    return trainer.step, trainer.predict


if __name__ == "__main__":
    kind, data, compiled = sys.argv[1:4]
    epochs, limit = int(sys.argv[4]) if len(sys.argv) > 4 else EPOCHS, float(sys.argv[5]) if len(sys.argv) > 5 else np.inf
    seed = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    x, y, x_test, y_test = load_cifar10(data)
    x_test = images(x_test)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    trainer = bt.Trainer(compiled) if kind == "bpu" else None
    step, predict = bpu(build(), trainer) if trainer else pytorch(build(), kind)
    wall = busy = steps = 0
    for epoch in range(epochs):
        t, c, order = time.perf_counter(), time.process_time(), rng.permutation(len(x))
        batches = ((images(x[b], rng), y[b]) for b in order[:len(x) // BATCH * BATCH].reshape(-1, BATCH))
        for i, (xb, yb) in enumerate(bt.prefetch(batches, trainer)):
            step(xb, yb, lr=rate((epoch + i * BATCH / len(x)) / epochs))
            steps += 1
            if time.perf_counter() - t > limit:
                break
        if kind == "cuda":
            torch.cuda.synchronize()
        wall, busy = wall + time.perf_counter() - t, busy + time.process_time() - c
        if limit < np.inf:
            break
        print(f"{kind} epoch {epoch + 1}: {wall:.2f} s, {100 * (predict(x_test).argmax(-1) == y_test).mean():.2f}%", flush=True)
    print(f"{kind}: {steps} steps, {wall / steps * 1e3:.2f} ms per step with batch preparation, {busy / wall:.1f} CPU cores")
