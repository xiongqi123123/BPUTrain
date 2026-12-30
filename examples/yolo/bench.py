"""Training time and accuracy of the detector on VOC, BPU against CPU or GPU: same random weights, same batches.

  python3 bench.py bpu <directory with the tar files of VOC> <compiled dir> [epochs] [seconds]
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16 python3 bench.py cpu <directory with the tar files of VOC> - [epochs] [seconds]
  python3 bench.py cuda <directory with the tar files of VOC> - [epochs] [seconds]
Times cover batch preparation and training, not the test after every 10 epochs. With seconds, only the time per step is
measured, for that long. "cores" is CPU time / wall time, with the processes that prepare the batches.
"""

import os
import resource
import sys
import tempfile
import time

import numpy as np
import torch
from compile import BATCH, SIZE
from data import CLASSES
from loss import Loss
from model import Detector
from train import load_voc, rate, score, shuffled

import bputrain as bt


def pytorch(model, at, device):
    model, loss = model.to(device), Loss(at, len(CLASSES)).to(device)
    opt = torch.optim.SGD(model.parameters(), momentum=0.937, weight_decay=5e-4)

    def step(x, y, lr):
        model.train()
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad()
        loss(model(torch.from_numpy(x).to(device)), torch.from_numpy(y).to(device)).backward()
        opt.step()

    def predict(x):
        model.eval()
        with torch.no_grad():
            return model(torch.from_numpy(x).to(device)).cpu().numpy()

    return step, predict


def bpu(model, trainer):
    with tempfile.TemporaryDirectory() as d:
        np.savez(os.path.join(d, "w.npz"), **{k: v.numpy() for k, v in model.state_dict().items()})
        trainer.load(os.path.join(d, "w.npz"))
    return trainer.step, trainer.predict


def children():
    """CPU time of all processes that this one has started and that have ended."""
    return sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2])


if __name__ == "__main__":
    kind, data, compiled = sys.argv[1:4]
    epochs, limit = int(sys.argv[4]) if len(sys.argv) > 4 else 100, float(sys.argv[5]) if len(sys.argv) > 5 else np.inf
    train, test = load_voc(data, SIZE, BATCH)
    torch.manual_seed(0)
    model, trainer = Detector(len(CLASSES)), bt.Trainer(compiled) if kind == "bpu" else None
    step, predict = bpu(model, trainer) if trainer else pytorch(model, train.at, kind)
    wall, busy, steps = 0, -children(), 0
    for epoch in range(epochs):
        t, c, order = time.perf_counter(), time.process_time(), shuffled(len(train.data), BATCH, epoch)
        for i, (x, y) in enumerate(bt.prefetch(train(order, seed=epoch), trainer)):
            step(x, y, lr=rate((epoch + i / len(order)) / epochs, epochs))
            steps += 1
            if time.perf_counter() - t > limit:
                break
        if kind == "cuda":
            torch.cuda.synchronize()
        wall, busy = wall + time.perf_counter() - t, busy + time.process_time() - c
        if limit < np.inf:
            break
        if (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print(f"{kind} epoch {epoch + 1}: {wall:.0f} s, mAP50 {100 * score(predict, test):.2f}%", flush=True)
    train.pool.shutdown(cancel_futures=True)
    busy += children()
    print(f"{kind}: {steps} steps, {wall / steps * 1e3:.2f} ms per step with batch preparation, {busy / wall:.1f} CPU cores")
