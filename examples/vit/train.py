"""Step 2, on the RDK: python3 train.py <out dir of compile.py> <cifar-10-python.tar.gz> [epochs]"""

import pickle
import sys
import tarfile
import time

import numpy as np

import bputrain as bt

PEAK, EPOCHS = 1e-3, 40
MEAN, STD = (np.float32(v).reshape(3, 1, 1) for v in ((125.3, 123.0, 113.9), (63.0, 62.1, 66.7)))


def load_cifar10(path):
    with tarfile.open(path) as tar:
        files = {m.name.split("/")[-1]: pickle.load(tar.extractfile(m), encoding="bytes")
                 for m in tar if "_batch" in m.name}
    test = files.pop("test_batch")
    x = np.concatenate([files[k][b"data"] for k in sorted(files)])
    y = np.concatenate([files[k][b"labels"] for k in sorted(files)])
    return x.reshape(-1, 3, 32, 32), y, test[b"data"].reshape(-1, 3, 32, 32), np.array(test[b"labels"])


def images(x, rng=None):
    """uint8 -> normalized floats; with rng, moved by up to 4 pixels in each direction and half of them mirrored."""
    if rng is not None:
        n, i = len(x), np.arange(len(x))
        x = np.pad(x, ((0, 0), (0, 0), (4, 4), (4, 4)))
        moved = np.lib.stride_tricks.sliding_window_view(x, (32, 32), (2, 3))
        x = moved[i, :, rng.integers(9, size=n), rng.integers(9, size=n)]
        flip = rng.random(n) < 0.5
        x[flip] = x[flip, :, :, ::-1]
    return (x - MEAN) / STD


def rate(done):
    """Learning rate after this share of the training: up for a fifth of it, then down to 0."""
    return PEAK * min(done / 0.2, (1 - done) / 0.8)


if __name__ == "__main__":
    x, y, x_test, y_test = load_cifar10(sys.argv[2])
    trainer, rng = bt.Trainer(sys.argv[1]), np.random.default_rng()
    size, epochs = trainer.meta["x"][0], int(sys.argv[3]) if len(sys.argv) > 3 else EPOCHS
    steps = len(x) // size
    for epoch in range(epochs):
        start, order = time.perf_counter(), rng.permutation(len(x))
        batches = ((images(x[b], rng), y[b]) for b in order[:steps * size].reshape(steps, size))
        for i, (xb, yb) in enumerate(bt.prefetch(batches, trainer)):
            loss = trainer.step(xb, yb, lr=rate((epoch + i / steps) / epochs))
        seconds = time.perf_counter() - start
        accuracy = (trainer.predict(images(x_test)).argmax(-1) == y_test).mean()
        print(f"epoch {epoch + 1}: {seconds:.2f} s, last loss {loss:.4f}, test accuracy {100 * accuracy:.2f}%", flush=True)
    trainer.save("vit.npz")
