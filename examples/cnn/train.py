"""Step 2, on the RDK: python3 train.py <out dir of compile.py> <cifar-10-python.tar.gz> [epochs]"""

import pickle
import sys
import tarfile
import time

import numpy as np

import bputrain as bt


def load_cifar10(path):
    with tarfile.open(path) as tar:
        files = {m.name.split("/")[-1]: pickle.load(tar.extractfile(m), encoding="bytes")
                 for m in tar if "_batch" in m.name}
    test = files.pop("test_batch")
    x = np.concatenate([files[k][b"data"] for k in sorted(files)])
    y = np.concatenate([files[k][b"labels"] for k in sorted(files)])
    return x.reshape(-1, 3, 32, 32), y, test[b"data"].reshape(-1, 3, 32, 32), np.array(test[b"labels"])


def images(x, rng=None):
    """uint8 -> floats in [-1, 1]; with rng, half of the images are mirrored."""
    x = x.astype(np.float32) / 127.5 - 1
    if rng is not None:
        flip = rng.random(len(x)) < 0.5
        x[flip] = x[flip, :, :, ::-1]
    return x


if __name__ == "__main__":
    x, y, x_test, y_test = load_cifar10(sys.argv[2])
    trainer, rng = bt.Trainer(sys.argv[1]), np.random.default_rng()
    size, epochs = trainer.meta["x"][0], int(sys.argv[3]) if len(sys.argv) > 3 else 15
    for epoch in range(epochs):
        start, order = time.perf_counter(), rng.permutation(len(x))
        lr = 1e-3 * (1 - epoch / epochs)
        batches = ((images(x[b], rng), y[b]) for b in order[:len(x) // size * size].reshape(-1, size))
        for xb, yb in bt.prefetch(batches, trainer):
            loss = trainer.step(xb, yb, lr=lr)
        seconds = time.perf_counter() - start
        accuracy = (trainer.predict(images(x_test)).argmax(-1) == y_test).mean()
        print(f"epoch {epoch + 1}: {seconds:.2f} s, last loss {loss:.4f}, test accuracy {100 * accuracy:.2f}%", flush=True)
    trainer.save("cnn.npz")
