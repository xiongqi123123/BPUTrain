"""Step 2, on the RDK: python3 train.py <out dir of compile.py> <dir with the four MNIST .gz files>"""

import gzip
import os
import sys
import time

import numpy as np

import bputrain as bt


def load_mnist(path):
    def read(name, offset):
        with gzip.open(os.path.join(path, name)) as f:
            return np.frombuffer(f.read(), np.uint8, offset=offset)

    x, y = zip(*((read(f"{s}-images-idx3-ubyte.gz", 16).reshape(-1, 784).astype(np.float32) / 255,
                  read(f"{s}-labels-idx1-ubyte.gz", 8).astype(np.int64)) for s in ("train", "t10k")))
    return x[0], y[0], x[1], y[1]


if __name__ == "__main__":
    x, y, x_test, y_test = load_mnist(sys.argv[2])
    trainer = bt.Trainer(sys.argv[1])
    for epoch in range(5):
        start, order = time.perf_counter(), np.random.permutation(len(x))
        for xb, yb in bt.prefetch(((x[b], y[b]) for b in order[:len(x) // 512 * 512].reshape(-1, 512)), trainer):
            loss = trainer.step(xb, yb, lr=0.1)
        seconds = time.perf_counter() - start
        accuracy = (trainer.predict(x_test).argmax(-1) == y_test).mean()
        print(f"epoch {epoch + 1}: {seconds:.2f} s, last loss {loss:.4f}, test accuracy {100 * accuracy:.2f}%")
    trainer.save("mnist.npz")  # model.load_state_dict({k: torch.from_numpy(v) for k, v in np.load("mnist.npz").items()})
