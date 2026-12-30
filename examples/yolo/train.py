"""Step 2, on the RDK: python3 train.py <out dir of compile.py> <directory with the tar files of VOC> [epochs]"""

import glob
import sys
import time

import numpy as np
from boxes import average_precision, decode, suppress
from data import CLASSES, VOC, Batches, whole

import bputrain as bt


def rate(done, epochs):
    """Learning rate after this share of the training: up during 3 epochs, then down along a line."""
    return 0.01 * min(done * epochs / 3, 1 - 0.99 * done)


def load_voc(folder, size, batch):
    """The batches of the training images and of the test images."""
    tars = glob.glob(folder + "/VOC*.tar")
    return [Batches(VOC(tars, names), size, batch) for names in (["VOC2007/trainval", "VOC2012/trainval"], ["VOC2007/test"])]


def shuffled(images, batch, epoch):
    """The numbers of the images of each batch in this epoch."""
    steps = images // batch
    return np.random.default_rng((0, epoch)).permutation(images)[:steps * batch].reshape(steps, batch)


def score(predict, batches):
    """mAP50 on the images of batches."""
    data, size = batches.data, batches.batch
    order = [range(i, min(i + size, len(data))) for i in range(0, len(data), size)]
    found, truth = [], [whole(data[i], batches.size)[1:] for i in range(len(data))]
    for row, (x, _) in zip(order, batches([[*row, *[0] * (size - len(row))] for row in order])):
        found += list(batches.pool.map(suppress, *decode(predict(x), batches.at)))[:len(row)]
    return average_precision(found, truth, len(CLASSES))


if __name__ == "__main__":
    trainer, epochs = bt.Trainer(sys.argv[1]), int(sys.argv[3]) if len(sys.argv) > 3 else 100
    batch, _, size, _ = trainer.meta["x"]
    train, test = load_voc(sys.argv[2], size, batch)
    for epoch in range(epochs):
        start, order = time.perf_counter(), shuffled(len(train.data), batch, epoch)
        losses = [trainer.step(x, y, lr=rate((epoch + i / len(order)) / epochs, epochs))
                  for i, (x, y) in enumerate(bt.prefetch(train(order, seed=epoch), trainer))]
        seconds = time.perf_counter() - start
        print(f"epoch {epoch + 1}: {seconds:.1f} s, loss {np.mean(losses) / batch:.4f}", flush=True)
        if (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print(f"    mAP50 on the test images: {100 * score(trainer.predict, test):.2f}%", flush=True)
            trainer.save("yolo.npz")
