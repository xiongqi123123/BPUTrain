"""Random numbers for nn.Dropout and the like. The board draws them for every step, see runtime/noise.h: they are an input
of the graph called noise, int16 numbers with a random bit for every element of every mask."""

import math

import torch


def mask(noise, start, shape):
    """1.0 where the bit of an element is 1, else 0.0; the bits are those of noise[0, 0, start:], the lowest one first.
    ops/dropout.py is the same for the BPU, whose order of 4-D tensors, N,H,W,C, decides which bit an element gets."""
    stored = [shape[i] for i in (0, 2, 3, 1)] if len(shape) == 4 else shape
    bits = noise[0, 0, start:start + words(shape), None] >> torch.arange(16) & 1
    x = bits.flatten()[:math.prod(shape)].reshape(stored).float()
    return x.permute(0, 3, 1, 2) if len(shape) == 4 else x


def words(shape):
    """How many int16 numbers a mask takes. The board draws 4 at once."""
    return -(-math.prod(shape) // 64) * 4


def draws(gm):
    """Turns the random masks of a graph into parts of a new last input, noise. Returns the length of each and how probable
    its ones are."""
    found, start = [], 0
    nodes = [n for n in gm.graph.nodes if str(n.target) == "aten.bernoulli.p"]
    if nodes:
        with gm.graph.inserting_after([n for n in gm.graph.nodes if n.op == "placeholder"][-1]):
            noise = gm.graph.placeholder("noise")
    for n in nodes:
        shape = list(n.meta["val"].shape)
        with gm.graph.inserting_before(n):
            new = gm.graph.call_function(mask, (noise, start, shape))
        new.meta = n.meta
        n.replace_all_uses_with(new)
        gm.graph.erase_node(n)  # as dead code it would stay, because it draws random numbers
        found.append([words(shape), n.args[1]])
        start += words(shape)
    gm.graph.set_codegen(torch.fx.graph.CodeGen())  # to call it with all inputs in a row
    gm.graph.eliminate_dead_code()
    gm.recompile()
    return found
