"""bt.compile: turn a PyTorch model into one training step that runs entirely on the RDK S600 BPU (nash-p).

    import bputrain as bt
    bt.compile(model, loss=nn.CrossEntropyLoss(), optimizer=bt.SGD(momentum=0.9), example=(x, y), out="mnist_train")

Needs an x86 host with torch and hbdk4. PyTorch traces forward + backward of the model; every aten op is lowered to an
HBIR op that stays on the BPU, and an op without such a lowering is an error, never a silent CPU fallback.

Writes <out>/{step.hbm, predict.hbm, init.npz, meta.json}:
  step     x, y (one-hot), lr, p*, r*, v*  ->  loss (batch sum), p*_n, r*_n, v*_n
  predict  x, p*                           ->  out
p = weights in f16, r = what f16 rounding has dropped from them so far (Kahan), v = momentum of the batch-SUM gradient.
Tensors are 3-D on the BPU: (512, 10) is (1, 512, 10) and a bias (10,) is (1, 1, 10).
"""

import copy
import json
import os
import tempfile
from dataclasses import dataclass

import numpy as np

MARCH = "nash-p"
L2M = 6 * 2**20  # bytes, matches HB_DNN_USER_DEFINED_L2M_SIZES=6:6:6:6 on the board
F16 = np.float16
FORMAT = 1  # of the output directory; raise it when an older Trainer could not run the files


@dataclass
class SGD:
    """v = momentum * v + grad; w -= lr * v, as torch.optim.SGD. lr is an input of every step."""

    momentum: float = 0.0


def compile(model, loss, optimizer, example, out, jobs=16):
    import torch
    from torch import nn

    if type(loss) is not nn.CrossEntropyLoss or loss.weight is not None or loss.label_smoothing:
        raise NotImplementedError(f"loss {loss}: only a plain nn.CrossEntropyLoss() is supported")
    if type(optimizer) is not SGD:
        raise NotImplementedError(f"optimizer {optimizer}: only bputrain.SGD is supported")
    if frozen := [n for n, p in model.named_parameters() if not p.requires_grad]:
        raise NotImplementedError(f"frozen parameters are not supported: {frozen}")
    names, params = zip(*((n, p.detach().float().cpu()) for n, p in model.named_parameters()))
    x, y = example[0].detach().float().cpu(), example[1].cpu()
    model = copy.deepcopy(model).float().cpu().train()
    classes = model(x).shape[-1]
    if not 2 <= classes <= 100:
        raise NotImplementedError(f"{classes} classes: 2 to 100 are supported")  # range of _log
    if y.shape != x.shape[:1] or y.is_floating_point():
        raise ValueError(f"example y must hold one class index per sample, got {y.dtype} {tuple(y.shape)}")
    onehot = nn.functional.one_hot(y.long(), classes).float()

    from torch.fx.experimental.proxy_tensor import make_fx
    from torch.func import functional_call, grad_and_value

    def forward(ps, x):
        return functional_call(model, dict(zip(names, ps)), (x,))

    def backward(ps, x, y):  # gradient of the batch sum: a mean would push f16 into its subnormal range
        g, l = grad_and_value(lambda ps: nn.functional.cross_entropy(forward(ps, x), y, reduction="sum"))(ps)
        return [l, *g]

    fwd, bwd = make_fx(forward)(list(params), x), make_fx(backward)(list(params), x, onehot)

    n, mom, scale = len(names), optimizer.momentum, 1 / len(x) if loss.reduction == "mean" else 1.0
    io = {"x": _lift(x.shape), "y": _lift(onehot.shape), "lr": [1, 1, 1]}
    P, R, V = ({f"{k}{i}": _lift(p.shape) for i, p in enumerate(params)} for k in "prv")
    state = {**P, **R, **(V if mom else {})}

    def step(x, y, lr, *s):
        from hbdk4.compiler.ops import hbir

        p, r, v = s[:n], s[n:2 * n], s[2 * n:]
        l, *g = _lower(bwd, [*p, x, y])
        if mom:
            g = v = [hbir.add(hbir.mul(a, _const(mom)), b) for a, b in zip(v, g)]
        pn, rn = [], []
        for w, c, d in zip(p, r, g):
            # two factors, because lr / batch as one f16 number loses its digits below 6e-5
            u = hbir.sub(c, hbir.mul(hbir.mul(d, lr), _const(scale)))
            pn.append(hbir.add(w, u))
            rn.append(hbir.sub(u, hbir.sub(pn[-1], w)))
        return (l, *pn, *rn, *v)

    os.makedirs(out, exist_ok=True)
    _build(step, {**io, **state}, ["loss"] + [k + "_n" for k in state], os.path.join(out, "step.hbm"), jobs)
    _build(lambda x, *p: tuple(_lower(fwd, [*p, x])), {"x": io["x"], **P}, ["out"], os.path.join(out, "predict.hbm"), jobs)
    init = {}
    for i, p in enumerate(params):
        w = p.numpy().reshape(_lift(p.shape))
        init[f"p{i}"] = w.astype(F16)
        init[f"r{i}"] = (w - init[f"p{i}"]).astype(F16)
    np.savez(os.path.join(out, "init.npz"), **init)
    meta = dict(format=FORMAT, params=[[a, list(p.shape)] for a, p in zip(names, params)], x=list(x.shape), classes=classes,
                momentum=mom, loss_scale=scale)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


# ------------------------------------------------------------------------------------------------ aten -> HBIR


def _lift(shape):
    if len(shape) > 3:
        raise NotImplementedError(f"{len(shape)}-D tensor {tuple(shape)}: at most 3 dimensions are supported")
    return [1] * (3 - len(shape)) + list(shape)


def _const(v):
    v = np.asarray(v, F16)
    v = v.reshape(_lift(v.shape))
    return v[:1, :1, :1] if (v == v.flat[0]).all() else v


def _T(x):
    from hbdk4.compiler.ops import hbir

    return hbir.transpose(x, [0, 2, 1])


def _mm(a, bt):
    """a (1,M,K) @ bt (1,N,K)^T in f16, both quantized to int8 on the fly with one scale per row."""
    from hbdk4.compiler import ir
    from hbdk4.compiler.ops import hbir, qnt

    def q(x):
        return qnt.dynamic_quantize(x, blockSize=x.type.shape[-1], output_type=ir.IntegerType.get_signed(8),
                                    scales_type=ir.F16Type.get())

    (aq, sa), (bq, sb) = q(a), q(bt)
    return hbir.block_quantized_matmul(aq, bq, sa, sb, mmaAlpha=1024.0)


def _log(s):
    """log(s) for s in [1, 100]. hbir.log runs on the CPU, so solve exp(y) = s (Halley, error e -> e^3 / 12)."""
    from hbdk4.compiler.ops import hbir

    y = hbir.mul(hbir.mul(hbir.sub(s, _const(1)), _const(2)), hbir.reciprocal(hbir.add(s, _const(1))))
    for _ in range(3):
        e = hbir.exp(y)
        y = hbir.add(y, hbir.mul(hbir.mul(hbir.sub(s, e), _const(2)), hbir.reciprocal(hbir.add(s, e))))
    return y


def _lower(gm, values):
    """Replay a make_fx graph on HBIR values (one per placeholder); returns its outputs as a list."""
    import torch
    from hbdk4.compiler import ir
    from hbdk4.compiler.ops import hbir
    from torch.fx.node import map_arg

    g = copy.deepcopy(gm.graph)
    is_t = lambda n: isinstance(n, torch.fx.Node) and str(n.target) == "aten.t.default"
    for n in list(g.nodes):  # drop detach and t(t(x))
        if str(n.target) == "aten.detach.default":
            n.replace_all_uses_with(n.args[0])
        elif is_t(n) and is_t(n.args[0]):
            n.replace_all_uses_with(n.args[0].args[0])
    g.eliminate_dead_code()

    env, values = {}, iter(values)
    val = lambda a: _const(env[a]) if isinstance(env[a], torch.Tensor) else env[a]
    shape = lambda n: _lift(n.meta["val"].shape)

    def last_dim(n, dim):
        if dim % len(n.meta["val"].shape) != len(n.meta["val"].shape) - 1:
            raise NotImplementedError(f"{n.target} over dimension {dim}: only the last one is supported")

    def matmul(a, b):
        return _mm(val(a), val(b.args[0]) if is_t(b) else _T(val(b)))

    def log_softmax(n, x, dim, _):
        last_dim(n, dim)
        z = hbir.sub(val(x), hbir.reduce_max(val(x), [-1]))
        return hbir.sub(z, _log(hbir.reduce_sum(hbir.exp(z), [-1])))

    def log_softmax_backward(n, grad, logp, dim, _):
        last_dim(n, dim)
        p = hbir.softmax(val(logp.args[0]), -1)  # from the logits, more accurate than exp(logp)
        return hbir.sub(val(grad), hbir.mul(p, hbir.reduce_sum(val(grad), [-1])))

    def sum_all(n, x):  # over the batch in f32: f16 has steps of 1 above 1024
        rows = hbir.cast_type(hbir.reduce_sum(val(x), [-1]), output_type=ir.F32Type.get())
        return hbir.reduce_sum(rows, [0, 1])

    def sum_dims(n, x, dims, keep=False):
        rank = len(x.meta["val"].shape)
        s = hbir.reduce_sum(val(x), [d % rank + 3 - rank for d in dims])
        return s if keep else hbir.reshape(s, shape(n))

    def threshold_backward(n, grad, x, threshold):
        return hbir.where(hbir.greater(val(x), _const(threshold)), val(grad), _const(0))

    view = lambda n, x, _: val(x) if shape(x) == shape(n) else hbir.reshape(val(x), shape(n))
    ops = {
        "aten.t.default": lambda n, x: _T(val(x)),
        "aten.mm.default": lambda n, a, b: matmul(a, b),
        "aten.addmm.default": lambda n, c, a, b: hbir.add(matmul(a, b), val(c)),
        "aten.add.Tensor": lambda n, a, b: hbir.add(val(a), val(b)),
        "aten.sub.Tensor": lambda n, a, b: hbir.sub(val(a), val(b)),
        "aten.mul.Tensor": lambda n, a, b: hbir.mul(val(a), val(b)),
        "aten.neg.default": lambda n, x: hbir.neg(val(x)),
        "aten.relu.default": lambda n, x: hbir.relu(val(x)),
        "aten.threshold_backward.default": threshold_backward,
        "aten._log_softmax.default": log_softmax,
        "aten._log_softmax_backward_data.default": log_softmax_backward,
        "aten.sum.default": sum_all,
        "aten.sum.dim_IntList": sum_dims,
        "aten.view.default": view,
        "aten._unsafe_view.default": view,
        "aten.ones_like.default": lambda n, x: torch.ones(n.meta["val"].shape),
    }
    if bad := sorted({str(n.target) for n in g.nodes if n.op not in ("placeholder", "output") and str(n.target) not in ops
                      and str(n.target) != "aten.expand.default"}):
        raise NotImplementedError(f"no BPU lowering for: {', '.join(bad)}")
    for n in g.nodes:
        if n.op == "placeholder":
            env[n] = next(values)
        elif n.op == "output":
            r = n.args[0]
            return [val(a) for a in (r if isinstance(r, (list, tuple)) else [r])]
        elif all(isinstance(env[a], torch.Tensor) for a in n.all_input_nodes):  # constants only
            env[n] = n.target(*map_arg(n.args, env.get), **n.kwargs)
        elif str(n.target) not in ops or (n.kwargs and "ones_like" not in str(n.target)):
            raise NotImplementedError(f"no BPU lowering for: {n.format_node()}")
        else:
            env[n] = ops[str(n.target)](n, *n.args)


# ------------------------------------------------------------------------------------------------ HBIR -> HBM


def _build(graph, inputs, outputs, path, jobs):
    from hbdk4.compiler import compile, convert, leap, link, load, save, statistics
    from hbdk4.compiler.extra_apis import llm_convert

    m = leap.leap_export(graph, *[leap.TensorType(list(s), leap.float16) for s in inputs.values()],
                         name=os.path.basename(path)[:-4]).module
    for a, k in zip(m[0].inputs, inputs):
        a.name = k
    for a, k in zip(m[0].outputs, outputs):
        a.name = k
    with tempfile.TemporaryDirectory() as d:
        save(m, os.path.join(d, "m.bc"))
        m = load(os.path.join(d, "m.bc"))
        # same flags as the SDK's LLM flow, the only one that uses the dynamic int8 matmul
        m._llm_extra, m._high_precision_qpp, m._skip_move_cpu_ops_pass = True, False, True
        m = llm_convert(m, march=MARCH, rmsnorm_version="cuda_hp", softmax_version="skip")
        m._use_f16_quant_dequant_on_vae_always = True
        m = convert(m, march=MARCH, enable_vpu=True, enable_spu=False)
        if cpu := sorted({str(k) for s in statistics(m) for k in s if "hbtl" in str(k)}):
            raise RuntimeError(f"{path}: these ops would run on the CPU: {cpu}")
        hbo = compile(m, march=MARCH, path=os.path.join(d, "m.hbo"), opt=2, jobs=jobs, progress_bar=False,
                      input_no_padding=True, output_no_padding=True, enable_hpc=True, core_num=1, max_l2m_size=L2M)
        link([hbo], path)
