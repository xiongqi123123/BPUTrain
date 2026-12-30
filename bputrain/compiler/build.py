"""HBIR graph -> HBM file."""

import os
import re
import signal
import subprocess
import sys
import tempfile
import time

from hbdk4.compiler import compile, convert, leap, link, load, save
from hbdk4.compiler.extra_apis import llm_convert
from hbdk4.compiler.utils import default


def translate(graph, inputs, outputs, path, target, integers=()):
    """graph(*inputs) -> outputs as a module that finish can compile for one core. inputs: name -> shape, f16 or, if among
    integers, int32, and int16 for noise; outputs: names."""
    if not default.handler.attached:  # by the last finish, see below; without it hbdk4 prints errors, but goes on
        default.handler = default.default_context.attach_diagnostic_handler(default.callback)
    kind = lambda k: leap.int16 if k == "noise" else leap.int32 if k in integers else leap.float16
    types = [leap.TensorType(list(s), kind(k)) for k, s in inputs.items()]
    m = leap.leap_export(graph, *types, name=os.path.basename(path)[:-4]).module
    for a, k in zip(m[0].inputs, inputs):
        a.name = k
    for a, k in zip(m[0].outputs, outputs):
        a.name = k
    with tempfile.TemporaryDirectory() as d:
        save(m, os.path.join(d, "m.bc"))
        m = load(os.path.join(d, "m.bc"))
    # same flags as the SDK's LLM flow, the only one that uses the dynamic int8 matmul
    m._llm_extra, m._high_precision_qpp, m._skip_move_cpu_ops_pass = True, False, True
    m = llm_convert(m, march=target.march, rmsnorm_version="cuda_hp", softmax_version="skip")
    m._use_f16_quant_dequant_on_vae_always = True
    m = convert(m, march=target.march, enable_vpu=True, enable_spu=False)
    # after convert, what is left for the CPU are the operators hbtl.*; statistics() finds them as well, but takes minutes
    # for a large graph
    if cpu := sorted(map(" ".join, set(re.findall(r'(hbtl\.\w+)(?:.*signature = "([\w:]+))?', str(m.module))))):
        raise RuntimeError(f"{path}: these ops would run on the CPU: {cpu}")
    return m


def finish(m, path, march, l2m, jobs):
    """The module of translate, or a file with it -> HBM. Takes nearly all of the time."""
    # hbdk4 prints its messages through Python, but compile() keeps the GIL: one from a worker thread hangs forever.
    # Without this handler they go straight to stderr.
    default.handler.detach()
    with tempfile.TemporaryDirectory() as d:
        # balance: 2, as hbdk4 recommends. A training step takes up to 6% less time than with 100, the default, on the board;
        # hbdk4 itself expects it to take longer
        hbo = compile(load(m) if isinstance(m, str) else m, march=march, path=os.path.join(d, "m.hbo"), opt=2, jobs=jobs,
                      progress_bar=False, input_no_padding=True, output_no_padding=True, enable_hpc=True, core_num=1, balance=2,
                      max_l2m_size=l2m * 2**20)
        link([hbo], path)


def build(graph, inputs, outputs, path, target, jobs, integers=()):
    finish(translate(graph, inputs, outputs, path, target, integers), path, target.march, target.l2m, jobs)


def build_all(tasks, target, jobs):
    """build for every (graph, inputs, outputs, path, integers), the first at the same time as the others: for more than half
    of its time compile() uses a single core. In new processes, as compile() keeps the GIL and a fork of torch may hang."""
    with tempfile.TemporaryDirectory() as d:
        files = []
        for i, (graph, inputs, outputs, path, integers) in enumerate(tasks):
            files.append((os.path.join(d, f"{i}.bc"), path, target.march, target.l2m, jobs))
            save(translate(graph, inputs, outputs, path, target, integers), files[-1][0])
        codes = _finish(d, files[:1], files[1:])
        if -signal.SIGKILL in codes:
            print("hbdk4 was killed, probably for lack of memory: starting again, one graph at a time", flush=True)
            codes = _finish(d, files)
        if any(codes):
            error = os.path.join(d, "error")
            raise RuntimeError(open(error).read() if os.path.exists(error) else f"hbdk4 failed, see above; exit codes {codes}")


def _finish(d, *parts):
    """finish for the files of every part, each part in a process of its own. Returns the exit codes; one that is not 0 ends
    all. An exception goes to the file error in d."""
    path = [*sys.path, os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))]
    running = []
    try:
        for part in parts:
            running.append(subprocess.Popen([sys.executable, "-c", f"""import ctypes, sys, traceback
ctypes.CDLL(None).prctl(1, 9)  # PR_SET_PDEATHSIG: ends with the process that started it
sys.path[:] = {path}
try:
    from bputrain.compiler.build import finish
    for f in {part}:
        finish(*f)
except Exception:
    open({os.path.join(d, "error")!r}, "w").write(traceback.format_exc())
    sys.exit(1)"""]))
        while None in (codes := [p.poll() for p in running]) and not any(codes):
            time.sleep(0.2)
        return codes
    finally:
        for p in running:
            p.kill()
            p.wait()
