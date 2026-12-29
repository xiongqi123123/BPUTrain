// Board side of bputrain (C ABI, called from trainer.py): runs step.hbm and predict.hbm with all training state in BPU
// memory. Every state tensor has two buffers: a step reads one, writes the other, then they swap, so weights are never
// copied. The CPU only touches a state buffer in bt_state.
#include <hobot/dnn/hb_dnn.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

thread_local std::string g_error;

void check(int32_t code, const std::string &what) {
  if (code) throw std::runtime_error(what + " failed with code " + std::to_string(code));
}

struct Model {
  hbDNNPackedHandle_t packed = nullptr;
  hbDNNHandle_t handle = nullptr;
  std::vector<std::string> in, out;
  std::map<std::string, hbDNNTensorProperties> prop;
  hbUCPTaskHandle_t last = nullptr;  // the previous task, see Trainer::run

  void load(const char *path) {
    check(hbDNNInitializeFromFiles(&packed, &path, 1), std::string("loading ") + path);
    const char **names;
    int32_t n;
    check(hbDNNGetModelNameList(&names, &n, packed), "hbDNNGetModelNameList");
    check(hbDNNGetModelHandle(&handle, packed, names[0]), "hbDNNGetModelHandle");
    const char *s;
    check(hbDNNGetInputCount(&n, handle), "hbDNNGetInputCount");
    for (int i = 0; i < n; i++) {
      check(hbDNNGetInputName(&s, handle, i), "hbDNNGetInputName");
      check(hbDNNGetInputTensorProperties(&prop[s], handle, i), "hbDNNGetInputTensorProperties");
      in.push_back(s);
    }
    check(hbDNNGetOutputCount(&n, handle), "hbDNNGetOutputCount");
    for (int i = 0; i < n; i++) {
      check(hbDNNGetOutputName(&s, handle, i), "hbDNNGetOutputName");
      check(hbDNNGetOutputTensorProperties(&prop[s], handle, i), "hbDNNGetOutputTensorProperties");
      out.push_back(s);
    }
    for (auto &p : prop) size(p.first);
  }

  // bytes of a tensor; padded layouts are refused because buffers are filled and swapped as plain arrays
  int64_t size(const std::string &name) const {
    const auto &p = prop.at(name);
    int64_t bytes = p.tensorType == HB_DNN_TENSOR_TYPE_F16 ? 2 : 4;
    if (p.tensorType != HB_DNN_TENSOR_TYPE_F16 && p.tensorType != HB_DNN_TENSOR_TYPE_F32)
      throw std::runtime_error(name + ": unexpected data type " + std::to_string(p.tensorType));
    for (int d = p.validShape.numDimensions - 1; d >= 0; d--) {
      if (p.validShape.dimensionSize[d] > 1 && p.stride[d] != bytes) throw std::runtime_error(name + ": padded layout");
      bytes *= p.validShape.dimensionSize[d];
    }
    return bytes;
  }
};

struct Trainer {
  Model step, predict;
  std::map<std::string, std::array<hbUCPSysMem, 2>> mem;  // state: both used; x, y, lr, loss, out: only [0]
  std::map<std::string, int64_t> bytes;
  int cur = 0;

  void alloc(const std::string &name, int64_t size, int64_t aligned, int copies) {
    auto &m = mem[name];
    bytes[name] = size;
    for (int i = 0; i < copies; i++) {
      check(hbUCPMallocCached(&m[i], std::max(size, aligned), 0), "allocating " + name);
      std::memset(m[i].virAddr, 0, m[i].memSize);
      check(hbUCPMemFlush(&m[i], HB_SYS_MEM_CACHE_CLEAN), "hbUCPMemFlush");
    }
  }

  static bool is_data(const std::string &n) { return n == "x" || n == "y" || n == "lr"; }

  Trainer(const char *step_hbm, const char *predict_hbm) {
    try {
      step.load(step_hbm);
      predict.load(predict_hbm);
      for (auto &n : step.in) alloc(n, step.size(n), step.prop[n].alignedByteSize, is_data(n) ? 1 : 2);
      for (auto &n : step.out) {
        if (n == "loss") {
          alloc(n, step.size(n), step.prop[n].alignedByteSize, 1);
        } else if (n.size() < 3 || !bytes.count(n.substr(0, n.size() - 2)) ||
                   bytes[n.substr(0, n.size() - 2)] != step.size(n)) {
          throw std::runtime_error("step.hbm: output " + n + " does not match an input");
        }
      }
      for (auto &n : predict.in)
        if (!bytes.count(n) || bytes[n] != predict.size(n))
          throw std::runtime_error("predict.hbm does not match step.hbm at " + n);
      alloc("out", predict.size("out"), predict.prop["out"].alignedByteSize, 1);
    } catch (...) {
      release();
      throw;
    }
  }
  ~Trainer() { release(); }

  void release() {
    for (auto *m : {&step, &predict})
      if (m->last) hbUCPReleaseTask(m->last), m->last = nullptr;
    for (auto &m : mem)
      for (auto &b : m.second)
        if (b.virAddr) hbUCPFree(&b);
    mem.clear();
    for (auto *m : {&step, &predict})
      if (m->packed) hbDNNRelease(m->packed), m->packed = nullptr;
  }

  void run(Model &m) {
    std::vector<hbDNNTensor> in, out;
    for (auto &n : m.in) in.push_back({mem.at(n)[is_data(n) ? 0 : cur], m.prop.at(n)});
    for (auto &n : m.out) {
      bool plain = n == "loss" || n == "out";
      out.push_back({plain ? mem.at(n)[0] : mem.at(n.substr(0, n.size() - 2))[1 - cur], m.prop.at(n)});
    }
    hbUCPTaskHandle_t task = nullptr;
    check(hbDNNInferV2(&task, out.data(), in.data(), m.handle), "hbDNNInferV2");
    hbUCPSchedParam p;
    HB_UCP_INITIALIZE_SCHED_PARAM(&p);
    p.backend = HB_UCP_BPU_CORE_ANY;
    int32_t code = hbUCPSubmitTask(task, &p);
    if (!code) code = hbUCPWaitTaskDone(task, 0);
    // Releasing a task unmaps its buffers from the BPU unless another task still holds them. Mapping them anew for
    // every step costs up to 4 ms, so each task is kept until the next one has run.
    if (m.last) hbUCPReleaseTask(m.last);
    m.last = task;
    check(code, "BPU task");
  }

  template <class F>
  void write(const std::string &name, F fill) {
    auto &m = mem.at(name)[0];
    fill(static_cast<__fp16 *>(m.virAddr));
    check(hbUCPMemFlush(&m, HB_SYS_MEM_CACHE_CLEAN), "hbUCPMemFlush");
  }

  void write_x(const float *x) {
    int64_t n = bytes.at("x") / 2;
    write("x", [&](__fp16 *d) { for (int64_t i = 0; i < n; i++) d[i] = x[i]; });
  }

  const void *read(const std::string &name) {
    auto &m = mem.at(name)[0];
    check(hbUCPMemFlush(&m, HB_SYS_MEM_CACHE_INVALIDATE), "hbUCPMemFlush");
    return m.virAddr;
  }
};

template <class F>
int guard(F f) {
  try {
    f();
    return 0;
  } catch (const std::exception &e) {
    g_error = e.what();
    return -1;
  }
}

}  // namespace

extern "C" {

const char *bt_error() { return g_error.c_str(); }

Trainer *bt_open(const char *step_hbm, const char *predict_hbm) {
  Trainer *t = nullptr;
  guard([&] { t = new Trainer(step_hbm, predict_hbm); });
  return t;
}

void bt_close(Trainer *t) { delete t; }

// one training step on x (batch, features...) and class indices y (batch); *loss is the batch sum
int bt_step(Trainer *t, const float *x, const int64_t *y, float lr, float *loss) {
  return guard([&] {
    const auto &s = t->step.prop.at("y").validShape;
    const int64_t batch = s.dimensionSize[1], classes = s.dimensionSize[2];
    for (int64_t i = 0; i < batch; i++)
      if (y[i] < 0 || y[i] >= classes) throw std::runtime_error("label " + std::to_string(y[i]) + " is out of range");
    t->write_x(x);
    t->write("y", [&](__fp16 *d) {
      std::memset(d, 0, t->bytes.at("y"));
      for (int64_t i = 0; i < batch; i++) d[i * classes + y[i]] = 1;
    });
    t->write("lr", [&](__fp16 *d) { *d = lr; });
    t->run(t->step);
    t->cur ^= 1;
    *loss = *static_cast<const float *>(t->read("loss"));
  });
}

int bt_predict(Trainer *t, const float *x, float *out) {
  return guard([&] {
    t->write_x(x);
    t->run(t->predict);
    auto *o = static_cast<const __fp16 *>(t->read("out"));
    for (int64_t i = 0, n = t->bytes.at("out") / 2; i < n; i++) out[i] = o[i];
  });
}

// copy one state tensor (f16) from or to BPU memory
int bt_state(Trainer *t, const char *name, void *data, int64_t size, int write) {
  return guard([&] {
    if (Trainer::is_data(name) || !t->bytes.count(name) || t->bytes[name] != size)
      throw std::runtime_error(std::string("no state tensor ") + name + " of " + std::to_string(size) + " bytes");
    auto &m = t->mem.at(name)[t->cur];
    if (!write) check(hbUCPMemFlush(&m, HB_SYS_MEM_CACHE_INVALIDATE), "hbUCPMemFlush");
    std::memcpy(write ? m.virAddr : data, write ? data : m.virAddr, size);
    if (write) check(hbUCPMemFlush(&m, HB_SYS_MEM_CACHE_CLEAN), "hbUCPMemFlush");
  });
}
}
