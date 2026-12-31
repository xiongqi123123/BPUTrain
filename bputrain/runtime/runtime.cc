// Board side of bputrain (C ABI, called from session.py): runs the HBMs of a package, see targets.py, on all cores at once,
// with all training state in BPU memory. Every state array has two buffers: a step reads one, writes the other, then they
// swap, so weights are never copied. The CPU only touches them in bt_state.
#include <hobot/dnn/hb_dnn.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <future>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "noise.h"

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
  std::vector<hbUCPTaskHandle_t> last[2];  // the previous tasks, of grad for each slot of Trainer, see Trainer::submit
  std::vector<std::array<std::vector<hbDNNTensor>, 2>> tensors[4];  // [cur + 2 * slot of Trainer][core]: inputs, outputs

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
    int64_t bytes = p.tensorType == HB_DNN_TENSOR_TYPE_F16 || p.tensorType == HB_DNN_TENSOR_TYPE_S16 ? 2 : 4;
    if (bytes != 2 && p.tensorType != HB_DNN_TENSOR_TYPE_F32 &&
        p.tensorType != HB_DNN_TENSOR_TYPE_S32)
      throw std::runtime_error(name + ": unexpected data type " + std::to_string(p.tensorType));
    for (int d = p.validShape.numDimensions - 1; d >= 0; d--) {
      if (p.validShape.dimensionSize[d] > 1 && p.stride[d] != bytes) throw std::runtime_error(name + ": padded layout");
      bytes *= p.validShape.dimensionSize[d];
    }
    return bytes;
  }
};

constexpr int64_t kAlign = 256;  // bytes, of what starts inside a buffer
// A task can fail and still report success, so its result (loss, done, out or held) must overwrite this mark.
constexpr uint32_t kMark = 0xffffffff;  // starts with a NaN in f16 and f32

struct Trainer {
  Model grad, update, predict, hold, norm;  // norm: only to clip gradients
  const std::vector<int64_t> offsets;  // where each tensor starts in the state, counted in f16
  const int cores, classes;  // classes: 0 if the labels are not class indices
  const double clip, scale;  // the largest norm of the gradients, or 0; scale: from the loss of the BPU to that of the user
  // from the end of a gradient on, up to where the next may start, in bytes: grad writes a few more there, left from what
  // the BPU did before (seen: up to a multiple of 8 bytes), which can even be NaN; norm would count them
  std::vector<std::array<int64_t, 2>> gaps;
  const std::vector<double> masks;  // see fill_noise
  std::array<uint64_t, 2> drawn{};  // seed and step that ahead is for; the first step is 1
  std::vector<uint64_t> ahead;  // what goes into noise next, drawn while the BPU computes gradients: 2 ms in a large model
  std::future<void> drawing;  // of ahead
  // 0x, 1x, 0y0, 1y0, ..., the two buffers of what grad takes, so that one can be filled while it reads the other, and 2x
  // for predict; noise, lr, cut, and loss, done, held or out0, out1, ..., sq, gsum of each model; g0, g1, ..., t0, t1, ...
  // of each core;
  // p0, p1, r0, r1, ... the two buffers of the state
  std::map<std::string, hbUCPSysMem> mem;
  std::map<std::string, int64_t> stride;  // of all before g0 above: bytes from the part of one core to the next
  int cur = 0, slot = 0;  // the buffers that the next step reads: of the state, of x, y0, y1, ...
  Model *running = nullptr;  // submitted, but not yet waited for

  void alloc(const std::string &name, int64_t size) {
    auto &m = mem[name];
    check(hbUCPMallocCached(&m, size, 0), "allocating " + name);
    std::memset(m.virAddr, 0, m.memSize);
    check(hbUCPMemFlush(&m, HB_SYS_MEM_CACHE_CLEAN), "hbUCPMemFlush");
  }

  void alloc_data(const Model &m, const std::string &name, const std::string &prefix = "") {
    int64_t size = std::max<int64_t>(m.size(name), m.prop.at(name).alignedByteSize);
    stride[prefix + name] = (size + kAlign - 1) / kAlign * kAlign;
    alloc(prefix + name, stride[prefix + name] * cores);
  }

  Trainer(const char *grad_hbm, const char *update_hbm, const char *predict_hbm, const char *hold_hbm, const char *norm_hbm,
          std::vector<int64_t> offsets, int cores, int classes, std::vector<double> masks, double clip, double scale)
      : offsets(std::move(offsets)), cores(cores), classes(classes), clip(clip), scale(scale), masks(std::move(masks)) {
    try {
      grad.load(grad_hbm);
      update.load(update_hbm);
      predict.load(predict_hbm);
      hold.load(hold_hbm);
      if (clip) {
        norm.load(norm_hbm);
        for (auto &n : norm.out) alloc_data(norm, n);
        for (auto &n : grad.out)
          if (n[0] == 'g') {
            int64_t end = this->offsets.at(std::stoi(n.substr(1))) * 2 + grad.size(n);
            if (end % kAlign) gaps.push_back({end, end / kAlign * kAlign + kAlign});
          }
      }
      for (auto &n : grad.in)
        if (n[0] == 'x' || n[0] == 'y') alloc_data(grad, n, "0"), alloc_data(grad, n, "1");
        else if (n == "noise") alloc_data(grad, n);  // only one: it is written in bt_step, see there
      alloc_data(predict, "x", "2");
      alloc_data(grad, "loss");
      if (!this->masks.empty()) ahead.resize(stride.at("noise") / 8 * cores);
      for (auto &n : predict.out) alloc_data(predict, n);
      alloc_data(hold, "held");
      alloc_data(update, "done");
      alloc_data(update, "lr");
      stride["lr"] = 0;  // the same for all
      if (clip) alloc_data(update, "cut"), stride["cut"] = 0;
      for (auto &n : hold.in) alloc(n, hold.size(n));
      for (auto *m : models())
        for (int c = 0; c < cores; c++)
          for (auto &p : m->prop)
            if (place(*m, p.first, c).memSize < static_cast<uint64_t>(m->size(p.first)))
              throw std::runtime_error("the HBMs of the package do not match at " + p.first);
      // A task maps its tensors for its BPU core. One that reaches beyond a range already mapped, as parameters and pieces
      // of the state do to each other, makes the task fail without an error. These tasks map the arrays as a whole, and
      // they are not released before the Trainer, so all that follows lies within. Neither may a tensor start where one
      // of another core does, see write_package in compiler/.
      run(hold);
    } catch (...) {
      release();
      throw;
    }
  }
  ~Trainer() { release(); }

  std::vector<Model *> models() {
    std::vector<Model *> all{&grad, &update, &predict, &hold};
    if (clip) all.push_back(&norm);
    return all;
  }

  void release() {
    if (drawing.valid()) drawing.wait();
    if (running)
      for (auto t : last(*running)) hbUCPWaitTaskDone(t, 0);
    for (auto *m : models())
      for (auto &tasks : m->last) {
        for (auto t : tasks) hbUCPReleaseTask(t);
        tasks.clear();
      }
    for (auto &m : mem)
      if (m.second.virAddr) hbUCPFree(&m.second);
    mem.clear();
    for (auto *m : models())
      if (m->packed) hbDNNRelease(m->packed), m->packed = nullptr;
  }

  // the rest of a buffer from an offset on
  hbUCPSysMem part(const std::string &name, int64_t offset) const {
    hbUCPSysMem m = mem.at(name);
    if (offset < 0 || offset >= static_cast<int64_t>(m.memSize)) throw std::runtime_error(name + ": offset out of range");
    return {m.phyAddr + offset, static_cast<char *>(m.virAddr) + offset, m.memSize - offset};
  }

  // Steps take turns on two buffers of each kind of state, see cur, but W and M (groups of parameters) do not change
  std::string buffer(char kind, bool next = false) const {
    return {kind, std::isupper(static_cast<unsigned char>(kind)) ? '0' : char('0' + (next ? 1 - cur : cur))};
  }

  hbUCPSysMem state(char kind, int i) const { return part(buffer(kind), offsets.at(i) * 2); }

  // where core c finds a tensor of a model, by the names in targets.py
  hbUCPSysMem place(const Model &m, const std::string &n, int c) const {
    for (auto &name : {n, (&m == &predict ? "2" : slot ? "1" : "0") + n})
      if (stride.count(name)) return part(name, c * stride.at(name));
    if (&m == &hold) return part(n, 0);
    if (&m != &update && &m != &norm) {
      int i = std::stoi(n.substr(1));
      return n[0] == 'g' || n[0] == 't' ? part(n[0] + std::to_string(c), offsets.at(i) * 2) : state(n[0], i);
    }
    int64_t at = c * m.size(n);
    if (n.find("core") == 1) return part(n[0] + n.substr(5), at);
    bool next = n.size() > 1;  // p_n
    return part(buffer(n[0], next), at);
  }

  std::vector<hbUCPTaskHandle_t> &last(Model &m) { return m.last[&m == &grad ? slot : 0]; }

  void run(Model &m) {
    submit(m);
    wait();
  }

  void submit(Model &m) {
    wait();
    auto &tensors = m.tensors[cur + 2 * slot];
    if (tensors.empty()) {
      tensors.resize(cores);
      for (int c = 0; c < cores; c++) {
        for (auto &n : m.in) tensors[c][0].push_back({place(m, n, c), m.prop.at(n)});
        for (auto &n : m.out) tensors[c][1].push_back({place(m, n, c), m.prop.at(n)});
      }
    }
    std::vector<hbUCPTaskHandle_t> tasks;
    int32_t code = 0;
    const auto &result = this->result(m);
    write(result, [&](__fp16 *d, int) { std::memcpy(d, &kMark, m.size(result) < 4 ? 2 : 4); });
    for (int c = 0; c < cores && !code; c++) {
      hbUCPTaskHandle_t task = nullptr;
      hbUCPSchedParam p;
      HB_UCP_INITIALIZE_SCHED_PARAM(&p);
      p.backend = HB_UCP_BPU_CORE_0 << c;  // never ANY: what hold has mapped is only known to the core it ran on
      code = hbDNNInferV2(&task, tensors[c][1].data(), tensors[c][0].data(), m.handle);
      if (!code) code = hbUCPSubmitTask(task, &p);
      if (!code) tasks.push_back(task);
      else if (task) hbUCPReleaseTask(task);
    }
    // Releasing a task unmaps its buffers from the BPU unless another task still holds them. Mapping them anew for
    // every step costs up to 4 ms, so tasks are kept until the next ones with the same buffers, which for x, y0, y1, ...
    // are those of the same slot. This also uses the time to wait.
    for (auto t : last(m)) hbUCPReleaseTask(t);
    last(m) = tasks;
    running = &m;
    if (code) {
      try { wait(); } catch (...) {}
      check(code, "submitting a BPU task");
    }
  }

  // The state changes here, once the update is known to have worked: call this before using it.
  void wait() {
    if (!running) return;
    Model &m = *running;
    running = nullptr;
    int32_t code = 0;
    for (auto t : last(m))
      if (int32_t e = hbUCPWaitTaskDone(t, 0)) code = e;
    check(code, "BPU task");
    const auto &result = this->result(m);
    read(result, [&](const void *d, int c) {
      if (!std::memcmp(d, &kMark, m.size(result) < 4 ? 2 : 4))
        throw std::runtime_error("the BPU task for " + result + " failed on core " + std::to_string(c));
    });
    if (&m == &update) cur ^= 1;
  }

  const std::string &result(const Model &m) const {
    return *std::find_if(m.out.begin(), m.out.end(), [&](const std::string &n) { return stride.count(n); });
  }

  // fill(first f16 number of a core's part, core), from 1 MB on with a thread for each part: one thread needs 3 ms for 16
  // images of 320 x 320, but several take longer for less than 1 MB
  template <class F>
  void write(const std::string &name, F fill) {
    const auto how = mem.at(name).memSize > 1 << 20 ? std::launch::async : std::launch::deferred;
    std::vector<std::future<void>> parts;
    for (int c = 0; c < cores; c++)
      parts.push_back(std::async(how, fill, static_cast<__fp16 *>(part(name, c * stride.at(name)).virAddr), c));
    for (auto &p : parts) p.get();
    check(hbUCPMemFlush(&mem.at(name), HB_SYS_MEM_CACHE_CLEAN), "hbUCPMemFlush");
  }

  // the numbers of all cores in a row, float or, for ids, int32_t; or those of lr, the same for all
  void write(const Model &m, const std::string &name, const void *from, const std::string &prefix = "") {
    const int64_t bytes = m.size(name), n = bytes / 2, next = stride.at(prefix + name) ? n : 0;
    if (m.prop.at(name).tensorType == HB_DNN_TENSOR_TYPE_S32)
      return write(prefix + name,
                   [&](__fp16 *d, int c) { std::memcpy(d, static_cast<const char *>(from) + c * bytes, bytes); });
    const float *v = static_cast<const float *>(from);
    write(prefix + name, [&](__fp16 *d, int c) { for (int64_t i = 0; i < n; i++) d[i] = v[c * next + i]; });
  }

  void fill(int slot, const void *x, const float *const *y) {
    for (int64_t i = 0; classes && i < grad.size("y0") / 2 * cores; i++)
      if (!(y[0][i] >= 0 && y[0][i] < classes))
        throw std::runtime_error("label " + std::to_string(int64_t(y[0][i])) + " is out of range");
    for (auto &n : grad.in)
      if (n[0] == 'x' || n[0] == 'y')
        write(grad, n, n[0] == 'x' ? x : y[std::stoi(n.substr(1))], std::to_string(slot));
  }

  void draw(uint64_t seed, uint64_t step) {
    drawn = {};
    std::vector<std::future<void>> parts;
    for (int c = 0; c < cores; c++)
      parts.push_back(std::async(std::launch::async, [=] {
        fill_noise(&ahead[c * ahead.size() / cores], masks, seed, step, c);
      }));
    for (auto &p : parts) p.get();
    drawn = {seed, step};
  }

  // use(first byte of a core's part, core)
  template <class F>
  void read(const std::string &name, F use) {
    check(hbUCPMemFlush(&mem.at(name), HB_SYS_MEM_CACHE_INVALIDATE), "hbUCPMemFlush");
    for (int c = 0; c < cores; c++) use(static_cast<const void *>(part(name, c * stride.at(name)).virAddr), c);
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

// clip: the largest norm of the gradients, as torch.nn.utils.clip_grad_norm_, with norm_hbm; 0 for none
Trainer *bt_open(const char *grad_hbm, const char *update_hbm, const char *predict_hbm, const char *hold_hbm,
                 const char *norm_hbm, const int64_t *offsets, int tensors, int cores, int classes, const double *masks,
                 int parts, double clip, double scale) {
  Trainer *t = nullptr;
  guard([&] {
    t = new Trainer(grad_hbm, update_hbm, predict_hbm, hold_hbm, norm_hbm, {offsets, offsets + tensors}, cores, classes,
                    {masks, masks + 2 * parts}, clip, scale);
  });
  return t;
}

void bt_close(Trainer *t) { delete t; }

// Fill input buffer 0 or 1 with x (batch, features...) and the labels y[0], y[1], ... (batch, ...). Another thread may do so
// while bt_step runs on the other one.
int bt_fill(Trainer *t, int slot, const void *x, const float *const *y) {
  return guard([&] { t->fill(slot, x, y); });
}

// One training step on input buffer 0 or 1, after bt_fill, or with x and y as there; lr: as many numbers as update.hbm
// takes; seed and step: see fill_noise; *loss is the batch sum, *norm that of the gradients before clipping, as the user
// sees it. The update still runs when this returns, so the BPU works while the caller prepares the next batch; if it
// fails, the next call says so.
int bt_step(Trainer *t, int slot, const void *x, const float *const *y, const float *lr, float *loss, uint64_t seed,
            uint64_t step, float *norm) {
  return guard([&] {
    if (x) t->fill(slot, x, y);
    t->slot = slot;
    if (!t->masks.empty()) {  // here, not in bt_fill: what is random depends on the step, not on the batch
      if (t->drawing.valid()) t->drawing.get();
      if (t->drawn != std::array<uint64_t, 2>{seed, step}) t->draw(seed, step);
      const int64_t n = t->ahead.size() / t->cores;
      t->write("noise", [&](__fp16 *d, int c) { std::memcpy(d, &t->ahead[c * n], n * 8); });
      t->drawing = std::async(std::launch::async, [=] { t->draw(seed, step + 1); });
    }
    t->run(t->grad);
    if (t->clip) {  // the sum of the gradients of all cores, its sum of squares on each core
      for (int c = 0; c < t->cores; c++)
        for (auto &g : t->gaps) {
          auto m = t->part("g" + std::to_string(c), g[0]);
          m.memSize = g[1] - g[0];
          // what the cache holds of the gradient around them is old: it must not be written back
          check(hbUCPMemFlush(&m, HB_SYS_MEM_CACHE_INVALIDATE), "hbUCPMemFlush");
          std::memset(m.virAddr, 0, m.memSize);
          check(hbUCPMemFlush(&m, HB_SYS_MEM_CACHE_CLEAN), "hbUCPMemFlush");
        }
      t->run(t->norm);
      double sum = 0;
      t->read("sq", [&](const void *s, int) { sum += *static_cast<const float *>(s); });
      *norm = std::sqrt(sum) * t->scale;
      double c = t->clip / (std::sqrt(sum) * t->scale + 1e-6);  // as torch.nn.utils.clip_grad_norm_: a NaN stays
      const float cut = c >= 1 ? 1 : c;
      t->write(t->update, "cut", &cut);
    }
    t->write(t->update, "lr", lr);
    t->submit(t->update);
    *loss = 0;
    t->read("loss", [&](const void *l, int) { *loss += *static_cast<const float *>(l); });
  });
}

// out[0], out[1], ...: arrays (batch, ...) for what the model returns
int bt_predict(Trainer *t, const void *x, float *const *out) {
  return guard([&] {
    t->write(t->predict, "x", x, "2");
    t->run(t->predict);
    for (auto &name : t->predict.out) {
      const int64_t n = t->predict.size(name) / 2;
      float *to = out[std::stoi(name.substr(3))];
      t->read(name, [&](const void *o, int c) {
        for (int64_t i = 0; i < n; i++) to[c * n + i] = static_cast<const __fp16 *>(o)[i];
      });
    }
  });
}

// copy parameter i of one kind of state (f16) from or to BPU memory
int bt_state(Trainer *t, char kind, int i, void *data, int64_t size, int write) {
  return guard([&] {
    t->wait();
    auto m = t->state(kind, i);
    if (size > static_cast<int64_t>(m.memSize))
      throw std::runtime_error("state of " + std::to_string(size) + " bytes is too large");
    auto &all = t->mem.at(t->buffer(kind));
    if (!write) check(hbUCPMemFlush(&all, HB_SYS_MEM_CACHE_INVALIDATE), "hbUCPMemFlush");
    std::memcpy(write ? m.virAddr : data, write ? data : m.virAddr, size);
    if (write) check(hbUCPMemFlush(&all, HB_SYS_MEM_CACHE_CLEAN), "hbUCPMemFlush");
  });
}
}
