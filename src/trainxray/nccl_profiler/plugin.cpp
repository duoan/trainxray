// trainxray NCCL profiler plugin (RFC P3 / ARGUS-style collective visibility).
//
// Loaded by NCCL through NCCL_PROFILER_PLUGIN=<path>. Implements the v5
// profiler ABI (NCCL >= 2.26; newer NCCL falls back to v5 when no v6 symbol
// exists). Records one line per collective / point-to-point operation with
// NCCL's own view of it -- function, size, datatype, algorithm, protocol,
// channels, sequence number -- and its host start/stop (CLOCK_REALTIME ns,
// the clock CUPTI events are calibrated to), plus the per-channel GPU kernel
// timer span when NCCL reports it. Output: $TRAINXRAY_DIR/nccl-PID.jsonl.
//
// Event lifetime follows NCCL's reference plugin: stopEvent on a collective
// only means "enqueued", and kernel channel children start later with the
// collective as parentObj. Operations therefore live in a fixed per-comm slot
// ring that is never freed before finalize, so a late child can never touch
// freed memory. An op is complete when it is enqueued and all nChannels
// children have stopped; ops whose children never come (self send/recv,
// single-rank comms) are flushed with "complete":false when their slot is
// recycled or at finalize.
//
// Design rules (same as the CUPTI collector): never block or fail NCCL. Any
// internal error drops the event; startEvent with a null handle tells NCCL
// the event is not tracked.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <string>
#include <vector>
#include <unistd.h>

#include "nccl/err.h"
#include "nccl/profiler.h"

namespace {

constexpr size_t kSlots = 8192;  // per communicator

uint64_t now_ns() {
  timespec ts{};
  clock_gettime(CLOCK_REALTIME, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
}

struct Context;

struct Op {
  uint64_t type = 0;  // ncclProfileColl / ncclProfileP2p; 0 = free slot
  Context* context = nullptr;
  std::string detail;
  uint64_t start_ns = 0;
  uint64_t enqueued_ns = 0;
  uint64_t last_child_ns = 0;
  uint64_t gpu_start = 0;
  uint64_t gpu_end = 0;
  int expected_children = 0;
  int live_children = 0;
  int stopped_children = 0;
  bool written = true;
};

struct Child {
  uint64_t type = ncclProfileKernelCh;
  Op* parent = nullptr;
};

struct Context {
  uint64_t comm_id = 0;
  std::string comm_name;
  int nranks = 0;
  int rank = 0;
  int nnodes = 0;
  std::vector<Op> slots = std::vector<Op>(kSlots);
  size_t next = 0;
  uint64_t dropped = 0;
  uint64_t incomplete = 0;
};

std::mutex g_mutex;  // guards every Op/Context field and g_out
FILE* g_out = nullptr;
int g_contexts = 0;

void open_output() {
  if (g_out) return;
  const char* dir = std::getenv("TRAINXRAY_DIR");
  if (!dir || !*dir) return;
  std::string path = std::string(dir) + "/nccl-" + std::to_string(getpid()) + ".jsonl";
  g_out = std::fopen(path.c_str(), "a");
  if (g_out) std::setvbuf(g_out, nullptr, _IOFBF, 1 << 16);
}

std::string escape(const char* text) {
  std::string out;
  if (!text) return out;
  for (const char* p = text; *p; ++p) {
    unsigned char c = static_cast<unsigned char>(*p);
    if (c == '"' || c == '\\') { out += '\\'; out += static_cast<char>(c); }
    else if (c < 0x20) { char buf[8]; std::snprintf(buf, sizeof buf, "\\u%04x", c); out += buf; }
    else out += static_cast<char>(c);
  }
  return out;
}

using ull = unsigned long long;

// Caller holds g_mutex.
void write_op(Op& op, bool complete) {
  if (op.written) return;
  op.written = true;
  if (!complete) op.context->incomplete++;
  if (!g_out) return;
  uint64_t end = complete ? op.last_child_ns : op.enqueued_ns;
  std::fprintf(g_out,
               "{\"kind\":\"nccl\",%s,\"comm_id\":%llu,\"comm_name\":\"%s\",\"rank\":%d,"
               "\"nranks\":%d,\"start_ns\":%llu,\"enqueued_ns\":%llu,\"end_ns\":%llu,"
               "\"complete\":%s,\"channels_seen\":%d,\"gpu_timer_start\":%llu,\"gpu_timer_end\":%llu}\n",
               op.detail.c_str(), static_cast<ull>(op.context->comm_id),
               escape(op.context->comm_name.c_str()).c_str(), op.context->rank, op.context->nranks,
               static_cast<ull>(op.start_ns), static_cast<ull>(op.enqueued_ns),
               static_cast<ull>(end ? end : op.start_ns), complete ? "true" : "false",
               op.stopped_children, static_cast<ull>(op.gpu_start), static_cast<ull>(op.gpu_end));
}

// Caller holds g_mutex.
void maybe_complete(Op& op) {
  if (op.written || op.enqueued_ns == 0 || op.live_children != 0) return;
  if (op.stopped_children > 0 && op.stopped_children >= op.expected_children) write_op(op, true);
}

ncclResult_t init(void** context, uint64_t comm_id, int* mask, const char* comm_name, int nnodes,
                  int nranks, int rank, ncclDebugLogger_t) {
  Context* c = nullptr;
  try {
    c = new Context();
  } catch (...) {
    *context = nullptr;
    *mask = 0;
    return ncclSuccess;
  }
  c->comm_id = comm_id;
  c->comm_name = comm_name ? comm_name : "";
  c->nranks = nranks;
  c->rank = rank;
  c->nnodes = nnodes;
  *context = c;
  *mask = ncclProfileColl | ncclProfileP2p | ncclProfileKernelCh;
  std::lock_guard<std::mutex> lock(g_mutex);
  open_output();
  g_contexts++;
  if (g_out) {
    std::fprintf(g_out,
                 "{\"kind\":\"comm\",\"comm_id\":%llu,\"comm_name\":\"%s\",\"nranks\":%d,"
                 "\"rank\":%d,\"nnodes\":%d,\"ts_ns\":%llu}\n",
                 static_cast<ull>(comm_id), escape(comm_name).c_str(), nranks, rank, nnodes,
                 static_cast<ull>(now_ns()));
  }
  return ncclSuccess;
}

ncclResult_t start_event(void* context, void** handle, ncclProfilerEventDescr_v5_t* d) {
  *handle = nullptr;
  auto* c = static_cast<Context*>(context);
  if (!c || !d) return ncclSuccess;
  if (d->type == ncclProfileKernelCh) {
    auto* parent = static_cast<Op*>(d->parentObj);
    if (!parent) return ncclSuccess;
    auto* child = new (std::nothrow) Child();
    if (!child) return ncclSuccess;
    child->parent = parent;
    std::lock_guard<std::mutex> lock(g_mutex);
    parent->live_children++;
    if (d->kernelCh.pTimer && (parent->gpu_start == 0 || d->kernelCh.pTimer < parent->gpu_start)) {
      parent->gpu_start = d->kernelCh.pTimer;
    }
    *handle = child;
    return ncclSuccess;
  }
  if (d->type != ncclProfileColl && d->type != ncclProfileP2p) return ncclSuccess;
  char buf[512];
  int expected = 0;
  if (d->type == ncclProfileColl) {
    expected = d->coll.nChannels;
    std::snprintf(buf, sizeof buf,
                  "\"op\":\"coll\",\"func\":\"%s\",\"seq\":%llu,\"count\":%zu,\"datatype\":\"%s\","
                  "\"root\":%d,\"algo\":\"%s\",\"proto\":\"%s\",\"channels\":%u,\"warps\":%u",
                  escape(d->coll.func).c_str(), static_cast<ull>(d->coll.seqNumber), d->coll.count,
                  escape(d->coll.datatype).c_str(), d->coll.root, escape(d->coll.algo).c_str(),
                  escape(d->coll.proto).c_str(), static_cast<unsigned>(d->coll.nChannels),
                  static_cast<unsigned>(d->coll.nWarps));
  } else {
    expected = d->p2p.nChannels;
    std::snprintf(buf, sizeof buf,
                  "\"op\":\"p2p\",\"func\":\"%s\",\"count\":%zu,\"datatype\":\"%s\",\"peer\":%d,"
                  "\"channels\":%u",
                  escape(d->p2p.func).c_str(), d->p2p.count, escape(d->p2p.datatype).c_str(),
                  d->p2p.peer, static_cast<unsigned>(d->p2p.nChannels));
  }
  uint64_t start = now_ns();
  std::lock_guard<std::mutex> lock(g_mutex);
  Op& op = c->slots[c->next];
  if (!op.written && op.live_children > 0) {  // ring full of in-flight ops
    c->dropped++;
    return ncclSuccess;
  }
  write_op(op, false);  // recycled before its children came: flush as incomplete
  c->next = (c->next + 1) % kSlots;
  op.type = d->type;
  op.context = c;
  op.detail = buf;
  op.start_ns = start;
  op.enqueued_ns = op.last_child_ns = op.gpu_start = op.gpu_end = 0;
  op.expected_children = expected;
  op.live_children = op.stopped_children = 0;
  op.written = false;
  *handle = &op;
  return ncclSuccess;
}

ncclResult_t record_state(void* handle, ncclProfilerEventState_v5_t state,
                          ncclProfilerEventStateArgs_v5_t* args) {
  if (!handle || *static_cast<uint64_t*>(handle) != ncclProfileKernelCh) return ncclSuccess;
  auto* child = static_cast<Child*>(handle);
  if (state == ncclProfilerKernelChStop && args && args->kernelCh.pTimer) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (args->kernelCh.pTimer > child->parent->gpu_end) child->parent->gpu_end = args->kernelCh.pTimer;
  }
  return ncclSuccess;
}

ncclResult_t stop_event(void* handle) {
  if (!handle) return ncclSuccess;
  uint64_t now = now_ns();
  if (*static_cast<uint64_t*>(handle) == ncclProfileKernelCh) {
    auto* child = static_cast<Child*>(handle);
    {
      std::lock_guard<std::mutex> lock(g_mutex);
      Op& op = *child->parent;
      op.live_children--;
      op.stopped_children++;
      op.last_child_ns = now;
      maybe_complete(op);
    }
    delete child;
    return ncclSuccess;
  }
  std::lock_guard<std::mutex> lock(g_mutex);
  Op& op = *static_cast<Op*>(handle);
  op.enqueued_ns = now;
  maybe_complete(op);
  return ncclSuccess;
}

ncclResult_t finalize(void* context) {
  auto* c = static_cast<Context*>(context);
  if (!c) return ncclSuccess;
  std::lock_guard<std::mutex> lock(g_mutex);
  for (size_t i = 0; i < kSlots; ++i) {  // oldest first
    Op& op = c->slots[(c->next + i) % kSlots];
    if (!op.written) write_op(op, false);
  }
  if (g_out) {
    std::fprintf(g_out,
                 "{\"kind\":\"comm_end\",\"comm_id\":%llu,\"dropped\":%llu,\"incomplete\":%llu,"
                 "\"ts_ns\":%llu}\n",
                 static_cast<ull>(c->comm_id), static_cast<ull>(c->dropped),
                 static_cast<ull>(c->incomplete), static_cast<ull>(now_ns()));
    std::fflush(g_out);
  }
  delete c;  // NCCL guarantees no events for this comm after finalize
  if (--g_contexts == 0 && g_out) {
    std::fclose(g_out);
    g_out = nullptr;
  }
  return ncclSuccess;
}

struct FlushAtExit {
  ~FlushAtExit() {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_out) std::fflush(g_out);
  }
} g_flush_at_exit;

}  // namespace

extern "C" {
__attribute__((visibility("default"))) ncclProfiler_v5_t ncclProfiler_v5 = {
    "trainxray", init, start_event, stop_event, record_state, finalize,
};
}
