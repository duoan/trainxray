// Replays NCCL's documented profiler call order against the trainxray plugin:
// a collective is stopped (enqueued) BEFORE its kernel channel children start
// and stop, which must not touch freed memory. Run under -fsanitize=address.
#include <cstdio>
#include <thread>
#include <vector>

#include "../../src/trainxray/nccl_profiler/nccl/err.h"
#include "../../src/trainxray/nccl_profiler/nccl/profiler.h"

extern "C" ncclProfiler_v5_t ncclProfiler_v5;

int main() {
  auto& p = ncclProfiler_v5;
  void* ctx = nullptr;
  int mask = 0;
  p.init(&ctx, 42, &mask, "harness", 1, 2, 1, nullptr);
  if (!(mask & ncclProfileKernelCh)) return 2;
  for (int op = 0; op < 200; ++op) {
    ncclProfilerEventDescr_v5_t coll{};
    coll.type = ncclProfileColl;
    coll.rank = 1;
    coll.coll.func = "AllReduce";
    coll.coll.seqNumber = op;
    coll.coll.count = 1024;
    coll.coll.datatype = "ncclFloat32";
    coll.coll.algo = "RING";
    coll.coll.proto = "SIMPLE";
    coll.coll.nChannels = 4;
    void* handle = nullptr;
    p.startEvent(ctx, &handle, &coll);
    if (!handle) return 3;
    p.stopEvent(handle);  // enqueued: children still to come
    std::vector<std::thread> channels;
    for (int ch = 0; ch < 4; ++ch) {
      channels.emplace_back([&, ch] {
        ncclProfilerEventDescr_v5_t k{};
        k.type = ncclProfileKernelCh;
        k.parentObj = handle;
        k.kernelCh.channelId = ch;
        k.kernelCh.pTimer = 1000 + ch;
        void* kh = nullptr;
        p.startEvent(ctx, &kh, &k);
        ncclProfilerEventStateArgs_v5_t args{};
        args.kernelCh.pTimer = 5000 + ch;
        p.recordEventState(kh, ncclProfilerKernelChStop, &args);
        p.stopEvent(kh);
      });
      if (op % 2) channels.back().join(), channels.pop_back();  // mix serial and racing
    }
    for (auto& t : channels) t.join();
  }
  // Ops whose children never arrive (self send/recv): more than the slot
  // ring holds, so slots are recycled and flushed as incomplete.
  for (int op = 0; op < 10000; ++op) {
    ncclProfilerEventDescr_v5_t p2p{};
    p2p.type = ncclProfileP2p;
    p2p.p2p.func = "Send";
    p2p.p2p.datatype = "ncclFloat32";
    p2p.p2p.nChannels = 2;
    void* handle = nullptr;
    p.startEvent(ctx, &handle, &p2p);
    p.stopEvent(handle);
  }
  p.finalize(ctx);
  std::puts("harness ok");
  return 0;
}
