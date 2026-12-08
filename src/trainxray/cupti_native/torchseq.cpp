// Optional helper, compiled against the installed PyTorch headers and linked to
// its libtorch_cpu/libc10. It exposes three libtorch facts through a C ABI so the
// CUPTI collector never depends on libtorch object layouts:
//
//   * forward: the autograd sequence number of the node just created on this thread;
//   * backward: the sequence number and creating thread of the autograd node the
//     engine is currently evaluating on this thread;
//   * the RecordFunction thread id, which is what Node::thread_id() stores.
//
// Joining (forward thread, sequence number) maps an eager backward kernel to the
// Python stack of the forward op that created its autograd node. The collector
// dlopen()s this library lazily, only after libtorch_cpu is already loaded.
#include <ATen/SequenceNumber.h>
#include <ATen/record_function.h>
#include <torch/csrc/autograd/function.h>

#include <cstdint>

#ifndef TRAINXRAY_TORCH_VERSION
#define TRAINXRAY_TORCH_VERSION "unknown"
#endif

extern "C" {

const char* trainxray_torchseq_version() { return TRAINXRAY_TORCH_VERSION; }

// Next sequence number on this thread; the most recent node got peek() - 1.
uint64_t trainxray_torchseq_peek() { return at::sequence_number::peek(); }

uint64_t trainxray_torchseq_thread_id() { return at::RecordFunction::currentThreadId(); }

// 1 and fills seq/thread when the autograd engine is evaluating a node here.
int trainxray_torchseq_current_node(uint64_t* seq, uint64_t* thread) {
  c10::intrusive_ptr<torch::autograd::Node> node = torch::autograd::get_current_node();
  if (!node) return 0;
  *seq = node->sequence_nr();
  *thread = node->thread_id();
  return 1;
}

}  // extern "C"
