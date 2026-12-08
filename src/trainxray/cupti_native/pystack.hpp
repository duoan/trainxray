// In-process CPython stack capture for CUDA launch callbacks.
//
// The launch callback runs on the launching thread while it is parked in native
// code, so that thread's own Python frame chain cannot change underneath us.
// PyTorch bindings usually release the GIL before dispatch, so nothing here may
// require it: the thread state comes from the GIL-state TSS slot, frames are read
// directly, and strings are copied only from already-materialised UTF-8/ASCII
// buffers. No Python object is created, mutated, or reference-counted.
//
// CPython symbols are resolved with dlsym at runtime, so the collector still
// loads into processes that are not Python or run a different minor version.
#pragma once
#include <dlfcn.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifdef TRAINXRAY_PYSTACK
#include <Python.h>
#include <frameobject.h>
#endif

namespace trainxray_pystack {

constexpr int kMaxFrames = 128;

// Identity of one frame: code object address plus the current bytecode offset.
// Lines are resolved only when a never-seen stack is defined.
struct RawFrame {
  const void* code = nullptr;
  int lasti = 0;
};

struct Frame {
  std::string filename, name;
  int line = 0;
};

class Api {
 public:
  bool ok = false;
  std::string reason = "not initialised";

  void init() {
#ifndef TRAINXRAY_PYSTACK
    reason = "collector built without Python headers";
#elif PY_VERSION_HEX >= 0x030B0000
    reason = "launch stacks currently support CPython 3.10 only";
#else
    using VersionFn = const char* (*)();
    auto version = reinterpret_cast<VersionFn>(dlsym(RTLD_DEFAULT, "Py_GetVersion"));
    if (!version) { reason = "target process is not CPython"; return; }
    char expected[16];
    std::snprintf(expected, sizeof expected, "%d.%d.", PY_MAJOR_VERSION, PY_MINOR_VERSION);
    const char* actual = version();
    if (!actual || std::strncmp(actual, expected, std::strlen(expected)) != 0) {
      reason = std::string("CPython version mismatch: built for ") + expected + " target is " +
               (actual ? std::string(actual).substr(0, 8) : "unknown");
      return;
    }
    get_tstate_ = reinterpret_cast<TstateFn>(dlsym(RTLD_DEFAULT, "PyGILState_GetThisThreadState"));
    addr2line_ = reinterpret_cast<Addr2LineFn>(dlsym(RTLD_DEFAULT, "PyCode_Addr2Line"));
    if (!get_tstate_ || !addr2line_) { reason = "required CPython symbols unavailable"; return; }
    ok = true;
    reason = "";
#endif
  }

  // Innermost frame first. Returns 0 for threads without Python frames
  // (e.g. the autograd engine's device threads during eager backward).
  int walk(RawFrame* out) const {
#ifdef TRAINXRAY_PYSTACK
#if PY_VERSION_HEX < 0x030B0000
    if (!ok) return 0;
    PyThreadState* tstate = get_tstate_();
    if (!tstate) return 0;
    PyFrameObject* frame = tstate->frame;
    int n = 0;
    while (frame && n < kMaxFrames) {
      out[n].code = frame->f_code;
      out[n].lasti = frame->f_lasti;
      ++n;
      frame = frame->f_back;
    }
    return n;
#endif
#endif
    (void)out;
    return 0;
  }

  // Resolve one frame. Called only for stacks never seen before; the code
  // object is alive because it is still referenced by the live frame chain.
  Frame resolve(const RawFrame& raw) const {
    Frame result;
#ifdef TRAINXRAY_PYSTACK
#if PY_VERSION_HEX < 0x030B0000
    auto* code = static_cast<PyCodeObject*>(const_cast<void*>(raw.code));
    result.filename = text(code->co_filename);
    result.name = text(code->co_name);
    // 3.10 stores f_lasti in code units; PyCode_Addr2Line takes a byte offset.
    result.line = raw.lasti < 0 ? code->co_firstlineno
                                : addr2line_(code, raw.lasti * static_cast<int>(sizeof(_Py_CODEUNIT)));
#endif
#endif
    (void)raw;
    return result;
  }

 private:
#ifdef TRAINXRAY_PYSTACK
  using TstateFn = PyThreadState* (*)();
  using Addr2LineFn = int (*)(PyCodeObject*, int);
  TstateFn get_tstate_ = nullptr;
  Addr2LineFn addr2line_ = nullptr;

  // Read-only string copy: compact ASCII data, or a UTF-8 cache that already
  // exists. Never calls PyUnicode_AsUTF8, which would allocate the cache.
  static std::string text(PyObject* object) {
    if (!object || !PyUnicode_Check(object)) return "<unknown>";
    auto* ascii = reinterpret_cast<PyASCIIObject*>(object);
    if (ascii->state.compact && ascii->state.ascii)
      return std::string(reinterpret_cast<const char*>(ascii + 1), static_cast<size_t>(ascii->length));
    auto* compact = reinterpret_cast<PyCompactUnicodeObject*>(object);
    if (ascii->state.compact && compact->utf8)
      return std::string(compact->utf8, static_cast<size_t>(compact->utf8_length));
    return "<non-ascii>";
  }
#endif
};

inline uint64_t hash_frames(const RawFrame* frames, int n) {
  uint64_t h = 0xcbf29ce484222325ULL ^ static_cast<uint64_t>(n);
  for (int i = 0; i < n; ++i) {
    uint64_t v = reinterpret_cast<uintptr_t>(frames[i].code) ^ (static_cast<uint64_t>(frames[i].lasti) << 48);
    v ^= v >> 33; v *= 0xff51afd7ed558ccdULL; v ^= v >> 33;
    h = (h ^ v) * 0x100000001b3ULL;
  }
  return h ? h : 1;
}

}  // namespace trainxray_pystack
