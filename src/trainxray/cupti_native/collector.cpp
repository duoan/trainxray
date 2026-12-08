// External CUDA injection collector, built against the CUDA 13 CUPTI SDK.
// pystack.hpp must come first: it may include Python.h, which sets feature macros.
#include "pystack.hpp"
// Buffer callbacks only transfer ownership of preallocated storage. In particular,
// neither callback calls CUPTI, allocates, parses records, or performs disk I/O.
#include <cupti.h>
#include <algorithm>
#include <cmath>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>
#include <unistd.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <cerrno>
#include <cstddef>
#include <time.h>

namespace {
thread_local std::vector<uint64_t> external_stack;
// Launch-stack state for the calling thread. Runtime launches nest a driver
// launch; the nested call reuses the outer stack instead of walking again.
thread_local int launch_depth = 0;
thread_local uint32_t launch_stack = 0;
thread_local uint32_t launch_counter = 0;
// True while the outermost active launch is a graph launch: nodes CREATED then
// belong to lazy instantiation/upload, not to stream capture of model code.
thread_local bool launch_is_graph = false;
// Autograd sequence joins (eager backward -> forward stack), see torchseq.cpp.
thread_local uint64_t fwd_last_seq = 0, fwd_thread_id = 0;
thread_local bool bwd_valid = false;
thread_local uint64_t bwd_seq = 0, bwd_thread = 0;
thread_local std::unordered_map<uint64_t, uint32_t> launch_stack_cache;
// Stack id 1 is the explicit "launched from a thread without Python frames" bucket.
constexpr uint32_t kNoPythonStack = 1;
constexpr size_t kMaxPendingLaunches = size_t(4) << 20;
struct Buffer { uint8_t* data = nullptr; size_t valid = 0; };
struct RingEvent {
  uint8_t kind_idx = 0;
  uint16_t copy_kind = 0;
  uint32_t name_id = 0, device = 0, context = 0, stream = 0, correlation = 0, tid = 0;
  uint64_t start_ns = 0, end_ns = 0, bytes = 0;
};
struct KernelAgg {
  uint32_t device = 0, stream = 0, name_id = 0;
  uint64_t count = 0, total_ns = 0, min_ns = UINT64_MAX, max_ns = 0;
  uint64_t reservoir[256] = {};
  uint32_t reservoir_n = 0;
};
struct DeviceAgg {
  uint32_t device = 0;
  uint64_t first_start_ns = 0, last_end_ns = 0, busy_ns = 0;
  uint64_t gap_count = 0, gap_total_ns = 0, gap_max_ns = 0;
  uint64_t gap_reservoir[256] = {};
  uint32_t gap_reservoir_n = 0;
  uint64_t tail_start_ns = 0, tail_end_ns = 0;
  bool has_tail = false;
  std::vector<std::pair<uint64_t, uint64_t>> batch_intervals;
};
// Lazily dlopen()ed libtorch helper (torchseq.cpp). Loading is retried until
// libtorch_cpu is present in the process, then succeeds or fails once.
struct TorchSeq {
  std::mutex mutex;
  std::atomic<int> state{0};  // 0 pending, 1 ready, 2 failed
  std::string path, reason = "not loaded";
  uint64_t (*peek)() = nullptr;
  uint64_t (*thread_id)() = nullptr;
  int (*current_node)(uint64_t*, uint64_t*) = nullptr;
  bool ready() {
    int current = state.load(std::memory_order_acquire);
    if (current) return current == 1;
    std::lock_guard<std::mutex> lock(mutex);
    current = state.load(std::memory_order_relaxed);
    if (current) return current == 1;
    if (path.empty()) { reason = "torchseq helper unavailable"; state.store(2); return false; }
    if (!dlopen("libtorch_cpu.so", RTLD_LAZY | RTLD_NOLOAD)) { reason = "libtorch_cpu not loaded yet"; return false; }
    void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) { const char* e = dlerror(); reason = e ? e : "dlopen failed"; state.store(2); return false; }
    peek = reinterpret_cast<uint64_t (*)()>(dlsym(handle, "trainxray_torchseq_peek"));
    thread_id = reinterpret_cast<uint64_t (*)()>(dlsym(handle, "trainxray_torchseq_thread_id"));
    current_node = reinterpret_cast<int (*)(uint64_t*, uint64_t*)>(dlsym(handle, "trainxray_torchseq_current_node"));
    if (!peek || !thread_id || !current_node) { reason = "torchseq symbols missing"; state.store(2); return false; }
    reason = "";
    state.store(1, std::memory_order_release);
    return true;
  }
};
struct FwdSeq { uint64_t seq; uint32_t thread, stack; };

// ARGUS-style log-KDE valley clustering; the reference is trainxray/windows.py
// (cluster_durations) and tests compare the two on identical input.
struct Cluster { uint64_t count; double p50, p99; };
constexpr size_t kClusterSamples = 256;
constexpr int kClusterGrid = 64;
double sorted_quantile(const double* v, size_t n, double fraction) {
  double position = static_cast<double>(n - 1) * fraction;
  size_t left = static_cast<size_t>(std::floor(position));
  size_t right = left + 1 < n ? left + 1 : n - 1;
  return v[left] + (v[right] - v[left]) * (position - static_cast<double>(left));
}
std::vector<Cluster> cluster_durations(std::vector<double> values) {
  std::vector<Cluster> clusters;
  for (double& value : values) value = std::max(value, 1.0);
  std::sort(values.begin(), values.end());
  const size_t n = values.size();
  if (n == 0) return clusters;
  auto triple = [&](size_t begin, size_t end) {
    clusters.push_back({end - begin, sorted_quantile(values.data() + begin, end - begin, 0.5),
                        sorted_quantile(values.data() + begin, end - begin, 0.99)});
  };
  const size_t min_side = std::max<size_t>(5, static_cast<size_t>(std::ceil(0.03 * static_cast<double>(n))));
  if (n < 2 * min_side || values.front() == values.back()) { triple(0, n); return clusters; }
  std::vector<double> logs(n);
  for (size_t i = 0; i < n; ++i) logs[i] = std::log(values[i]);
  std::vector<double> sample;
  if (n <= kClusterSamples) sample = logs;
  else {
    sample.resize(kClusterSamples);
    for (size_t i = 0; i < kClusterSamples; ++i)
      sample[i] = sorted_quantile(logs.data(), n, static_cast<double>(i) / (kClusterSamples - 1));
  }
  const double m = static_cast<double>(sample.size());
  long double mean = 0, var = 0;
  for (double x : sample) mean += x;
  mean /= m;
  for (double x : sample) var += (x - mean) * (x - mean);
  const double std_dev = std::sqrt(static_cast<double>(var / (m - 1)));
  const double bandwidth = std::max(0.05, 1.06 * std_dev * std::pow(m, -0.2));
  const double low = sample.front() - 3 * bandwidth, high = sample.back() + 3 * bandwidth;
  const double step = (high - low) / (kClusterGrid - 1);
  double grid[kClusterGrid], density[kClusterGrid];
  for (int i = 0; i < kClusterGrid; ++i) {
    grid[i] = low + step * i;
    long double sum = 0;
    for (double x : sample) { double z = (grid[i] - x) / bandwidth; sum += std::exp(-0.5 * z * z); }
    density[i] = static_cast<double>(sum);
  }
  std::vector<size_t> cuts;
  size_t previous_cut = 0;
  double previous_boundary = 0;
  for (int i = 1; i < kClusterGrid - 1; ++i) {
    if (!(density[i] < density[i - 1] && density[i] <= density[i + 1])) continue;
    size_t cut = static_cast<size_t>(std::lower_bound(logs.begin(), logs.end(), grid[i]) - logs.begin());
    if (cut - previous_cut < min_side || n - cut < min_side) continue;
    if (!cuts.empty() && grid[i] - previous_boundary < 2.0 * bandwidth) continue;
    cuts.push_back(cut);
    previous_cut = cut;
    previous_boundary = grid[i];
  }
  size_t begin = 0;
  for (size_t cut : cuts) { triple(begin, cut); begin = cut; }
  triple(begin, n);
  return clusters;
}

// Best-effort link to a resident `trainxray agent` over a Unix socket.
// Used only from the collector worker thread, never from CUDA/app threads.
// Non-blocking with a bounded outbox: if the agent is slow or gone, whole
// messages are dropped and counted; local files remain the source of truth.
// An address starting with '@' is a Linux abstract socket name.
struct AgentLink {
  std::string address, hello;
  int fd = -1;
  std::string outbox, inbox;
  uint64_t sent = 0, dropped = 0, connects = 0, commands = 0;
  std::chrono::steady_clock::time_point next_attempt{};
  static constexpr size_t kMaxOutbox = size_t(4) << 20;

  bool enabled() const { return !address.empty(); }
  void close_link() { if (fd >= 0) { ::close(fd); fd = -1; } outbox.clear(); inbox.clear(); }
  // Commands from the agent (one JSON object per line), read without blocking.
  void poll(std::vector<std::string>& lines) {
    if (fd < 0) return;
    char buffer[4096];
    while (true) {
      ssize_t n = ::recv(fd, buffer, sizeof buffer, MSG_DONTWAIT);
      if (n > 0) {
        inbox.append(buffer, static_cast<size_t>(n));
        if (inbox.size() > 65536) inbox.clear();  // misbehaving peer: drop, never grow
        continue;
      }
      if (n == 0) { close_link(); return; }
      if (errno != EAGAIN && errno != EWOULDBLOCK) close_link();
      break;
    }
    size_t start = 0, end;
    while ((end = inbox.find('\n', start)) != std::string::npos) {
      lines.emplace_back(inbox.substr(start, end - start));
      ++commands;
      start = end + 1;
    }
    inbox.erase(0, start);
  }
  void try_connect() {
    if (fd >= 0 || !enabled()) return;
    auto now = std::chrono::steady_clock::now();
    if (now < next_attempt) return;
    next_attempt = now + std::chrono::seconds(2);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    size_t length = address.size();
    if (length >= sizeof(addr.sun_path)) return;
    std::memcpy(addr.sun_path, address.data(), length);
    if (address[0] == '@') addr.sun_path[0] = '\0';
    socklen_t size = static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + length + (address[0] == '@' ? 0 : 1));
    int sock = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (sock < 0) return;
    if (::connect(sock, reinterpret_cast<sockaddr*>(&addr), size) != 0) { ::close(sock); return; }
    int flags = fcntl(sock, F_GETFL, 0);
    fcntl(sock, F_SETFL, flags | O_NONBLOCK);
    fd = sock;
    ++connects;
    outbox = hello;  // every (re)connection starts with identification
  }
  void send(const std::string& message) {
    if (!enabled()) return;
    try_connect();
    if (fd < 0 || outbox.size() + message.size() > kMaxOutbox) { ++dropped; return; }
    outbox += message;
    ++sent;
    pump();
  }
  void pump() {
    if (fd < 0) { try_connect(); if (fd < 0) return; }
    while (!outbox.empty()) {
      ssize_t n = ::send(fd, outbox.data(), outbox.size(), MSG_DONTWAIT | MSG_NOSIGNAL);
      if (n > 0) { outbox.erase(0, static_cast<size_t>(n)); continue; }
      if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return;
      close_link();  // peer gone: drop the partial stream, reconnect later
      return;
    }
  }
};

struct WindowAgg {
  uint32_t device = 0, stream = 0, name_id = 0;
  uint32_t seen = 0;
  uint64_t samples[kClusterSamples] = {};
};
struct BwdSeq { uint32_t correlation, thread; uint64_t seq; };

struct Collector {
  pid_t pid = getpid();
  std::string directory, error;
  size_t buffer_size = 0;
  unsigned flush_ms = 100;
  bool layers = false, provenance = false, graph_subscribed = false, flight_mode = false;
  bool launch_stacks = false;
  uint32_t launch_sample = 1;
  trainxray_pystack::Api py;
  std::mutex stack_mutex;
  std::unordered_map<uint64_t, uint32_t> stack_ids;
  uint32_t next_stack_id = kNoPythonStack + 1;
  std::vector<uint64_t> pending_launches;  // (correlation << 32) | stack_id
  std::string pending_stack_defs;          // JSONL definitions, written by the worker
  FILE* launches_out = nullptr;
  TorchSeq torchseq;
  std::vector<FwdSeq> pending_fwd;
  std::vector<BwdSeq> pending_bwd;
  FILE* fwd_out = nullptr;
  FILE* bwd_out = nullptr;
  std::atomic<uint64_t> fwd_records{0}, bwd_records{0}, bwd_no_node{0};
  FILE* stacks_out = nullptr;
  std::atomic<uint64_t> launch_calls{0}, launch_walks{0}, launch_no_python{0},
    launch_sampled_out{0}, launch_dropped{0}, graph_node_stacks{0};
  size_t ring_capacity = 100000, marker_ring_capacity = 50000, max_dumps = 5;
  CUpti_SubscriberHandle graph_subscriber{};
  FILE* graph_nodes = nullptr;
  std::mutex graph_mutex;
  std::vector<Buffer> buffers;
  // Fixed-capacity rings; each buffer is free, owned by CUPTI, ready, or parsing.
  std::vector<size_t> free_ring, ready_ring;
  size_t free_head = 0, free_count = 0, ready_head = 0, ready_count = 0;
  std::mutex queue_mutex, error_mutex, control_mutex, dump_mutex;
  std::condition_variable ready_cv, control_cv;
  std::atomic<bool> stop_control{false}, stop_worker{false}, initialized{false};
  std::atomic<uint64_t> starvation{0}, parse_errors{0}, dropped{0};
  uint64_t records = 0, counts[6] = {}, dumps_written = 0;
  uint64_t sync_wait_ns = 0, memcpy_bytes = 0, memset_bytes = 0;
  uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
  uint32_t version = 0;
  FILE* events = nullptr;
  FILE* markers = nullptr;
  FILE* triggers = nullptr;
  std::thread worker, control;
  std::vector<CUpti_ActivityKind> enabled;
  // Flight-mode worker-owned state (no extra locks in emit()).
  std::unordered_map<std::string, uint32_t> name_to_id;
  std::vector<std::string> id_to_name;
  std::vector<RingEvent> event_ring;
  size_t event_ring_head = 0, event_ring_count = 0;
  std::vector<std::string> marker_ring;
  size_t marker_ring_head = 0, marker_ring_count = 0;
  std::unordered_map<uint64_t, KernelAgg> kernel_aggs;
  std::unordered_map<uint32_t, DeviceAgg> device_aggs;
  // Online windowed kernel summaries (flight mode): one reservoir per kernel key
  // for the current GPU-time window, clustered and written at window rollover.
  uint64_t window_ns = 0, window_origin = 0, current_window = UINT64_MAX;
  uint64_t window_late = 0, windows_flushed = 0, window_records = 0;
  std::unordered_map<uint64_t, WindowAgg> window_aggs;
  FILE* windows_out = nullptr;
  std::string identity = "{}";  // host + torchrun coordinates, JSON object
  AgentLink agent;
  std::vector<std::pair<std::string, int64_t>> pending_dumps;

  void fail(const std::string& message) {
    std::lock_guard<std::mutex> lock(error_mutex);
    if (error.empty()) error = message;
  }
  bool check(CUptiResult result, const char* operation) {
    if (result == CUPTI_SUCCESS) return true;
    const char* name = nullptr;
    cuptiGetResultString(result, &name);
    fail(std::string(operation) + ": " + (name ? name : "unknown CUPTI error"));
    return false;
  }
  static std::string quote(const char* value) {
    std::string result = "\"";
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(value ? value : ""); *p; ++p) {
      if (*p == '"' || *p == '\\') { result += '\\'; result += static_cast<char>(*p); }
      else if (*p < 32) { char escape[7]; std::snprintf(escape, sizeof escape, "\\u%04x", *p); result += escape; }
      else result += static_cast<char>(*p);
    }
    return result + '"';
  }
  void status(bool finished) {
    std::string path = directory + "/status-" + std::to_string(pid) + ".json";
    std::string temporary = path + ".tmp";
    FILE* output = std::fopen(temporary.c_str(), "w");
    if (!output) { fail("cannot open status output"); return; }
    std::string message;
    { std::lock_guard<std::mutex> lock(error_mutex); message = error; }
    std::string torchseq_reason;
    { std::lock_guard<std::mutex> lock(torchseq.mutex); torchseq_reason = launch_stacks ? torchseq.reason : ""; }
    uint32_t unique_stacks = 0;
    { std::lock_guard<std::mutex> lock(stack_mutex); unique_stacks = next_stack_id - kNoPythonStack - 1; }
    std::fprintf(output,
      "{\"initialized\":%s,\"cupti_version\":%u,\"records_written\":%llu,"
      "\"dropped_records\":%llu,\"buffer_starvation\":%llu,\"parse_errors\":%llu,"
      "\"error\":%s,\"finished\":%s,\"pid\":%d,\"identity\":%s,\"counts\":{"
      "\"kernel\":%llu,\"memcpy\":%llu,\"memset\":%llu,\"driver\":%llu,\"synchronization\":%llu,\"runtime\":%llu},"
      "\"launch_stacks\":{\"requested\":%s,\"active\":%s,\"reason\":%s,\"sample_every\":%u,"
      "\"launches\":%llu,\"stack_walks\":%llu,\"no_python_frames\":%llu,\"sampled_out\":%llu,"
      "\"dropped\":%llu,\"unique_stacks\":%u,\"graph_node_stacks\":%llu,"
      "\"autograd\":{\"active\":%s,\"reason\":%s,\"forward_records\":%llu,"
      "\"backward_records\":%llu,\"backward_without_node\":%llu}}}\n",
      initialized ? "true" : "false", version, (unsigned long long)records,
      (unsigned long long)dropped.load(), (unsigned long long)starvation.load(),
      (unsigned long long)parse_errors.load(), quote(message.c_str()).c_str(), finished ? "true" : "false", pid, identity.c_str(),
      (unsigned long long)counts[0], (unsigned long long)counts[1], (unsigned long long)counts[2],
      (unsigned long long)counts[3], (unsigned long long)counts[4], (unsigned long long)counts[5],
      launch_stacks ? "true" : "false", launch_stacks && py.ok ? "true" : "false",
      quote(launch_stacks ? py.reason.c_str() : "").c_str(), launch_sample,
      (unsigned long long)launch_calls.load(), (unsigned long long)launch_walks.load(),
      (unsigned long long)launch_no_python.load(), (unsigned long long)launch_sampled_out.load(),
      (unsigned long long)launch_dropped.load(), unique_stacks,
      (unsigned long long)graph_node_stacks.load(),
      torchseq.state.load() == 1 ? "true" : "false", quote(torchseq_reason.c_str()).c_str(),
      (unsigned long long)fwd_records.load(), (unsigned long long)bwd_records.load(),
      (unsigned long long)bwd_no_node.load());
    bool bad = std::ferror(output);
    if (std::fclose(output) != 0) bad = true;
    if (bad || std::rename(temporary.c_str(), path.c_str()) != 0) fail("cannot write status output");
  }
  uint64_t next_rand() {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return rng_state * 0x2545F4914F6CDD1DULL;
  }
  uint32_t intern_name(const char* raw) {
    std::string key = raw ? raw : "";
    auto it = name_to_id.find(key);
    if (it != name_to_id.end()) return it->second;
    if (id_to_name.size() >= 65535) {
      auto other = name_to_id.find("<other>");
      if (other != name_to_id.end()) return other->second;
      uint32_t id = static_cast<uint32_t>(id_to_name.size());
      id_to_name.push_back("<other>");
      name_to_id.emplace("<other>", id);
      return id;
    }
    uint32_t id = static_cast<uint32_t>(id_to_name.size());
    id_to_name.push_back(key);
    name_to_id.emplace(std::move(key), id);
    return id;
  }
  template <size_t Cap>
  void reservoir_push(uint64_t (&samples)[Cap], uint32_t& seen, uint64_t value) {
    if (seen < Cap) {
      samples[seen] = value;
    } else {
      uint64_t idx = next_rand() % (static_cast<uint64_t>(seen) + 1);
      if (idx < Cap) samples[idx] = value;
    }
    ++seen;
  }
  static double reservoir_pct_ms(const uint64_t* samples, uint32_t seen, size_t cap, double pct) {
    uint32_t n = seen < cap ? seen : static_cast<uint32_t>(cap);
    if (n == 0) return 0.0;
    std::vector<uint64_t> sorted(samples, samples + n);
    std::sort(sorted.begin(), sorted.end());
    double pos = (pct / 100.0) * static_cast<double>(n - 1);
    size_t lo = static_cast<size_t>(pos);
    size_t hi = lo + 1 < n ? lo + 1 : lo;
    double frac = pos - static_cast<double>(lo);
    double val = static_cast<double>(sorted[lo]) * (1.0 - frac) + static_cast<double>(sorted[hi]) * frac;
    return val / 1e6;
  }
  void flush_device_intervals(DeviceAgg& d) {
    if (d.batch_intervals.empty()) return;
    std::sort(d.batch_intervals.begin(), d.batch_intervals.end());
    for (const auto& iv : d.batch_intervals) {
      if (d.first_start_ns == 0 || iv.first < d.first_start_ns) d.first_start_ns = iv.first;
      if (iv.second > d.last_end_ns) d.last_end_ns = iv.second;
      if (!d.has_tail) {
        d.tail_start_ns = iv.first;
        d.tail_end_ns = iv.second;
        d.has_tail = true;
      } else if (iv.first <= d.tail_end_ns) {
        if (iv.second > d.tail_end_ns) d.tail_end_ns = iv.second;
      } else {
        d.busy_ns += d.tail_end_ns - d.tail_start_ns;
        uint64_t gap = iv.first - d.tail_end_ns;
        ++d.gap_count;
        d.gap_total_ns += gap;
        if (gap > d.gap_max_ns) d.gap_max_ns = gap;
        reservoir_push(d.gap_reservoir, d.gap_reservoir_n, gap);
        d.tail_start_ns = iv.first;
        d.tail_end_ns = iv.second;
      }
    }
    d.batch_intervals.clear();
  }
  void flush_window() {
    if (!windows_out || window_aggs.empty()) return;
    std::string line;
    for (const auto& kv : window_aggs) {
      const WindowAgg& a = kv.second;
      size_t m = a.seen < kClusterSamples ? a.seen : kClusterSamples;
      std::vector<double> durations(a.samples, a.samples + m);
      std::vector<Cluster> clusters = cluster_durations(std::move(durations));
      const char* name = a.name_id < id_to_name.size() ? id_to_name[a.name_id].c_str() : "";
      line = "{\"window\":" + std::to_string(current_window) + ",\"pid\":" + std::to_string(pid) +
        ",\"device\":" + std::to_string(a.device) + ",\"stream\":" + std::to_string(a.stream) +
        ",\"name\":" + quote(name) + ",\"count\":" + std::to_string(a.seen) + ",\"clusters\":[";
      // Counts scale from the reservoir to the window's full population.
      uint64_t assigned = 0;
      for (size_t i = 0; i < clusters.size(); ++i) {
        uint64_t count = i + 1 == clusters.size() ? a.seen - assigned
          : static_cast<uint64_t>(std::llround(static_cast<double>(clusters[i].count) * a.seen / m));
        assigned += count;
        char buffer[96];
        std::snprintf(buffer, sizeof buffer, "%s[%llu,%.1f,%.1f]", i ? "," : "",
                      (unsigned long long)count, clusters[i].p50, clusters[i].p99);
        line += buffer;
      }
      line += "]}\n";
      window_records += clusters.size();
      if (std::fwrite(line.data(), 1, line.size(), windows_out) != line.size()) { fail("cannot write windows"); break; }
      agent.send(line);
    }
    window_aggs.clear();
    ++windows_flushed;
    if (agent.enabled()) {
      agent.send("{\"kind\":\"window_close\",\"pid\":" + std::to_string(pid) +
        ",\"window\":" + std::to_string(current_window) +
        ",\"window_ns\":" + std::to_string(window_ns) +
        ",\"origin_ns\":" + std::to_string(window_origin) +
        ",\"dropped_records\":" + std::to_string(dropped.load()) +
        ",\"late_events\":" + std::to_string(window_late) +
        ",\"agent_dropped\":" + std::to_string(agent.dropped) + "}\n");
    }
  }
  void write_window_meta() {
    if (!windows_out) return;
    std::fprintf(windows_out,
      "{\"kind\":\"window_meta\",\"pid\":%d,\"origin_ns\":%llu,\"window_ns\":%llu,"
      "\"windows\":%llu,\"records\":%llu,\"late_events\":%llu,"
      "\"agent_sent\":%llu,\"agent_dropped\":%llu,\"agent_connects\":%llu}\n",
      pid, (unsigned long long)window_origin, (unsigned long long)window_ns,
      (unsigned long long)windows_flushed, (unsigned long long)window_records,
      (unsigned long long)window_late, (unsigned long long)agent.sent,
      (unsigned long long)agent.dropped, (unsigned long long)agent.connects);
  }
  void window_add(uint64_t key, uint32_t device, uint32_t stream, uint32_t name_id, uint64_t start, uint64_t dur) {
    if (!window_origin) window_origin = start;
    uint64_t w = start >= window_origin ? (start - window_origin) / window_ns : 0;
    if (current_window == UINT64_MAX) current_window = w;
    if (w > current_window) { flush_window(); current_window = w; }
    else if (w < current_window || start < window_origin) ++window_late;  // folded into the current window
    WindowAgg& a = window_aggs[key];
    if (a.seen == 0) { a.device = device; a.stream = stream; a.name_id = name_id; }
    reservoir_push(a.samples, a.seen, dur);
  }
  void finalize_device_intervals() {
    for (auto& kv : device_aggs) flush_device_intervals(kv.second);
  }
  void write_aggregate(bool finished) {
    if (!flight_mode) return;
    finalize_device_intervals();
    std::string path = directory + "/aggregate-" + std::to_string(pid) + ".json";
    std::string temporary = path + ".tmp";
    FILE* output = std::fopen(temporary.c_str(), "w");
    if (!output) { fail("cannot open aggregate output"); return; }
    std::fprintf(output,
      "{\"pid\":%d,\"finished\":%s,\"mode\":\"flight\",\"records_seen\":%llu,"
      "\"dumps_written\":%llu,\"max_dumps\":%zu,\"sync_wait_ms\":%.6f,"
      "\"memcpy_bytes\":%llu,\"memset_bytes\":%llu,"
      "\"counts\":{\"kernel\":%llu,\"memcpy\":%llu,\"memset\":%llu,"
      "\"driver\":%llu,\"synchronization\":%llu,\"runtime\":%llu},"
      "\"gpu_devices\":[",
      pid, finished ? "true" : "false", (unsigned long long)records,
      (unsigned long long)dumps_written, max_dumps,
      static_cast<double>(sync_wait_ns) / 1e6,
      (unsigned long long)memcpy_bytes, (unsigned long long)memset_bytes,
      (unsigned long long)counts[0], (unsigned long long)counts[1], (unsigned long long)counts[2],
      (unsigned long long)counts[3], (unsigned long long)counts[4], (unsigned long long)counts[5]);
    bool first_dev = true;
    for (const auto& kv : device_aggs) {
      const DeviceAgg& d = kv.second;
      uint64_t total_busy = d.busy_ns + (d.has_tail ? (d.tail_end_ns - d.tail_start_ns) : 0);
      double span_ms = d.last_end_ns > d.first_start_ns ? static_cast<double>(d.last_end_ns - d.first_start_ns) / 1e6 : 0.0;
      double gap_p50 = reservoir_pct_ms(d.gap_reservoir, d.gap_reservoir_n, 256, 50.0);
      double gap_p99 = reservoir_pct_ms(d.gap_reservoir, d.gap_reservoir_n, 256, 99.0);
      if (!first_dev) std::fputc(',', output);
      first_dev = false;
      std::fprintf(output,
        "{\"pid\":%d,\"device\":%u,\"start_ns\":%llu,\"end_ns\":%llu,"
        "\"busy_ms\":%.6f,\"activity_span_ms\":%.6f,"
        "\"gap_count\":%llu,\"gap_total_ms\":%.6f,\"gap_p50_ms\":%.6f,"
        "\"gap_p99_ms\":%.6f,\"gap_max_ms\":%.6f}",
        pid, d.device, (unsigned long long)d.first_start_ns, (unsigned long long)d.last_end_ns,
        static_cast<double>(total_busy) / 1e6, span_ms,
        (unsigned long long)d.gap_count, static_cast<double>(d.gap_total_ns) / 1e6,
        gap_p50, gap_p99, static_cast<double>(d.gap_max_ns) / 1e6);
    }
    std::fputs("],\"kernel_stats\":[", output);
    std::vector<const KernelAgg*> sorted_kernels;
    sorted_kernels.reserve(kernel_aggs.size());
    for (const auto& kv : kernel_aggs) sorted_kernels.push_back(&kv.second);
    size_t limit = sorted_kernels.size() < 200 ? sorted_kernels.size() : 200;
    std::partial_sort(sorted_kernels.begin(), sorted_kernels.begin() + limit, sorted_kernels.end(),
      [](const KernelAgg* a, const KernelAgg* b) { return a->total_ns > b->total_ns; });
    for (size_t i = 0; i < limit; ++i) {
      const KernelAgg* k = sorted_kernels[i];
      if (i > 0) std::fputc(',', output);
      const char* kname = k->name_id < id_to_name.size() ? id_to_name[k->name_id].c_str() : "";
      double p50 = reservoir_pct_ms(k->reservoir, k->reservoir_n, 256, 50.0);
      double p99 = reservoir_pct_ms(k->reservoir, k->reservoir_n, 256, 99.0);
      std::fprintf(output,
        "{\"pid\":%d,\"device\":%u,\"stream\":%u,\"name\":%s,\"count\":%llu,"
        "\"total_ms\":%.6f,\"min_ms\":%.6f,\"max_ms\":%.6f,\"p50_ms\":%.6f,\"p99_ms\":%.6f}",
        pid, k->device, k->stream, quote(kname).c_str(), (unsigned long long)k->count,
        static_cast<double>(k->total_ns) / 1e6,
        static_cast<double>(k->min_ns == UINT64_MAX ? 0 : k->min_ns) / 1e6,
        static_cast<double>(k->max_ns) / 1e6, p50, p99);
    }
    std::fputs("]}\n", output);
    bool bad = std::ferror(output);
    if (std::fclose(output) != 0) bad = true;
    if (bad || std::rename(temporary.c_str(), path.c_str()) != 0) fail("cannot write aggregate output");
  }
  void format_event_line(const RingEvent& ev, std::string& line) {
    static const char* kKinds[6] = {"kernel", "memcpy", "memset", "driver", "synchronization", "runtime"};
    const char* kind = ev.kind_idx < 6 ? kKinds[ev.kind_idx] : "kernel";
    const char* name = ev.name_id < id_to_name.size() ? id_to_name[ev.name_id].c_str() : "";
    bool gpu = ev.kind_idx == 0 || ev.kind_idx == 1 || ev.kind_idx == 2 || ev.kind_idx == 4;
    line = "{\"kind\":" + quote(kind) + ",\"name\":" + quote(name) +
      ",\"start_ns\":" + std::to_string(ev.start_ns) + ",\"end_ns\":" + std::to_string(ev.end_ns) +
      ",\"pid\":" + std::to_string(pid) + ",\"correlation\":" + std::to_string(ev.correlation);
    if (gpu) {
      line += ",\"context\":" + std::to_string(ev.context) + ",\"stream\":" + std::to_string(ev.stream);
      if (ev.kind_idx != 4) line += ",\"device\":" + std::to_string(ev.device);
    } else {
      line += ",\"tid\":" + std::to_string(ev.tid);
    }
    if (ev.kind_idx == 1 || ev.kind_idx == 2) line += ",\"bytes\":" + std::to_string(ev.bytes);
    if (ev.kind_idx == 1) line += ",\"copy_kind\":" + std::to_string(ev.copy_kind);
    line += "}\n";
  }
  void process_pending_dumps() {
    if (!flight_mode) return;
    std::vector<std::pair<std::string, int64_t>> batch;
    {
      std::lock_guard<std::mutex> lock(dump_mutex);
      batch.swap(pending_dumps);
    }
    for (const auto& req : batch) {
      if (dumps_written >= max_dumps) break;
      std::string line;
      size_t dumped_events = 0;
      if (events && event_ring_count > 0) {
        size_t start_idx = (event_ring_head + ring_capacity - event_ring_count) % ring_capacity;
        for (size_t i = 0; i < event_ring_count; ++i) {
          const RingEvent& ev = event_ring[(start_idx + i) % ring_capacity];
          format_event_line(ev, line);
          if (std::fwrite(line.data(), 1, line.size(), events) != line.size()) {
            fail("cannot write dumped events"); break;
          }
          ++dumped_events;
        }
        std::fflush(events);
        event_ring_count = 0;
        event_ring_head = 0;
      }
      if (markers && marker_ring_count > 0) {
        size_t start_idx = (marker_ring_head + marker_ring_capacity - marker_ring_count) % marker_ring_capacity;
        for (size_t i = 0; i < marker_ring_count; ++i) {
          const std::string& m = marker_ring[(start_idx + i) % marker_ring_capacity];
          if (std::fwrite(m.data(), 1, m.size(), markers) != m.size()) {
            fail("cannot write dumped markers"); break;
          }
        }
        std::fflush(markers);
        marker_ring_count = 0;
        marker_ring_head = 0;
      }
      if (triggers) {
        timespec ts{}; clock_gettime(CLOCK_REALTIME, &ts);
        uint64_t now_ns = uint64_t(ts.tv_sec) * 1000000000ULL + ts.tv_nsec;
        std::string tline = "{\"dump_index\":" + std::to_string(dumps_written) +
          ",\"reason\":" + quote(req.first.c_str()) +
          ",\"step\":" + std::to_string(req.second) +
          ",\"events\":" + std::to_string(dumped_events) +
          ",\"pid\":" + std::to_string(pid) +
          ",\"timestamp_ns\":" + std::to_string(now_ns) + "}\n";
        if (std::fwrite(tline.data(), 1, tline.size(), triggers) != tline.size()) fail("cannot write trigger output");
        std::fflush(triggers);
      }
      ++dumps_written;
      write_aggregate(false);
    }
  }
  void marker(const std::string& fields) {
    std::string line = fields + ",\"pid\":" + std::to_string(pid) + "}\n";
    if (flight_mode) {
      if (marker_ring_capacity > 0) {
        marker_ring[marker_ring_head] = std::move(line);
        marker_ring_head = (marker_ring_head + 1) % marker_ring_capacity;
        if (marker_ring_count < marker_ring_capacity) ++marker_ring_count;
      }
      return;
    }
    if (std::fwrite(line.data(), 1, line.size(), markers) != line.size()) fail("cannot write markers output");
  }
  // Called on the launching thread. Fast path: walk raw frames, hash, hit the
  // thread-local cache. Slow path (new stack): resolve names/lines under a lock.
  uint32_t capture_stack() {
    trainxray_pystack::RawFrame frames[trainxray_pystack::kMaxFrames];
    int n = py.walk(frames);
    ++launch_walks;
    if (n == 0) { ++launch_no_python; return kNoPythonStack; }
    uint64_t hash = trainxray_pystack::hash_frames(frames, n);
    auto cached = launch_stack_cache.find(hash);
    if (cached != launch_stack_cache.end()) return cached->second;
    uint32_t id = 0;
    {
      std::lock_guard<std::mutex> lock(stack_mutex);
      auto known = stack_ids.find(hash);
      if (known != stack_ids.end()) id = known->second;
      else {
        id = next_stack_id++;
        stack_ids.emplace(hash, id);
        std::string line = "{\"kind\":\"stack\",\"stack_id\":" + std::to_string(id) + ",\"frames\":[";
        for (int i = 0; i < n; ++i) {
          trainxray_pystack::Frame f = py.resolve(frames[i]);
          if (i) line += ',';
          line += "[" + quote(f.filename.c_str()) + "," + quote(f.name.c_str()) + "," + std::to_string(f.line) + "]";
        }
        line += "]}\n";
        pending_stack_defs += line;
      }
    }
    launch_stack_cache.emplace(hash, id);
    return id;
  }
  void record_launch(uint32_t correlation, uint32_t stack_id) {
    std::lock_guard<std::mutex> lock(stack_mutex);
    if (pending_launches.size() >= kMaxPendingLaunches) { ++launch_dropped; return; }
    pending_launches.push_back((static_cast<uint64_t>(correlation) << 32) | stack_id);
  }
  void record_fwd(uint64_t thread, uint64_t seq, uint32_t stack) {
    std::lock_guard<std::mutex> lock(stack_mutex);
    if (pending_fwd.size() >= kMaxPendingLaunches) { ++launch_dropped; return; }
    pending_fwd.push_back({seq, static_cast<uint32_t>(thread), stack});
    ++fwd_records;
  }
  void record_bwd(uint32_t correlation, uint64_t thread, uint64_t seq) {
    std::lock_guard<std::mutex> lock(stack_mutex);
    if (pending_bwd.size() >= kMaxPendingLaunches) { ++launch_dropped; return; }
    pending_bwd.push_back({correlation, static_cast<uint32_t>(thread), seq});
    ++bwd_records;
  }
  void define_graph_node(const std::string& line) {
    std::lock_guard<std::mutex> lock(stack_mutex);
    pending_stack_defs += line;
  }
  void drain_launch_stacks() {
    if (!launch_stacks) return;
    std::vector<uint64_t> launches;
    std::vector<FwdSeq> fwd;
    std::vector<BwdSeq> bwd;
    std::string defs;
    {
      std::lock_guard<std::mutex> lock(stack_mutex);
      launches.swap(pending_launches);
      fwd.swap(pending_fwd);
      bwd.swap(pending_bwd);
      defs.swap(pending_stack_defs);
    }
    if (fwd_out && !fwd.empty() && std::fwrite(fwd.data(), sizeof(FwdSeq), fwd.size(), fwd_out) != fwd.size())
      fail("cannot write forward sequence records");
    if (bwd_out && !bwd.empty() && std::fwrite(bwd.data(), sizeof(BwdSeq), bwd.size(), bwd_out) != bwd.size())
      fail("cannot write backward sequence records");
    // Definitions first, so a reader never sees a launch before its stack.
    if (stacks_out && !defs.empty() &&
        std::fwrite(defs.data(), 1, defs.size(), stacks_out) != defs.size()) fail("cannot write stack definitions");
    if (launches_out && !launches.empty() &&
        std::fwrite(launches.data(), sizeof(uint64_t), launches.size(), launches_out) != launches.size())
      fail("cannot write launch stacks");
  }
  void calibrate_clock() {
    // Bracket CUPTI's host clock with wall time. This never synchronizes CUDA.
    // The midpoint and half-width express the clock mapping and its uncertainty.
    timespec before{}, after{}; uint64_t timestamp = 0;
    if (clock_gettime(CLOCK_REALTIME, &before) != 0) { fail("cannot read realtime clock"); return; }
    if (!check(cuptiGetTimestamp(&timestamp), "calibrate clock")) return;
    if (clock_gettime(CLOCK_REALTIME, &after) != 0) { fail("cannot read realtime clock"); return; }
    uint64_t first = uint64_t(before.tv_sec) * 1000000000ULL + before.tv_nsec;
    uint64_t last = uint64_t(after.tv_sec) * 1000000000ULL + after.tv_nsec;
    if (last < first) { fail("realtime clock moved backwards during calibration"); return; }
    marker("{\"kind\":\"clock\",\"cupti_ns\":" + std::to_string(timestamp) +
      ",\"realtime_ns\":" + std::to_string(first + (last - first) / 2) +
      ",\"uncertainty_ns\":" + std::to_string((last - first + 1) / 2));
  }
  void emit(CUpti_Activity* record) {
    const char* kind = nullptr; const char* name = nullptr;
    uint64_t start = 0, end = 0, bytes = 0;
    uint32_t device = 0, context = 0, stream = 0, correlation = 0, tid = 0;
    unsigned index = 0, copy_kind = 0; bool gpu = true;
    std::string fallback, extra;
    switch (record->kind) {
      case CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION: {
        auto* r = reinterpret_cast<CUpti_ActivityExternalCorrelation*>(record);
        if (r->externalKind == CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0)
          marker("{\"kind\":\"external\",\"correlation\":" + std::to_string(r->correlationId) +
            ",\"external_id\":" + std::to_string(r->externalId));
        return;
      }
      case CUPTI_ACTIVITY_KIND_CUDA_EVENT: {
        auto* r = reinterpret_cast<CUpti_ActivityCudaEvent2*>(record);
        marker("{\"kind\":\"cuda_event\",\"correlation\":" + std::to_string(r->correlationId) +
          ",\"device\":" + std::to_string(r->deviceId) + ",\"context\":" + std::to_string(r->contextId) +
          ",\"stream\":" + std::to_string(r->streamId) + ",\"timestamp_ns\":" + std::to_string(r->deviceTimestamp) +
          ",\"event_id\":" + std::to_string(r->eventId) + ",\"sync_id\":" + std::to_string(r->cudaEventSyncId));
        return;
      }
      case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: {
        auto* r = reinterpret_cast<CUpti_ActivityKernel10*>(record);
        kind = "kernel"; name = r->name; start = r->start; end = r->end;
        extra = ",\"graph_id\":" + std::to_string(r->graphId) +
          ",\"graph_node_id\":" + std::to_string(r->graphNodeId) +
          ",\"grid\":[" + std::to_string(r->gridX) + "," + std::to_string(r->gridY) + "," + std::to_string(r->gridZ) + "]" +
          ",\"block\":[" + std::to_string(r->blockX) + "," + std::to_string(r->blockY) + "," + std::to_string(r->blockZ) + "]" +
          ",\"registers_per_thread\":" + std::to_string(r->registersPerThread) +
          ",\"static_shared_bytes\":" + std::to_string(r->staticSharedMemory) +
          ",\"dynamic_shared_bytes\":" + std::to_string(r->dynamicSharedMemory);
        device = r->deviceId; context = r->contextId; stream = r->streamId; correlation = r->correlationId; break;
      }
      case CUPTI_ACTIVITY_KIND_GRAPH_TRACE: {
        // --graph-trace: one span per CUDA Graph launch instead of one record
        // per kernel node. Treated as a kernel-kind span named by graph id so
        // every downstream aggregation (stats, windows, flamegraphs) applies.
        auto* r = reinterpret_cast<CUpti_ActivityGraphTrace2*>(record);
        fallback = "cudaGraph#" + std::to_string(r->graphId);
        kind = "kernel"; name = fallback.c_str(); start = r->start; end = r->end;
        extra = ",\"graph_id\":" + std::to_string(r->graphId) + ",\"graph_node_id\":0,\"graph_trace\":true";
        device = r->deviceId; context = r->contextId; stream = r->streamId; correlation = r->correlationId; break;
      }
      case CUPTI_ACTIVITY_KIND_MEMCPY: {
        auto* r = reinterpret_cast<CUpti_ActivityMemcpy6*>(record);
        kind = "memcpy"; name = "memcpy"; index = 1; start = r->start; end = r->end;
        device = r->deviceId; context = r->contextId; stream = r->streamId; correlation = r->correlationId;
        bytes = r->bytes; copy_kind = r->copyKind; break;
      }
      case CUPTI_ACTIVITY_KIND_MEMSET: {
        auto* r = reinterpret_cast<CUpti_ActivityMemset4*>(record);
        kind = "memset"; name = "memset"; index = 2; start = r->start; end = r->end;
        device = r->deviceId; context = r->contextId; stream = r->streamId; correlation = r->correlationId; bytes = r->bytes; break;
      }
      case CUPTI_ACTIVITY_KIND_DRIVER:
      case CUPTI_ACTIVITY_KIND_RUNTIME: {
        auto* r = reinterpret_cast<CUpti_ActivityAPI*>(record);
        bool runtime = record->kind == CUPTI_ACTIVITY_KIND_RUNTIME;
        kind = runtime ? "runtime" : "driver"; index = runtime ? 5 : 3;
        gpu = false; start = r->start; end = r->end;
        correlation = r->correlationId; tid = r->threadId;
        auto domain = runtime ? CUPTI_CB_DOMAIN_RUNTIME_API : CUPTI_CB_DOMAIN_DRIVER_API;
        if (cuptiGetCallbackName(domain, r->cbid, &name) != CUPTI_SUCCESS || !name) {
          fallback = std::string(kind) + "_" + std::to_string(r->cbid); name = fallback.c_str();
        }
        break;
      }
      case CUPTI_ACTIVITY_KIND_SYNCHRONIZATION: {
        auto* r = reinterpret_cast<CUpti_ActivitySynchronization2*>(record);
        kind = "synchronization"; index = 4; start = r->start; end = r->end;
        context = r->contextId; stream = r->streamId; correlation = r->correlationId;
        fallback = "synchronization_" + std::to_string(r->type); name = fallback.c_str(); break;
      }
      default: return;
    }
    // Forced flush can return incomplete records. Explicitly flag missing timings.
    if (start == 0 || end < start || end == 0) { ++parse_errors; return; }
    if (flight_mode) {
      ++records;
      ++counts[index];
      uint64_t dur = end - start;
      uint32_t name_id = intern_name(name);
      if (index == 0) {
        uint64_t key = (static_cast<uint64_t>(device) << 48) ^
                       (static_cast<uint64_t>(stream & 0xFFFFU) << 32) ^
                       static_cast<uint64_t>(name_id);
        KernelAgg& k = kernel_aggs[key];
        if (k.count == 0) {
          k.device = device;
          k.stream = stream;
          k.name_id = name_id;
        }
        ++k.count;
        k.total_ns += dur;
        if (dur < k.min_ns) k.min_ns = dur;
        if (dur > k.max_ns) k.max_ns = dur;
        reservoir_push(k.reservoir, k.reservoir_n, dur);
        if (window_ns) window_add(key, device, stream, name_id, start, dur);
      }
      if (index == 0 || index == 1 || index == 2) {
        DeviceAgg& d = device_aggs[device];
        d.device = device;
        d.batch_intervals.emplace_back(start, end);
      }
      if (index == 1) memcpy_bytes += bytes;
      else if (index == 2) memset_bytes += bytes;
      else if (index == 4) sync_wait_ns += dur;

      if (ring_capacity > 0) {
        RingEvent& ev = event_ring[event_ring_head];
        ev.kind_idx = static_cast<uint8_t>(index);
        ev.copy_kind = static_cast<uint16_t>(copy_kind);
        ev.name_id = name_id;
        ev.device = device;
        ev.context = context;
        ev.stream = stream;
        ev.correlation = correlation;
        ev.tid = tid;
        ev.start_ns = start;
        ev.end_ns = end;
        ev.bytes = bytes;
        event_ring_head = (event_ring_head + 1) % ring_capacity;
        if (event_ring_count < ring_capacity) ++event_ring_count;
      }
      return;
    }
    std::string line = "{\"kind\":" + quote(kind) + ",\"name\":" + quote(name) +
      ",\"start_ns\":" + std::to_string(start) + ",\"end_ns\":" + std::to_string(end) +
      ",\"pid\":" + std::to_string(pid) + ",\"correlation\":" + std::to_string(correlation);
    if (gpu) {
      line += ",\"context\":" + std::to_string(context) + ",\"stream\":" + std::to_string(stream);
      // Synchronization records do not carry a device ID in CUPTI.
      if (index != 4) line += ",\"device\":" + std::to_string(device);
    } else line += ",\"tid\":" + std::to_string(tid);
    if (index == 1 || index == 2) line += ",\"bytes\":" + std::to_string(bytes);
    if (index == 1) line += ",\"copy_kind\":" + std::to_string(copy_kind);
    line += extra + "}\n";
    if (std::fwrite(line.data(), 1, line.size(), events) != line.size()) fail("cannot write events output");
    else { ++records; ++counts[index]; }
  }
  void parse(size_t index) {
    auto& buffer = buffers[index]; CUpti_Activity* record = nullptr;
    while (true) {
      CUptiResult result = cuptiActivityGetNextRecord(buffer.data, buffer.valid, &record);
      if (result == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
      if (result != CUPTI_SUCCESS) { ++parse_errors; check(result, "parse activity"); break; }
      emit(record);
    }
    // CUDA 6+ buffers and the dropped-record counter are global, not per context.
    size_t lost = 0;
    if (check(cuptiActivityGetNumDroppedRecords(nullptr, 0, &lost), "query dropped records")) dropped += lost;
    if (flight_mode) finalize_device_intervals();
    { std::lock_guard<std::mutex> lock(queue_mutex);
      free_ring[(free_head + free_count) % buffers.size()] = index; ++free_count;
    }
  }
  // Agent-initiated flight dumps (L1 anomaly or `trainxray trigger`):
  // {"kind":"trigger","reason":"..."}. Reason is sanitized; the dump budget
  // (TRAINXRAY_MAX_DUMPS) still applies.
  void handle_agent_commands() {
    std::vector<std::string> lines;
    agent.poll(lines);
    for (const std::string& raw_line : lines) {
      std::string line;  // tolerate `"kind": "trigger"` spacing
      for (char ch : raw_line) if (ch != ' ' && ch != '\t') line += ch;
      if (line.find("\"kind\":\"trigger\"") == std::string::npos) continue;
      std::string reason = "agent";
      size_t at = line.find("\"reason\":\"");
      if (at != std::string::npos) {
        std::string raw = line.substr(at + 10, 48);
        std::string clean;
        for (char ch : raw) {
          if (ch == '"') break;
          if (std::isalnum(static_cast<unsigned char>(ch)) || ch == '_' || ch == '-' || ch == ':') clean += ch;
        }
        if (!clean.empty()) reason = "agent:" + clean;
      }
      std::lock_guard<std::mutex> lock(dump_mutex);
      if (pending_dumps.size() < 16) pending_dumps.emplace_back(reason, -1);
    }
  }
  void run_worker() {
    calibrate_clock();
    auto next_clock = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    auto next_status = std::chrono::steady_clock::now();
    while (true) {
      size_t index = 0; bool have = false;
      { std::unique_lock<std::mutex> lock(queue_mutex);
        ready_cv.wait_for(lock, std::chrono::milliseconds(flush_ms < 1000 ? flush_ms : 1000), [&] { return ready_count || stop_worker.load(); });
        if (ready_count) { index = ready_ring[ready_head]; ready_head = (ready_head + 1) % buffers.size(); --ready_count; have = true; }
        else if (stop_worker) break;
      }
      if (have) parse(index);
      if (flight_mode) process_pending_dumps();
      if (agent.enabled()) {
        agent.pump();
        if (flight_mode) handle_agent_commands();
      }
      drain_launch_stacks();
      if (std::chrono::steady_clock::now() >= next_clock) {
        calibrate_clock(); next_clock = std::chrono::steady_clock::now() + std::chrono::seconds(1);
      }
      if (std::chrono::steady_clock::now() >= next_status) {
        if (std::fflush(markers) != 0) fail("cannot flush markers output");
        if (std::fflush(events) != 0) fail("cannot flush events output");
        if (triggers && std::fflush(triggers) != 0) fail("cannot flush trigger output");
        if (stacks_out && std::fflush(stacks_out) != 0) fail("cannot flush stack definitions");
        if (launches_out && std::fflush(launches_out) != 0) fail("cannot flush launch stacks");
        if (flight_mode) write_aggregate(false);
        status(false); next_status = std::chrono::steady_clock::now() + std::chrono::milliseconds(flush_ms);
      }
    }
    if (flight_mode) process_pending_dumps();
    size_t lost = 0;
    if (check(cuptiActivityGetNumDroppedRecords(nullptr, 0, &lost), "query final dropped records")) dropped += lost;
    calibrate_clock();
    if (flight_mode) write_aggregate(true);
    if (windows_out) {
      flush_window();
      write_window_meta();
      if (agent.enabled()) {
        agent.send("{\"kind\":\"bye\",\"pid\":" + std::to_string(pid) + "}\n");
        for (int i = 0; i < 50 && !agent.outbox.empty() && agent.fd >= 0; ++i) {
          agent.pump();
          if (!agent.outbox.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        agent.close_link();
      }
      if (std::fclose(windows_out) != 0) fail("cannot close windows");
      windows_out = nullptr;
    }
    drain_launch_stacks();
    if (stacks_out && std::fclose(stacks_out) != 0) fail("cannot close stack definitions");
    stacks_out = nullptr;
    if (launches_out && std::fclose(launches_out) != 0) fail("cannot close launch stacks");
    launches_out = nullptr;
    if (fwd_out && std::fclose(fwd_out) != 0) fail("cannot close forward sequence records");
    fwd_out = nullptr;
    if (bwd_out && std::fclose(bwd_out) != 0) fail("cannot close backward sequence records");
    bwd_out = nullptr;
    if (std::fclose(markers) != 0) fail("cannot close markers output");
    markers = nullptr;
    if (std::fclose(events) != 0) fail("cannot close events output");
    events = nullptr;
    if (triggers) {
      if (std::fclose(triggers) != 0) fail("cannot close trigger output");
      triggers = nullptr;
    }
    status(true);
  }
  void finish() {
    if (getpid() != pid) return; // A forked child must not touch inherited threads/locks.
    stop_control = true; control_cv.notify_one();
    // Resource callbacks own a separate diagnostic file. Unsubscribe before
    // closing it; on failure retain process-lifetime storage and report loss.
    bool graph_stopped = !graph_subscribed;
    if (graph_subscribed) {
      graph_stopped = check(cuptiUnsubscribe(graph_subscriber), "unsubscribe graph resources");
      if (graph_stopped) graph_subscribed = false;
    }
    { std::lock_guard<std::mutex> lock(graph_mutex);
      if (graph_nodes && graph_stopped) {
        if (std::fclose(graph_nodes) != 0) fail("cannot close graph node output");
        graph_nodes = nullptr;
      } else if (graph_nodes && std::fflush(graph_nodes) != 0) fail("cannot flush graph node output");
    }
    if (control.joinable()) control.join();
    // Flush without imposing any CUDA device synchronization. Keep callbacks and
    // their storage alive through process teardown; deliberately do not finalize CUPTI.
    check(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED), "final flush");
    for (auto kind : enabled) check(cuptiActivityDisable(kind), "disable activity");
    check(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED), "post-disable flush");
    stop_worker = true; ready_cv.notify_one();
    if (worker.joinable()) worker.join();
    else { if (events) { std::fclose(events); events = nullptr; }
      if (markers) { std::fclose(markers); markers = nullptr; } status(true); }
  }
};
Collector* collector = nullptr;

// Launch callbacks (RUNTIME/DRIVER launch cbids only). ENTER runs on the
// launching thread before the launch; record its Python stack by correlation ID.
bool is_graph_launch(CUpti_CallbackDomain domain, CUpti_CallbackId cbid) {
  if (domain == CUPTI_CB_DOMAIN_RUNTIME_API)
    return cbid == CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000 || cbid == CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000;
  return cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch || cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz;
}

void launch_callback(Collector* c, CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const CUpti_CallbackData* data) {
  if (data->callbackSite == CUPTI_API_ENTER) {
    uint32_t id = 0;
    if (launch_depth > 0) id = launch_stack;
    else {
      launch_is_graph = is_graph_launch(domain, cbid);
      ++c->launch_calls;
      if (c->launch_sample > 1 && (launch_counter++ % c->launch_sample) != 0) ++c->launch_sampled_out;
      else id = c->capture_stack();
      launch_stack = id;
      bwd_valid = false;
      if (id == kNoPythonStack) {
        // Typically the autograd engine's device thread running eager backward.
        if (c->torchseq.ready() && c->torchseq.current_node(&bwd_seq, &bwd_thread)) bwd_valid = true;
        else ++c->bwd_no_node;
      } else if (id && c->torchseq.ready()) {
        // The forward op created its autograd node (seq = peek() - 1) before
        // dispatching to the kernel; the first launch after a new node owns it.
        uint64_t next = c->torchseq.peek();
        if (next && next != fwd_last_seq) {
          fwd_last_seq = next;
          if (!fwd_thread_id) fwd_thread_id = c->torchseq.thread_id();
          c->record_fwd(fwd_thread_id, next - 1, id);
        }
      }
    }
    ++launch_depth;
    if (id) c->record_launch(data->correlationId, id);
    if (id == kNoPythonStack && bwd_valid) c->record_bwd(data->correlationId, bwd_thread, bwd_seq);
  } else if (launch_depth > 0 && --launch_depth == 0) {
    launch_stack = 0;
    launch_is_graph = false;
    bwd_valid = false;
  }
}

// These opt-in RESOURCE callbacks are distinct from the allocation-free activity
// buffer callbacks. Retain only exact node/source and clone edges, never order.
void CUPTIAPI on_callback(void* userdata, CUpti_CallbackDomain domain,
                          CUpti_CallbackId cbid, const void* cbdata) {
  auto* c = static_cast<Collector*>(userdata);
  if (!c || getpid() != c->pid || !cbdata) return;
  if (domain == CUPTI_CB_DOMAIN_RUNTIME_API || domain == CUPTI_CB_DOMAIN_DRIVER_API) {
    if (c->launch_stacks) launch_callback(c, domain, cbid, static_cast<const CUpti_CallbackData*>(cbdata));
    return;
  }
  if (domain != CUPTI_CB_DOMAIN_RESOURCE) return;
  if (cbid != CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED && cbid != CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED) return;
  const auto* resource = static_cast<const CUpti_ResourceData*>(cbdata);
  const auto* data = static_cast<const CUpti_GraphData*>(resource->resourceDescriptor);
  if (!data) { c->fail("missing graph resource descriptor"); return; }
  uint64_t node = 0, original = 0;
  if (!c->check(cuptiGetGraphNodeId(data->node, &node), "get graph node ID")) return;
  if (cbid == CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED &&
      !c->check(cuptiGetGraphNodeId(data->originalNode, &original), "get original graph node ID")) return;
  if (c->launch_stacks) {
    // Stream capture records nodes from inside the launch call, so the active
    // launch stack is the capture-time Python stack; replay reuses it for free.
    if (cbid == CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED) {
      c->define_graph_node("{\"kind\":\"graph_clone\",\"graph_node_id\":" + std::to_string(node) +
        ",\"original_graph_node_id\":" + std::to_string(original) + "}\n");
    } else {
      // "captured": created inside a kernel launch, i.e. by stream capture, so
      // the stack is the model code. Otherwise (explicit node APIs, or lazy
      // instantiation inside a graph launch) the stack is weaker evidence and
      // readers prefer a clone edge back to a captured node.
      bool captured = launch_depth > 0 && !launch_is_graph && launch_stack;
      uint32_t id = captured ? launch_stack : c->capture_stack();
      ++c->graph_node_stacks;
      c->define_graph_node("{\"kind\":\"graph_node\",\"graph_node_id\":" + std::to_string(node) +
        ",\"stack_id\":" + std::to_string(id) + ",\"captured\":" + (captured ? "true" : "false") + "}\n");
    }
  }
  if (!c->provenance) return;
  const uint64_t external = external_stack.empty() ? 0 : external_stack.back();
  if (cbid == CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED && !external) return;
  std::lock_guard<std::mutex> lock(c->graph_mutex);
  if (!c->graph_nodes) { c->fail("graph callback without output file"); return; }
  int written = cbid == CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED
    ? std::fprintf(c->graph_nodes, "{\"kind\":\"clone\",\"graph_node_id\":%llu,\"original_graph_node_id\":%llu,\"pid\":%d}\n",
        (unsigned long long)node, (unsigned long long)original, c->pid)
    : std::fprintf(c->graph_nodes, "{\"kind\":\"node\",\"graph_node_id\":%llu,\"external_id\":%llu,\"pid\":%d}\n",
        (unsigned long long)node, (unsigned long long)external, c->pid);
  if (written < 0 || std::fflush(c->graph_nodes) != 0) c->fail("cannot write graph node output");
}

void CUPTIAPI request_buffer(uint8_t** buffer, size_t* size, size_t* max_records) {
  *buffer = nullptr; *size = 0; *max_records = 0;
  Collector* c = collector;
  if (!c || getpid() != c->pid || c->stop_worker) return;
  std::lock_guard<std::mutex> lock(c->queue_mutex);
  if (!c->free_count) { ++c->starvation; return; }
  size_t index = c->free_ring[c->free_head];
  c->free_head = (c->free_head + 1) % c->buffers.size(); --c->free_count;
  *buffer = c->buffers[index].data; *size = c->buffer_size;
}
void CUPTIAPI complete_buffer(CUcontext, uint32_t, uint8_t* buffer, size_t, size_t valid) {
  Collector* c = collector;
  if (!c || getpid() != c->pid) return;
  { std::lock_guard<std::mutex> lock(c->queue_mutex);
    for (size_t index = 0; index < c->buffers.size(); ++index) {
      if (c->buffers[index].data == buffer) {
        c->buffers[index].valid = valid;
        c->ready_ring[(c->ready_head + c->ready_count) % c->buffers.size()] = index; ++c->ready_count; break;
      }
    }
  }
  c->ready_cv.notify_one();
}
void finish_capture() { if (collector) collector->finish(); }
size_t env_number(const char* key, size_t default_value, size_t minimum, size_t maximum) {
  const char* text = std::getenv(key);
  if (!text) return default_value;
  char* end = nullptr; unsigned long long value = std::strtoull(text, &end, 10);
  if (!*text || *end || value < minimum || value > maximum) throw std::runtime_error(std::string("invalid ") + key);
  return static_cast<size_t>(value);
}
// Launcher mode (torchrun, deepspeed, accelerate): the target PID is the
// launcher, which never touches CUDA. Activate in a process that has RANK set
// and descends from the launcher, unless an ancestor is already a captured rank
// (its claim file exists): that excludes a rank's own helpers (Inductor compile
// workers, DataLoader workers) which inherit RANK.
pid_t parent_of(pid_t process) {
  std::string path = "/proc/" + std::to_string(process) + "/stat";
  FILE* file = std::fopen(path.c_str(), "r");
  if (!file) return 0;
  char buffer[1024] = {};
  size_t n = std::fread(buffer, 1, sizeof buffer - 1, file);
  std::fclose(file);
  buffer[n] = 0;
  const char* close = std::strrchr(buffer, ')');
  if (!close) return 0;
  char state = 0; int parent = 0;
  if (std::sscanf(close + 1, " %c %d", &state, &parent) != 2) return 0;
  return static_cast<pid_t>(parent);
}

bool launcher_rank_process(const char* target, const std::string& directory) {
  const char* rank = std::getenv("RANK");
  if (!rank || !*rank || !target) return false;
  pid_t launcher = static_cast<pid_t>(std::atol(target));
  pid_t process = getppid();
  for (int depth = 0; process > 1 && depth < 8; ++depth, process = parent_of(process)) {
    std::string claim = directory + "/identity-" + std::to_string(process) + ".json";
    if (access(claim.c_str(), F_OK) == 0) return false;
    if (process == launcher) return true;
  }
  return false;
}
} // namespace

extern "C" int InitializeInjection() {
  static std::once_flag once;
  static int result = 1;
  std::call_once(once, [] {
    const char* target = std::getenv("TRAINXRAY_TARGET_PID");
    const char* directory = std::getenv("TRAINXRAY_DIR");
    const char* launcher = std::getenv("TRAINXRAY_LAUNCHER");
    bool launcher_mode = launcher && std::strcmp(launcher, "1") == 0;
    if (launcher_mode) {
      // The launcher itself does no GPU work: capture only its rank descendants.
      if (!directory || !target || !launcher_rank_process(target, directory)) return;
    } else if (target && std::string(target) != std::to_string(getpid())) {
      return;
    }
    if (!directory || !*directory) { result = 0; return; }
    // The state is intentionally process-lifetime: CUPTI may still own buffers
    // after forced flush, and its teardown may invoke registered callbacks.
    collector = new Collector(); Collector& c = *collector; c.directory = directory;
    try {
      const char* layers = std::getenv("TRAINXRAY_LAYERS");
      {
        char host[256] = {};
        gethostname(host, sizeof host - 1);
        auto env_or = [](const char* key) { const char* v = std::getenv(key); return std::string(v ? v : ""); };
        c.identity = "{\"host\":" + Collector::quote(host) +
          ",\"rank\":" + Collector::quote(env_or("RANK").c_str()) +
          ",\"local_rank\":" + Collector::quote(env_or("LOCAL_RANK").c_str()) +
          ",\"world_size\":" + Collector::quote(env_or("WORLD_SIZE").c_str()) +
          ",\"group_rank\":" + Collector::quote(env_or("GROUP_RANK").c_str()) +
          ",\"job_id\":" + Collector::quote(env_or("TORCHELASTIC_RUN_ID").c_str()) + "}";
      }
      if (launcher_mode) {
        std::string claim = c.directory + "/identity-" + std::to_string(getpid()) + ".json";
        if (FILE* file = std::fopen(claim.c_str(), "w")) {
          std::fprintf(file, "%s\n", c.identity.c_str());
          std::fclose(file);
        }
      }
      const char* markers = std::getenv("TRAINXRAY_MARKERS");
      // GPU step/phase markers (CUDA event timestamps + CUSTOM0 correlation)
      // are needed by both --layers and --auto-steps.
      c.layers = (layers && std::strcmp(layers, "1") == 0) || (markers && std::strcmp(markers, "1") == 0);
      const char* provenance = std::getenv("TRAINXRAY_PROVENANCE");
      c.provenance = provenance && std::strcmp(provenance, "1") == 0;
      const char* mode_env = std::getenv("TRAINXRAY_MODE");
      c.flight_mode = mode_env && std::strcmp(mode_env, "flight") == 0;
      const char* launch_env = std::getenv("TRAINXRAY_LAUNCH_STACKS");
      c.launch_stacks = launch_env && std::strcmp(launch_env, "1") == 0;
      c.launch_sample = static_cast<uint32_t>(env_number("TRAINXRAY_LAUNCH_SAMPLE", 1, 1, 1000000));
      if (c.launch_stacks) c.py.init();
      if (c.flight_mode) {
        c.ring_capacity = env_number("TRAINXRAY_RING_EVENTS", 100000, 1000, 2000000);
        c.marker_ring_capacity = c.ring_capacity < 50000 ? c.ring_capacity : 50000;
        c.max_dumps = env_number("TRAINXRAY_MAX_DUMPS", 5, 0, 100);
        c.event_ring.resize(c.ring_capacity);
        c.window_ns = env_number("TRAINXRAY_WINDOW_MS", 10000, 0, 3600000) * 1000000ULL;
        if (const char* socket_env = std::getenv("TRAINXRAY_AGENT_SOCKET")) {
          c.agent.address = socket_env;
          char host[256] = {};
          gethostname(host, sizeof host - 1);
          auto env_or = [](const char* key) { const char* v = std::getenv(key); return std::string(v ? v : ""); };
          c.agent.hello = "{\"kind\":\"hello\",\"source\":\"collector\",\"pid\":" + std::to_string(c.pid) +
            ",\"host\":" + c.quote(host) + ",\"rank\":" + c.quote(env_or("RANK").c_str()) +
            ",\"local_rank\":" + c.quote(env_or("LOCAL_RANK").c_str()) +
            ",\"world_size\":" + c.quote(env_or("WORLD_SIZE").c_str()) + "}\n";
        }
        c.marker_ring.resize(c.marker_ring_capacity);
      }
      std::filesystem::create_directories(c.directory);
      c.buffer_size = env_number("TRAINXRAY_BUFFER_MB", 2, 1, 256) * 1024 * 1024;
      size_t pool = env_number("TRAINXRAY_POOL_BUFFERS", 8, 1, 1024);
      if (pool > (size_t(1024) * 1024 * 1024) / c.buffer_size) throw std::runtime_error("buffer pool exceeds 1 GiB limit");
      c.flush_ms = env_number("TRAINXRAY_FLUSH_MS", 1000, 1, 60000);
      c.buffers.resize(pool); c.free_ring.resize(pool); c.ready_ring.resize(pool);
      for (size_t index = 0; index < pool; ++index) {
        void* memory = nullptr;
        if (posix_memalign(&memory, 64, c.buffer_size) != 0) throw std::runtime_error("buffer pool allocation failed");
        // Fault in pages before callbacks ever hand storage to CUPTI.
        std::memset(memory, 0, c.buffer_size);
        c.buffers[index].data = static_cast<uint8_t*>(memory); c.free_ring[index] = index;
      }
      c.free_count = pool;
      c.events = std::fopen((c.directory + "/events-" + std::to_string(c.pid) + ".jsonl").c_str(), "w");
      if (!c.events) throw std::runtime_error("cannot open events output");
      c.markers = std::fopen((c.directory + "/markers-" + std::to_string(c.pid) + ".jsonl").c_str(), "w");
      if (!c.markers) { std::fclose(c.events); c.events = nullptr; throw std::runtime_error("cannot open markers output"); }
      if (c.flight_mode) {
        c.triggers = std::fopen((c.directory + "/triggers-" + std::to_string(c.pid) + ".jsonl").c_str(), "w");
        if (!c.triggers) {
          std::fclose(c.markers); c.markers = nullptr;
          std::fclose(c.events); c.events = nullptr;
          throw std::runtime_error("cannot open triggers output");
        }
        if (c.window_ns) {
          c.windows_out = std::fopen((c.directory + "/windows-" + std::to_string(c.pid) + ".jsonl").c_str(), "w");
          if (!c.windows_out) throw std::runtime_error("cannot open windows output");
        }
      }
      if (c.launch_stacks && c.py.ok) {
        c.stacks_out = std::fopen((c.directory + "/stacks-" + std::to_string(c.pid) + ".jsonl").c_str(), "w");
        c.launches_out = std::fopen((c.directory + "/launches-" + std::to_string(c.pid) + ".bin").c_str(), "wb");
        c.fwd_out = std::fopen((c.directory + "/fwdseq-" + std::to_string(c.pid) + ".bin").c_str(), "wb");
        c.bwd_out = std::fopen((c.directory + "/bwdseq-" + std::to_string(c.pid) + ".bin").c_str(), "wb");
        if (!c.stacks_out || !c.launches_out || !c.fwd_out || !c.bwd_out)
          throw std::runtime_error("cannot open launch stack output");
        const char* helper = std::getenv("TRAINXRAY_TORCHSEQ_LIB");
        c.torchseq.path = helper ? helper : "";
        c.pending_launches.reserve(size_t(1) << 16);
      }
      std::atexit(finish_capture);
      if (!c.check(cuptiGetVersion(&c.version), "get version")) { result = 0; c.status(false); return; }
      uint8_t per_thread = 0; size_t attribute_size = sizeof per_thread; // Global buffers avoid one held buffer per application thread.
      if (!c.check(cuptiActivitySetAttribute(CUPTI_ACTIVITY_ATTR_PER_THREAD_ACTIVITY_BUFFER, &attribute_size, &per_thread), "global buffers") ||
          !c.check(cuptiActivityRegisterCallbacks(request_buffer, complete_buffer), "register callbacks")) {
        result = 0; c.status(false); return;
      }
      if (c.layers && !c.check(cuptiActivityEnableCudaEventDeviceTimestamps(1), "enable CUDA event timestamps")) {
        result = 0; c.status(false); return;
      }
      c.worker = std::thread([&c] { c.run_worker(); });
      for (auto kind : {CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, CUPTI_ACTIVITY_KIND_MEMCPY,
                        CUPTI_ACTIVITY_KIND_MEMSET, CUPTI_ACTIVITY_KIND_DRIVER, CUPTI_ACTIVITY_KIND_SYNCHRONIZATION}) {
        if (!c.check(cuptiActivityEnable(kind), "enable activity")) { result = 0; break; }
        c.enabled.push_back(kind);
      }
      if (result != 0) {
        const char* graph_env = std::getenv("TRAINXRAY_GRAPH_TRACE");
        if (graph_env && std::strcmp(graph_env, "1") == 0) {
          if (!c.check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_GRAPH_TRACE), "enable graph trace")) result = 0;
          else c.enabled.push_back(CUPTI_ACTIVITY_KIND_GRAPH_TRACE);
        }
      }
      if (c.layers && result != 0) {
        // Runtime API detail and CUSTOM0 mappings are opt-in aligned layers.
        // CUPTI emits runtime mappings for runtime-launched kernels/events.
        for (auto kind : {CUPTI_ACTIVITY_KIND_RUNTIME, CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION, CUPTI_ACTIVITY_KIND_CUDA_EVENT}) {
          if (!c.check(cuptiActivityEnable(kind), "enable aligned activity")) { result = 0; break; }
          c.enabled.push_back(kind);
        }
      }
      if (c.provenance && result != 0) {
        c.graph_nodes = std::fopen((c.directory + "/graphnodes-" + std::to_string(c.pid) + ".jsonl").c_str(), "w");
        if (!c.graph_nodes) { c.fail("cannot open graph node output"); result = 0; }
      }
      // CUPTI allows one subscriber per process: provenance and launch stacks share it.
      bool want_launch = c.launch_stacks && c.py.ok;
      if ((c.provenance || want_launch) && result != 0) {
        if (!c.check(cuptiSubscribe(&c.graph_subscriber, on_callback, &c), "subscribe callbacks")) result = 0;
        else {
          c.graph_subscribed = true;
          for (auto cbid : {CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED, CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED})
            if (!c.check(cuptiEnableCallback(1, c.graph_subscriber, CUPTI_CB_DOMAIN_RESOURCE, cbid), "enable graph resource callback")) result = 0;
          if (want_launch) {
            for (auto cbid : {CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000,
                              CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060,
                              CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000,
                              CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000, CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000})
              if (!c.check(cuptiEnableCallback(1, c.graph_subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, cbid), "enable runtime launch callback")) result = 0;
            for (auto cbid : {CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
                              CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
                              CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz,
                              CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz})
              if (!c.check(cuptiEnableCallback(1, c.graph_subscriber, CUPTI_CB_DOMAIN_DRIVER_API, cbid), "enable driver launch callback")) result = 0;
          }
        }
      }
      c.initialized = result != 0;
      c.control = std::thread([&c] {
        std::unique_lock<std::mutex> lock(c.control_mutex);
        while (!c.control_cv.wait_for(lock, std::chrono::milliseconds(c.flush_ms), [&c] { return c.stop_control.load(); })) {
          lock.unlock(); c.check(cuptiActivityFlushAll(0), "periodic flush"); lock.lock();
        }
      });
    } catch (const std::exception& e) {
      c.fail(e.what()); c.initialized = false; result = 0;
      // Once started, the writer exclusively owns record counts and status I/O.
      if (!c.worker.joinable()) c.status(false);
    }
  });
  return result;
}

// ctypes-facing thread-local CUSTOM0 stack. No disk I/O or CUDA
// synchronization occurs here. Callers must balance pushes/pops on the same thread.
extern "C" int trainxray_push(uint64_t external_id) {
  Collector* c = collector;
  if (!c || getpid() != c->pid || !c->initialized || !c->layers || c->stop_control) return -1;
  auto result = cuptiActivityPushExternalCorrelationId(CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, external_id);
  if (result == CUPTI_SUCCESS && c->provenance) {
    try { external_stack.push_back(external_id); }
    catch (...) {
      uint64_t ignored = 0;
      c->check(cuptiActivityPopExternalCorrelationId(CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, &ignored), "rollback external push");
      c->fail("cannot retain graph source external ID"); return -1;
    }
  }
  return static_cast<int>(result);
}
extern "C" int trainxray_pop() {
  Collector* c = collector;
  if (!c || getpid() != c->pid || !c->initialized || !c->layers || c->stop_control) return -1;
  uint64_t external_id = 0;
  auto result = cuptiActivityPopExternalCorrelationId(CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, &external_id);
  if (result == CUPTI_SUCCESS && c->provenance) {
    if (external_stack.empty() || external_stack.back() != external_id) {
      external_stack.clear(); c->fail("graph source external stack mismatch");
    } else external_stack.pop_back();
  }
  return static_cast<int>(result);
}

// Test hook: the online clustering, callable through ctypes. Writes up to
// max_clusters (count, p50_ns, p99_ns) triples; returns the cluster count.
extern "C" size_t trainxray_cluster_durations(const double* durations, size_t n,
                                              double* out, size_t max_clusters) {
  std::vector<Cluster> clusters = cluster_durations(std::vector<double>(durations, durations + n));
  for (size_t i = 0; i < clusters.size() && i < max_clusters; ++i) {
    out[3 * i] = static_cast<double>(clusters[i].count);
    out[3 * i + 1] = clusters[i].p50;
    out[3 * i + 2] = clusters[i].p99;
  }
  return clusters.size();
}

extern "C" int trainxray_trigger_dump(const char* reason, int64_t step) {
  Collector* c = collector;
  if (!c || getpid() != c->pid || !c->initialized || !c->flight_mode || c->stop_worker) return -1;
  {
    std::lock_guard<std::mutex> lock(c->dump_mutex);
    if (c->pending_dumps.size() < 16) {
      c->pending_dumps.emplace_back(reason ? reason : "manual", step);
    }
  }
  c->ready_cv.notify_one();
  return 0;
}
