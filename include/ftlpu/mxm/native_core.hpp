#pragma once
#include "ftlpu/mxm/native_datapath.hpp"
#include "ftlpu/mxm/native_timing.hpp"
#include "ftlpu/mxm/packet_cell.hpp"
namespace ftlpu::rtl {
using Batch = std::vector<Value>;
class ResultReturn {
public:
  explicit ResultReturn(Config c = {}) : c_(c), history_(c.rows * c.columns) {
    c_.validate(); // Square array. Each input column has exactly c_.rows links.
  }
  void reset() {
    next_ = 0;
    for (auto& x : history_) x.reset();
    if (!left_.empty()) observe_links();
  }
  std::vector<std::optional<Batch>> output() const {
    const auto first = history_.begin() + next_ * c_.columns;
    return {first, first + c_.columns};
  }
  void tick(const std::vector<std::optional<Batch>> &top) {
    // A packet from column j travels down to (j,j), then left to (j,0).
    // The hop count is independent of j. Rotate *all* links, including
    // bubbles, by replacing the oldest row of packets with this edge.
    auto* incoming = history_.data() + next_ * c_.columns;
    for (std::size_t j = 0; j < c_.columns; ++j) incoming[j] = top.at(j);
    advance();
  }
  const auto &arrival(std::size_t r) const { return history_[next_ * c_.columns + r]; }
  const auto &row(std::size_t r) const { enable_links(); return left_[r * c_.columns]; }
  const auto &down_links() const { enable_links(); return down_; }
  const auto &left_links() const { enable_links(); return left_; }
  bool idle() const {
    for (const auto &x : history_) if (x) return false;
    return true;
  }

private:
  friend class MxmCore;
  void advance() {
    if (++next_ == c_.rows) next_ = 0;
    if (!left_.empty()) observe_links();
  }
  // The accumulator holds its own sample of the previously arrived word.
  // The core overwrites every top port below, so recycle the old storage.
  void exchange_top(std::vector<std::optional<Batch>>& top) {
    auto* incoming = history_.data() + next_ * c_.columns;
    for (std::size_t j = 0; j < c_.columns; ++j) incoming[j].swap(top.at(j));
    advance();
  }
  // The diagnostic API exposes stable references. Once requested, keep
  // both views current on each edge, including reset and invalid lanes.
  void enable_links() const {
    if (!left_.empty()) return;
    down_.resize(history_.size());
    left_.resize(history_.size());
    observe_links();
  }
  void observe_links() const {
    for (std::size_t step = 0; step < c_.rows; ++step) {
      const auto* saved = history_.data() + ((next_ + step) % c_.rows) * c_.columns;
      for (std::size_t col = 0; col < step; ++col)
        down_[step*c_.columns + col] = saved[col];
      for (std::size_t row = step; row < c_.rows; ++row)
        left_[row*c_.columns + step] = saved[row];
    }
  }
  Config c_;
  std::size_t next_ = 0;
  std::vector<std::optional<Batch>> history_;
  mutable std::vector<std::optional<Batch>> down_, left_;
};
template <class T> class CommandWave {
public:
  CommandWave(std::size_t rows, std::size_t interval)
      : rows_(rows), interval_(interval), stages_(1 + (rows - 1) * interval) {}
  const std::optional<T> &row(std::size_t r) const {
    // Callers may retain a reference to a row across clocks.
    if (ports_.empty()) {
      ports_.resize(stages_.size());
      observe();
    }
    return ports_.at(r * interval_);
  }
  const std::optional<T> &sample(std::size_t r) const {
    const auto offset = r * interval_;
    if (offset >= stages_.size()) throw std::out_of_range("MXM command row");
    const auto i = head_ + offset;
    return stages_[i < stages_.size() ? i : i - stages_.size()];
  }
  void tick(std::optional<T> v = {}) {
    head_ = head_ ? head_ - 1 : stages_.size() - 1;
    live_ -= stages_[head_].has_value();
    live_ += v.has_value();
    stages_[head_] = std::move(v);
    if (!ports_.empty()) observe();
  }
  void reset() {
    for (auto &s : stages_) s.reset();
    head_ = live_ = 0;
    for (auto& port : ports_) port.reset();
  }
  bool idle() const { return !live_; }

private:
  void observe() const {
    for (std::size_t r = 0; r < rows_; ++r)
      ports_[r * interval_] = sample(r);
  }
  mutable std::vector<std::optional<T>> ports_;
  std::size_t rows_, interval_, head_{}, live_{};
  std::vector<std::optional<T>> stages_;
};
// Full native array -> downward/left return -> independent accumulator banks.
// Inputs are the same pre-edge ports as lpu_mxm_core. Enqueue is not launch;
// enqueue+launch on an empty queue cannot execute the new word on that edge.
class MxmCore {
public:
  using Streams = WeightDequantizer::Streams;
  struct Input {
    bool run = true;
    std::optional<ComputeInstruction> compute_enqueue;
    std::optional<LoadInstruction> load_enqueue;
    std::optional<ParamLoadInstruction> parameter_enqueue;
    std::optional<DequantInstruction> dequant_enqueue;
    std::optional<BackendInstruction> backend_enqueue;
    bool compute_launch = false, load_launch = false, parameter_launch = false,
         dequant_launch = false, backend_launch = false;
    std::vector<std::optional<std::vector<std::uint16_t>>> activation;
    std::vector<Streams> weight;
  };
  struct Output {
    std::vector<std::optional<ComputeInstruction>> compute;
    std::vector<std::optional<LoadInstruction>> load;
    std::vector<std::optional<ParamLoadInstruction>> parameter;
    std::vector<std::optional<DequantInstruction>> dequant;
    // Per row, per stream, one bit for each consumed lane on this edge.
    std::vector<WeightDequantizer::Consume> weight_consume;
    std::vector<std::optional<Batch>> top, returned;
    std::vector<Accumulator::Output> result;
    // Ordering: compute, weight load, parameter load, dequant, backend.
    std::array<bool, 5> enqueue_ready{}, launch_ready{};
    // Passive post-edge trace, in the same order. Never used for flow control.
    std::array<bool, 5> launched{};
    bool fault = false;
  };
  explicit MxmCore(Config c = {})
      : c_(c), compute_(c.rows, Config::compute_hop), load_(c.rows, Config::compute_hop),
        parameter_(c.rows, Config::compute_hop), dequant_(c.rows, Config::compute_hop),
        backend_(c.columns, Config::result_hop), returns_(c),
        remaining_(c.rows), load_word_(c.rows), compute_queue_(c.queue_depth),
        load_queue_(c.queue_depth), parameter_queue_(c.queue_depth),
        dequant_queue_(c.queue_depth), backend_queue_(c.queue_depth) {
    c_.validate();
#ifdef FTLPU_HOST_AVX2
    if (c.terms == 16 && c.outputs == 16 &&
        (fp::narrow_available() || fp::has_avx2())) {
      packets_.resize(c.rows*c.columns);
      packet_weights_.resize(packets_.size());
      packet_registers_.resize(PacketPipe::planes*packets_.size());
      activation_lines_.reserve(c.rows);
      for (std::size_t r=0; r<c.rows; ++r) activation_lines_.emplace_back(c.columns);
    } else
#endif
      cells_.reserve(c.rows*c.columns);
    for (std::size_t r = 0; r < c.rows; ++r) {
      dequantizers_.emplace_back(c);
#ifdef FTLPU_HOST_AVX2
      if (!packets_.empty()) continue;
#endif
      for (std::size_t col = 0; col < c.columns; ++col)
        cells_.emplace_back(c, r == 0, col == c.columns - 1);
    }
    for (std::size_t col = 0; col < c.columns; ++col)
      accumulators_.emplace_back(c);
    reset();
  }
  void reset() { flush(true); }
  void flush(bool reset_storage = false) {
    quiet_ = false;
    if (reset_storage) {
      parameter_queue_.clear();
      dequant_queue_.clear();
      compute_queue_.clear();
      load_queue_.clear();
      backend_queue_.clear();
    }
    compute_.reset();
    load_.reset();
    parameter_.reset();
    dequant_.reset();
    backend_.reset();
    returns_.reset();
    timing_.reset();
#ifdef FTLPU_HOST_AVX2
    packet_phase_ = {};
    for (std::size_t i=0; i<packets_.size(); ++i)
      packets_[i].reset(packet_weights_[i]);
    for (auto& line : activation_lines_) line.reset();
#endif
    for (auto &c : cells_)
      c.reset();
    for (auto &d : dequantizers_) {
      if (reset_storage)
        d.reset();
      else
        d.flush();
    }
    for (auto &a : accumulators_) {
      if (reset_storage)
        a.reset();
      else
        a.flush();
    }
    std::fill(remaining_.begin(), remaining_.end(), 0);
    tag_ = 0;
    out_ = {};
    out_.top.resize(c_.columns);
    out_.returned.resize(c_.rows);
    out_.result.resize(c_.columns);
    out_.parameter.resize(c_.rows);
    out_.dequant.resize(c_.rows);
    out_.weight_consume.resize(c_.rows);
    readiness(out_, false);
    if (fast_) timing_idle_ = drained();
  }
  const Output &output() const { return out_; }
  bool idle() const { return fast_ ? timing_idle_ : quiet_ || drained(); }
private:
  bool drained() const {
    if (!compute_queue_.empty() || !load_queue_.empty() ||
        !parameter_queue_.empty() || !dequant_queue_.empty() ||
        !backend_queue_.empty() || !compute_.idle() || !load_.idle() ||
        !parameter_.idle() || !dequant_.idle() || !backend_.idle() ||
        (fast_ ? !timing_.idle() : !returns_.idle())) return false;
    for (auto n : remaining_) if (n) return false;
#ifdef FTLPU_HOST_AVX2
    if (!fast_) for (const auto& p : packets_) if (!p.idle()) return false;
#endif
    if (!fast_) for (const auto &c : cells_) if (!c.idle()) return false;
    for (const auto &d : dequantizers_) if (!d.idle()) return false;
    for (const auto &a : accumulators_) if (!a.idle()) return false;
    for (const auto &t : out_.top) if (t) return false;
    for (const auto &r : out_.result) if (r.values) return false;
    return true;
  }
public:
  Accumulator &accumulator(std::size_t c) {
    // A testbench can keep this reference and enqueue outside MxmCore.
    external_accumulator_ = true;
    quiet_ = false;
    return accumulators_.at(c);
  }
  // One real empty tick after drain clears post-edge pulses (launch,
  // per-lane consumes and accumulator bank events). Thereafter empty
  // edges are fixed points. Accumulator timestamps are relative to a
  // pending request; no requests exist while quiet_ is true.
  bool quiet() const noexcept { return quiet_; }
  void bind_weight_streams(std::size_t q, const std::array<std::size_t, 5> &parameters) {
    if (!idle()) throw std::logic_error("rebind busy native MXM");
    auto next = c_;
    next.weight_q_stream = q; next.weight_parameter_streams = parameters;
    next.validate();
    for (auto &d : dequantizers_) d.bind_streams(q, parameters);
    c_ = next;
  }
  const Config& config() const noexcept { return c_; }
  const ResultReturn &return_fabric() const { return returns_; }
  void enable_timing() {
    if (!idle()) throw std::logic_error("enable Fast before MXM issue");
    fast_ = true;
  }
  const Output &tick(const Input &in, const std::vector<WeightDequantizer::Consume>& valid_lanes = {}) {
    if (!valid_lanes.empty() && (!fast_ || valid_lanes.size() != c_.rows))
      throw std::logic_error("invalid Fast MXM lane-mask geometry");
    if (!in.run) {
      flush();
      enqueue_all(in);
      readiness(out_, false);
      if (fast_) timing_idle_ = drained();
      return out_;
    }
    const bool empty_edge = !external_accumulator_ && !out_.fault &&
        !in.compute_launch && !in.load_launch && !in.parameter_launch &&
        !in.dequant_launch && !in.backend_launch && !in.compute_enqueue &&
        !in.load_enqueue && !in.parameter_enqueue && !in.dequant_enqueue &&
        !in.backend_enqueue && idle();
    quiet_ = false;
    auto& next = out_;
    next.compute.resize(c_.rows);
    next.load.resize(c_.rows);
    auto compute_pop = compute_queue_.pop(in.compute_launch, next.fault);
    const bool load_busy =
        load_.sample(0) ? (!load_.sample(0)->column && c_.columns * c_.outputs > 1)
                     : remaining_[0] > 1;
    auto load_pop = load_queue_.pop(in.load_launch && !load_busy, next.fault);
    if (in.load_launch && load_busy)
      next.fault = true;
    auto parameter_pop = parameter_queue_.pop(in.parameter_launch, next.fault);
    auto dequant_pop = dequant_queue_.pop(in.dequant_launch, next.fault);
    auto backend_pop = backend_queue_.pop(in.backend_launch, next.fault);
    next.launched = {bool(compute_pop), bool(load_pop), bool(parameter_pop),
                     bool(dequant_pop), bool(backend_pop)};
    // Return links sample the previous top edge. The old return is already
    // in out_.returned, and will be consumed before we replace each row.
    if (fast_) {
      if (compute_pop) timing_.launch(c_, tag_);
      capture_.resize(c_.columns);
      for (std::size_t col = 0; col < c_.columns; ++col)
        capture_[col] = timing_.capture(col);
    } else {
      returns_.exchange_top(out_.top);
    }
    const Streams absent;
    const std::optional<Activation> empty;
    // Both the left and below links must retain the pre-edge value. Visit
    // cells in reverse dependency order instead of cloning the entire array.
    for (std::size_t r = c_.rows; r--;) {
      const auto arrival = load_.sample(r);
      if (arrival)
        load_word_[r] = *arrival;
      const bool load_active = bool(arrival) || remaining_[r] != 0;
      const auto &dq = dequant_.sample(r);
      if (load_active != bool(dq))
        next.fault = true;
      WeightDequantizer::Input di;
      di.load = parameter_.sample(r);
      if (load_active)
        di.dequant = dq;
      di.weight_buffer = load_word_[r].weight_buffer;
      if (fast_) {
        if (const auto& cmd = compute_.sample(r)) {
          if (r >= in.activation.size() || !in.activation[r]) next.fault = true;
          timing_.ingress(c_, r, cmd->command.weight_buffer, false);
        }
        if (const auto& w = dequantizers_[r].output().weight)
          timing_.ingress(c_, r, w->buffer, true);
      } else {
        const auto& command = compute_.sample(r);
        const bool present = command && r < in.activation.size() && in.activation[r];
        if (present) {
          sampled_->values = *in.activation[r];
          sampled_->buffer = command->command.weight_buffer;
          sampled_->tag = command->tag;
        } else if (command) {
          next.fault = true;
        }
        const auto& ingress = present ? sampled_ : empty;
#ifdef FTLPU_HOST_AVX2
        if (!packets_.empty()) {
          const auto& w = dequantizers_[r].output().weight;
#ifdef FTLPU_X86_DOT
          if (fp::narrow_available()) {
            if (__builtin_cpu_supports("avx512vnni")) tick_vnni(r, ingress, w);
            else tick_packets(r, ingress, w);
          } else
#endif
            tick_avx2(r, ingress, w);
        } else
#endif
        for (std::size_t col = c_.columns; col--;) {
        const auto p = r * c_.columns + col;
        const auto& a = col ? cells_[p-1].output().activation : ingress;
        const auto& w = col ? cells_[p-1].output().weight : dequantizers_[r].output().weight;
        const auto below = r ? std::span<const std::optional<Value>>(
            cells_[p-c_.columns].output().partial) : std::span<const std::optional<Value>>{};
        const auto &co = cells_[p].tick_ports(a, w, below);
        next.fault |= co.fault;
        if (r == c_.rows - 1) {
          auto& top = next.top[col];
          if (std::all_of(co.partial.begin(), co.partial.end(),
                          [](const auto& v){ return v.has_value(); })) {
            if (!top) activate_batch(top);
            for (std::size_t n = 0; n < c_.outputs; ++n) (*top)[n] = *co.partial[n];
          } else if (top) retire_batch(top);
        }
      }
      }
      const auto &d = dequantizers_[r].tick(di, r < in.weight.size() ? in.weight[r] : absent,
                                             fast_, valid_lanes.empty() ? nullptr : &valid_lanes[r]);
      next.weight_consume[r] = d.consume;
      next.fault |= d.fault;
      if (arrival)
        remaining_[r] = arrival->column ? 0 : c_.columns * c_.outputs - 1;
      else if (remaining_[r])
        --remaining_[r];
    }
    if (fast_) timing_.advance(c_);
#ifdef FTLPU_HOST_AVX2
    if (!fast_ && !packets_.empty()) packet_phase_.advance();
#endif
    std::optional<TaggedCompute> tc;
    if (compute_pop)
      tc = TaggedCompute{*compute_pop, tag_++};
    compute_.tick(tc);
    load_.tick(load_pop);
    parameter_.tick(parameter_pop);
    dequant_.tick(dequant_pop);
    backend_.tick(backend_pop);
    for (std::size_t col = 0; col < c_.columns; ++col) {
      std::optional<Accumulator::Request> request;
      if (backend_.sample(col))
        request = Accumulator::Request{*backend_.sample(col), {}};
      if (fast_) {
        auto tag = capture_[col];
        // The accumulator clock is used only for the age of pending entries.
        if (!request && !tag && accumulators_[col].idle()) {
          next.result[col] = {};
          continue;
        }
        std::optional<Batch> partial;
        if (tag) partial.emplace(c_.outputs, Value{0, *tag, false});
        next.result[col] = accumulators_[col].tick(request, std::move(partial), true);
      } else {
        accumulators_[col].tick_into(next.result[col], request, next.returned[col]);
        auto& port = next.returned[col];
        if (const auto& source = returns_.arrival(col)) {
          if (!port) activate_batch(port);
          *port = *source;
        } else if (port) retire_batch(port);
      }
      next.fault = next.fault || next.result[col].fault;
    }
    for (std::size_t r = 0; r < c_.rows; ++r) {
      next.compute[r] = compute_.sample(r) ? std::optional(compute_.sample(r)->command) : std::nullopt;
      next.load[r] = load_.sample(r);
      next.parameter[r] = parameter_.sample(r);
      next.dequant[r] = dequant_.sample(r);
    }
    enqueue_all(in);
    readiness(next, true);
    quiet_ = empty_edge && !out_.fault;
    if (fast_) timing_idle_ = drained();
    return out_;
  }

private:
  // Empty links hold no value. Their backing buffers can serve any
  // same-width output in this core. Every lane is overwritten before
  // exposure, and all live links (including the diagnostic views) still
  // own independent batches. The pool cannot grow past the high-water
  // mark of the top, return pipeline and accumulator input registers.
  std::vector<Batch> free_batches_;
  void activate_batch(std::optional<Batch>& port) {
    if (free_batches_.empty()) {
      port.emplace(c_.outputs);
    } else {
      port.emplace(std::move(free_batches_.back()));
      free_batches_.pop_back();
    }
  }
  void retire_batch(std::optional<Batch>& port) {
    free_batches_.push_back(std::move(*port));
    port.reset();
  }
  struct TaggedCompute {
    ComputeInstruction command;
    std::uint16_t tag;
  };
  // Each instruction port is a bounded FIFO. The read happens before the
  // write, so a full queue can replace its oldest word on a launch edge.
  // A non-reset flush preserves both counters and all resident words.
  template<class T> class CommandQueue {
    std::vector<T> storage_;
    std::size_t first_ = 0, count_ = 0;

  public:
    explicit CommandQueue(std::size_t depth) : storage_(depth) {}
    void clear() { first_ = count_ = 0; }
    bool empty() const { return count_ == 0; }
    bool ready() const { return count_ < storage_.size(); }

    std::optional<T> pop(bool launch, bool &fault) {
      if (!launch) return {};
      if (empty()) {
        fault = true;
        return {};
      }
      const auto word = storage_[first_];
      if (++first_ == storage_.size()) first_ = 0;
      --count_;
      return word;
    }

    void enqueue(const std::optional<T>& word) {
      if (!word || !ready()) return;
      auto slot = first_ + count_;
      if (slot >= storage_.size()) slot -= storage_.size();
      storage_[slot] = *word;
      ++count_;
    }
  };
  void enqueue_all(const Input &in) {
    if (in.compute_enqueue)
      in.compute_enqueue->encode();
    if (in.load_enqueue)
      in.load_enqueue->encode();
    if (in.parameter_enqueue)
      in.parameter_enqueue->encode();
    if (in.dequant_enqueue)
      in.dequant_enqueue->encode();
    if (in.backend_enqueue)
      in.backend_enqueue->encode(c_);
    compute_queue_.enqueue(in.compute_enqueue);
    load_queue_.enqueue(in.load_enqueue);
    parameter_queue_.enqueue(in.parameter_enqueue);
    dequant_queue_.enqueue(in.dequant_enqueue);
    backend_queue_.enqueue(in.backend_enqueue);
  }
  void readiness(Output &o, bool run) const {
    o.enqueue_ready = {compute_queue_.ready(),
                       load_queue_.ready(),
                       parameter_queue_.ready(),
                       dequant_queue_.ready(),
                       backend_queue_.ready()};
    const bool busy =
        load_.sample(0) ? (!load_.sample(0)->column && c_.columns * c_.outputs > 1)
                     : remaining_[0] > 1;
    o.launch_ready = {
        run && !compute_queue_.empty(), run && !load_queue_.empty() && !busy,
        run && !parameter_queue_.empty(), run && !dequant_queue_.empty(),
        run && !backend_queue_.empty()};
  }
  Config c_;
  MxmTiming timing_{c_};
  bool fast_{}, timing_idle_{true};
  std::vector<std::optional<std::uint16_t>> capture_;
#ifdef FTLPU_HOST_AVX2
  std::vector<PacketPipe> packets_;
  PacketPipe::Phase packet_phase_;
  std::vector<PacketPipe::Payload> packet_registers_;
  std::vector<PacketPipe::Banks> packet_weights_;
  std::vector<PacketPipe::ActivationLine> activation_lines_;
  // Select the host ISA outside the column loop. All three paths share
  // the same registers and consume the old left and below ports.
  FTLPU_AVX2_KERNEL
  void tick_avx2(std::size_t r, const std::optional<Activation>& a,
                 const std::optional<Weight>& w) {
    fp::PacketRoundScope rounding;
    clock_row<true>(r, a, w);
  }
#ifdef FTLPU_X86_DOT
  __attribute__((target("avx512f,avx512dq")))
  void tick_packets(std::size_t r, const std::optional<Activation>& a,
                    const std::optional<Weight>& w) {
    clock_row(r, a, w);
  }
  // Keep the dot-pair kernel inside the loop when the host can use
  // VNNI. This is the same edge transition on both host ISAs.
  __attribute__((target("avx512f,avx512dq,avx512vnni")))
  void tick_vnni(std::size_t r, const std::optional<Activation>& a,
                 const std::optional<Weight>& w) {
    clock_row(r, a, w);
  }
#endif
  template<bool Avx2 = false>
  FTLPU_HOST_INLINE
  void clock_row(std::size_t r, const std::optional<Activation>& a,
                 const std::optional<Weight>& w) {
    auto& line = activation_lines_[r];
    PacketPipe::WeightPort load;
    line.advance(a);
    load.assign(w);
    const bool gradual = fp::gradual_underflow();
    const auto pitch = packets_.size();
    // Derive the lines once per row. Reads of the old below port and
    // writes for this row use the same plane, in reverse row order.
    auto phase = packet_phase_;
    auto next = phase;
    next.advance();
    auto* const payload = packet_registers_.data() + r*c_.columns;
    auto* const products = payload + phase.dot * pitch;
    auto* const sums = payload + phase.sum() * pitch;
    const auto* const retiring = payload + next.sum() * pitch;
    auto* row = &packets_[r*c_.columns];
    auto* weights = &packet_weights_[r*c_.columns];
    for (std::size_t col = c_.columns; col--;) {
      // Prefetch only the selected host bank. No hardware read, tag or
      // validity test moves across the edge, even during a reload.
      if (col >= 3) {
        const auto& future = line.at(col - 3);
        if (future.valid) {
          const auto& next = weights[col - 3][future.buffer].decoded;
          fp::prefetch_packet(&next.prepared);
          fp::prefetch_packet(next.coeff[0]);
          fp::prefetch_packet(next.coeff[4]);
        }
      }
      // A replacement weight consumes the old row before depositing the
      // new one. Warm the host line for that port too, even when the other
      // buffer is computing. Observe only previous-edge valid ports.
      // The rotated address depends on the write bank's head, which
      // is a different host line from every payload. Fetch the header
      // before the dependent prefetch. Observe only old left ports.
      if (col >= 7) {
        const auto& writing = row[col-7].weight;
        if (writing.valid) {
          const auto& target = weights[col-6][writing.buffer];
          fp::prefetch_packet<true>(&target.head);
        }
      }
      if (col >= 4) {
        const auto& arriving = row[col-4].weight;
        if (arriving.valid) {
          const auto& target = weights[col-3][arriving.buffer];
          fp::prefetch_packet<true>(target.data.data() + 16*((target.head + 15)&15));
        }
      }
      auto& cell = row[col];
      cell.tick<Avx2>(phase, products[col], sums[col], weights[col], line.at(col),
                col ? row[col-1].weight : load,
                r ? (row-c_.columns)[col].partial(phase, *(sums+col-c_.columns))
                  : PacketPipe::Register{},
                col == c_.columns-1, gradual);
      out_.fault |= cell.fault;
      if (r == c_.rows-1) {
        auto& top = out_.top[col];
        const auto& reg = cell.partial(next, retiring[col]);
        if (reg.mask==0xffff) {
          if (!top) activate_batch(top);
          for (unsigned i=0;i<16;++i) (*top)[i] = Value{reg.bits[i],reg.tag,false};
        } else if (top) retire_batch(top);
      }
    }
  }
#endif
  // Both array implementations latch a copy on entry to the row.
  // No cell observes this scratch port on a bubble or after flush.
  std::optional<Activation> sampled_{std::in_place};
  std::vector<Supercell> cells_;
  std::vector<WeightDequantizer> dequantizers_;
  std::vector<Accumulator> accumulators_;
  CommandWave<TaggedCompute> compute_;
  CommandWave<LoadInstruction> load_;
  CommandWave<ParamLoadInstruction> parameter_;
  CommandWave<DequantInstruction> dequant_;
  CommandWave<BackendInstruction> backend_;
  ResultReturn returns_;
  std::vector<std::size_t> remaining_;
  std::vector<LoadInstruction> load_word_;
  CommandQueue<ComputeInstruction> compute_queue_;
  CommandQueue<LoadInstruction> load_queue_;
  CommandQueue<ParamLoadInstruction> parameter_queue_;
  CommandQueue<DequantInstruction> dequant_queue_;
  CommandQueue<BackendInstruction> backend_queue_;
  std::uint16_t tag_ = 0;
  bool quiet_ = false, external_accumulator_ = false;
  Output out_;
};
} // namespace ftlpu::rtl
