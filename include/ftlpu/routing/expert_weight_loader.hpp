#pragma once
#include "ftlpu/c2c/c2c.hpp"
#include "ftlpu/c2c/dma.hpp"
#include "ftlpu/c2c/icu_instruction.hpp"
#include "ftlpu/routing/expert_task_controller.hpp"
#include <deque>
#include <tuple>

namespace ftlpu {
struct ExpertWeightStatistics {
  std::uint64_t table_reads{}, dma_segments{}, committed_vectors{},
      residency_hits{}, wait_cycles{}, prefetches{}, prefetch_hits{};
};

// RX and MEM Write share the existing transport path. Baseline serializes
// vectors through bank idle. Distributed D can overlap a bounded set of waves.
class ExpertWeightBufferLoader final : public ExpertWeightService {
public:
  static constexpr std::uint64_t owner = UINT64_MAX;
  static constexpr std::uint32_t sync_tag = 65535;
  static constexpr std::size_t wave_limit = AxiProfile::distributed ? pins::d_waves : 1;
  std::size_t pending_vectors() const { return waves_.size(); }
  bool idle() const { return state_ == State::Idle && banks_.empty(); }
  const ExpertWeightStatistics &statistics() const { return statistics_; }
  void configure(const ExpertWeightTableDescriptor *table, std::uint32_t bank_xor) {
    if (!idle())
      throw std::logic_error("configure busy expert weight loader");
    table_ = table;
    bank_xor_ = bank_xor;
    next_tag_ = std::uint64_t(bank_xor) << 62;
    resident_ = false;
  }
  const ExpertTaskContext &task() const { return task_; }
  void start(const ExpertTaskContext &task) override {
    if (state_ != State::Idle || !table_ || task.expert_id >= table_->experts ||
        !task.identity.task_id)
      throw std::logic_error("invalid expert weight task");
    task_ = task;
    if (resident_ &&
        resident_identity_.generation == task.identity.generation &&
        resident_identity_.plan_epoch == task.identity.plan_epoch &&
        resident_expert_ == task.expert_id) {
      ++statistics_.residency_hits;
      state_ = State::Ready;
      return;
    }
    if (!banks_.empty())
      throw std::logic_error("previous expert weight lease not released");
    resident_ = false;
    field_ = 0;
    state_ = State::Entry;
  }
  bool ready(ExpertTaskIdentity identity) const override {
    if (identity.generation < task_.identity.generation ||
        (identity.generation == task_.identity.generation &&
         identity.task_id < task_.identity.task_id))
      return false;
    if (identity != task_.identity)
      throw std::logic_error("wrong weight completion identity");
    return state_ == State::Ready;
  }
  bool transfer_started(ExpertTaskIdentity identity) const override {
    return ready(identity) || (identity == task_.identity && state_ == State::Transfer);
  }
  void release_task(ExpertTaskIdentity identity) override {
    release_task(identity, task_.more);
  }
  void release_task(ExpertTaskIdentity identity, bool more) {
    if (identity != task_.identity || state_ != State::Ready)
      throw std::logic_error("release unfinished weights");
    state_ = more ? State::Idle : State::Release;
  }
  bool matches(std::size_t hemisphere, std::uint32_t tag) const {
    return state_ == State::Transfer && hemisphere == segment_.hemisphere &&
           tag == sync_tag;
  }
  bool can_receive() const {
    return state_ == State::Transfer && waves_.size() < wave_limit &&
           received_ < segment_.vector_count;
  }
  void validate_receiver(const C2cInstruction& rx, std::uint64_t vector_tag) const {
    if (!matches(hemisphere_index(rx.consumer.hemisphere), rx.sync_tag) ||
        !rx.consumer.notify_mem || rx.consumer.mem_slice != segment_.slice ||
        rx.consumer.mem_bank != segment_.bank || rx.fabric_stream_index != segment_.fabric_stream ||
        rx.stream_index != expert_weight_port(segment_.fabric_stream) ||
        vector_tag != next_tag_ - segment_.vector_count + received_)
      throw std::logic_error("expert weight RX owner or vector order mismatch");
  }
  void notify_vector(std::uint64_t vector_tag) {
    if (!can_receive())
      throw std::logic_error("weight RX without credit");
    const auto due = clock_ + hw::kMemEastBoundaryStreamRegisterColumn -
                     (segment_.slice / hw::kMemSlicesPerGroup + 1) + 2;
    waves_.push_back({due, vector_tag, received_});
    ++received_;
  }
  void tick(std::array<MemArrayModel, hw::kHemispheres> &mems,
            const std::array<C2cEndpoint *, hw::kHemispheres> &endpoints,
            const std::array<C2cDmaEngine *, hw::kHemispheres> &dmas) {
    ++clock_;
    // A single descriptor-RAM request and response slot; response appears
    // on a later tick and remains until consumed. One u32 read per cycle.
    if (read_request_) {
      read_response_ = table_->words.at(*read_request_);
      read_request_.reset();
      ++statistics_.table_reads;
    }
    switch (state_) {
    case State::Idle:
    case State::Ready:
      break;
    case State::Entry:
      if (auto value = read(2 * task_.expert_id + field_)) {
        entry_[field_++] = *value;
        if (field_ == 2) {
          if (!entry_[1] ||
              std::uint64_t(entry_[0]) + entry_[1] > table_->segments)
            throw std::logic_error("invalid weight entry");
          field_ = 0;
          segment_index_ = 0;
          state_ = State::Scan;
        }
      }
      break;
    case State::Scan:
    case State::LoadSegment:
      if (auto value = read(2 * table_->experts +
                            8 * (entry_[0] + segment_index_) + field_)) {
        raw_[field_++] = *value;
        if (field_ == 8) {
          segment_ = decode_expert_weight_segment(raw_);
          segment_.bank ^= bank_xor_;
          field_ = 0;
          if (state_ == State::Scan) {
            banks_.emplace_back(segment_.hemisphere, segment_.slice,
                                segment_.bank);
            if (++segment_index_ == entry_[1]) {
              std::sort(banks_.begin(), banks_.end());
              banks_.erase(std::unique(banks_.begin(), banks_.end()),
                           banks_.end());
              segment_index_ = 0;
              state_ = State::Acquire;
            }
          } else
            state_ = State::Submit;
        }
      }
      break;
    case State::Acquire:
      for (auto [h, s, b] : banks_)
        if (!mems[h].routing_bank_available(s, b)) {
          ++statistics_.wait_cycles;
          return;
        }
      for (auto [h, s, b] : banks_)
        if (!mems[h].acquire_routing_bank(s, b, owner))
          throw std::logic_error("weight bank lease race");
      state_ = State::LoadSegment;
      break;
    case State::Submit: {
      auto *dma = dmas[segment_.hemisphere];
      auto *endpoint = endpoints[segment_.hemisphere];
      if (!dma || !endpoint)
        throw std::logic_error("weights require real C2C DMA");
      if (!dma->drained() || !endpoint->rx().idle()) {
        ++statistics_.wait_cycles;
        break;
      }
      const auto port = expert_weight_port(segment_.fabric_stream);
#if FTLPU_DETAILED_DMA
      if (port >= dma->stream_count())
        throw std::invalid_argument("disabled expert D port");
#endif
      const auto rx = C2cRxIcuInstruction::Receive(
          static_cast<Hemisphere>(segment_.hemisphere), port,
          segment_.fabric_stream, segment_.vector_count, sync_tag,
          C2cMemNotifyRoute::Mem(static_cast<Hemisphere>(segment_.hemisphere),
                                 segment_.slice, segment_.bank));
      (void)C2cIcuPacketCodec::encode(rx);
      const auto receive = rx.to_endpoint(segment_.base_row);
      auto load =
          C2cDmaInstruction::Load(segment_.ddr_address, segment_.vector_count,
                                  hw::kPhysicalVectorBytes, next_tag_ + 1, port);
      if constexpr (AxiProfile::distributed)
        load.station = segment_.slice * 7 / hw::kMemSliceColumns;
      load.sync_tag = sync_tag;
      // A native window can still own this D port after RX has drained.
      // Reserve the validated RX in the same tick only if DMA accepts.
      dma->issue(load);
      endpoint->rx().issue(receive);
      next_tag_ = load.vector_tag_base + segment_.vector_count;
      received_ = written_ = 0;
      waves_.clear();
      ++statistics_.dma_segments;
      state_ = State::Transfer;
      break;
    }
    case State::Transfer: {
      auto &mem = mems[segment_.hemisphere];
      // Each RX notification owns a distinct destination row. Issue at most
      // one write per tick, then retire by the matching last tile commit.
      for (auto& wave : waves_) {
        if (wave.issued) continue;
        if (clock_ < wave.due) break;
        auto write = MemInstruction::Write(segment_.base_row + wave.index,
                                           StreamId::West(segment_.fabric_stream));
        write.routing_owner = owner;
        write.routing_transfer = wave.tag;
        mem.enqueue_instruction(segment_.slice, segment_.bank, write);
        wave.issued = true;
        break;
      }
      while (!waves_.empty() && waves_.front().issued &&
             mem.routing_commit_count(owner, waves_.front().tag) == hw::kTileRows &&
             (AxiProfile::distributed ||
              mem.routing_bank_idle(segment_.slice, segment_.bank))) {
        mem.retire_routing_commit(owner, waves_.front().tag);
        waves_.pop_front();
        ++written_;
        ++statistics_.committed_vectors;
      }
      if (written_ == segment_.vector_count && waves_.empty() &&
          mem.routing_bank_idle(segment_.slice, segment_.bank) &&
          dmas[segment_.hemisphere]->drained() &&
          endpoints[segment_.hemisphere]->rx().idle()) {
        if (++segment_index_ == entry_[1]) {
          for (auto [h, s, b] : banks_)
            mems[h].retain_weight_bank(s, b, owner);
          resident_ = true;
          resident_identity_ = task_.identity;
          resident_expert_ = task_.expert_id;
          state_ = State::Ready;
        } else
          state_ = State::LoadSegment;
      }
      break;
    }
    case State::Release:
      for (auto [h, s, b] : banks_)
        if (!mems[h].routing_bank_idle(s, b)) {
          ++statistics_.wait_cycles;
          return;
        }
      for (auto [h, s, b] : banks_)
        mems[h].release_weight_bank(s, b);
      banks_.clear();
      resident_ = false;
      state_ = State::Idle;
      break;
    }
  }

private:
  std::optional<std::uint32_t> read(std::size_t address) {
    if (read_response_) {
      auto result = read_response_;
      read_response_.reset();
      return result;
    }
    if (!read_request_)
      read_request_ = address;
    return {};
  }
  enum class State {
    Idle,
    Entry,
    Scan,
    Acquire,
    LoadSegment,
    Submit,
    Transfer,
    Ready,
    Release
  };
  State state_{State::Idle};
  const ExpertWeightTableDescriptor *table_{};
  ExpertTaskContext task_{};
  ExpertTaskIdentity resident_identity_{};
  ExpertWeightStatistics statistics_{};
  std::array<std::uint32_t, 2> entry_{};
  std::array<std::uint32_t, 8> raw_{};
  ExpertWeightSegment segment_{};
  std::vector<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>> banks_;
  std::optional<std::size_t> read_request_;
  std::optional<std::uint32_t> read_response_;
  struct Wave {
    std::uint64_t due, tag;
    std::uint32_t index;
    bool issued{};
  };
  std::deque<Wave> waves_;
  std::uint64_t clock_{}, next_tag_{};
  std::uint32_t field_{}, segment_index_{}, received_{}, written_{},
      resident_expert_{}, bank_xor_{};
  bool resident_{};
};

// A/B leases are independent. Only one buffer can be loading through the
// shared C2C RX and DMA service while the other is resident for expert reads.
class ExpertWeightLoader final : public ExpertWeightService {
public:
  static constexpr auto owner = ExpertWeightBufferLoader::owner;
  static constexpr auto sync_tag = ExpertWeightBufferLoader::sync_tag;
  bool idle() const { return buffers_[0].idle() && buffers_[1].idle(); }
  bool supports_prefetch() const override { return double_buffered_; }
  void set_double_buffered(bool enabled) {
    if (!idle() || (enabled && hw::kMemBanksPerSlice != 2))
      throw std::logic_error("expert double buffering requires idle two-bank MEM");
    double_buffered_ = enabled;
  }
  void configure(const ExpertWeightTableDescriptor *table) {
    buffers_[0].configure(table, 0);
    buffers_[1].configure(table, 1);
  }
  void reset() {
    const auto enabled = double_buffered_;
    *this = ExpertWeightLoader{};
    double_buffered_ = enabled;
  }
  void start(const ExpertTaskContext &task) override {
    if (active_) throw std::logic_error("previous expert task still holds weights");
    if (prefetched_ && prefetched_->identity == task.identity) {
      if (prefetched_->expert_id != task.expert_id)
        throw std::logic_error("prefetched expert disagrees with dispatch");
      active_slot_ = transfer_slot_;
      prefetched_.reset();
      ++prefetch_hits_;
    } else {
      buffers_[active_slot_].start(task);
      if (!prefetched_) {
        transfer_slot_ = active_slot_;
        transfer_prefetch_ = false;
      }
    }
    active_ = task;
  }
  void prefetch(const ExpertTaskContext &task) override {
    if (!double_buffered_ || !active_ || prefetched_ || !ready(active_->identity) ||
        active_->expert_id == task.expert_id || task.identity.task_id <= active_->identity.task_id ||
        task.identity.generation != active_->identity.generation ||
        task.identity.plan_epoch != active_->identity.plan_epoch)
      throw std::logic_error("invalid next expert prefetch");
    const auto slot = 1 - active_slot_;
    buffers_[slot].start(task);
    transfer_slot_ = slot;
    transfer_prefetch_ = true;
    prefetched_ = task;
    ++prefetches_;
  }
  bool ready(ExpertTaskIdentity task) const override {
    return active_ && buffers_[active_slot_].ready(task);
  }
  bool transfer_started(ExpertTaskIdentity task) const override {
    return active_ && buffers_[active_slot_].transfer_started(task);
  }
  std::size_t buffer_for(ExpertTaskIdentity task) const override {
    if (!ready(task)) throw std::logic_error("expert weight buffer is not ready");
    return active_slot_;
  }
  void release_task(ExpertTaskIdentity task) override {
    if (!active_ || task != active_->identity)
      throw std::logic_error("invalid active expert weight release");
    buffers_[active_slot_].release_task(task, active_->more);
    active_.reset();
  }
  const ExpertTaskContext &loading_task() const { return buffers_[transfer_slot_].task(); }
  std::size_t loading_slot() const { return transfer_slot_; }
  std::size_t pending_vectors() const { return buffers_[transfer_slot_].pending_vectors(); }
  bool loading_is_prefetch() const { return transfer_prefetch_; }
  bool matches(std::size_t hemisphere, std::uint32_t tag) const {
    return buffers_[transfer_slot_].matches(hemisphere, tag);
  }
  bool can_receive() const { return buffers_[transfer_slot_].can_receive(); }
  void validate_receiver(const C2cInstruction& rx, std::uint64_t vector_tag) const {
    buffers_[transfer_slot_].validate_receiver(rx, vector_tag);
  }
  void notify_vector(std::uint64_t tag) { buffers_[transfer_slot_].notify_vector(tag); }
  void tick(std::array<MemArrayModel, hw::kHemispheres> &mems,
            const std::array<C2cEndpoint *, hw::kHemispheres> &endpoints,
            const std::array<C2cDmaEngine *, hw::kHemispheres> &dmas) {
    buffers_[0].tick(mems, endpoints, dmas);
    if (double_buffered_) buffers_[1].tick(mems, endpoints, dmas);
  }
  ExpertWeightStatistics statistics() const {
    const auto &a = buffers_[0].statistics(), &b = buffers_[1].statistics();
    return {a.table_reads + b.table_reads, a.dma_segments + b.dma_segments,
            a.committed_vectors + b.committed_vectors, a.residency_hits + b.residency_hits,
            a.wait_cycles + b.wait_cycles, prefetches_, prefetch_hits_};
  }

private:
  std::array<ExpertWeightBufferLoader, 2> buffers_;
  std::optional<ExpertTaskContext> active_, prefetched_;
  std::size_t active_slot_{}, transfer_slot_{};
  std::uint64_t prefetches_{}, prefetch_hits_{};
  bool double_buffered_{}, transfer_prefetch_{};
};
} // namespace ftlpu
