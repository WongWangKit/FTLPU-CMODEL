#pragma once

#include "ftlpu/mxm/native_mxm.hpp"
#include <array>
#include <atomic>
#include <charconv>
#include <cstdlib>
#include <exception>
#include <memory>
#include <optional>
#include <string_view>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#endif

namespace ftlpu {

// Only the private register transitions are distributed. All SR samples
// precede publication, and errors, SR writes and logs retire in unit order.
// Jobs never outlive the device edge, including its exceptional exits.
class MxmDispatch {
    static constexpr std::size_t units = hw::kMxmCount;
    static_assert(units > 0);

    struct alignas(64) Job {
        Mxm* mxm{};
        Mxm::Edge edge;
        std::exception_ptr error;
        void compute() noexcept {
            if (error) return;
            try {
                mxm->evaluate(edge);
            } catch (...) {
                error = std::current_exception();
            }
        }
    };
    struct Batch {
        std::array<Job*, units> jobs;
        unsigned count{};
        void operator()() const noexcept {
            for (unsigned i = 0; i < count; ++i) jobs[i]->compute();
        }
    };
    static void relax() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }

    // The worker alone may park on the mailbox. The owner and the west
    // half must also make progress if the peer has just been descheduled
    // on the same host core. Never wait for an extra simulated edge.
    static void backoff(unsigned spins) {
        if ((spins & 1023u) == 1023u) std::this_thread::yield();
        else relax();
    }

    // One writer per mailbox. A worker parks after a short gap so idle
    // accelerator blocks do not permanently occupy CPU cores.
    class alignas(64) Worker {
        enum State : unsigned { Idle, Parked, Ready, Stop };
        std::atomic<unsigned> state_{Idle};
        void* command_{};
        void (*invoke_)(void*) noexcept {};
        std::thread worker_;
        void send(State s) {
            if (state_.exchange(s, std::memory_order_acq_rel) == Parked)
                state_.notify_one();
        }
        void loop() {
            for (;;) {
                // Avoid a locked operation on the handoff path. A worker
                // observes either this publication or the transition to
                // Parked that forces the sender to notify it.
                unsigned state = state_.load(std::memory_order_acquire);
                for (unsigned i = 0; i < 16384 && state == Idle; ++i) {
                    backoff(i);
                    state = state_.load(std::memory_order_acquire);
                }
                if (state == Idle && state_.compare_exchange_strong(state, Parked)) {
                    state_.wait(Parked, std::memory_order_acquire);
                    state = state_.load(std::memory_order_acquire);
                }
                if (state == Stop) return;
                invoke_(command_);
                state_.store(Idle, std::memory_order_release);
            }
        }
    public:
        Worker() : worker_([this] { loop(); }) {}
        ~Worker() { send(Stop); worker_.join(); }
        template<class Command>
        void submit(Command& command) {
            static_assert(noexcept(command()));
            command_ = &command;
            invoke_ = [](void* p) noexcept { (*static_cast<Command*>(p))(); };
            send(Ready);
        }
        void finish() const {
            for (unsigned spins = 0; state_.load(std::memory_order_acquire) == Ready; ++spins)
                backoff(spins);
        }
    };

    static unsigned parallelism() {
        auto env = std::getenv("FTLPU_SIM_MXM_THREADS");
        if (!env || !*env) return 1;
        std::string_view value(env);
        unsigned n = 0;
        auto end = value.data() + value.size();
        auto parsed = std::from_chars(value.data(), end, n);
        if (parsed.ec != std::errc{} || parsed.ptr != end || !n || n > units)
            throw std::invalid_argument("FTLPU_SIM_MXM_THREADS must be in [1, number of MXMs]");
        return n;
    }

    unsigned threads_{parallelism()};
    std::array<std::unique_ptr<Worker>, units - 1> workers_{};

public:
    MxmDispatch() = default;
    MxmDispatch(const MxmDispatch& d) : threads_(d.threads_) {}
    MxmDispatch& operator=(const MxmDispatch& d) {
        if (this != &d) { workers_ = {}; threads_ = d.threads_; }
        return *this;
    }
    MxmDispatch(MxmDispatch&&) noexcept = default;
    MxmDispatch& operator=(MxmDispatch&&) noexcept = default;
    bool enabled() const { return threads_ > 1; }

    // MEM, SXM and SR staging are hemisphere-local. C2C alone can publish
    // into either side's ICU or consult shared expert and link state. Keep
    // those operations in east-before-west order, even when one side has
    // no DMA work. No worker is shared with a live matrix job on this edge.
    class alignas(64) TransportOrder {
        enum State : unsigned { Pending, Released, Cancelled };
        std::atomic<unsigned> state_{Pending};
    public:
        bool wait() const noexcept {
            unsigned s;
            for (unsigned spins = 0; (s = state_.load(std::memory_order_acquire)) == Pending; ++spins)
                backoff(spins);
            return s == Released;
        }
        void release() noexcept { state_.store(Released, std::memory_order_release); }
        void cancel() noexcept {
            unsigned pending = Pending;
            state_.compare_exchange_strong(pending, Cancelled, std::memory_order_release);
        }
    };

    template<class Side>
    void tick_sides(bool serial, Side side) {
        if (serial || !enabled() || hw::kHemispheres != 2) {
            for (std::size_t i = 0; i < hw::kHemispheres; ++i) side(i, nullptr);
            return;
        }
        if (!workers_[0]) workers_[0] = std::make_unique<Worker>();
        auto& worker = *workers_[0];
        TransportOrder order;
        std::exception_ptr west_error;
        auto west = [&]() noexcept {
            try { side(1, &order); }
            catch (...) { west_error = std::current_exception(); }
        };
        worker.submit(west);
        try {
            side(0, &order);
        } catch (...) {
            order.cancel();
            worker.finish();
            throw;
        }
        worker.finish();
        if (west_error) std::rethrow_exception(west_error);
    }

    template<class FabricFor, class Report>
    void tick(std::array<Mxm, units>& mxms, FabricFor fabric, Report report,
              std::size_t activation_col, std::size_t weight_col,
              StreamDirection weight_dir, std::size_t result_col, std::size_t cycle) {
        std::array<std::optional<Job>, units> tasks;
        std::array<Batch, units> batches;
        unsigned count = 0;
        for (std::size_t m = 0; m < units; ++m) {
            if (!mxms[m].needs_edge()) continue;
            auto& task = tasks[m].emplace();
            task.mxm = &mxms[m];
            try {
                task.mxm->sample(fabric(m), activation_col, weight_col, weight_dir, task.edge);
            } catch (...) {
                task.error = std::current_exception();
                break;
            }
            auto& batch = batches[count++ % threads_];
            batch.jobs[batch.count++] = &task;
        }

        const unsigned used = std::min(threads_, count);
        // Complete all potentially throwing allocations before dispatch.
        for (unsigned i = 1; i < used; ++i)
            if (!workers_[i-1]) workers_[i-1] = std::make_unique<Worker>();
        for (unsigned i = 1; i < used; ++i)
            workers_[i-1]->submit(batches[i]);
        batches[0]();
        for (unsigned i = 1; i < used; ++i)
            workers_[i-1]->finish();

        for (std::size_t m = 0; m < units; ++m) {
            try {
                if (auto& task = tasks[m]) {
                    if (task->error) std::rethrow_exception(task->error);
                    task->mxm->publish(fabric(m), weight_col, weight_dir, result_col);
                }
            } catch (const std::exception& e) {
                throw std::logic_error("MXM" + std::to_string(m) + " at cycle " +
                    std::to_string(cycle) + ": " + e.what());
            }
            report(m);
        }
    }
};

} // namespace ftlpu
