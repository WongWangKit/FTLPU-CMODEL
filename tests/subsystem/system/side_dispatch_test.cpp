#include "ftlpu/system/mxm_dispatch.hpp"

#include <array>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

using ftlpu::MxmDispatch;

int main() try {
    if constexpr (ftlpu::hw::kHemispheres != 2 || ftlpu::hw::kMxmCount < 2) return 0;
    MxmDispatch dispatch;
    if (!dispatch.enabled()) throw std::runtime_error("test needs two threads");
    const auto host = std::this_thread::get_id();
    for (unsigned edge = 0; edge < 8000; ++edge) {
        if (edge % 512 == 0) {
            // Exercise moves and copies at a quiescent edge, including
            // destruction of parked workers and first dispatch after a copy.
            auto moved = std::move(dispatch);
            dispatch = moved;
        }
        std::array<std::thread::id,2> workers{};
        std::array<unsigned,2> local{};
        unsigned shared = 0;
        const bool serial = edge % 7 == 0;
        const bool first = edge % 73 == 1, second = edge % 61 == 1;
        const bool late = edge % 97 == 6;
        std::string error;
        try {
            dispatch.tick_sides(serial, [&](std::size_t h, MxmDispatch::TransportOrder* order) {
                workers[h] = std::this_thread::get_id();
                local[h] = 1;
                if (first && !h) throw std::logic_error("early east");
                if (second && h) throw std::logic_error("west");
                if (order && h && !order->wait()) return;
                if (shared != h) throw std::logic_error("out of order");
                ++shared;
                if (order && !h) order->release();
                if (late && !h) throw std::logic_error("late east");
                local[h] = 2;
            });
        } catch (const std::logic_error& exc) {
            error = exc.what();
        }
        if (error != (first ? "early east" : late ? "late east" : second ? "west" : ""))
            throw std::runtime_error("wrong exception precedence");
        if (error.empty() && (shared != 2 || local[0] != 2 || local[1] != 2 ||
              workers[0] != host || (workers[1] == host) != serial))
            throw std::runtime_error("incorrect worker lifetime or join");
    }
    std::cout << "8000 ordered transport, cancellation and join edges passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
