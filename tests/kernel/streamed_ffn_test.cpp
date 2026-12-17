#include "ftlpu/kernels/streamed_ffn.hpp"
#include <iostream>

using namespace ftlpu;
using Ffn = kernels::StreamedFfn;

namespace {
void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

void replay(const std::vector<MemMacro>& run) {
    InstructionControlUnit::MemIcu q;
    const auto image = encode_mem_macro_image(run, MemMacroEncoding::AffineRun);
    check(image.size() == 5, "Down should fit in five MEM96 words");
    q.load_raw_macro(IcuMacroQueueKind::Mem, image);
    for (unsigned t = 0; !q.raw_macro_ready(); ++t) {
        check(t < 128, "prime timeout");
        q.prefetch_raw_macro();
    }
    const auto start = run.front().schedule.start_cycle;
    for (unsigned t = 0; t < start + 48 * 256; ++t) {
        auto op = q.tick();
        const auto dt = t - start;
        check(bool(op) == (t >= start && dt % 2 == 0), "row replay issue");
        if (op) {
            const auto addr = run.at(dt / 256).instruction.address + (dt % 256) / 8;
            check(op->address == addr && op->stream == run.front().instruction.stream,
                  "row replay address or stream");
        }
    }
}

void reject(const std::vector<MemMacro>& run) {
    try { (void)encode_mem_macro_image(run, MemMacroEncoding::AffineRun); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("accepted malformed affine run");
}
}

int main() try {
    if (Ffn::width != 32 || hw::kTileRows != 4 || hw::kMemBanksPerSlice != 2)
        return 0;
    auto down = Ffn::projection(true);
    auto gu = Ffn::projection(false);
    auto sw = Ffn::swiglu();
    check(down.mxm.runs.size() == 240 && gu.mxm.runs.size() == 180, "MXM queues");
    for (const auto* plan : {&down, &gu}) {
        auto image = encode_mxm_program_image(MxmProgramImage{plan->mxm});
        auto decoded = decode_mxm_program_image(image);
        for (unsigned j = 0; j < plan->mxm.runs.size()/5; ++j) {
            const auto& load = decoded.program.runs.at(j*5+1);
            const auto& mac = decoded.program.runs.at(j*5+3);
            check(load.start == 128+j*(plan == &down ? 256 : 64) &&
                  load.word == 2*(j%2) && mac.word == 8+j%2 &&
                  mac.start == load.start+64 && mac.count == 32 &&
                  mac.interval == (plan == &down ? 8 : 1), "projection schedule");
        }
    }
    const auto& cmd = sw.vxm.runs.at(0).command;
    validate_vxm_command(cmd);
    check(cmd.resident.count == 768 && cmd.resident.interval == 48 &&
          cmd.resident.output_each, "VXM repeats");
    for (unsigned b : {4, 5}) {
        auto run = down.queues.at(Ffn::queue(Hemisphere::East,b));
        check(run.size() == 48, "Down pages");
        replay(run);
        auto bad = run;
        bad[12].schedule.inner_interval = 1;
        reject(bad);
        bad = run;
        ++bad[20].instruction.address;
        reject(bad);
        bad = run;
        ++bad.back().schedule.start_cycle;
        reject(bad);
        for (unsigned i = 0; i < run.size(); ++i)
            run[i].instruction.address = 4 + 32*(47-i);
        replay(run); // signed dictionary operand
    }
    std::cout << "PASS FFN schedule and MEM affine replay\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
