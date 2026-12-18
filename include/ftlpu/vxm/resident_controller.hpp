#pragma once
#include "ftlpu/vxm/native_tile.hpp"
#include "ftlpu/vxm/program_limits.hpp"

namespace ftlpu::rtl {
// Cycle model of lpu_vxm_instruction_controller. Tile load, repeated execute,
// and final-marker retirement are distinct handshakes, with one shared count.
class VxmController {
public:
  struct Command {
    VxmTile::Configuration config;
    std::uint32_t count = 1, interval = 1;
    bool accumulate = false, output = true, output_each = false;
  };
  struct Output {
    bool command_ready = true, done = false, fault = false;
    std::optional<VxmTile::Configuration> load;
    bool execute = false;
    VxmTile::Phase phase;
  };
  VxmController() { reset(); }
  void reset() {
    state_ = Idle;
    remaining_ = cooldown_ = 0;
    first_ = false;
    fault_ = false;
    command_ = {};
    command_.output = false;
  }
  Output tick(std::optional<Command> command, bool load_ready,
              bool execute_ready, bool config_done) {
    Output o;
    o.fault = fault_;
    if (state_ == Idle) {
      if (command) {
        if (command->count > kVxmResidentMaxCount || command->interval > 255)
          throw std::invalid_argument("VXM resident repeat field width");
        if (!command->count || (command->output_each &&
                                (command->accumulate || !command->output)))
          o.fault = true;
        else {
          command_ = *command;
          remaining_ = command->count;
          first_ = true;
          state_ = Load;
        }
      }
    } else if (state_ == Load) {
      if (load_ready)
        state_ = Run;
    } else if (state_ == Run) {
      if (cooldown_)
        --cooldown_;
      else if (execute_ready) {
        if (remaining_ == 1) {
          remaining_ = 0;
          state_ = WaitDone;
        } else {
          --remaining_;
          first_ = false;
          cooldown_ = command_.interval > 1 ? command_.interval - 1 : 0;
        }
      }
    } else if (state_ == WaitDone && config_done) {
      o.done = true;
      state_ = Idle;
    }
    o.command_ready = state_ == Idle;
    o.fault = fault_ = o.fault;
    if (state_ == Load)
      o.load = command_.config;
    o.execute = state_ == Run && !cooldown_;
    o.phase = {first_, remaining_ == 1, command_.accumulate, command_.output,
               command_.output_each};
    return o;
  }

private:
  enum State { Idle, Load, Run, WaitDone };
  State state_ = Idle;
  Command command_{};
  std::uint32_t remaining_ = 0, cooldown_ = 0;
  bool first_ = false, fault_ = false;
};
} // namespace ftlpu::rtl
