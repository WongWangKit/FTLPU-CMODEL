#pragma once
// Current hardware-model entry point. Include system/tsp_slice_system.hpp
// explicitly for the whole-chip MEM/ICU/SXM/MoE model with native MXM/VXM timing.
#include "ftlpu/system/port_model.hpp"
namespace ftlpu {
using CModel = rtl::Model;
}
