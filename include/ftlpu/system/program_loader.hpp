#pragma once
#include "ftlpu/c2c/axi_profile.hpp"

#if FTLPU_DETAILED_DMA
#include "ftlpu/system/program_loader_axi.hpp"
#else
#include "ftlpu/system/program_loader_baseline.hpp"
#endif
