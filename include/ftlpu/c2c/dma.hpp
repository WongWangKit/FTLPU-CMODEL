#pragma once
#include "ftlpu/c2c/axi_profile.hpp"

#if FTLPU_DETAILED_DMA
#include "ftlpu/c2c/dma_axi.hpp"
#else
#include "ftlpu/c2c/dma_baseline.hpp"
#endif
