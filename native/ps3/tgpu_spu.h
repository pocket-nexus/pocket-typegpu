/* PlayStation 3 Cell 6xSPU Compute Host Controller for pocket-typegpu. */
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct tgpu_spu tgpu_spu;

typedef struct {
  uint32_t active_spus;
  float last_ms;
  uint32_t total_dispatches;
} TgpuSpuStats;

tgpu_spu *tgpu_spu_create(const void *spu_elf, size_t spu_elf_size);
void tgpu_spu_destroy(tgpu_spu *spu);

/* Dispatch compiled WGSL compute kernel across all 6 Cell SPUs in parallel. */
bool tgpu_spu_dispatch(tgpu_spu *spu,
                       uint32_t kernel_id,
                       uint32_t dim_x,
                       uint32_t dim_y,
                       const void *uniform_bytes,
                       size_t uniform_size,
                       const void *in_buf,
                       uint32_t in_bytes,
                       void *out_buf,
                       uint32_t out_bytes,
                       uint32_t elem_count,
                       uint32_t elem_bytes);

void tgpu_spu_get_stats(const tgpu_spu *spu, TgpuSpuStats *out);
