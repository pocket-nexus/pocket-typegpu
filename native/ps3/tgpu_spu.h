/* PlayStation 3 Cell 6xSPU Universal Compute Host Controller for pocket-typegpu (M2.4). */
#pragma once
#include "tgpu_spu_protocol.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct tgpu_spu tgpu_spu;

typedef struct {
  uint32_t active_spus;
  float last_ms;
  uint32_t total_dispatches;
} TgpuSpuStats;

typedef struct {
  uint32_t kernel_id;
  uint32_t wg_x;
  uint32_t wg_y;
  uint32_t wg_z;
  uint32_t total_x;
  uint32_t total_y;
  uint32_t total_z;
  uint32_t wg_size_x;
  uint32_t wg_size_y;
  uint32_t wg_size_z;
  uint32_t write_elem_bytes; /* Minimum element byte size among writable buffers (for 16B slice align) */
  uint32_t buf_count;
  void    *buf_ptrs[TGPU_SPU_MAX_BUFFERS];
  uint32_t buf_bytes[TGPU_SPU_MAX_BUFFERS];
  uint32_t buf_flags[TGPU_SPU_MAX_BUFFERS];
  const float *params;
  uint32_t param_floats;
} TgpuSpuGenericDispatch;

tgpu_spu *tgpu_spu_create(const void *spu_elf, size_t spu_elf_size);
void tgpu_spu_destroy(tgpu_spu *spu);

/* Legacy 2-buffer dispatch (boids/gol/slime). */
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

/* Universal M2.4 auto-generated multi-buffer 1D/2D/3D workgroup compute dispatch across all 6 SPUs. */
bool tgpu_spu_dispatch_generic(tgpu_spu *spu, const TgpuSpuGenericDispatch *desc);

void tgpu_spu_get_stats(const tgpu_spu *spu, TgpuSpuStats *out);
