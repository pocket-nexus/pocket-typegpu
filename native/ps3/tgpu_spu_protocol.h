/* PlayStation 3 Cell 6xSPU Compute Dispatch Protocol for pocket-typegpu. */
#pragma once
#include <stdint.h>

#define TGPU_SPU_WORKERS          6u
#define TGPU_SPU_MAX_UNIFORMS     16u /* 16 floats = 64 bytes */
#define TGPU_SPU_MAX_BUF_BYTES    (64u * 1024u) /* 64 KiB max resident storage input per SPU */

enum {
  TGPU_SPU_CMD_IDLE = 0u,
  TGPU_SPU_CMD_RUN  = 1u,
  TGPU_SPU_CMD_EXIT = 2u,
};

enum {
  TGPU_KERNEL_BOIDS_SIM     = 0u,
  TGPU_KERNEL_GOL_STEP      = 1u,
  TGPU_KERNEL_SLIME_DIFFUSE = 2u,
  TGPU_KERNEL_SLIME_AGENTS  = 3u,
};

/* 128-byte cache-line aligned SPU job descriptor (shared PPU <-> SPU via DMA). */
typedef struct __attribute__((aligned(128))) {
  uint32_t seq;
  uint32_t cmd;
  uint32_t kernel_id;
  uint32_t done_seq;

  uint32_t item_start;
  uint32_t item_end;
  uint32_t dim_x;
  uint32_t dim_y;

  uint64_t in_ea;
  uint64_t out_ea;
  uint32_t in_bytes;
  uint32_t out_bytes;
  uint32_t elem_count;
  uint32_t elem_bytes;

  float uniforms[TGPU_SPU_MAX_UNIFORMS];
} TgpuSpuJob;
