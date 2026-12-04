/* PlayStation 3 Cell 6xSPU Universal Compute Dispatch Protocol for pocket-typegpu (M2.4). */
#pragma once
#include <stdint.h>

#define TGPU_SPU_WORKERS          6u
#define TGPU_SPU_MAX_UNIFORMS     32u           /* 32 floats = 128 bytes */
#define TGPU_SPU_MAX_BUFFERS      8u            /* Up to 8 storage buffers per kernel */
#define TGPU_SPU_MAX_BUF_BYTES    (64u * 1024u) /* Legacy 2-buffer compat cap */

/* Storage buffer flags for generic multi-buffer SPU dispatch */
enum {
  TGPU_BUF_FLAG_READ   = 1u << 0, /* Kernel reads this buffer */
  TGPU_BUF_FLAG_WRITE  = 1u << 1, /* Kernel writes this buffer */
  TGPU_BUF_FLAG_SLICE  = 1u << 2, /* Partitioned per-SPU disjoint slice */
  TGPU_BUF_FLAG_ATOMIC = 1u << 3, /* Coherent main-RAM MFC LL/SC atomic buffer */
};

enum {
  TGPU_SPU_CMD_IDLE             = 0u,
  TGPU_SPU_CMD_RUN              = 1u, /* Legacy 2-buffer dispatch (boids/gol/slime) */
  TGPU_SPU_CMD_EXIT             = 2u,
  TGPU_SPU_CMD_DISPATCH_GENERIC = 3u, /* Universal M2.4 auto-generated multi-buffer dispatch */
};

/* Legacy hardcoded kernel IDs (used only with TGPU_SPU_CMD_RUN) */
enum {
  TGPU_KERNEL_BOIDS_SIM     = 0u,
  TGPU_KERNEL_GOL_STEP      = 1u,
  TGPU_KERNEL_SLIME_DIFFUSE = 2u,
  TGPU_KERNEL_SLIME_AGENTS  = 3u,
};

/* 128-byte cache-line aligned SPU job descriptor (384 bytes = 3 cache lines, PPU <-> SPU DMA). */
typedef struct __attribute__((aligned(128))) {
  /* Control header (16 bytes) */
  uint32_t seq;
  uint32_t cmd;
  uint32_t kernel_id;
  uint32_t done_seq;

  /* Legacy 2-buffer fields (48 bytes; kept intact for boids/gol/slime backward compatibility) */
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

  /* Universal M2.4 multi-buffer dispatch fields (144 bytes) */
  uint32_t wg_x;
  uint32_t wg_y;
  uint32_t wg_z;
  uint32_t total_x;

  uint32_t total_y;
  uint32_t total_z;
  uint32_t spu_id;
  uint32_t num_spus;

  uint32_t wg_start;
  uint32_t wg_end;
  uint32_t part_axis; /* 0 = X, 1 = Y, 2 = Z */
  uint32_t buf_count;

  uint32_t buf_ea[TGPU_SPU_MAX_BUFFERS];
  uint32_t buf_bytes[TGPU_SPU_MAX_BUFFERS];
  uint32_t buf_flags[TGPU_SPU_MAX_BUFFERS];

  /* Pad to 256-byte offset so params[32] is 128-byte aligned (48 bytes) */
  uint32_t _pad[12];

  /* Uniform parameter block: 32 floats = 128 bytes (offset 256, total sizeof = 384) */
  float params[TGPU_SPU_MAX_UNIFORMS];
} TgpuSpuJob;
