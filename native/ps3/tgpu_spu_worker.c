/* PlayStation 3 Cell 6xSPU Compute Worker (compiled with spu-gcc -O3).
 * Executes WGSL @compute kernels compiled by pocket-typegpu into
 * generated/spu/tgpu_generated_kernels.h across all 6 hardware SPUs.
 */
#include "tgpu_spu_protocol.h"
#include <dma/spu_dma.h>
#include <math.h>
#include <spu_intrinsics.h>
#include <spu_mfcio.h>
#include <stdint.h>
#include <string.h>
#include <sys/spu_thread.h>

/* ---- Standard WGSL Vector & Math Runtime for Cell SPU ---- */
typedef struct { float x, y; } tg_vec2;
typedef struct { float x, y, z; } tg_vec3;
typedef struct { float x, y, z, w; } tg_vec4;
typedef struct { uint32_t x, y; } tg_uvec2;
typedef struct { uint32_t x, y, z; } tg_uvec3;
typedef struct { int32_t x, y; } tg_ivec2;
typedef struct { int32_t x, y, z; } tg_ivec3;

static inline tg_vec2 tg_v2_make(float x, float y) { tg_vec2 v = {x, y}; return v; }
static inline tg_vec2 tg_v2_splat(float s) { tg_vec2 v = {s, s}; return v; }
static inline tg_vec2 tg_v2_add(tg_vec2 a, tg_vec2 b) { return tg_v2_make(a.x + b.x, a.y + b.y); }
static inline tg_vec2 tg_v2_sub(tg_vec2 a, tg_vec2 b) { return tg_v2_make(a.x - b.x, a.y - b.y); }
static inline tg_vec2 tg_v2_mul(tg_vec2 a, tg_vec2 b) { return tg_v2_make(a.x * b.x, a.y * b.y); }
static inline tg_vec2 tg_v2_div(tg_vec2 a, tg_vec2 b) { return tg_v2_make(a.x / b.x, a.y / b.y); }
static inline tg_vec2 tg_v2_neg(tg_vec2 a) { return tg_v2_make(-a.x, -a.y); }
static inline float tg_v2_dot(tg_vec2 a, tg_vec2 b) { return a.x * b.x + a.y * b.y; }

static inline float tg_fast_rsqrt(float x) {
  if (x <= 1e-12f) return 0.0f;
  vector float vx = spu_splats(x);
  vector float y = spu_rsqrte(vx);
  vector float half = spu_splats(0.5f);
  vector float three = spu_splats(3.0f);
  y = spu_mul(spu_mul(half, y), spu_nmsub(vx, spu_mul(y, y), three));
  return spu_extract(y, 0);
}

static inline float tg_v2_len(tg_vec2 a) {
  float d2 = a.x * a.x + a.y * a.y;
  if (d2 <= 1e-12f) return 0.0f;
  return d2 * tg_fast_rsqrt(d2);
}

static inline float tg_v2_dist(tg_vec2 a, tg_vec2 b) {
  float dx = a.x - b.x;
  float dy = a.y - b.y;
  float d2 = dx * dx + dy * dy;
  if (d2 <= 1e-12f) return 0.0f;
  return d2 * tg_fast_rsqrt(d2);
}

static inline tg_vec2 tg_v2_norm(tg_vec2 a) {
  float d2 = a.x * a.x + a.y * a.y;
  float inv = tg_fast_rsqrt(d2);
  return tg_v2_make(a.x * inv, a.y * inv);
}

static inline float tg_fractf(float x) {
  float fl = (float)((int32_t)x - (x < (float)(int32_t)x ? 1 : 0));
  return x - fl;
}

static inline tg_vec2 tg_v2_fract(tg_vec2 a) {
  return tg_v2_make(tg_fractf(a.x), tg_fractf(a.y));
}

static inline float tg_clampf(float x, float lo, float hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}

/* Include auto-compiled WGSL -> Cell SPU C99 compute kernels! */
#include "tgpu_generated_kernels.h"

/* ---- SPU Local Store Buffers (total ~98 KiB, fits easily inside 256 KiB LS) ---- */
static TgpuSpuJob g_job __attribute__((aligned(128)));
static uint8_t g_in_buf[TGPU_SPU_MAX_BUF_BYTES] __attribute__((aligned(128)));
static uint8_t g_out_buf[16u * 1024u] __attribute__((aligned(128))); /* 16 KiB slice output */

static void dma_get_large(void *ls, uint64_t ea, uint32_t bytes) {
  uint32_t off = 0;
  while (off < bytes) {
    uint32_t chunk = bytes - off;
    if (chunk > 16384u) chunk = 16384u;
    chunk = (chunk + 15u) & ~15u;
    spu_dma_get((uint8_t *)ls + off, ea + off, chunk, 0, 0, 0);
    off += chunk;
  }
  spu_dma_wait_tag_status_all(1u << 0);
}

static void dma_put_large(const void *ls, uint64_t ea, uint32_t bytes) {
  uint32_t off = 0;
  while (off < bytes) {
    uint32_t chunk = bytes - off;
    if (chunk > 16384u) chunk = 16384u;
    chunk = (chunk + 15u) & ~15u;
    spu_dma_put((const uint8_t *)ls + off, ea + off, chunk, 1, 0, 0);
    off += chunk;
  }
  spu_dma_wait_tag_status_all(1u << 1);
}

static void run_boids_sim(const TgpuSpuJob *job) {
  const uint32_t total = job->elem_count;
  const uint32_t in_bytes = total * (uint32_t)sizeof(tg_TriangleData);
  if (in_bytes == 0 || in_bytes > TGPU_SPU_MAX_BUF_BYTES) return;

  /* Pull all boids into ultra-fast Local Store once */
  dma_get_large(g_in_buf, job->in_ea, in_bytes);

  const tg_Params *params = (const tg_Params *)job->uniforms;
  const tg_TriangleData *in_arr = (const tg_TriangleData *)g_in_buf;
  tg_TriangleData *out_slice = (tg_TriangleData *)g_out_buf;

  const uint32_t start = job->item_start;
  const uint32_t end = job->item_end;
  const uint32_t slice_n = end - start;
  if (slice_n == 0) return;

  /* Execute the auto-compiled WGSL compute kernel for our slice [start, end) */
  for (uint32_t i = start; i < end; i++) {
    tg_uvec3 gid = {i, 0u, 0u};
    /* Pass shifted pointer so nextPos[index] writes directly into out_slice[i - start] */
    tg_kernel_boids_sim_item(gid, params, in_arr, total, out_slice - start, total);
  }

  /* DMA slice back to main RAM / RSX shared buffer (16-byte aligned since sizeof(TriangleData)==16) */
  const uint32_t slice_bytes = slice_n * (uint32_t)sizeof(tg_TriangleData);
  const uint64_t dst_ea = job->out_ea + (uint64_t)start * sizeof(tg_TriangleData);
  dma_put_large(out_slice, dst_ea, slice_bytes);
}

static void run_gol_step(const TgpuSpuJob *job) {
  const uint32_t size = job->dim_x;
  const uint32_t total = size * size;
  const uint32_t in_bytes = total * (uint32_t)sizeof(uint32_t);
  if (total == 0 || in_bytes > TGPU_SPU_MAX_BUF_BYTES) return;

  dma_get_large(g_in_buf, job->in_ea, in_bytes);

  const tg_GolParams *params = (const tg_GolParams *)job->uniforms;
  const uint32_t *in_grid = (const uint32_t *)g_in_buf;
  uint32_t *out_slice = (uint32_t *)g_out_buf;

  /* Slice is partitioned by rows [row_start, row_end) */
  const uint32_t row_start = job->item_start;
  const uint32_t row_end = job->item_end;
  if (row_end <= row_start) return;

  const uint32_t base_idx = row_start * size;
  for (uint32_t y = row_start; y < row_end; y++) {
    for (uint32_t x = 0; x < size; x++) {
      tg_uvec3 gid = {x, y, 0u};
      tg_kernel_gol_step_item(gid, params, in_grid, total, out_slice - base_idx, total);
    }
  }

  const uint32_t slice_bytes = (row_end - row_start) * size * (uint32_t)sizeof(uint32_t);
  const uint64_t dst_ea = job->out_ea + (uint64_t)base_idx * sizeof(uint32_t);
  dma_put_large(out_slice, dst_ea, slice_bytes);
}

static void run_slime_diffuse(const TgpuSpuJob *job) {
  const uint32_t size = job->dim_x;
  const uint32_t total = size * size;
  const uint32_t in_bytes = total * (uint32_t)sizeof(uint32_t);
  if (total == 0 || in_bytes > TGPU_SPU_MAX_BUF_BYTES) return;

  dma_get_large(g_in_buf, job->in_ea, in_bytes);

  const tg_SlimeParams *params = (const tg_SlimeParams *)job->uniforms;
  const uint32_t *in_grid = (const uint32_t *)g_in_buf;
  uint32_t *out_slice = (uint32_t *)g_out_buf;

  const uint32_t row_start = job->item_start;
  const uint32_t row_end = job->item_end;
  if (row_end <= row_start) return;

  const uint32_t base_idx = row_start * size;
  for (uint32_t y = row_start; y < row_end; y++) {
    for (uint32_t x = 0; x < size; x++) {
      tg_uvec3 gid = {x, y, 0u};
      tg_kernel_slime_diffuse_item(gid, params, in_grid, total, out_slice - base_idx, total);
    }
  }

  const uint32_t slice_bytes = (row_end - row_start) * size * (uint32_t)sizeof(uint32_t);
  const uint64_t dst_ea = job->out_ea + (uint64_t)base_idx * sizeof(uint32_t);
  dma_put_large(out_slice, dst_ea, slice_bytes);
}

typedef struct {
  float x, y, angle, pad;
} SlimeAgent;

static float slime_sense(const uint32_t *grid, uint32_t size, float x, float y, float ang, float dist) {
  float sx = x + cosf(ang) * dist;
  float sy = y + sinf(ang) * dist;
  int32_t ix = (int32_t)sx;
  int32_t iy = (int32_t)sy;
  int32_t s = (int32_t)size;
  if (ix < 0) ix += s; else if (ix >= s) ix -= s;
  if (iy < 0) iy += s; else if (iy >= s) iy -= s;
  if (ix < 0 || ix >= s || iy < 0 || iy >= s) return 0.0f;
  return (float)grid[(uint32_t)iy * size + (uint32_t)ix];
}

static void run_slime_agents(const TgpuSpuJob *job) {
  const tg_SlimeParams *p = (const tg_SlimeParams *)job->uniforms;
  const uint32_t size = p->gridSize;
  const uint32_t grid_bytes = size * size * (uint32_t)sizeof(uint32_t);
  const uint32_t start = job->item_start;
  const uint32_t end = job->item_end;
  const uint32_t slice_n = end - start;
  if (slice_n == 0 || grid_bytes > TGPU_SPU_MAX_BUF_BYTES) return;
  if (slice_n * sizeof(SlimeAgent) > sizeof(g_out_buf)) return;

  /* Pull full pheromone trail map into SPU Local Store + our slice of agents */
  dma_get_large(g_in_buf, job->in_ea, grid_bytes);
  const uint32_t slice_bytes = slice_n * (uint32_t)sizeof(SlimeAgent);
  const uint64_t agent_ea = job->out_ea + (uint64_t)start * sizeof(SlimeAgent);
  dma_get_large(g_out_buf, agent_ea, slice_bytes);

  const uint32_t *grid = (const uint32_t *)g_in_buf;
  SlimeAgent *agents = (SlimeAgent *)g_out_buf;
  const float fsize = (float)size;

  for (uint32_t k = 0; k < slice_n; k++) {
    uint32_t idx = start + k;
    SlimeAgent a = agents[k];

    float w_fwd = slime_sense(grid, size, a.x, a.y, a.angle, p->sensorDist);
    float w_lft = slime_sense(grid, size, a.x, a.y, a.angle + p->sensorAngle, p->sensorDist);
    float w_rgt = slime_sense(grid, size, a.x, a.y, a.angle - p->sensorAngle, p->sensorDist);

    uint32_t h = (idx * 747796405u + p->seed * 2891336453u);
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    float rnd = (float)((h >> 8u) & 0xFFFFu) * (1.0f / 65535.0f);

    if (w_fwd > w_lft && w_fwd > w_rgt) {
      /* straight */
    } else if (w_fwd < w_lft && w_fwd < w_rgt) {
      a.angle += (rnd * 2.0f - 1.0f) * p->turnSpeed;
    } else if (w_rgt > w_lft) {
      a.angle -= p->turnSpeed;
    } else if (w_lft > w_rgt) {
      a.angle += p->turnSpeed;
    }

    a.x += cosf(a.angle) * p->moveSpeed;
    a.y += sinf(a.angle) * p->moveSpeed;

    if (a.x < 1.0f || a.x >= fsize - 1.0f || a.y < 1.0f || a.y >= fsize - 1.0f) {
      if (a.x < 1.0f) a.x = 1.0f; else if (a.x >= fsize - 1.0f) a.x = fsize - 2.0f;
      if (a.y < 1.0f) a.y = 1.0f; else if (a.y >= fsize - 1.0f) a.y = fsize - 2.0f;
      a.angle = rnd * 6.2831853f;
    }
    agents[k] = a;
  }

  dma_put_large(g_out_buf, agent_ea, slice_bytes);
}

int main(uint64_t job_ea, uint64_t arg1, uint64_t arg2, uint64_t arg3) {
  (void)arg1;
  (void)arg2;
  (void)arg3;

  uint32_t last_seq = 0u;
  for (;;) {
    spu_dma_get(&g_job, job_ea, sizeof(TgpuSpuJob), 0, 0, 0);
    spu_dma_wait_tag_status_all(1u << 0);

    if (g_job.seq == last_seq) {
      continue;
    }
    last_seq = g_job.seq;

    if (g_job.cmd == TGPU_SPU_CMD_EXIT) {
      g_job.done_seq = last_seq;
      spu_dma_put(&g_job, job_ea, sizeof(TgpuSpuJob), 0, 0, 0);
      spu_dma_wait_tag_status_all(1u << 0);
      break;
    }

    if (g_job.cmd == TGPU_SPU_CMD_RUN) {
      if (g_job.kernel_id == TGPU_KERNEL_BOIDS_SIM) {
        run_boids_sim(&g_job);
      } else if (g_job.kernel_id == TGPU_KERNEL_GOL_STEP) {
        run_gol_step(&g_job);
      } else if (g_job.kernel_id == TGPU_KERNEL_SLIME_DIFFUSE) {
        run_slime_diffuse(&g_job);
      } else if (g_job.kernel_id == TGPU_KERNEL_SLIME_AGENTS) {
        run_slime_agents(&g_job);
      }
    }

    g_job.done_seq = last_seq;
    spu_dma_put(&g_job, job_ea, sizeof(TgpuSpuJob), 0, 0, 0);
    spu_dma_wait_tag_status_all(1u << 0);
  }

  spu_thread_exit(0);
  return 0;
}
