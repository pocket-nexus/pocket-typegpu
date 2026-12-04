/* PlayStation 3 Cell 6xSPU Universal Compute Worker (compiled with spu-gcc -O3).
 * Executes auto-generated WGSL @compute kernels (workgroupVar + workgroupBarrier,
 * multi-buffer chunked 16 KiB DMA streaming, Cell MFC LL/SC hardware atomics)
 * inside generated/spu/tgpu_generated_kernels.h across all 6 hardware SPUs.
 */
#include "tgpu_spu_protocol.h"
#include <dma/spu_dma.h>
#include <math.h>
#include <spu_intrinsics.h>
#include <spu_mfcio.h>
#include <stdint.h>
#include <string.h>
#include <sys/spu_thread.h>

/* ---- Standard WGSL Vector & Scalar Math Runtime for Cell SPU ---- */
typedef struct { float x, y; } tg_vec2;
typedef struct { float x, y, z; } tg_vec3;
typedef struct { float x, y, z, w; } tg_vec4;
typedef struct { uint32_t x, y; } tg_uvec2;
typedef struct { uint32_t x, y, z; } tg_uvec3;
typedef struct { uint32_t x, y, z, w; } tg_uvec4;
typedef struct { int32_t x, y; } tg_ivec2;
typedef struct { int32_t x, y, z; } tg_ivec3;
typedef struct { int32_t x, y, z, w; } tg_ivec4;

typedef struct { uint32_t old_value; int exchanged; } tg_atomic_cas_u32;
typedef struct { int32_t old_value; int exchanged; } tg_atomic_cas_i32;

static inline float tg_fast_rsqrt(float x) {
  if (x <= 1e-12f) return 0.0f;
  vector float vx = spu_splats(x);
  vector float y = spu_rsqrte(vx);
  vector float half = spu_splats(0.5f);
  vector float three = spu_splats(3.0f);
  y = spu_mul(spu_mul(half, y), spu_nmsub(vx, spu_mul(y, y), three));
  return spu_extract(y, 0);
}

static inline float tg_fractf(float x) {
  float fl = floorf(x);
  return x - fl;
}

static inline float tg_clampf(float x, float lo, float hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}

static inline uint32_t tg_minu(uint32_t a, uint32_t b) { return a < b ? a : b; }
static inline uint32_t tg_maxu(uint32_t a, uint32_t b) { return a > b ? a : b; }
static inline uint32_t tg_clampu(uint32_t x, uint32_t lo, uint32_t hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}
static inline int32_t tg_mini(int32_t a, int32_t b) { return a < b ? a : b; }
static inline int32_t tg_maxi(int32_t a, int32_t b) { return a > b ? a : b; }
static inline int32_t tg_absi(int32_t x) { return x < 0 ? -x : x; }
static inline int32_t tg_clampi(int32_t x, int32_t lo, int32_t hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}
static inline float tg_smoothstepf(float e0, float e1, float x) {
  float d = e1 - e0;
  float t = tg_clampf(d != 0.0f ? (x - e0) / d : 0.0f, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}
static inline float tg_bitcast_u32_to_f32(uint32_t u) {
  float f = 0.0f;
  memcpy(&f, &u, sizeof f);
  return f;
}
static inline uint32_t tg_bitcast_f32_to_u32(float f) {
  uint32_t u = 0u;
  memcpy(&u, &f, sizeof u);
  return u;
}

/* vec2f */
static inline tg_vec2 tg_v2_make(float x, float y) { tg_vec2 v = {x, y}; return v; }
static inline tg_vec2 tg_v2_splat(float s) { tg_vec2 v = {s, s}; return v; }
static inline tg_vec2 tg_v2_add(tg_vec2 a, tg_vec2 b) { return tg_v2_make(a.x + b.x, a.y + b.y); }
static inline tg_vec2 tg_v2_sub(tg_vec2 a, tg_vec2 b) { return tg_v2_make(a.x - b.x, a.y - b.y); }
static inline tg_vec2 tg_v2_mul(tg_vec2 a, tg_vec2 b) { return tg_v2_make(a.x * b.x, a.y * b.y); }
static inline tg_vec2 tg_v2_div(tg_vec2 a, tg_vec2 b) { return tg_v2_make(a.x / b.x, a.y / b.y); }
static inline tg_vec2 tg_v2_neg(tg_vec2 a) { return tg_v2_make(-a.x, -a.y); }
static inline float tg_v2_dot(tg_vec2 a, tg_vec2 b) { return a.x * b.x + a.y * b.y; }
static inline float tg_v2_len(tg_vec2 a) {
  float d2 = a.x * a.x + a.y * a.y;
  return d2 <= 1e-12f ? 0.0f : d2 * tg_fast_rsqrt(d2);
}
static inline float tg_v2_dist(tg_vec2 a, tg_vec2 b) {
  float dx = a.x - b.x, dy = a.y - b.y;
  float d2 = dx * dx + dy * dy;
  return d2 <= 1e-12f ? 0.0f : d2 * tg_fast_rsqrt(d2);
}
static inline tg_vec2 tg_v2_norm(tg_vec2 a) {
  float inv = tg_fast_rsqrt(a.x * a.x + a.y * a.y);
  return tg_v2_make(a.x * inv, a.y * inv);
}
static inline tg_vec2 tg_v2_fract(tg_vec2 a) { return tg_v2_make(tg_fractf(a.x), tg_fractf(a.y)); }
static inline tg_vec2 tg_v2_floor(tg_vec2 a) { return tg_v2_make(floorf(a.x), floorf(a.y)); }
static inline tg_vec2 tg_v2_ceil(tg_vec2 a) { return tg_v2_make(ceilf(a.x), ceilf(a.y)); }
static inline tg_vec2 tg_v2_abs(tg_vec2 a) { return tg_v2_make(fabsf(a.x), fabsf(a.y)); }
static inline tg_vec2 tg_v2_min(tg_vec2 a, tg_vec2 b) { return tg_v2_make(fminf(a.x, b.x), fminf(a.y, b.y)); }
static inline tg_vec2 tg_v2_max(tg_vec2 a, tg_vec2 b) { return tg_v2_make(fmaxf(a.x, b.x), fmaxf(a.y, b.y)); }
static inline tg_vec2 tg_v2_clamp(tg_vec2 x, tg_vec2 lo, tg_vec2 hi) {
  return tg_v2_make(tg_clampf(x.x, lo.x, hi.x), tg_clampf(x.y, lo.y, hi.y));
}
static inline tg_vec2 tg_v2_mix(tg_vec2 a, tg_vec2 b, tg_vec2 t) {
  return tg_v2_make(a.x + (b.x - a.x) * t.x, a.y + (b.y - a.y) * t.y);
}
static inline tg_vec2 tg_v2_sin(tg_vec2 a) { return tg_v2_make(sinf(a.x), sinf(a.y)); }
static inline tg_vec2 tg_v2_cos(tg_vec2 a) { return tg_v2_make(cosf(a.x), cosf(a.y)); }

/* vec3f */
static inline tg_vec3 tg_v3_make(float x, float y, float z) { tg_vec3 v = {x, y, z}; return v; }
static inline tg_vec3 tg_v3_splat(float s) { tg_vec3 v = {s, s, s}; return v; }
static inline tg_vec3 tg_v3_add(tg_vec3 a, tg_vec3 b) { return tg_v3_make(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline tg_vec3 tg_v3_sub(tg_vec3 a, tg_vec3 b) { return tg_v3_make(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline tg_vec3 tg_v3_mul(tg_vec3 a, tg_vec3 b) { return tg_v3_make(a.x * b.x, a.y * b.y, a.z * b.z); }
static inline tg_vec3 tg_v3_div(tg_vec3 a, tg_vec3 b) { return tg_v3_make(a.x / b.x, a.y / b.y, a.z / b.z); }
static inline tg_vec3 tg_v3_neg(tg_vec3 a) { return tg_v3_make(-a.x, -a.y, -a.z); }
static inline float tg_v3_dot(tg_vec3 a, tg_vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline tg_vec3 tg_v3_cross(tg_vec3 a, tg_vec3 b) {
  return tg_v3_make(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static inline float tg_v3_len(tg_vec3 a) {
  float d2 = a.x * a.x + a.y * a.y + a.z * a.z;
  return d2 <= 1e-12f ? 0.0f : d2 * tg_fast_rsqrt(d2);
}
static inline float tg_v3_dist(tg_vec3 a, tg_vec3 b) {
  float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
  float d2 = dx * dx + dy * dy + dz * dz;
  return d2 <= 1e-12f ? 0.0f : d2 * tg_fast_rsqrt(d2);
}
static inline tg_vec3 tg_v3_norm(tg_vec3 a) {
  float inv = tg_fast_rsqrt(a.x * a.x + a.y * a.y + a.z * a.z);
  return tg_v3_make(a.x * inv, a.y * inv, a.z * inv);
}
static inline tg_vec3 tg_v3_fract(tg_vec3 a) { return tg_v3_make(tg_fractf(a.x), tg_fractf(a.y), tg_fractf(a.z)); }
static inline tg_vec3 tg_v3_floor(tg_vec3 a) { return tg_v3_make(floorf(a.x), floorf(a.y), floorf(a.z)); }
static inline tg_vec3 tg_v3_ceil(tg_vec3 a) { return tg_v3_make(ceilf(a.x), ceilf(a.y), ceilf(a.z)); }
static inline tg_vec3 tg_v3_abs(tg_vec3 a) { return tg_v3_make(fabsf(a.x), fabsf(a.y), fabsf(a.z)); }
static inline tg_vec3 tg_v3_min(tg_vec3 a, tg_vec3 b) { return tg_v3_make(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)); }
static inline tg_vec3 tg_v3_max(tg_vec3 a, tg_vec3 b) { return tg_v3_make(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)); }
static inline tg_vec3 tg_v3_clamp(tg_vec3 x, tg_vec3 lo, tg_vec3 hi) {
  return tg_v3_make(tg_clampf(x.x, lo.x, hi.x), tg_clampf(x.y, lo.y, hi.y), tg_clampf(x.z, lo.z, hi.z));
}
static inline tg_vec3 tg_v3_mix(tg_vec3 a, tg_vec3 b, tg_vec3 t) {
  return tg_v3_make(a.x + (b.x - a.x) * t.x, a.y + (b.y - a.y) * t.y, a.z + (b.z - a.z) * t.z);
}
static inline tg_vec3 tg_v3_sin(tg_vec3 a) { return tg_v3_make(sinf(a.x), sinf(a.y), sinf(a.z)); }
static inline tg_vec3 tg_v3_cos(tg_vec3 a) { return tg_v3_make(cosf(a.x), cosf(a.y), cosf(a.z)); }

/* vec4f */
static inline tg_vec4 tg_v4_make(float x, float y, float z, float w) { tg_vec4 v = {x, y, z, w}; return v; }
static inline tg_vec4 tg_v4_splat(float s) { tg_vec4 v = {s, s, s, s}; return v; }
static inline tg_vec4 tg_v4_add(tg_vec4 a, tg_vec4 b) { return tg_v4_make(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
static inline tg_vec4 tg_v4_sub(tg_vec4 a, tg_vec4 b) { return tg_v4_make(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
static inline tg_vec4 tg_v4_mul(tg_vec4 a, tg_vec4 b) { return tg_v4_make(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
static inline tg_vec4 tg_v4_div(tg_vec4 a, tg_vec4 b) { return tg_v4_make(a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w); }
static inline tg_vec4 tg_v4_neg(tg_vec4 a) { return tg_v4_make(-a.x, -a.y, -a.z, -a.w); }
static inline float tg_v4_dot(tg_vec4 a, tg_vec4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
static inline float tg_v4_len(tg_vec4 a) {
  float d2 = tg_v4_dot(a, a);
  return d2 <= 1e-12f ? 0.0f : d2 * tg_fast_rsqrt(d2);
}
static inline float tg_v4_dist(tg_vec4 a, tg_vec4 b) { return tg_v4_len(tg_v4_sub(a, b)); }
static inline tg_vec4 tg_v4_norm(tg_vec4 a) {
  float inv = tg_fast_rsqrt(tg_v4_dot(a, a));
  return tg_v4_make(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
}
static inline tg_vec4 tg_v4_fract(tg_vec4 a) { return tg_v4_make(tg_fractf(a.x), tg_fractf(a.y), tg_fractf(a.z), tg_fractf(a.w)); }
static inline tg_vec4 tg_v4_floor(tg_vec4 a) { return tg_v4_make(floorf(a.x), floorf(a.y), floorf(a.z), floorf(a.w)); }
static inline tg_vec4 tg_v4_ceil(tg_vec4 a) { return tg_v4_make(ceilf(a.x), ceilf(a.y), ceilf(a.z), ceilf(a.w)); }
static inline tg_vec4 tg_v4_abs(tg_vec4 a) { return tg_v4_make(fabsf(a.x), fabsf(a.y), fabsf(a.z), fabsf(a.w)); }
static inline tg_vec4 tg_v4_min(tg_vec4 a, tg_vec4 b) { return tg_v4_make(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z), fminf(a.w, b.w)); }
static inline tg_vec4 tg_v4_max(tg_vec4 a, tg_vec4 b) { return tg_v4_make(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w)); }
static inline tg_vec4 tg_v4_clamp(tg_vec4 x, tg_vec4 lo, tg_vec4 hi) {
  return tg_v4_make(tg_clampf(x.x, lo.x, hi.x), tg_clampf(x.y, lo.y, hi.y), tg_clampf(x.z, lo.z, hi.z), tg_clampf(x.w, lo.w, hi.w));
}
static inline tg_vec4 tg_v4_mix(tg_vec4 a, tg_vec4 b, tg_vec4 t) {
  return tg_v4_make(a.x + (b.x - a.x) * t.x, a.y + (b.y - a.y) * t.y, a.z + (b.z - a.z) * t.z, a.w + (b.w - a.w) * t.w);
}
static inline tg_vec4 tg_v4_sin(tg_vec4 a) { return tg_v4_make(sinf(a.x), sinf(a.y), sinf(a.z), sinf(a.w)); }
static inline tg_vec4 tg_v4_cos(tg_vec4 a) { return tg_v4_make(cosf(a.x), cosf(a.y), cosf(a.z), cosf(a.w)); }

/* integer vectors */
static inline tg_uvec2 tg_uv2_make(uint32_t x, uint32_t y) { tg_uvec2 v = {x, y}; return v; }
static inline tg_uvec2 tg_uv2_splat(uint32_t s) { tg_uvec2 v = {s, s}; return v; }
static inline tg_uvec2 tg_uv2_add(tg_uvec2 a, tg_uvec2 b) { return tg_uv2_make(a.x + b.x, a.y + b.y); }
static inline tg_uvec2 tg_uv2_sub(tg_uvec2 a, tg_uvec2 b) { return tg_uv2_make(a.x - b.x, a.y - b.y); }
static inline tg_uvec2 tg_uv2_mul(tg_uvec2 a, tg_uvec2 b) { return tg_uv2_make(a.x * b.x, a.y * b.y); }
static inline tg_uvec3 tg_uv3_make(uint32_t x, uint32_t y, uint32_t z) { tg_uvec3 v = {x, y, z}; return v; }
static inline tg_uvec3 tg_uv3_splat(uint32_t s) { tg_uvec3 v = {s, s, s}; return v; }
static inline tg_uvec3 tg_uv3_add(tg_uvec3 a, tg_uvec3 b) { return tg_uv3_make(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline tg_uvec3 tg_uv3_sub(tg_uvec3 a, tg_uvec3 b) { return tg_uv3_make(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline tg_uvec3 tg_uv3_mul(tg_uvec3 a, tg_uvec3 b) { return tg_uv3_make(a.x * b.x, a.y * b.y, a.z * b.z); }
static inline tg_ivec2 tg_iv2_make(int32_t x, int32_t y) { tg_ivec2 v = {x, y}; return v; }
static inline tg_ivec2 tg_iv2_splat(int32_t s) { tg_ivec2 v = {s, s}; return v; }
static inline tg_ivec2 tg_iv2_add(tg_ivec2 a, tg_ivec2 b) { return tg_iv2_make(a.x + b.x, a.y + b.y); }
static inline tg_ivec2 tg_iv2_sub(tg_ivec2 a, tg_ivec2 b) { return tg_iv2_make(a.x - b.x, a.y - b.y); }
static inline tg_ivec2 tg_iv2_mul(tg_ivec2 a, tg_ivec2 b) { return tg_iv2_make(a.x * b.x, a.y * b.y); }
static inline tg_ivec2 tg_iv2_neg(tg_ivec2 a) { return tg_iv2_make(-a.x, -a.y); }
static inline tg_ivec3 tg_iv3_make(int32_t x, int32_t y, int32_t z) { tg_ivec3 v = {x, y, z}; return v; }
static inline tg_ivec3 tg_iv3_splat(int32_t s) { tg_ivec3 v = {s, s, s}; return v; }
static inline tg_ivec3 tg_iv3_add(tg_ivec3 a, tg_ivec3 b) { return tg_iv3_make(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline tg_ivec3 tg_iv3_sub(tg_ivec3 a, tg_ivec3 b) { return tg_iv3_make(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline tg_ivec3 tg_iv3_mul(tg_ivec3 a, tg_ivec3 b) { return tg_iv3_make(a.x * b.x, a.y * b.y, a.z * b.z); }
static inline tg_ivec3 tg_iv3_neg(tg_ivec3 a) { return tg_iv3_make(-a.x, -a.y, -a.z); }

/* ---- SPU Local Store Memory Arena & Software DMA Cache (~114 KiB total BSS in 256 KiB LS) ---- */
#define TGPU_SPU_ARENA_BYTES      (96u * 1024u)
#define TGPU_SPU_CACHE_LINES      16u
#define TGPU_SPU_CACHE_LINE_SHIFT 10u /* 1 KiB line */
#define TGPU_SPU_CACHE_LINE_SIZE  (1u << TGPU_SPU_CACHE_LINE_SHIFT)
#define TGPU_SPU_CACHE_MASK       (TGPU_SPU_CACHE_LINE_SIZE - 1u)

static TgpuSpuJob g_job __attribute__((aligned(128)));
static uint8_t g_arena[TGPU_SPU_ARENA_BYTES] __attribute__((aligned(128)));
static uint8_t g_cache_data[TGPU_SPU_CACHE_LINES][TGPU_SPU_CACHE_LINE_SIZE] __attribute__((aligned(128)));
static uint32_t g_cache_tag[TGPU_SPU_CACHE_LINES];
static uint8_t g_cache_straddle[64] __attribute__((aligned(16)));
static uint32_t g_rd_ea[TGPU_SPU_MAX_BUFFERS];
static uint8_t g_atomic_line[128] __attribute__((aligned(128)));
static uint32_t g_spu_id = 0u;

static inline void tgpu_atomic_backoff(uint32_t *attempt) {
  uint32_t a = (*attempt)++;
  if (a > 6u) a = 6u;
  uint32_t spins = ((g_spu_id + 1u) * 13u) << a;
  for (volatile uint32_t k = 0u; k < spins; ++k) {
    __asm__ volatile("nop");
  }
}

/* ---- Generic Chunked 16 KiB Cell MFC DMA Streaming Helpers (buffers > 16 KiB & > 64 KiB) ---- */
static void tgpu_dma_get_chunked(void *ls, uint32_t ea, uint32_t bytes, uint32_t tag) {
  uint32_t off = 0u;
  uint32_t in_flight = 0u;
  uint64_t ea64 = (uint64_t)ea;
  while (off < bytes) {
    uint32_t chunk = bytes - off;
    if (chunk > 16384u) chunk = 16384u;
    chunk = (chunk + 15u) & ~15u;
    mfc_get((uint8_t *)ls + off, ea64 + (uint64_t)off, chunk, tag, 0, 0);
    off += chunk;
    in_flight++;
    if (in_flight >= 8u) {
      mfc_write_tag_mask(1u << tag);
      mfc_read_tag_status_all();
      in_flight = 0u;
    }
  }
  if (in_flight > 0u) {
    mfc_write_tag_mask(1u << tag);
    mfc_read_tag_status_all();
  }
}

static void tgpu_dma_put_chunked(const void *ls, uint32_t ea, uint32_t bytes, uint32_t tag) {
  uint32_t off = 0u;
  uint32_t in_flight = 0u;
  uint64_t ea64 = (uint64_t)ea;
  while (off < bytes) {
    uint32_t chunk = bytes - off;
    if (chunk > 16384u) chunk = 16384u;
    chunk = (chunk + 15u) & ~15u;
    mfc_put((void *)(uintptr_t)((const uint8_t *)ls + off), ea64 + (uint64_t)off, chunk, tag, 0, 0);
    off += chunk;
    in_flight++;
    if (in_flight >= 8u) {
      mfc_write_tag_mask(1u << tag);
      mfc_read_tag_status_all();
      in_flight = 0u;
    }
  }
  if (in_flight > 0u) {
    mfc_write_tag_mask(1u << tag);
    mfc_read_tag_status_all();
  }
}

/* ---- Direct-Mapped 1 KiB Out-of-Core DMA Read Cache (for read buffers > 112 KiB) ---- */
static inline void tgpu_cache_reset(void) {
  for (uint32_t i = 0u; i < TGPU_SPU_CACHE_LINES; i++) g_cache_tag[i] = 0xFFFFFFFFu;
}

static const uint8_t *tgpu_cache_load_line(uint32_t line_addr) {
  uint32_t slot = (line_addr >> TGPU_SPU_CACHE_LINE_SHIFT) & (TGPU_SPU_CACHE_LINES - 1u);
  if (__builtin_expect(g_cache_tag[slot] != line_addr, 0)) {
    mfc_get(g_cache_data[slot], (uint64_t)line_addr, TGPU_SPU_CACHE_LINE_SIZE, 2u, 0, 0);
    mfc_write_tag_mask(1u << 2u);
    mfc_read_tag_status_all();
    g_cache_tag[slot] = line_addr;
  }
  return g_cache_data[slot];
}

static inline const void *tgpu_cache_fetch(uint32_t base_ea, uint32_t byte_off, uint32_t elem_sz) {
  uint32_t addr = base_ea + byte_off;
  uint32_t line_addr = addr & ~TGPU_SPU_CACHE_MASK;
  uint32_t line_off = addr & TGPU_SPU_CACHE_MASK;
  const uint8_t *line0 = tgpu_cache_load_line(line_addr);
  if (__builtin_expect(line_off + elem_sz <= TGPU_SPU_CACHE_LINE_SIZE, 1)) {
    return line0 + line_off;
  }
  uint32_t first = TGPU_SPU_CACHE_LINE_SIZE - line_off;
  memcpy(g_cache_straddle, line0 + line_off, first);
  const uint8_t *line1 = tgpu_cache_load_line(line_addr + TGPU_SPU_CACHE_LINE_SIZE);
  memcpy(g_cache_straddle + first, line1, elem_sz - first);
  return g_cache_straddle;
}

/* ---- Real Cell SPU MFC Hardware LL/SC Atomic Operations (128-byte Lock-Line Reservations) ---- */
/* Marked noinline to keep SPU Local Store .text compact; MFC DMA latency dominates call overhead. */
#define TGPU_SPU_ATOMIC_FN static __attribute__((noinline, unused))

TGPU_SPU_ATOMIC_FN uint32_t tgpu_spu_atomic_load_u32(uint64_t ea) {
  uint64_t line_ea = ea & ~127ull;
  uint32_t idx = (uint32_t)((ea & 127ull) >> 2u);
  volatile uint32_t *words = (volatile uint32_t *)g_atomic_line;
  mfc_getllar(g_atomic_line, line_ea, 0, 0);
  (void)mfc_read_atomic_status();
  __asm__ volatile("" ::: "memory");
  return words[idx];
}

TGPU_SPU_ATOMIC_FN void tgpu_spu_atomic_store_u32(uint64_t ea, uint32_t val) {
  uint64_t line_ea = ea & ~127ull;
  uint32_t idx = (uint32_t)((ea & 127ull) >> 2u);
  volatile uint32_t *words = (volatile uint32_t *)g_atomic_line;
  uint32_t attempt = 0u;
  for (;;) {
    mfc_getllar(g_atomic_line, line_ea, 0, 0);
    (void)mfc_read_atomic_status();
    __asm__ volatile("" ::: "memory");
    if (words[idx] == val) return;
    words[idx] = val;
    spu_dsync();
    mfc_putllc(g_atomic_line, line_ea, 0, 0);
    if ((mfc_read_atomic_status() & MFC_PUTLLC_STATUS) == 0u) return;
    tgpu_atomic_backoff(&attempt);
  }
}

TGPU_SPU_ATOMIC_FN uint32_t tgpu_spu_atomic_add_u32(uint64_t ea, uint32_t val) {
  uint64_t line_ea = ea & ~127ull;
  uint32_t idx = (uint32_t)((ea & 127ull) >> 2u);
  volatile uint32_t *words = (volatile uint32_t *)g_atomic_line;
  uint32_t old_val;
  uint32_t attempt = 0u;
  for (;;) {
    mfc_getllar(g_atomic_line, line_ea, 0, 0);
    (void)mfc_read_atomic_status();
    __asm__ volatile("" ::: "memory");
    old_val = words[idx];
    if (val == 0u) return old_val;
    words[idx] = old_val + val;
    spu_dsync();
    mfc_putllc(g_atomic_line, line_ea, 0, 0);
    if ((mfc_read_atomic_status() & MFC_PUTLLC_STATUS) == 0u) return old_val;
    tgpu_atomic_backoff(&attempt);
  }
}

TGPU_SPU_ATOMIC_FN uint32_t tgpu_spu_atomic_sub_u32(uint64_t ea, uint32_t val) {
  uint64_t line_ea = ea & ~127ull;
  uint32_t idx = (uint32_t)((ea & 127ull) >> 2u);
  volatile uint32_t *words = (volatile uint32_t *)g_atomic_line;
  uint32_t old_val;
  uint32_t attempt = 0u;
  for (;;) {
    mfc_getllar(g_atomic_line, line_ea, 0, 0);
    (void)mfc_read_atomic_status();
    __asm__ volatile("" ::: "memory");
    old_val = words[idx];
    if (val == 0u) return old_val;
    words[idx] = old_val - val;
    spu_dsync();
    mfc_putllc(g_atomic_line, line_ea, 0, 0);
    if ((mfc_read_atomic_status() & MFC_PUTLLC_STATUS) == 0u) return old_val;
    tgpu_atomic_backoff(&attempt);
  }
}

TGPU_SPU_ATOMIC_FN uint32_t tgpu_spu_atomic_max_u32(uint64_t ea, uint32_t val) {
  uint64_t line_ea = ea & ~127ull;
  uint32_t idx = (uint32_t)((ea & 127ull) >> 2u);
  volatile uint32_t *words = (volatile uint32_t *)g_atomic_line;
  uint32_t old_val;
  uint32_t attempt = 0u;
  for (;;) {
    mfc_getllar(g_atomic_line, line_ea, 0, 0);
    (void)mfc_read_atomic_status();
    __asm__ volatile("" ::: "memory");
    old_val = words[idx];
    if (val <= old_val) return old_val;
    words[idx] = val;
    spu_dsync();
    mfc_putllc(g_atomic_line, line_ea, 0, 0);
    if ((mfc_read_atomic_status() & MFC_PUTLLC_STATUS) == 0u) return old_val;
    tgpu_atomic_backoff(&attempt);
  }
}

TGPU_SPU_ATOMIC_FN uint32_t tgpu_spu_atomic_min_u32(uint64_t ea, uint32_t val) {
  uint64_t line_ea = ea & ~127ull;
  uint32_t idx = (uint32_t)((ea & 127ull) >> 2u);
  volatile uint32_t *words = (volatile uint32_t *)g_atomic_line;
  uint32_t old_val;
  uint32_t attempt = 0u;
  for (;;) {
    mfc_getllar(g_atomic_line, line_ea, 0, 0);
    (void)mfc_read_atomic_status();
    __asm__ volatile("" ::: "memory");
    old_val = words[idx];
    if (val >= old_val) return old_val;
    words[idx] = val;
    spu_dsync();
    mfc_putllc(g_atomic_line, line_ea, 0, 0);
    if ((mfc_read_atomic_status() & MFC_PUTLLC_STATUS) == 0u) return old_val;
    tgpu_atomic_backoff(&attempt);
  }
}

TGPU_SPU_ATOMIC_FN uint32_t tgpu_spu_atomic_and_u32(uint64_t ea, uint32_t val) {
  uint64_t line_ea = ea & ~127ull;
  uint32_t idx = (uint32_t)((ea & 127ull) >> 2u);
  volatile uint32_t *words = (volatile uint32_t *)g_atomic_line;
  uint32_t old_val;
  uint32_t attempt = 0u;
  for (;;) {
    mfc_getllar(g_atomic_line, line_ea, 0, 0);
    (void)mfc_read_atomic_status();
    __asm__ volatile("" ::: "memory");
    old_val = words[idx];
    uint32_t next_val = old_val & val;
    if (next_val == old_val) return old_val;
    words[idx] = next_val;
    spu_dsync();
    mfc_putllc(g_atomic_line, line_ea, 0, 0);
    if ((mfc_read_atomic_status() & MFC_PUTLLC_STATUS) == 0u) return old_val;
    tgpu_atomic_backoff(&attempt);
  }
}

TGPU_SPU_ATOMIC_FN uint32_t tgpu_spu_atomic_or_u32(uint64_t ea, uint32_t val) {
  uint64_t line_ea = ea & ~127ull;
  uint32_t idx = (uint32_t)((ea & 127ull) >> 2u);
  volatile uint32_t *words = (volatile uint32_t *)g_atomic_line;
  uint32_t old_val;
  uint32_t attempt = 0u;
  for (;;) {
    mfc_getllar(g_atomic_line, line_ea, 0, 0);
    (void)mfc_read_atomic_status();
    __asm__ volatile("" ::: "memory");
    old_val = words[idx];
    uint32_t next_val = old_val | val;
    if (next_val == old_val) return old_val;
    words[idx] = next_val;
    spu_dsync();
    mfc_putllc(g_atomic_line, line_ea, 0, 0);
    if ((mfc_read_atomic_status() & MFC_PUTLLC_STATUS) == 0u) return old_val;
    tgpu_atomic_backoff(&attempt);
  }
}

TGPU_SPU_ATOMIC_FN uint32_t tgpu_spu_atomic_xor_u32(uint64_t ea, uint32_t val) {
  uint64_t line_ea = ea & ~127ull;
  uint32_t idx = (uint32_t)((ea & 127ull) >> 2u);
  volatile uint32_t *words = (volatile uint32_t *)g_atomic_line;
  uint32_t old_val;
  uint32_t attempt = 0u;
  for (;;) {
    mfc_getllar(g_atomic_line, line_ea, 0, 0);
    (void)mfc_read_atomic_status();
    __asm__ volatile("" ::: "memory");
    old_val = words[idx];
    if (val == 0u) return old_val;
    words[idx] = old_val ^ val;
    spu_dsync();
    mfc_putllc(g_atomic_line, line_ea, 0, 0);
    if ((mfc_read_atomic_status() & MFC_PUTLLC_STATUS) == 0u) return old_val;
    tgpu_atomic_backoff(&attempt);
  }
}

TGPU_SPU_ATOMIC_FN uint32_t tgpu_spu_atomic_xchg_u32(uint64_t ea, uint32_t val) {
  uint64_t line_ea = ea & ~127ull;
  uint32_t idx = (uint32_t)((ea & 127ull) >> 2u);
  volatile uint32_t *words = (volatile uint32_t *)g_atomic_line;
  uint32_t old_val;
  uint32_t attempt = 0u;
  for (;;) {
    mfc_getllar(g_atomic_line, line_ea, 0, 0);
    (void)mfc_read_atomic_status();
    __asm__ volatile("" ::: "memory");
    old_val = words[idx];
    if (old_val == val) return old_val;
    words[idx] = val;
    spu_dsync();
    mfc_putllc(g_atomic_line, line_ea, 0, 0);
    if ((mfc_read_atomic_status() & MFC_PUTLLC_STATUS) == 0u) return old_val;
    tgpu_atomic_backoff(&attempt);
  }
}

TGPU_SPU_ATOMIC_FN tg_atomic_cas_u32 tgpu_spu_atomic_cas_u32(uint64_t ea, uint32_t cmp, uint32_t val) {
  uint64_t line_ea = ea & ~127ull;
  uint32_t idx = (uint32_t)((ea & 127ull) >> 2u);
  volatile uint32_t *words = (volatile uint32_t *)g_atomic_line;
  tg_atomic_cas_u32 res = {0u, 0};
  uint32_t attempt = 0u;
  for (;;) {
    mfc_getllar(g_atomic_line, line_ea, 0, 0);
    (void)mfc_read_atomic_status();
    __asm__ volatile("" ::: "memory");
    uint32_t old_val = words[idx];
    res.old_value = old_val;
    if (old_val != cmp) {
      res.exchanged = 0;
      return res;
    }
    words[idx] = val;
    spu_dsync();
    mfc_putllc(g_atomic_line, line_ea, 0, 0);
    if ((mfc_read_atomic_status() & MFC_PUTLLC_STATUS) == 0u) {
      res.exchanged = 1;
      return res;
    }
    tgpu_atomic_backoff(&attempt);
  }
}

/* Signed i32 MFC LL/SC atomic helpers */
static inline int32_t tgpu_spu_atomic_load_i32(uint64_t ea) {
  return (int32_t)tgpu_spu_atomic_load_u32(ea);
}
static inline void tgpu_spu_atomic_store_i32(uint64_t ea, int32_t val) {
  tgpu_spu_atomic_store_u32(ea, (uint32_t)val);
}
static inline int32_t tgpu_spu_atomic_add_i32(uint64_t ea, int32_t val) {
  return (int32_t)tgpu_spu_atomic_add_u32(ea, (uint32_t)val);
}
static inline int32_t tgpu_spu_atomic_sub_i32(uint64_t ea, int32_t val) {
  return (int32_t)tgpu_spu_atomic_sub_u32(ea, (uint32_t)val);
}
TGPU_SPU_ATOMIC_FN int32_t tgpu_spu_atomic_max_i32(uint64_t ea, int32_t val) {
  uint64_t line_ea = ea & ~127ull;
  uint32_t idx = (uint32_t)((ea & 127ull) >> 2u);
  volatile int32_t *words = (volatile int32_t *)g_atomic_line;
  int32_t old_val;
  uint32_t attempt = 0u;
  for (;;) {
    mfc_getllar(g_atomic_line, line_ea, 0, 0);
    (void)mfc_read_atomic_status();
    __asm__ volatile("" ::: "memory");
    old_val = words[idx];
    if (val <= old_val) return old_val;
    words[idx] = val;
    spu_dsync();
    mfc_putllc(g_atomic_line, line_ea, 0, 0);
    if ((mfc_read_atomic_status() & MFC_PUTLLC_STATUS) == 0u) return old_val;
    tgpu_atomic_backoff(&attempt);
  }
}
TGPU_SPU_ATOMIC_FN int32_t tgpu_spu_atomic_min_i32(uint64_t ea, int32_t val) {
  uint64_t line_ea = ea & ~127ull;
  uint32_t idx = (uint32_t)((ea & 127ull) >> 2u);
  volatile int32_t *words = (volatile int32_t *)g_atomic_line;
  int32_t old_val;
  uint32_t attempt = 0u;
  for (;;) {
    mfc_getllar(g_atomic_line, line_ea, 0, 0);
    (void)mfc_read_atomic_status();
    __asm__ volatile("" ::: "memory");
    old_val = words[idx];
    if (val >= old_val) return old_val;
    words[idx] = val;
    spu_dsync();
    mfc_putllc(g_atomic_line, line_ea, 0, 0);
    if ((mfc_read_atomic_status() & MFC_PUTLLC_STATUS) == 0u) return old_val;
    tgpu_atomic_backoff(&attempt);
  }
}
static inline tg_atomic_cas_i32 tgpu_spu_atomic_cas_i32(uint64_t ea, int32_t cmp, int32_t val) {
  tg_atomic_cas_u32 r = tgpu_spu_atomic_cas_u32(ea, (uint32_t)cmp, (uint32_t)val);
  tg_atomic_cas_i32 out = {(int32_t)r.old_value, r.exchanged};
  return out;
}

/* Local Store workgroup atomic helpers (single-threaded per workgroup phase on SPU) */
static inline uint32_t tgpu_ls_atomic_load_u32(const uint32_t *p) { return *p; }
static inline void tgpu_ls_atomic_store_u32(uint32_t *p, uint32_t v) { *p = v; }
static inline uint32_t tgpu_ls_atomic_add_u32(uint32_t *p, uint32_t v) { uint32_t o = *p; *p = o + v; return o; }
static inline uint32_t tgpu_ls_atomic_sub_u32(uint32_t *p, uint32_t v) { uint32_t o = *p; *p = o - v; return o; }
static inline uint32_t tgpu_ls_atomic_max_u32(uint32_t *p, uint32_t v) { uint32_t o = *p; if (v > o) *p = v; return o; }
static inline uint32_t tgpu_ls_atomic_min_u32(uint32_t *p, uint32_t v) { uint32_t o = *p; if (v < o) *p = v; return o; }
static inline tg_atomic_cas_u32 tgpu_ls_atomic_cas_u32(uint32_t *p, uint32_t cmp, uint32_t v) {
  uint32_t o = *p;
  if (o == cmp) { *p = v; return (tg_atomic_cas_u32){o, 1}; }
  return (tg_atomic_cas_u32){o, 0};
}
static inline int32_t tgpu_ls_atomic_load_i32(const int32_t *p) { return *p; }
static inline void tgpu_ls_atomic_store_i32(int32_t *p, int32_t v) { *p = v; }
static inline int32_t tgpu_ls_atomic_add_i32(int32_t *p, int32_t v) { int32_t o = *p; *p = o + v; return o; }
static inline int32_t tgpu_ls_atomic_sub_i32(int32_t *p, int32_t v) { int32_t o = *p; *p = o - v; return o; }
static inline int32_t tgpu_ls_atomic_max_i32(int32_t *p, int32_t v) { int32_t o = *p; if (v > o) *p = v; return o; }
static inline int32_t tgpu_ls_atomic_min_i32(int32_t *p, int32_t v) { int32_t o = *p; if (v < o) *p = v; return o; }
static inline tg_atomic_cas_i32 tgpu_ls_atomic_cas_i32(int32_t *p, int32_t cmp, int32_t v) {
  int32_t o = *p;
  if (o == cmp) { *p = v; return (tg_atomic_cas_i32){o, 1}; }
  return (tg_atomic_cas_i32){o, 0};
}

/* Include ALL auto-compiled WGSL -> Cell SPU C99 compute kernels + generic dispatcher! */
#include "tgpu_generated_kernels.h"

/* ---- Legacy 2-Buffer Runners (preserved for zero regression on boids/gol/slime) ---- */
static void run_boids_sim(const TgpuSpuJob *job) {
  const uint32_t total = job->elem_count;
  const uint32_t in_bytes = total * (uint32_t)sizeof(tg_TriangleData);
  if (in_bytes == 0u || in_bytes > TGPU_SPU_MAX_BUF_BYTES) return;

  uint8_t *in_ls = &g_arena[0];
  uint8_t *out_ls = &g_arena[TGPU_SPU_MAX_BUF_BYTES];
  tgpu_dma_get_chunked(in_ls, (uint32_t)job->in_ea, in_bytes, 0u);

  const tg_Params *params = (const tg_Params *)job->params;
  const tg_TriangleData *in_arr = (const tg_TriangleData *)in_ls;
  tg_TriangleData *out_slice = (tg_TriangleData *)out_ls;

  const uint32_t start = job->item_start;
  const uint32_t end = job->item_end;
  const uint32_t slice_n = end - start;
  if (slice_n == 0u) return;

  for (uint32_t i = start; i < end; i++) {
    tg_uvec3 gid = {i, 0u, 0u};
    tg_kernel_boids_sim_item(gid, params, in_arr, total, out_slice - start, total);
  }

  const uint32_t slice_bytes = slice_n * (uint32_t)sizeof(tg_TriangleData);
  const uint32_t dst_ea = (uint32_t)job->out_ea + start * (uint32_t)sizeof(tg_TriangleData);
  tgpu_dma_put_chunked(out_slice, dst_ea, slice_bytes, 1u);
}

static void run_gol_step(const TgpuSpuJob *job) {
  const uint32_t size = job->dim_x;
  const uint32_t total = size * size;
  const uint32_t in_bytes = total * (uint32_t)sizeof(uint32_t);
  if (total == 0u || in_bytes > TGPU_SPU_MAX_BUF_BYTES) return;

  uint8_t *in_ls = &g_arena[0];
  uint8_t *out_ls = &g_arena[TGPU_SPU_MAX_BUF_BYTES];
  tgpu_dma_get_chunked(in_ls, (uint32_t)job->in_ea, in_bytes, 0u);

  const tg_GolParams *params = (const tg_GolParams *)job->params;
  const uint32_t *in_grid = (const uint32_t *)in_ls;
  uint32_t *out_slice = (uint32_t *)out_ls;

  const uint32_t row_start = job->item_start;
  const uint32_t row_end = job->item_end;
  if (row_end <= row_start) return;

  const uint32_t base_idx = row_start * size;
  for (uint32_t y = row_start; y < row_end; y++) {
    for (uint32_t x = 0u; x < size; x++) {
      tg_uvec3 gid = {x, y, 0u};
      tg_kernel_gol_step_item(gid, params, in_grid, total, out_slice - base_idx, total);
    }
  }

  const uint32_t slice_bytes = (row_end - row_start) * size * (uint32_t)sizeof(uint32_t);
  const uint32_t dst_ea = (uint32_t)job->out_ea + base_idx * (uint32_t)sizeof(uint32_t);
  tgpu_dma_put_chunked(out_slice, dst_ea, slice_bytes, 1u);
}

static void run_slime_diffuse(const TgpuSpuJob *job) {
  const uint32_t size = job->dim_x;
  const uint32_t total = size * size;
  const uint32_t in_bytes = total * (uint32_t)sizeof(uint32_t);
  if (total == 0u || in_bytes > TGPU_SPU_MAX_BUF_BYTES) return;

  uint8_t *in_ls = &g_arena[0];
  uint8_t *out_ls = &g_arena[TGPU_SPU_MAX_BUF_BYTES];
  tgpu_dma_get_chunked(in_ls, (uint32_t)job->in_ea, in_bytes, 0u);

  const tg_SlimeParams *params = (const tg_SlimeParams *)job->params;
  const uint32_t *in_grid = (const uint32_t *)in_ls;
  uint32_t *out_slice = (uint32_t *)out_ls;

  const uint32_t row_start = job->item_start;
  const uint32_t row_end = job->item_end;
  if (row_end <= row_start) return;

  const uint32_t base_idx = row_start * size;
  for (uint32_t y = row_start; y < row_end; y++) {
    for (uint32_t x = 0u; x < size; x++) {
      tg_uvec3 gid = {x, y, 0u};
      tg_kernel_slime_diffuse_item(gid, params, in_grid, total, out_slice - base_idx, total);
    }
  }

  const uint32_t slice_bytes = (row_end - row_start) * size * (uint32_t)sizeof(uint32_t);
  const uint32_t dst_ea = (uint32_t)job->out_ea + base_idx * (uint32_t)sizeof(uint32_t);
  tgpu_dma_put_chunked(out_slice, dst_ea, slice_bytes, 1u);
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
  const tg_SlimeParams *p = (const tg_SlimeParams *)job->params;
  const uint32_t size = p->gridSize;
  const uint32_t grid_bytes = size * size * (uint32_t)sizeof(uint32_t);
  const uint32_t start = job->item_start;
  const uint32_t end = job->item_end;
  const uint32_t slice_n = end - start;
  if (slice_n == 0u || grid_bytes > TGPU_SPU_MAX_BUF_BYTES) return;
  const uint32_t slice_bytes = slice_n * (uint32_t)sizeof(SlimeAgent);
  if (slice_bytes > TGPU_SPU_MAX_BUF_BYTES) return;

  uint8_t *in_ls = &g_arena[0];
  uint8_t *out_ls = &g_arena[TGPU_SPU_MAX_BUF_BYTES];
  tgpu_dma_get_chunked(in_ls, (uint32_t)job->in_ea, grid_bytes, 0u);
  const uint32_t agent_ea = (uint32_t)job->out_ea + start * (uint32_t)sizeof(SlimeAgent);
  tgpu_dma_get_chunked(out_ls, agent_ea, slice_bytes, 0u);

  const uint32_t *grid = (const uint32_t *)in_ls;
  SlimeAgent *agents = (SlimeAgent *)out_ls;
  const float fsize = (float)size;

  for (uint32_t k = 0u; k < slice_n; k++) {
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

  tgpu_dma_put_chunked(out_ls, agent_ea, slice_bytes, 1u);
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

    if (g_job.cmd == TGPU_SPU_CMD_DISPATCH_GENERIC) {
      g_spu_id = g_job.spu_id;
      tgpu_spu_dispatch_generated(&g_job);
    } else if (g_job.cmd == TGPU_SPU_CMD_RUN) {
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
