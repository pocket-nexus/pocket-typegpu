/* PlayStation 3 RSX Programmable TypeGPU Execution Engine. */
#pragma once
#include "rsx_driver.h"
#include <rsx/rsx.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct tgpu_rsx tgpu_rsx;

#define TGPU_MAX_PIPELINES    32u
#define TGPU_MAX_BUFFERS      32u
#define TGPU_MAX_TEXTURES     16u
#define TGPU_MAX_CONST_SLOTS  16u
#define TGPU_MAX_DRAW_CMDS    32u

enum {
  TGPU_SCALE_1080P = 0, /* Native 1920x1080 (direct to TV backbuffer) */
  TGPU_SCALE_720P  = 1, /* 1280x720 offscreen RTT -> hardware bilinear upscale */
  TGPU_SCALE_540P  = 2, /*  960x540 offscreen RTT -> hardware bilinear upscale */
  TGPU_SCALE_360P  = 3, /*  640x360 offscreen RTT -> hardware bilinear upscale */
};

typedef struct {
  uint32_t draw_calls;
  uint32_t triangles;
  uint32_t render_w;
  uint32_t render_h;
  uint32_t tv_w;
  uint32_t tv_h;
  uint32_t vram_bytes;
  float gpu_ms;
  uint32_t pipelines;
  uint32_t buffers;
  uint32_t textures;
} TgpuRsxStats;

tgpu_rsx *tgpu_rsx_create(const void *blit_vp, size_t blit_vp_size,
                          const void *blit_fp, size_t blit_fp_size);
void tgpu_rsx_reset(tgpu_rsx *eng);
void tgpu_rsx_destroy(tgpu_rsx *eng);

/* Dynamically load compiled NV40 .vpo + .fpo microcode into RSX VRAM. Returns 1-based id or 0. */
uint32_t tgpu_rsx_create_pipeline(tgpu_rsx *eng,
                                  const void *vpo_data, size_t vpo_size,
                                  const void *fpo_data, size_t fpo_size);

/* Storage / Vertex buffer (128-byte aligned main RAM, zero-copy DMA for Cell 6xSPU). */
uint32_t tgpu_rsx_create_buffer(tgpu_rsx *eng, uint32_t byte_size);
void *tgpu_rsx_buffer_ptr(tgpu_rsx *eng, uint32_t buf_id, uint32_t *out_size);
bool tgpu_rsx_write_buffer(tgpu_rsx *eng, uint32_t buf_id, uint32_t offset,
                           const void *data, uint32_t len);

/* 2D RGBA8 Linear texture in RSX VRAM. Returns 1-based id or 0. */
uint32_t tgpu_rsx_create_texture(tgpu_rsx *eng, uint32_t width, uint32_t height,
                                 bool linear, bool repeat);
bool tgpu_rsx_upload_texture_rgba(tgpu_rsx *eng, uint32_t tex_id,
                                  const uint8_t *rgba, uint32_t len);
/* Fast native pack: converts u32 grid buffer (0..255 cell state) directly into RSX texture VRAM. */
bool tgpu_rsx_sync_u32_grid_to_texture(tgpu_rsx *eng, uint32_t tex_id, uint32_t buf_id,
                                       uint32_t width, uint32_t height);

/* Frame recording (invoked from JS TypeGPU runtime). */
void tgpu_rsx_set_render_scale(tgpu_rsx *eng, uint32_t scale_mode);
void tgpu_rsx_begin_frame(tgpu_rsx *eng, float clear_r, float clear_g, float clear_b, float clear_a);

/* Record a TypeGPU render pass draw command.
 * - If inst_buf_id == 0: draws `vertex_count` vertices using built-in vertex_index stream (v[0].x = vid).
 * - If inst_buf_id != 0: expands `instance_count` boid/instanced triangles from vert_buf_id (vec2f * vertex_count)
 *   + inst_buf_id (vec2f center + vec2f velocity per instance) into RSX VRAM and draws via compiled VP/FP.
 */
void tgpu_rsx_draw(tgpu_rsx *eng,
                   uint32_t pipe_id,
                   uint32_t vertex_count,
                   uint32_t instance_count,
                   uint32_t vert_buf_id,
                   uint32_t inst_buf_id,
                   uint32_t tex0_id,
                   const float *vp_consts, uint32_t vp_const_count,
                   const float *fp_consts, uint32_t fp_const_count);

void tgpu_rsx_end_frame(tgpu_rsx *eng);

/* Scene callback compatible with pocket_rsx_renderer_set_scene_callback. */
bool tgpu_rsx_execute_pass(void *ctx, gcmContextData *gcm,
                           const pocket_rsx_surface_info *surface);

void tgpu_rsx_get_stats(const tgpu_rsx *eng, TgpuRsxStats *out);
