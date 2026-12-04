/* PlayStation 3 RSX Programmable TypeGPU Execution Engine (M2.2 Full 3D + RTT + CubeMap). */
#pragma once
#include "rsx_driver.h"
#include <rsx/rsx.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct tgpu_rsx tgpu_rsx;

#define TGPU_MAX_PIPELINES      128u
#define TGPU_MAX_BUFFERS        128u
#define TGPU_MAX_VBUFS          64u
#define TGPU_MAX_IBUFS          64u
#define TGPU_MAX_TEXTURES       64u
#define TGPU_MAX_USER_RTTS      16u
#define TGPU_MAX_CUBE_RTTS      4u
#define TGPU_MAX_CONST_SLOTS    40u
#define TGPU_MAX_CMDS           256u
#define TGPU_MAX_VERTEX_ATTRIBS 8u
#define TGPU_MAX_TEX_UNITS      4u

enum {
  TGPU_SCALE_1080P = 0, /* Native 1920x1080 (direct to TV backbuffer) */
  TGPU_SCALE_720P  = 1, /* 1280x720 offscreen RTT -> hardware bilinear upscale */
  TGPU_SCALE_540P  = 2, /*  960x540 offscreen RTT -> hardware bilinear upscale */
  TGPU_SCALE_360P  = 3, /*  640x360 offscreen RTT -> hardware bilinear upscale */
};

enum {
  TGPU_CMP_LESS     = 0,
  TGPU_CMP_LEQUAL   = 1,
  TGPU_CMP_GREATER  = 2,
  TGPU_CMP_GEQUAL   = 3,
  TGPU_CMP_EQUAL    = 4,
  TGPU_CMP_NOTEQUAL = 5,
  TGPU_CMP_ALWAYS   = 6,
  TGPU_CMP_NEVER    = 7,
};

enum {
  TGPU_STENCIL_KEEP    = 0,
  TGPU_STENCIL_ZERO    = 1,
  TGPU_STENCIL_REPLACE = 2,
  TGPU_STENCIL_INCR    = 3,
  TGPU_STENCIL_DECR    = 4,
  TGPU_STENCIL_INVERT  = 5,
};

enum {
  TGPU_BLEND_NONE     = 0,
  TGPU_BLEND_ALPHA    = 1,
  TGPU_BLEND_ADDITIVE = 2,
};

enum {
  TGPU_CULL_NONE  = 0,
  TGPU_CULL_BACK  = 1,
  TGPU_CULL_FRONT = 2,
};

enum {
  TGPU_FRONT_CCW = 0,
  TGPU_FRONT_CW  = 1,
};

enum {
  TGPU_TOPO_TRIANGLES = 0,
  TGPU_TOPO_LINES     = 1,
  TGPU_TOPO_POINTS    = 2,
};

typedef struct {
  bool depth_test;
  bool depth_write;
  uint8_t depth_compare;     /* TGPU_CMP_* */
  uint8_t color_write_mask;  /* bit0=R, bit1=G, bit2=B, bit3=A (0xF = RGBA, 0 = none) */
  bool stencil_enable;
  uint8_t stencil_func;      /* TGPU_CMP_* */
  uint8_t stencil_ref;       /* 0..255 */
  uint8_t stencil_read_mask;
  uint8_t stencil_write_mask;
  uint8_t stencil_fail_op;   /* TGPU_STENCIL_* */
  uint8_t stencil_zfail_op;  /* TGPU_STENCIL_* */
  uint8_t stencil_pass_op;   /* TGPU_STENCIL_* */
  uint8_t blend_mode;        /* TGPU_BLEND_* */
  uint8_t cull_mode;         /* TGPU_CULL_* */
  uint8_t front_face;        /* TGPU_FRONT_* */
  uint8_t topology;          /* TGPU_TOPO_* */
} TgpuPipelineState;

typedef struct {
  uint8_t vreg;    /* RSX vertex attribute register 0..15 */
  uint8_t comps;   /* 1..4 components */
  uint8_t type;    /* 0 = f32, 1 = u8 */
  uint8_t _pad;
  uint16_t offset; /* byte offset within vertex stride */
  uint16_t _pad2;
} TgpuVertexAttrib;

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

void tgpu_rsx_default_state(TgpuPipelineState *out);

tgpu_rsx *tgpu_rsx_create(const void *blit_vp, size_t blit_vp_size,
                          const void *blit_fp, size_t blit_fp_size);
void tgpu_rsx_reset(tgpu_rsx *eng);
void tgpu_rsx_destroy(tgpu_rsx *eng);

/* Dynamically load compiled NV40 .vpo + .fpo microcode into RSX VRAM. Returns 1-based id or 0. */
uint32_t tgpu_rsx_create_pipeline(tgpu_rsx *eng,
                                  const void *vpo_data, size_t vpo_size,
                                  const void *fpo_data, size_t fpo_size);

/* Main-RAM Storage / Compute buffer (128-byte aligned, zero-copy DMA for Cell 6xSPU). */
uint32_t tgpu_rsx_create_buffer(tgpu_rsx *eng, uint32_t byte_size);
void *tgpu_rsx_buffer_ptr(tgpu_rsx *eng, uint32_t buf_id, uint32_t *out_size);
bool tgpu_rsx_write_buffer(tgpu_rsx *eng, uint32_t buf_id, uint32_t offset,
                           const void *data, uint32_t len);

/* Persistent RSX VRAM Vertex Buffers & 16/32-bit Index Buffers. */
uint32_t tgpu_rsx_create_vertex_buffer(tgpu_rsx *eng, const void *data, uint32_t byte_size);
bool tgpu_rsx_update_vertex_buffer(tgpu_rsx *eng, uint32_t vbuf_id, uint32_t offset,
                                   const void *data, uint32_t len);
uint32_t tgpu_rsx_create_index_buffer(tgpu_rsx *eng, const void *data, uint32_t byte_size,
                                      bool is_32bit);

/* 2D RGBA8 Linear texture & Hardware Swizzled CubeMap in RSX VRAM. Returns 1-based id or 0. */
uint32_t tgpu_rsx_create_texture(tgpu_rsx *eng, uint32_t width, uint32_t height,
                                 bool linear, bool repeat);
bool tgpu_rsx_upload_texture_rgba(tgpu_rsx *eng, uint32_t tex_id,
                                  const uint8_t *rgba, uint32_t len);
bool tgpu_rsx_sync_u32_grid_to_texture(tgpu_rsx *eng, uint32_t tex_id, uint32_t buf_id,
                                       uint32_t width, uint32_t height);
/* Fast C bridge: copy main-RAM SPU compute buffer into RSX VRAM vertex buffer or 2D texture.
 * mode: 0=u32 gray, 1=f32 heatmap, 2=vec4f RGBA, 3=u32 packed RGBA8888. */
bool tgpu_rsx_upload_buffer_to_vbuf(tgpu_rsx *eng, uint32_t buf_id, uint32_t vbuf_id,
                                    uint32_t byte_offset, uint32_t byte_len);
bool tgpu_rsx_upload_buffer_to_texture(tgpu_rsx *eng, uint32_t buf_id, uint32_t tex_id,
                                       uint32_t width, uint32_t height, uint32_t mode);

/* Hardware RSX CubeMap (6 contiguous size*size RGBA8 faces: +X, -X, +Y, -Y, +Z, -Z; size power-of-2). */
uint32_t tgpu_rsx_create_cube_texture(tgpu_rsx *eng, uint32_t size,
                                      const uint8_t *faces_rgba, uint32_t total_len,
                                      bool linear);
bool tgpu_rsx_upload_cube_texture(tgpu_rsx *eng, uint32_t tex_id,
                                  const uint8_t *faces_rgba, uint32_t total_len);

/* Hardware RSX 3D Volume Texture (width*height*depth RGBA8; each dim power-of-2; 3D Morton swizzled). */
uint32_t tgpu_rsx_create_texture_3d(tgpu_rsx *eng, uint32_t width, uint32_t height, uint32_t depth,
                                    const uint8_t *rgba, uint32_t total_len,
                                    bool linear, bool repeat);
bool tgpu_rsx_upload_texture_3d(tgpu_rsx *eng, uint32_t tex_id,
                                const uint8_t *rgba, uint32_t total_len);
/* Fast C bridge: Morton-3D swizzle a Cell 6xSPU main-RAM compute volume directly into an RSX 3D texture.
 * mode: 0=f32 bio-cyan/emerald/gold, 1=f32 plasma violet/magenta/gold, 2=vec4f RGBA, 3=u32 RGBA8, 4=u32 volume. */
bool tgpu_rsx_upload_buffer_to_texture3d(tgpu_rsx *eng, uint32_t tex_id,
                                         const void *src_bytes, uint32_t byte_len,
                                         uint32_t w, uint32_t h, uint32_t d,
                                         uint32_t mode);

/* User Offscreen Render Target (RGBA8 color + optional Z24S8 depth/stencil).
 * Returns 1-based rt_id or 0, and outputs a 1-based tex_id usable on sampler unit 0..3. */
uint32_t tgpu_rsx_create_render_target(tgpu_rsx *eng, uint32_t width, uint32_t height,
                                       bool with_depth, bool linear, uint32_t *out_tex_id);

/* Hardware RSX 6-Face Cube Render Target (power-of-two size, linear scratch + Z24S8 depth,
 * hardware rsxSetConvertSwizzleFormat into 128B-aligned Morton-swizzled RSX CUBE texture).
 * Returns 1-based cube_rt_id or 0, and outputs a 1-based cubemap tex_id usable on unit 0..3. */
uint32_t tgpu_rsx_create_cube_render_target(tgpu_rsx *eng, uint32_t size,
                                            bool with_depth, bool linear,
                                            uint32_t *out_tex_id);

/* Frame & multi-pass command recording (invoked from JS TypeGPU runtime). */
void tgpu_rsx_set_render_scale(tgpu_rsx *eng, uint32_t scale_mode);
void tgpu_rsx_begin_frame(tgpu_rsx *eng, float clear_r, float clear_g, float clear_b, float clear_a);

void tgpu_rsx_set_state(tgpu_rsx *eng, const TgpuPipelineState *state);
void tgpu_rsx_bind_texture(tgpu_rsx *eng, uint32_t unit, uint32_t tex_id, int8_t linear_override);
void tgpu_rsx_clear(tgpu_rsx *eng, uint32_t argb,
                    bool clear_color, bool clear_depth, bool clear_stencil,
                    uint8_t stencil_val);

void tgpu_rsx_begin_render_target(tgpu_rsx *eng, uint32_t rt_id, uint32_t clear_argb,
                                  bool clear_color, bool clear_depth, bool clear_stencil,
                                  uint8_t stencil_val);
void tgpu_rsx_end_render_target(tgpu_rsx *eng);

void tgpu_rsx_begin_cube_render_target_face(tgpu_rsx *eng, uint32_t cube_rt_id, uint32_t face,
                                            uint32_t clear_argb, bool clear_color, bool clear_depth);
void tgpu_rsx_end_cube_render_target_face(tgpu_rsx *eng, uint32_t cube_rt_id, uint32_t face);

/* Backward-compatible draw command (vid stream or legacy boids instanced path). */
void tgpu_rsx_draw(tgpu_rsx *eng,
                   uint32_t pipe_id,
                   uint32_t vertex_count,
                   uint32_t instance_count,
                   uint32_t vert_buf_id,
                   uint32_t inst_buf_id,
                   uint32_t tex0_id,
                   const float *vp_consts, uint32_t vp_const_count,
                   const float *fp_consts, uint32_t fp_const_count);

/* Full 3D draw command (arbitrary VBO + vertexLayout + optional IBO + multi-texture + full 3D state). */
void tgpu_rsx_draw_3d(tgpu_rsx *eng,
                      uint32_t pipe_id,
                      uint32_t vbuf_id,
                      uint32_t vertex_stride,
                      const TgpuVertexAttrib *attribs,
                      uint32_t attrib_count,
                      uint32_t ibuf_id,
                      uint32_t count,
                      uint32_t first,
                      const uint32_t tex_ids[TGPU_MAX_TEX_UNITS],
                      const int8_t tex_linear[TGPU_MAX_TEX_UNITS],
                      const float *vp_consts, uint32_t vp_const_count,
                      const float *fp_consts, uint32_t fp_const_count,
                      const TgpuPipelineState *state_override);

void tgpu_rsx_end_frame(tgpu_rsx *eng);

/* Scene callback compatible with pocket_rsx_renderer_set_scene_callback. */
bool tgpu_rsx_execute_pass(void *ctx, gcmContextData *gcm,
                           const pocket_rsx_surface_info *surface);

void tgpu_rsx_get_stats(const tgpu_rsx *eng, TgpuRsxStats *out);
