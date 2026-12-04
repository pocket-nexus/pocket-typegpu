/* PlayStation 3 RSX Programmable TypeGPU Execution Engine (M2.2 Full 3D + RTT + CubeMap). */
#include "rsx_tgpu.h"
#include <malloc.h>
#include <math.h>
#include <rsx/gcm_sys.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/systime.h>

#define TGPU_MAX_VID_VERTS    256u
#define TGPU_MAX_INST_VERTS   6144u /* Up to 2048 instanced triangles (6144 verts) per frame */

static uint64_t now_us(void) {
  u64 sec = 0, nsec = 0;
  sysGetCurrentTime(&sec, &nsec);
  return (uint64_t)sec * 1000000ull + (uint64_t)(nsec / 1000ull);
}

static u32 pack_argb(float r, float g, float b, float a) {
  int ri = (int)(r * 255.0f + 0.5f);
  int gi = (int)(g * 255.0f + 0.5f);
  int bi = (int)(b * 255.0f + 0.5f);
  int ai = (int)(a * 255.0f + 0.5f);
  if (ri < 0) ri = 0; else if (ri > 255) ri = 255;
  if (gi < 0) gi = 0; else if (gi > 255) gi = 255;
  if (bi < 0) bi = 0; else if (bi > 255) bi = 255;
  if (ai < 0) ai = 0; else if (ai > 255) ai = 255;
  return ((u32)ai << 24) | ((u32)ri << 16) | ((u32)gi << 8) | (u32)bi;
}

static u32 standard_argb_remap(void) {
  return ((GCM_TEXTURE_REMAP_TYPE_REMAP << GCM_TEXTURE_REMAP_TYPE_B_SHIFT) |
          (GCM_TEXTURE_REMAP_TYPE_REMAP << GCM_TEXTURE_REMAP_TYPE_G_SHIFT) |
          (GCM_TEXTURE_REMAP_TYPE_REMAP << GCM_TEXTURE_REMAP_TYPE_R_SHIFT) |
          (GCM_TEXTURE_REMAP_TYPE_REMAP << GCM_TEXTURE_REMAP_TYPE_A_SHIFT) |
          (GCM_TEXTURE_REMAP_COLOR_B << GCM_TEXTURE_REMAP_COLOR_B_SHIFT) |
          (GCM_TEXTURE_REMAP_COLOR_G << GCM_TEXTURE_REMAP_COLOR_G_SHIFT) |
          (GCM_TEXTURE_REMAP_COLOR_R << GCM_TEXTURE_REMAP_COLOR_R_SHIFT) |
          (GCM_TEXTURE_REMAP_COLOR_A << GCM_TEXTURE_REMAP_COLOR_A_SHIFT));
}

static u32 map_cmp(uint8_t c) {
  switch (c) {
    case TGPU_CMP_LESS:     return GCM_LESS;
    case TGPU_CMP_LEQUAL:   return GCM_LEQUAL;
    case TGPU_CMP_GREATER:  return GCM_GREATER;
    case TGPU_CMP_GEQUAL:   return GCM_GEQUAL;
    case TGPU_CMP_EQUAL:    return GCM_EQUAL;
    case TGPU_CMP_NOTEQUAL: return GCM_NOTEQUAL;
    case TGPU_CMP_ALWAYS:   return GCM_ALWAYS;
    case TGPU_CMP_NEVER:    return GCM_NEVER;
    default:                return GCM_LESS;
  }
}

static u32 map_stencil_op(uint8_t op) {
  switch (op) {
    case TGPU_STENCIL_KEEP:    return GCM_KEEP;
    case TGPU_STENCIL_ZERO:    return GCM_ZERO;
    case TGPU_STENCIL_REPLACE: return GCM_REPLACE;
    case TGPU_STENCIL_INCR:    return GCM_INCR;
    case TGPU_STENCIL_DECR:    return GCM_DECR;
    case TGPU_STENCIL_INVERT:  return GCM_INVERT;
    default:                   return GCM_KEEP;
  }
}

static u8 map_topology(uint8_t topo) {
  switch (topo) {
    case TGPU_TOPO_LINES:  return GCM_TYPE_LINES;
    case TGPU_TOPO_POINTS: return GCM_TYPE_POINTS;
    default:               return GCM_TYPE_TRIANGLES;
  }
}

static u32 map_color_mask(uint8_t m) {
  u32 out = 0;
  if (m & 1u) out |= GCM_COLOR_MASK_R;
  if (m & 2u) out |= GCM_COLOR_MASK_G;
  if (m & 4u) out |= GCM_COLOR_MASK_B;
  if (m & 8u) out |= GCM_COLOR_MASK_A;
  return out;
}

static u32 morton2d(u32 x, u32 y) {
  u32 z = 0;
  for (u32 bit = 0; bit < 12u; bit++) {
    z |= ((x & (1u << bit)) << bit) | ((y & (1u << bit)) << (bit + 1u));
  }
  return z;
}

static u32 log2_pot(u32 v) {
  u32 l = 0;
  while (v > 1u) {
    v >>= 1u;
    l++;
  }
  return l;
}

static u32 morton3d(u32 x, u32 y, u32 z, u32 log_w, u32 log_h, u32 log_d) {
  u32 idx = 0;
  u32 shift = 0;
  u32 max_bits = log_w;
  if (log_h > max_bits) max_bits = log_h;
  if (log_d > max_bits) max_bits = log_d;
  for (u32 bit = 0; bit < max_bits; bit++) {
    if (bit < log_w) { idx |= ((x >> bit) & 1u) << shift; shift++; }
    if (bit < log_h) { idx |= ((y >> bit) & 1u) << shift; shift++; }
    if (bit < log_d) { idx |= ((z >> bit) & 1u) << shift; shift++; }
  }
  return idx;
}

static bool is_power_of_two(uint32_t v) {
  return v > 0u && (v & (v - 1u)) == 0u;
}

/* Strict-aliasing-safe FP vec4 uniform upload (ppu-gcc 13 safe). */
static void set_fp_vec4(gcmContextData *ctx, const rsxFragmentProgram *fp,
                        const rsxProgramConst *param, const float val[4],
                        u32 fp_offset) {
  if (!param || param->index == 0xFFFFFFFFu) return;
  rsxConstOffsetTable *tab = rsxFragmentProgramGetConstOffsetTable(fp, param->index);
  if (!tab || tab->num == 0) return;
  u32 swapped[4];
  for (int i = 0; i < 4; i++) {
    u32 bits = 0;
    memcpy(&bits, &val[i], 4);
    swapped[i] = (bits >> 16) | (bits << 16);
  }
  for (u32 i = 0; i < tab->num; i++) {
    rsxInlineTransfer(ctx, fp_offset + tab->offset[i], swapped, 4, GCM_LOCATION_RSX);
  }
}

void tgpu_rsx_default_state(TgpuPipelineState *out) {
  if (!out) return;
  memset(out, 0, sizeof *out);
  out->depth_test = false;
  out->depth_write = false;
  out->depth_compare = TGPU_CMP_LESS;
  out->color_write_mask = 0x0Fu;
  out->stencil_enable = false;
  out->stencil_func = TGPU_CMP_ALWAYS;
  out->stencil_ref = 0;
  out->stencil_read_mask = 0xFFu;
  out->stencil_write_mask = 0xFFu;
  out->stencil_fail_op = TGPU_STENCIL_KEEP;
  out->stencil_zfail_op = TGPU_STENCIL_KEEP;
  out->stencil_pass_op = TGPU_STENCIL_KEEP;
  out->blend_mode = TGPU_BLEND_NONE;
  out->cull_mode = TGPU_CULL_NONE;
  out->front_face = TGPU_FRONT_CCW;
  out->topology = TGPU_TOPO_TRIANGLES;
}

typedef struct {
  bool used;
  void *vp_copy;
  void *fp_copy;
  rsxVertexProgram *vp;
  rsxFragmentProgram *fp;
  void *vp_ucode;
  void *fp_ucode_vram;
  u32 fp_offset;
  u32 fp_ucode_size;
  rsxProgramConst *fp_u[TGPU_MAX_CONST_SLOTS];
  rsxProgramAttrib *fp_tex[TGPU_MAX_TEX_UNITS];
  bool fp_consts_valid;
  bool drawn_this_frame;
  uint32_t last_fp_const_count;
  float last_fp_consts[TGPU_MAX_CONST_SLOTS * 4];
} TgpuPipeline;

typedef struct {
  bool used;
  void *data;
  uint32_t size;
} TgpuBuffer;

typedef struct {
  bool used;
  void *vram;
  u32 offset;
  uint32_t size;
  uint32_t alloc_bytes;
} TgpuVramBuf;

typedef struct {
  bool used;
  void *vram;
  u32 offset;
  uint32_t size;
  uint32_t alloc_bytes;
  bool is_32bit;
} TgpuIndexBuf;

typedef struct {
  bool used;
  bool owns_vram;
  bool is_cube;
  bool is_3d;
  bool linear;
  bool repeat;
  void *vram;
  uint32_t width;
  uint32_t height;
  uint32_t depth;
  uint32_t pitch;
  uint32_t face_bytes;
  uint32_t vram_bytes;
  gcmTexture gcm;
} TgpuTexture;

typedef struct {
  bool used;
  bool has_depth;
  void *color_vram;
  void *depth_vram;
  u32 color_offset;
  u32 depth_offset;
  u32 color_pitch;
  u32 depth_pitch;
  uint32_t width;
  uint32_t height;
  gcmTexture tex;
  uint32_t tex_id;
  uint32_t vram_bytes;
} TgpuRtt;

typedef struct {
  bool used;
  bool has_depth;
  uint32_t size;
  uint32_t face_bytes;
  uint32_t linear_pitch;
  uint32_t linear_face_bytes;
  void *linear_vram;
  void *cube_vram;
  void *depth_vram;
  u32 linear_offset;
  u32 cube_offset;
  u32 depth_offset;
  uint32_t vram_bytes;
  uint32_t tex_id;
  uint32_t dirty_faces;
  uint32_t pending_swizzle_faces;
  u32 mx[256];
  u32 my[256];
} TgpuCubeRtt;

typedef struct {
  float x, y, z, w;
} VidVert;

typedef struct {
  float vx, vy;
  float cx, cy;
  float velx, vely;
} InstVert;

typedef struct {
  float x, y, z, w;
  float u, v;
} BlitVert;

typedef enum {
  TGPU_CMD_DRAW = 0,
  TGPU_CMD_CLEAR = 1,
  TGPU_CMD_BEGIN_RT = 2,
  TGPU_CMD_END_RT = 3,
  TGPU_CMD_BEGIN_CUBE_FACE = 4,
  TGPU_CMD_END_CUBE_FACE = 5,
} TgpuCmdKind;

typedef struct {
  TgpuCmdKind kind;
  /* Clear / RT / CubeRT parameters */
  uint32_t rt_id;
  uint32_t cube_face;
  u32 clear_argb;
  bool clear_color;
  bool clear_depth;
  bool clear_stencil;
  uint8_t stencil_clear_val;

  /* Draw parameters */
  uint32_t pipe_id;
  uint32_t vertex_count;
  uint32_t instance_count;
  uint32_t first_elem;
  uint32_t vert_buf_id;  /* legacy main-RAM vert buffer (boids) */
  uint32_t inst_buf_id;  /* legacy main-RAM instance buffer (boids) */
  uint32_t vbuf_id;      /* RSX VRAM persistent vertex buffer */
  uint32_t ibuf_id;      /* RSX VRAM persistent index buffer */
  uint32_t vertex_stride;
  uint32_t attrib_count;
  TgpuVertexAttrib attribs[TGPU_MAX_VERTEX_ATTRIBS];
  uint32_t tex_ids[TGPU_MAX_TEX_UNITS];
  int8_t tex_linear[TGPU_MAX_TEX_UNITS]; /* -1=default, 0=nearest, 1=linear */
  uint32_t vp_const_count;
  uint32_t fp_const_count;
  float vp_consts[TGPU_MAX_CONST_SLOTS * 4];
  float fp_consts[TGPU_MAX_CONST_SLOTS * 4];
  TgpuPipelineState state;
} TgpuCmd;

struct tgpu_rsx {
  /* Built-in fullscreen blit shader for multi-res upscale */
  rsxVertexProgram *blit_vp;
  rsxFragmentProgram *blit_fp;
  void *blit_vp_ucode;
  void *blit_fp_vram;
  u32 blit_fp_offset;
  rsxProgramAttrib *blit_src_tex;

  /* Built-in vertex streams in RSX VRAM */
  VidVert *vid_vb;
  u32 vid_vb_offset;
  BlitVert *blit_vb;
  u32 blit_vb_offset;
  InstVert *inst_vb;
  u32 inst_vb_offset;

  /* Offscreen render targets for 720p / 540p / 360p + user 2D/Cube RTTs */
  TgpuRtt rtts[3]; /* 0=720p, 1=540p, 2=360p */
  TgpuRtt user_rtts[TGPU_MAX_USER_RTTS];
  TgpuCubeRtt cube_rtts[TGPU_MAX_CUBE_RTTS];
  u32 mid_finish_ref;

  TgpuPipeline pipes[TGPU_MAX_PIPELINES];
  TgpuBuffer bufs[TGPU_MAX_BUFFERS];
  TgpuVramBuf vbufs[TGPU_MAX_VBUFS];
  TgpuIndexBuf ibufs[TGPU_MAX_IBUFS];
  TgpuTexture texs[TGPU_MAX_TEXTURES];

  /* Stateful bindings during frame recording */
  TgpuPipelineState cur_state;
  uint32_t bound_tex[TGPU_MAX_TEX_UNITS];
  int8_t bound_tex_linear[TGPU_MAX_TEX_UNITS];

  /* Frame command list */
  bool frame_active;
  bool frame_ready;
  u32 clear_argb;
  uint32_t scale_mode;
  TgpuCmd cmds[TGPU_MAX_CMDS];
  uint32_t cmd_count;

  uint32_t base_vram_bytes;
  TgpuRsxStats stats;
};

static bool init_rtt(TgpuRtt *r, uint32_t w, uint32_t h, bool with_depth) {
  memset(r, 0, sizeof *r);
  r->width = w;
  r->height = h;
  r->has_depth = with_depth;
  r->color_pitch = ((w * 4u) + 63u) & ~63u;
  r->depth_pitch = ((w * 4u) + 63u) & ~63u;
  uint32_t cbytes = r->color_pitch * h;
  uint32_t dbytes = with_depth ? (r->depth_pitch * h) : 0u;
  r->color_vram = rsxMemalign(64, cbytes);
  if (with_depth) {
    r->depth_vram = rsxMemalign(64, dbytes);
  }
  if (!r->color_vram || (with_depth && !r->depth_vram)) {
    if (r->color_vram) rsxFree(r->color_vram);
    if (r->depth_vram) rsxFree(r->depth_vram);
    memset(r, 0, sizeof *r);
    return false;
  }
  memset(r->color_vram, 0, cbytes);
  rsxAddressToOffset(r->color_vram, &r->color_offset);
  if (with_depth) {
    rsxAddressToOffset(r->depth_vram, &r->depth_offset);
  }
  r->vram_bytes = cbytes + dbytes;

  memset(&r->tex, 0, sizeof r->tex);
  r->tex.format = GCM_TEXTURE_FORMAT_A8R8G8B8 | GCM_TEXTURE_FORMAT_LIN | GCM_TEXTURE_FORMAT_NRM;
  r->tex.mipmap = 1;
  r->tex.dimension = GCM_TEXTURE_DIMS_2D;
  r->tex.cubemap = GCM_FALSE;
  r->tex.remap = standard_argb_remap();
  r->tex.width = (u16)w;
  r->tex.height = (u16)h;
  r->tex.depth = 1;
  r->tex.location = GCM_LOCATION_RSX;
  r->tex.pitch = r->color_pitch;
  r->tex.offset = r->color_offset;
  r->used = true;
  return true;
}

static void free_rtt(TgpuRtt *r) {
  if (r->color_vram) rsxFree(r->color_vram);
  if (r->depth_vram) rsxFree(r->depth_vram);
  memset(r, 0, sizeof *r);
}

tgpu_rsx *tgpu_rsx_create(const void *blit_vp, size_t blit_vp_size,
                          const void *blit_fp, size_t blit_fp_size) {
  if (!blit_vp || !blit_fp || blit_vp_size == 0 || blit_fp_size == 0) return NULL;
  tgpu_rsx *e = (tgpu_rsx *)calloc(1, sizeof *e);
  if (!e) return NULL;

  e->blit_vp = (rsxVertexProgram *)blit_vp;
  e->blit_fp = (rsxFragmentProgram *)blit_fp;
  u32 vp_size = 0, fp_size = 0;
  void *fp_src = NULL;
  rsxVertexProgramGetUCode(e->blit_vp, &e->blit_vp_ucode, &vp_size);
  rsxFragmentProgramGetUCode(e->blit_fp, &fp_src, &fp_size);
  e->blit_fp_vram = rsxMemalign(64, fp_size);
  if (!e->blit_fp_vram) { tgpu_rsx_destroy(e); return NULL; }
  memcpy(e->blit_fp_vram, fp_src, fp_size);
  rsxAddressToOffset(e->blit_fp_vram, &e->blit_fp_offset);
  e->blit_src_tex = rsxFragmentProgramGetAttrib(e->blit_fp, "uSrc");
  e->base_vram_bytes += fp_size;

  /* Pre-built vertex_index buffer (0..255) for vertexIndex-based TypeGPU shaders */
  uint32_t vid_bytes = TGPU_MAX_VID_VERTS * sizeof(VidVert);
  e->vid_vb = (VidVert *)rsxMemalign(64, vid_bytes);
  if (!e->vid_vb) { tgpu_rsx_destroy(e); return NULL; }
  for (uint32_t i = 0; i < TGPU_MAX_VID_VERTS; i++) {
    e->vid_vb[i].x = (float)i;
    e->vid_vb[i].y = 0.0f;
    e->vid_vb[i].z = 0.0f;
    e->vid_vb[i].w = 1.0f;
  }
  rsxAddressToOffset(e->vid_vb, &e->vid_vb_offset);
  e->base_vram_bytes += vid_bytes;

  /* Fullscreen blit quad (2 triangles = 6 verts) */
  e->blit_vb = (BlitVert *)rsxMemalign(64, 6 * sizeof(BlitVert));
  if (!e->blit_vb) { tgpu_rsx_destroy(e); return NULL; }
  const BlitVert quad[6] = {
    {-1.0f,  1.0f, 0.0f, 1.0f, 0.0f, 0.0f},
    {-1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
    { 1.0f, -1.0f, 0.0f, 1.0f, 1.0f, 1.0f},
    {-1.0f,  1.0f, 0.0f, 1.0f, 0.0f, 0.0f},
    { 1.0f, -1.0f, 0.0f, 1.0f, 1.0f, 1.0f},
    { 1.0f,  1.0f, 0.0f, 1.0f, 1.0f, 0.0f},
  };
  memcpy(e->blit_vb, quad, sizeof quad);
  rsxAddressToOffset(e->blit_vb, &e->blit_vb_offset);
  e->base_vram_bytes += sizeof quad;

  /* Dynamic instanced vertex staging buffer in RSX VRAM */
  uint32_t inst_bytes = TGPU_MAX_INST_VERTS * sizeof(InstVert);
  e->inst_vb = (InstVert *)rsxMemalign(64, inst_bytes);
  if (!e->inst_vb) { tgpu_rsx_destroy(e); return NULL; }
  rsxAddressToOffset(e->inst_vb, &e->inst_vb_offset);
  e->base_vram_bytes += inst_bytes;

  /* Offscreen RTTs: 720p, 540p, 360p (all with Z24S8 depth/stencil) */
  static const uint32_t rtt_dims[3][2] = {
    {1280u, 720u},
    { 960u, 540u},
    { 640u, 360u},
  };
  for (int i = 0; i < 3; i++) {
    if (!init_rtt(&e->rtts[i], rtt_dims[i][0], rtt_dims[i][1], true)) {
      tgpu_rsx_destroy(e);
      return NULL;
    }
    e->base_vram_bytes += e->rtts[i].vram_bytes;
  }

  tgpu_rsx_default_state(&e->cur_state);
  for (uint32_t u = 0; u < TGPU_MAX_TEX_UNITS; u++) {
    e->bound_tex[u] = 0;
    e->bound_tex_linear[u] = -1;
  }
  e->scale_mode = TGPU_SCALE_1080P;
  e->stats.vram_bytes = e->base_vram_bytes;
  return e;
}

void tgpu_rsx_reset(tgpu_rsx *e) {
  if (!e) return;
  for (uint32_t i = 0; i < TGPU_MAX_PIPELINES; i++) {
    if (!e->pipes[i].used) continue;
    if (e->pipes[i].fp_ucode_vram) rsxFree(e->pipes[i].fp_ucode_vram);
    free(e->pipes[i].vp_copy);
    free(e->pipes[i].fp_copy);
    memset(&e->pipes[i], 0, sizeof e->pipes[i]);
  }
  for (uint32_t i = 0; i < TGPU_MAX_BUFFERS; i++) {
    if (!e->bufs[i].used) continue;
    free(e->bufs[i].data);
    memset(&e->bufs[i], 0, sizeof e->bufs[i]);
  }
  for (uint32_t i = 0; i < TGPU_MAX_VBUFS; i++) {
    if (!e->vbufs[i].used) continue;
    if (e->vbufs[i].vram) rsxFree(e->vbufs[i].vram);
    memset(&e->vbufs[i], 0, sizeof e->vbufs[i]);
  }
  for (uint32_t i = 0; i < TGPU_MAX_IBUFS; i++) {
    if (!e->ibufs[i].used) continue;
    if (e->ibufs[i].vram) rsxFree(e->ibufs[i].vram);
    memset(&e->ibufs[i], 0, sizeof e->ibufs[i]);
  }
  for (uint32_t i = 0; i < TGPU_MAX_TEXTURES; i++) {
    if (!e->texs[i].used) continue;
    if (e->texs[i].owns_vram && e->texs[i].vram) rsxFree(e->texs[i].vram);
    memset(&e->texs[i], 0, sizeof e->texs[i]);
  }
  for (uint32_t i = 0; i < TGPU_MAX_USER_RTTS; i++) {
    if (!e->user_rtts[i].used) continue;
    free_rtt(&e->user_rtts[i]);
  }
  for (uint32_t i = 0; i < TGPU_MAX_CUBE_RTTS; i++) {
    if (!e->cube_rtts[i].used) continue;
    if (e->cube_rtts[i].linear_vram) rsxFree(e->cube_rtts[i].linear_vram);
    if (e->cube_rtts[i].cube_vram) rsxFree(e->cube_rtts[i].cube_vram);
    if (e->cube_rtts[i].depth_vram) rsxFree(e->cube_rtts[i].depth_vram);
    memset(&e->cube_rtts[i], 0, sizeof e->cube_rtts[i]);
  }
  tgpu_rsx_default_state(&e->cur_state);
  for (uint32_t u = 0; u < TGPU_MAX_TEX_UNITS; u++) {
    e->bound_tex[u] = 0;
    e->bound_tex_linear[u] = -1;
  }
  e->frame_active = false;
  e->frame_ready = false;
  e->cmd_count = 0;
  e->stats.pipelines = 0;
  e->stats.buffers = 0;
  e->stats.textures = 0;
  e->stats.vram_bytes = e->base_vram_bytes;
}

void tgpu_rsx_destroy(tgpu_rsx *e) {
  if (!e) return;
  tgpu_rsx_reset(e);
  for (int i = 0; i < 3; i++) free_rtt(&e->rtts[i]);
  if (e->inst_vb) rsxFree(e->inst_vb);
  if (e->blit_vb) rsxFree(e->blit_vb);
  if (e->vid_vb) rsxFree(e->vid_vb);
  if (e->blit_fp_vram) rsxFree(e->blit_fp_vram);
  free(e);
}

uint32_t tgpu_rsx_create_pipeline(tgpu_rsx *e,
                                  const void *vpo_data, size_t vpo_size,
                                  const void *fpo_data, size_t fpo_size) {
  if (!e || !vpo_data || !fpo_data || vpo_size == 0 || fpo_size == 0) return 0;
  uint32_t slot = TGPU_MAX_PIPELINES;
  for (uint32_t i = 0; i < TGPU_MAX_PIPELINES; i++) {
    if (!e->pipes[i].used) { slot = i; break; }
  }
  if (slot == TGPU_MAX_PIPELINES) return 0;

  TgpuPipeline *p = &e->pipes[slot];
  memset(p, 0, sizeof *p);
  p->vp_copy = memalign(16, vpo_size);
  p->fp_copy = memalign(16, fpo_size);
  if (!p->vp_copy || !p->fp_copy) {
    free(p->vp_copy);
    free(p->fp_copy);
    return 0;
  }
  memcpy(p->vp_copy, vpo_data, vpo_size);
  memcpy(p->fp_copy, fpo_data, fpo_size);

  p->vp = (rsxVertexProgram *)p->vp_copy;
  p->fp = (rsxFragmentProgram *)p->fp_copy;

  u32 vp_ucode_size = 0;
  void *fp_src = NULL;
  rsxVertexProgramGetUCode(p->vp, &p->vp_ucode, &vp_ucode_size);
  rsxFragmentProgramGetUCode(p->fp, &fp_src, &p->fp_ucode_size);

  p->fp_ucode_vram = rsxMemalign(64, p->fp_ucode_size);
  if (!p->fp_ucode_vram) {
    free(p->vp_copy);
    free(p->fp_copy);
    memset(p, 0, sizeof *p);
    return 0;
  }
  memcpy(p->fp_ucode_vram, fp_src, p->fp_ucode_size);
  rsxAddressToOffset(p->fp_ucode_vram, &p->fp_offset);

  for (uint32_t k = 0; k < TGPU_MAX_CONST_SLOTS; k++) {
    char name[16];
    snprintf(name, sizeof name, "uC%u", (unsigned)k);
    p->fp_u[k] = rsxFragmentProgramGetConst(p->fp, name);
  }
  for (uint32_t k = 0; k < TGPU_MAX_TEX_UNITS; k++) {
    char name[16];
    snprintf(name, sizeof name, "uTex%u", (unsigned)k);
    p->fp_tex[k] = rsxFragmentProgramGetAttrib(p->fp, name);
  }

  p->used = true;
  e->stats.pipelines++;
  e->stats.vram_bytes += p->fp_ucode_size;
  return slot + 1u;
}

uint32_t tgpu_rsx_create_buffer(tgpu_rsx *e, uint32_t byte_size) {
  if (!e || byte_size == 0) return 0;
  uint32_t slot = TGPU_MAX_BUFFERS;
  for (uint32_t i = 0; i < TGPU_MAX_BUFFERS; i++) {
    if (!e->bufs[i].used) { slot = i; break; }
  }
  if (slot == TGPU_MAX_BUFFERS) return 0;
  uint32_t aligned = (byte_size + 127u) & ~127u;
  void *mem = memalign(128, aligned);
  if (!mem) return 0;
  memset(mem, 0, aligned);
  e->bufs[slot].used = true;
  e->bufs[slot].data = mem;
  e->bufs[slot].size = byte_size;
  e->stats.buffers++;
  return slot + 1u;
}

void *tgpu_rsx_buffer_ptr(tgpu_rsx *e, uint32_t buf_id, uint32_t *out_size) {
  if (!e || buf_id == 0 || buf_id > TGPU_MAX_BUFFERS) return NULL;
  TgpuBuffer *b = &e->bufs[buf_id - 1u];
  if (!b->used) return NULL;
  if (out_size) *out_size = b->size;
  return b->data;
}

bool tgpu_rsx_write_buffer(tgpu_rsx *e, uint32_t buf_id, uint32_t offset,
                           const void *data, uint32_t len) {
  uint32_t cap = 0;
  uint8_t *dst = (uint8_t *)tgpu_rsx_buffer_ptr(e, buf_id, &cap);
  if (!dst || !data || offset + len > cap) return false;
  memcpy(dst + offset, data, len);
  return true;
}

uint32_t tgpu_rsx_create_vertex_buffer(tgpu_rsx *e, const void *data, uint32_t byte_size) {
  if (!e || byte_size == 0) return 0;
  uint32_t slot = TGPU_MAX_VBUFS;
  for (uint32_t i = 0; i < TGPU_MAX_VBUFS; i++) {
    if (!e->vbufs[i].used) { slot = i; break; }
  }
  if (slot == TGPU_MAX_VBUFS) return 0;

  uint32_t aligned = (byte_size + 63u) & ~63u;
  void *vram = rsxMemalign(64, aligned);
  if (!vram) return 0;
  if (data) {
    memcpy(vram, data, byte_size);
  } else {
    memset(vram, 0, aligned);
  }
  __asm__ volatile("sync" ::: "memory");

  TgpuVramBuf *vb = &e->vbufs[slot];
  vb->used = true;
  vb->vram = vram;
  vb->size = byte_size;
  vb->alloc_bytes = aligned;
  rsxAddressToOffset(vram, &vb->offset);
  e->stats.buffers++;
  e->stats.vram_bytes += aligned;
  return slot + 1u;
}

bool tgpu_rsx_update_vertex_buffer(tgpu_rsx *e, uint32_t vbuf_id, uint32_t offset,
                                   const void *data, uint32_t len) {
  if (!e || vbuf_id == 0 || vbuf_id > TGPU_MAX_VBUFS || !data || len == 0) return false;
  TgpuVramBuf *vb = &e->vbufs[vbuf_id - 1u];
  if (!vb->used || offset + len > vb->size) return false;
  memcpy((uint8_t *)vb->vram + offset, data, len);
  __asm__ volatile("sync" ::: "memory");
  return true;
}

uint32_t tgpu_rsx_create_index_buffer(tgpu_rsx *e, const void *data, uint32_t byte_size,
                                      bool is_32bit) {
  if (!e || !data || byte_size == 0) return 0;
  uint32_t slot = TGPU_MAX_IBUFS;
  for (uint32_t i = 0; i < TGPU_MAX_IBUFS; i++) {
    if (!e->ibufs[i].used) { slot = i; break; }
  }
  if (slot == TGPU_MAX_IBUFS) return 0;

  uint32_t aligned = (byte_size + 63u) & ~63u;
  void *vram = rsxMemalign(64, aligned);
  if (!vram) return 0;
  memcpy(vram, data, byte_size);
  __asm__ volatile("sync" ::: "memory");

  TgpuIndexBuf *ib = &e->ibufs[slot];
  ib->used = true;
  ib->vram = vram;
  ib->size = byte_size;
  ib->alloc_bytes = aligned;
  ib->is_32bit = is_32bit;
  rsxAddressToOffset(vram, &ib->offset);
  e->stats.buffers++;
  e->stats.vram_bytes += aligned;
  return slot + 1u;
}

static uint32_t alloc_tex_slot(tgpu_rsx *e) {
  for (uint32_t i = 0; i < TGPU_MAX_TEXTURES; i++) {
    if (!e->texs[i].used) return i;
  }
  return TGPU_MAX_TEXTURES;
}

uint32_t tgpu_rsx_create_texture(tgpu_rsx *e, uint32_t width, uint32_t height,
                                 bool linear, bool repeat) {
  if (!e || width == 0 || height == 0) return 0;
  uint32_t slot = alloc_tex_slot(e);
  if (slot == TGPU_MAX_TEXTURES) return 0;

  TgpuTexture *t = &e->texs[slot];
  memset(t, 0, sizeof *t);
  t->width = width;
  t->height = height;
  t->pitch = ((width * 4u) + 63u) & ~63u;
  t->vram_bytes = t->pitch * height;
  t->vram = rsxMemalign(128, t->vram_bytes);
  if (!t->vram) return 0;
  memset(t->vram, 0, t->vram_bytes);

  u32 offset = 0;
  rsxAddressToOffset(t->vram, &offset);
  t->gcm.format = GCM_TEXTURE_FORMAT_A8R8G8B8 | GCM_TEXTURE_FORMAT_LIN | GCM_TEXTURE_FORMAT_NRM;
  t->gcm.mipmap = 1;
  t->gcm.dimension = GCM_TEXTURE_DIMS_2D;
  t->gcm.cubemap = GCM_FALSE;
  t->gcm.remap = standard_argb_remap();
  t->gcm.width = (u16)width;
  t->gcm.height = (u16)height;
  t->gcm.depth = 1;
  t->gcm.location = GCM_LOCATION_RSX;
  t->gcm.pitch = t->pitch;
  t->gcm.offset = offset;
  t->linear = linear;
  t->repeat = repeat;
  t->is_cube = false;
  t->owns_vram = true;

  t->used = true;
  e->stats.textures++;
  e->stats.vram_bytes += t->vram_bytes;
  return slot + 1u;
}

bool tgpu_rsx_upload_texture_rgba(tgpu_rsx *e, uint32_t tex_id,
                                  const uint8_t *rgba, uint32_t len) {
  if (!e || tex_id == 0 || tex_id > TGPU_MAX_TEXTURES || !rgba) return false;
  TgpuTexture *t = &e->texs[tex_id - 1u];
  if (!t->used || t->is_cube || t->is_3d || !t->vram || len < t->width * t->height * 4u) return false;
  for (uint32_t y = 0; y < t->height; y++) {
    u32 *dst = (u32 *)((uint8_t *)t->vram + y * t->pitch);
    const uint8_t *src = rgba + y * t->width * 4u;
    for (uint32_t x = 0; x < t->width; x++) {
      dst[x] = ((u32)src[3] << 24) | ((u32)src[0] << 16) | ((u32)src[1] << 8) | (u32)src[2];
      src += 4;
    }
  }
  __asm__ volatile("sync" ::: "memory");
  return true;
}

bool tgpu_rsx_sync_u32_grid_to_texture(tgpu_rsx *e, uint32_t tex_id, uint32_t buf_id,
                                       uint32_t width, uint32_t height) {
  if (!e || tex_id == 0 || tex_id > TGPU_MAX_TEXTURES) return false;
  TgpuTexture *t = &e->texs[tex_id - 1u];
  uint32_t cap = 0;
  const uint32_t *src = (const uint32_t *)tgpu_rsx_buffer_ptr(e, buf_id, &cap);
  if (!t->used || t->is_cube || t->is_3d || !t->vram || !src || width > t->width || height > t->height ||
      cap < width * height * 4u) {
    return false;
  }
  for (uint32_t y = 0; y < height; y++) {
    u32 *dst = (u32 *)((uint8_t *)t->vram + y * t->pitch);
    const uint32_t *row = src + y * width;
    for (uint32_t x = 0; x < width; x++) {
      uint32_t v = row[x];
      if (v > 255u) v = 255u;
      dst[x] = 0xFF000000u | (v << 16) | (v << 8) | v;
    }
  }
  __asm__ volatile("sync" ::: "memory");
  return true;
}

bool tgpu_rsx_upload_buffer_to_vbuf(tgpu_rsx *e, uint32_t buf_id, uint32_t vbuf_id,
                                    uint32_t byte_offset, uint32_t byte_len) {
  if (!e || vbuf_id == 0 || vbuf_id > TGPU_MAX_VBUFS) return false;
  uint32_t cap = 0;
  const uint8_t *src = (const uint8_t *)tgpu_rsx_buffer_ptr(e, buf_id, &cap);
  if (!src) return false;
  TgpuVramBuf *vb = &e->vbufs[vbuf_id - 1u];
  if (!vb->used || !vb->vram) return false;
  uint32_t len = byte_len > 0u ? byte_len : (cap < vb->size ? cap : vb->size);
  if (byte_offset + len > cap || len > vb->size) return false;
  memcpy(vb->vram, src + byte_offset, len);
  __asm__ volatile("sync" ::: "memory");
  return true;
}

static inline u32 f32_heatmap_argb(float v) {
  /* Map signed/normalized float in [-1, 1] -> deep indigo -> cyan -> pearl -> amber -> crimson */
  float t = v * 0.5f + 0.5f;
  if (t < 0.0f) t = 0.0f; else if (t > 1.0f) t = 1.0f;
  float r, g, b;
  if (t < 0.25f) {
    float u = t * 4.0f;
    r = 0.05f + 0.05f * u;
    g = 0.08f + 0.48f * u;
    b = 0.35f + 0.55f * u;
  } else if (t < 0.5f) {
    float u = (t - 0.25f) * 4.0f;
    r = 0.10f + 0.78f * u;
    g = 0.56f + 0.36f * u;
    b = 0.90f + 0.06f * u;
  } else if (t < 0.75f) {
    float u = (t - 0.5f) * 4.0f;
    r = 0.88f + 0.12f * u;
    g = 0.92f - 0.34f * u;
    b = 0.96f - 0.78f * u;
  } else {
    float u = (t - 0.75f) * 4.0f;
    r = 1.00f - 0.08f * u;
    g = 0.58f - 0.44f * u;
    b = 0.18f + 0.12f * u;
  }
  return pack_argb(r, g, b, 1.0f);
}

bool tgpu_rsx_upload_buffer_to_texture(tgpu_rsx *e, uint32_t buf_id, uint32_t tex_id,
                                       uint32_t width, uint32_t height, uint32_t mode) {
  if (!e || tex_id == 0 || tex_id > TGPU_MAX_TEXTURES) return false;
  TgpuTexture *t = &e->texs[tex_id - 1u];
  uint32_t cap = 0;
  const void *raw = tgpu_rsx_buffer_ptr(e, buf_id, &cap);
  if (!t->used || t->is_cube || t->is_3d || !t->vram || !raw || width > t->width || height > t->height) {
    return false;
  }
  if (mode == 0u) {
    if (cap < width * height * 4u) return false;
    const uint32_t *src = (const uint32_t *)raw;
    for (uint32_t y = 0; y < height; y++) {
      u32 *dst = (u32 *)((uint8_t *)t->vram + y * t->pitch);
      const uint32_t *row = src + y * width;
      for (uint32_t x = 0; x < width; x++) {
        uint32_t v = row[x] > 255u ? 255u : row[x];
        dst[x] = 0xFF000000u | (v << 16) | (v << 8) | v;
      }
    }
  } else if (mode == 1u) {
    if (cap < width * height * 4u) return false;
    const float *src = (const float *)raw;
    float max_abs = 1e-4f;
    uint32_t total = width * height;
    for (uint32_t i = 0; i < total; i++) {
      float a = fabsf(src[i]);
      if (a > max_abs) max_abs = a;
    }
    float inv = 1.0f / max_abs;
    for (uint32_t y = 0; y < height; y++) {
      u32 *dst = (u32 *)((uint8_t *)t->vram + y * t->pitch);
      const float *row = src + y * width;
      for (uint32_t x = 0; x < width; x++) {
        dst[x] = f32_heatmap_argb(row[x] * inv);
      }
    }
  } else if (mode == 2u) {
    if (cap < width * height * 16u) return false;
    const float *src = (const float *)raw;
    for (uint32_t y = 0; y < height; y++) {
      u32 *dst = (u32 *)((uint8_t *)t->vram + y * t->pitch);
      const float *row = src + y * width * 4u;
      for (uint32_t x = 0; x < width; x++) {
        const float *px = row + x * 4u;
        dst[x] = pack_argb(px[0], px[1], px[2], px[3]);
      }
    }
  } else if (mode == 3u) {
    if (cap < width * height * 4u) return false;
    const uint8_t *src = (const uint8_t *)raw;
    for (uint32_t y = 0; y < height; y++) {
      u32 *dst = (u32 *)((uint8_t *)t->vram + y * t->pitch);
      const uint8_t *row = src + y * width * 4u;
      for (uint32_t x = 0; x < width; x++) {
        const uint8_t *px = row + x * 4u;
        dst[x] = ((u32)px[3] << 24) | ((u32)px[0] << 16) | ((u32)px[1] << 8) | (u32)px[2];
      }
    }
  } else {
    return false;
  }
  __asm__ volatile("sync" ::: "memory");
  return true;
}

static void swizzle_cube_faces(uint8_t *vram, uint32_t size, uint32_t face_bytes,
                               const uint8_t *faces_rgba) {
  const uint32_t face_src_bytes = size * size * 4u;
  for (uint32_t f = 0; f < 6u; f++) {
    u32 *dst = (u32 *)(vram + f * face_bytes);
    const uint8_t *src_face = faces_rgba + f * face_src_bytes;
    for (uint32_t y = 0; y < size; y++) {
      const uint8_t *row = src_face + y * size * 4u;
      for (uint32_t x = 0; x < size; x++) {
        u32 idx = morton2d(x, y);
        const uint8_t *px = row + x * 4u;
        dst[idx] = ((u32)px[3] << 24) | ((u32)px[0] << 16) | ((u32)px[1] << 8) | (u32)px[2];
      }
    }
  }
  __asm__ volatile("sync" ::: "memory");
}

uint32_t tgpu_rsx_create_cube_texture(tgpu_rsx *e, uint32_t size,
                                      const uint8_t *faces_rgba, uint32_t total_len,
                                      bool linear) {
  if (!e || size < 8u || size > 1024u || !is_power_of_two(size)) return 0;
  uint32_t req = 6u * size * size * 4u;
  if (faces_rgba && total_len < req) return 0;

  uint32_t slot = alloc_tex_slot(e);
  if (slot == TGPU_MAX_TEXTURES) return 0;

  /* RSX NV40 hardware cubemaps require swizzled (Morton) format with 128-byte face alignment. */
  uint32_t face_bytes = ((size * size * 4u) + 127u) & ~127u;
  uint32_t total_vram = face_bytes * 6u;
  uint8_t *vram = (uint8_t *)rsxMemalign(128, total_vram);
  if (!vram) return 0;
  memset(vram, 0, total_vram);
  if (faces_rgba) {
    swizzle_cube_faces(vram, size, face_bytes, faces_rgba);
  }

  TgpuTexture *t = &e->texs[slot];
  memset(t, 0, sizeof *t);
  u32 offset = 0;
  rsxAddressToOffset(vram, &offset);

  t->vram = vram;
  t->width = size;
  t->height = size;
  t->pitch = 0;
  t->face_bytes = face_bytes;
  t->vram_bytes = total_vram;
  t->linear = linear;
  t->repeat = false;
  t->is_cube = true;
  t->owns_vram = true;

  t->gcm.format = GCM_TEXTURE_FORMAT_A8R8G8B8 | GCM_TEXTURE_FORMAT_SWZ | GCM_TEXTURE_FORMAT_NRM;
  t->gcm.mipmap = 1;
  t->gcm.dimension = GCM_TEXTURE_DIMS_2D;
  t->gcm.cubemap = GCM_TRUE;
  t->gcm.remap = standard_argb_remap();
  t->gcm.width = (u16)size;
  t->gcm.height = (u16)size;
  t->gcm.depth = 1;
  t->gcm.location = GCM_LOCATION_RSX;
  t->gcm.pitch = 0;
  t->gcm.offset = offset;

  t->used = true;
  e->stats.textures++;
  e->stats.vram_bytes += total_vram;
  return slot + 1u;
}

bool tgpu_rsx_upload_cube_texture(tgpu_rsx *e, uint32_t tex_id,
                                  const uint8_t *faces_rgba, uint32_t total_len) {
  if (!e || tex_id == 0 || tex_id > TGPU_MAX_TEXTURES || !faces_rgba) return false;
  TgpuTexture *t = &e->texs[tex_id - 1u];
  if (!t->used || !t->is_cube || !t->vram) return false;
  if (total_len < 6u * t->width * t->height * 4u) return false;
  swizzle_cube_faces((uint8_t *)t->vram, t->width, t->face_bytes, faces_rgba);
  return true;
}

static void swizzle_volume_3d(uint8_t *vram, uint32_t w, uint32_t h, uint32_t d,
                              const uint8_t *rgba) {
  u32 *dst = (u32 *)vram;
  u32 lw = log2_pot(w);
  u32 lh = log2_pot(h);
  u32 ld = log2_pot(d);
  for (uint32_t z = 0; z < d; z++) {
    const uint8_t *slice = rgba + z * w * h * 4u;
    for (uint32_t y = 0; y < h; y++) {
      const uint8_t *row = slice + y * w * 4u;
      for (uint32_t x = 0; x < w; x++) {
        u32 idx = morton3d(x, y, z, lw, lh, ld);
        const uint8_t *px = row + x * 4u;
        dst[idx] = ((u32)px[3] << 24) | ((u32)px[0] << 16) | ((u32)px[1] << 8) | (u32)px[2];
      }
    }
  }
  __asm__ volatile("sync" ::: "memory");
}

uint32_t tgpu_rsx_create_texture_3d(tgpu_rsx *e, uint32_t width, uint32_t height, uint32_t depth,
                                    const uint8_t *rgba, uint32_t total_len,
                                    bool linear, bool repeat) {
  if (!e || width < 2u || height < 2u || depth < 2u ||
      width > 256u || height > 256u || depth > 256u ||
      !is_power_of_two(width) || !is_power_of_two(height) || !is_power_of_two(depth)) {
    return 0;
  }
  uint32_t req = width * height * depth * 4u;
  if (req > 16u * 1024u * 1024u) return 0;
  if (rgba && total_len < req) return 0;

  uint32_t slot = alloc_tex_slot(e);
  if (slot == TGPU_MAX_TEXTURES) return 0;

  uint32_t total_vram = (req + 127u) & ~127u;
  uint8_t *vram = (uint8_t *)rsxMemalign(128, total_vram);
  if (!vram) return 0;
  memset(vram, 0, total_vram);
  if (rgba) {
    swizzle_volume_3d(vram, width, height, depth, rgba);
  }

  TgpuTexture *t = &e->texs[slot];
  memset(t, 0, sizeof *t);
  u32 offset = 0;
  rsxAddressToOffset(vram, &offset);

  t->vram = vram;
  t->width = width;
  t->height = height;
  t->depth = depth;
  t->pitch = 0;
  t->vram_bytes = total_vram;
  t->linear = linear;
  t->repeat = repeat;
  t->is_cube = false;
  t->is_3d = true;
  t->owns_vram = true;

  t->gcm.format = GCM_TEXTURE_FORMAT_A8R8G8B8 | GCM_TEXTURE_FORMAT_SWZ | GCM_TEXTURE_FORMAT_NRM;
  t->gcm.mipmap = 1;
  t->gcm.dimension = GCM_TEXTURE_DIMS_3D;
  t->gcm.cubemap = GCM_FALSE;
  t->gcm.remap = standard_argb_remap();
  t->gcm.width = (u16)width;
  t->gcm.height = (u16)height;
  t->gcm.depth = (u16)depth;
  t->gcm.location = GCM_LOCATION_RSX;
  t->gcm.pitch = 0;
  t->gcm.offset = offset;

  t->used = true;
  e->stats.textures++;
  e->stats.vram_bytes += total_vram;
  return slot + 1u;
}

bool tgpu_rsx_upload_texture_3d(tgpu_rsx *e, uint32_t tex_id,
                                const uint8_t *rgba, uint32_t total_len) {
  if (!e || tex_id == 0 || tex_id > TGPU_MAX_TEXTURES || !rgba) return false;
  TgpuTexture *t = &e->texs[tex_id - 1u];
  if (!t->used || !t->is_3d || !t->vram) return false;
  if (total_len < t->width * t->height * t->depth * 4u) return false;
  swizzle_volume_3d((uint8_t *)t->vram, t->width, t->height, t->depth, rgba);
  return true;
}

static inline u32 volume_density_argb(float v, uint32_t palette) {
  if (v <= 0.002f) return 0u;
  float t = v;
  if (t > 1.0f) t = 1.0f;
  float r, g, b;
  if (palette == 1u) {
    /* Bioluminescent plasma: deep violet -> neon magenta -> warm gold */
    if (t < 0.45f) {
      float u = t / 0.45f;
      r = 0.25f + 0.65f * u;
      g = 0.06f + 0.16f * u;
      b = 0.60f + 0.35f * u;
    } else {
      float u = (t - 0.45f) / 0.55f;
      r = 0.90f + 0.10f * u;
      g = 0.22f + 0.68f * u;
      b = 0.95f - 0.55f * u;
    }
  } else {
    /* Bioluminescent physarum: deep teal -> electric cyan -> emerald -> luminous gold */
    if (t < 0.40f) {
      float u = t / 0.40f;
      r = 0.02f + 0.08f * u;
      g = 0.22f + 0.56f * u;
      b = 0.42f + 0.52f * u;
    } else if (t < 0.78f) {
      float u = (t - 0.40f) / 0.38f;
      r = 0.10f + 0.52f * u;
      g = 0.78f + 0.20f * u;
      b = 0.94f - 0.42f * u;
    } else {
      float u = (t - 0.78f) / 0.22f;
      r = 0.62f + 0.38f * u;
      g = 0.98f;
      b = 0.52f + 0.36f * u;
    }
  }
  float a = t * 1.15f;
  if (a > 1.0f) a = 1.0f;
  return pack_argb(r, g, b, a);
}

bool tgpu_rsx_upload_buffer_to_texture3d(tgpu_rsx *e, uint32_t tex_id,
                                         const void *src_bytes, uint32_t byte_len,
                                         uint32_t w, uint32_t h, uint32_t d,
                                         uint32_t mode) {
  if (!e || tex_id == 0 || tex_id > TGPU_MAX_TEXTURES || !src_bytes) return false;
  TgpuTexture *t = &e->texs[tex_id - 1u];
  if (!t->used || !t->is_3d || !t->vram) return false;
  if (w == 0u || h == 0u || d == 0u || w != t->width || h != t->height || d != t->depth) return false;

  uint32_t voxels = w * h * d;
  uint32_t min_bytes = (mode == 2u) ? (voxels * 16u) : (voxels * 4u);
  if (byte_len < min_bytes) return false;

  u32 *dst = (u32 *)t->vram;
  u32 lw = log2_pot(w);
  u32 lh = log2_pot(h);
  u32 ld = log2_pot(d);

  /* Fast lookup tables for bit-interleaved Morton-3D coordinates when dims <= 64 */
  u32 mx[64], my[64], mz[64];
  bool use_lut = (w <= 64u && h <= 64u && d <= 64u);
  if (use_lut) {
    for (uint32_t x = 0; x < w; x++) mx[x] = morton3d(x, 0u, 0u, lw, lh, ld);
    for (uint32_t y = 0; y < h; y++) my[y] = morton3d(0u, y, 0u, lw, lh, ld);
    for (uint32_t z = 0; z < d; z++) mz[z] = morton3d(0u, 0u, z, lw, lh, ld);
  }

  if (mode == 0u || mode == 1u) {
    const float *src = (const float *)src_bytes;
    for (uint32_t z = 0; z < d; z++) {
      u32 mz_v = use_lut ? mz[z] : 0u;
      uint32_t z_off = z * w * h;
      for (uint32_t y = 0; y < h; y++) {
        u32 myz_v = use_lut ? (mz_v | my[y]) : 0u;
        const float *row = src + z_off + y * w;
        for (uint32_t x = 0; x < w; x++) {
          u32 idx = use_lut ? (myz_v | mx[x]) : morton3d(x, y, z, lw, lh, ld);
          dst[idx] = volume_density_argb(row[x], mode);
        }
      }
    }
  } else if (mode == 2u) {
    const float *src = (const float *)src_bytes;
    for (uint32_t z = 0; z < d; z++) {
      u32 mz_v = use_lut ? mz[z] : 0u;
      uint32_t z_off = z * w * h * 4u;
      for (uint32_t y = 0; y < h; y++) {
        u32 myz_v = use_lut ? (mz_v | my[y]) : 0u;
        const float *row = src + z_off + y * w * 4u;
        for (uint32_t x = 0; x < w; x++) {
          u32 idx = use_lut ? (myz_v | mx[x]) : morton3d(x, y, z, lw, lh, ld);
          const float *px = row + x * 4u;
          dst[idx] = pack_argb(px[0], px[1], px[2], px[3]);
        }
      }
    }
  } else if (mode == 3u) {
    const uint8_t *src = (const uint8_t *)src_bytes;
    for (uint32_t z = 0; z < d; z++) {
      u32 mz_v = use_lut ? mz[z] : 0u;
      uint32_t z_off = z * w * h * 4u;
      for (uint32_t y = 0; y < h; y++) {
        u32 myz_v = use_lut ? (mz_v | my[y]) : 0u;
        const uint8_t *row = src + z_off + y * w * 4u;
        for (uint32_t x = 0; x < w; x++) {
          u32 idx = use_lut ? (myz_v | mx[x]) : morton3d(x, y, z, lw, lh, ld);
          const uint8_t *px = row + x * 4u;
          dst[idx] = ((u32)px[3] << 24) | ((u32)px[0] << 16) | ((u32)px[1] << 8) | (u32)px[2];
        }
      }
    }
  } else if (mode == 4u) {
    const uint32_t *src = (const uint32_t *)src_bytes;
    for (uint32_t z = 0; z < d; z++) {
      u32 mz_v = use_lut ? mz[z] : 0u;
      uint32_t z_off = z * w * h;
      for (uint32_t y = 0; y < h; y++) {
        u32 myz_v = use_lut ? (mz_v | my[y]) : 0u;
        const uint32_t *row = src + z_off + y * w;
        for (uint32_t x = 0; x < w; x++) {
          u32 idx = use_lut ? (myz_v | mx[x]) : morton3d(x, y, z, lw, lh, ld);
          float v = (float)row[x] * (1.0f / 255.0f);
          dst[idx] = volume_density_argb(v, 0u);
        }
      }
    }
  } else {
    return false;
  }

  __asm__ volatile("sync" ::: "memory");
  return true;
}

uint32_t tgpu_rsx_create_render_target(tgpu_rsx *e, uint32_t width, uint32_t height,
                                       bool with_depth, bool linear, uint32_t *out_tex_id) {
  if (!e || width == 0 || height == 0 || width > 1920u || height > 1080u) return 0;
  uint32_t rt_slot = TGPU_MAX_USER_RTTS;
  for (uint32_t i = 0; i < TGPU_MAX_USER_RTTS; i++) {
    if (!e->user_rtts[i].used) { rt_slot = i; break; }
  }
  if (rt_slot == TGPU_MAX_USER_RTTS) return 0;

  uint32_t tex_slot = alloc_tex_slot(e);
  if (tex_slot == TGPU_MAX_TEXTURES) return 0;

  TgpuRtt *r = &e->user_rtts[rt_slot];
  if (!init_rtt(r, width, height, with_depth)) return 0;

  /* Expose RTT color buffer as a regular bindable texture handle (non-owning alias). */
  TgpuTexture *t = &e->texs[tex_slot];
  memset(t, 0, sizeof *t);
  t->used = true;
  t->owns_vram = false;
  t->is_cube = false;
  t->linear = linear;
  t->repeat = false;
  t->vram = r->color_vram;
  t->width = width;
  t->height = height;
  t->pitch = r->color_pitch;
  t->vram_bytes = 0;
  t->gcm = r->tex;

  r->tex_id = tex_slot + 1u;
  if (out_tex_id) *out_tex_id = r->tex_id;

  e->stats.textures++;
  e->stats.vram_bytes += r->vram_bytes;
  return rt_slot + 1u;
}

uint32_t tgpu_rsx_create_cube_render_target(tgpu_rsx *e, uint32_t size,
                                            bool with_depth, bool linear,
                                            uint32_t *out_tex_id) {
  if (!e || size < 8u || size > 256u || !is_power_of_two(size)) return 0;
  uint32_t cr_slot = TGPU_MAX_CUBE_RTTS;
  for (uint32_t i = 0; i < TGPU_MAX_CUBE_RTTS; i++) {
    if (!e->cube_rtts[i].used) { cr_slot = i; break; }
  }
  if (cr_slot == TGPU_MAX_CUBE_RTTS) return 0;

  uint32_t tex_slot = alloc_tex_slot(e);
  if (tex_slot == TGPU_MAX_TEXTURES) return 0;

  TgpuCubeRtt *cr = &e->cube_rtts[cr_slot];
  memset(cr, 0, sizeof *cr);

  /* Proven linear RSX VRAM color + per-face Z24S8 depth -> pipelined 64-bit LUT Morton swizzle */
  uint32_t linear_pitch = ((size * 4u) + 63u) & ~63u;
  uint32_t linear_face_bytes = linear_pitch * size;
  uint32_t linear_bytes = linear_face_bytes * 6u;
  uint32_t face_bytes = ((size * size * 4u) + 127u) & ~127u;
  uint32_t cube_bytes = face_bytes * 6u;
  uint32_t depth_bytes = with_depth ? linear_bytes : 0u;

  void *linear_vram = rsxMemalign(64, linear_bytes);
  void *cube_vram = rsxMemalign(128, cube_bytes);
  void *depth_vram = with_depth ? rsxMemalign(64, depth_bytes) : NULL;
  if (!linear_vram || !cube_vram || (with_depth && !depth_vram)) {
    if (linear_vram) rsxFree(linear_vram);
    if (cube_vram) rsxFree(cube_vram);
    if (depth_vram) rsxFree(depth_vram);
    memset(cr, 0, sizeof *cr);
    return 0;
  }
  memset(linear_vram, 0xFF, linear_bytes);
  memset(cube_vram, 0xFF, cube_bytes);

  cr->used = true;
  cr->has_depth = with_depth;
  cr->size = size;
  cr->face_bytes = face_bytes;
  cr->linear_pitch = linear_pitch;
  cr->linear_face_bytes = linear_face_bytes;
  cr->linear_vram = linear_vram;
  cr->cube_vram = cube_vram;
  cr->depth_vram = depth_vram;
  cr->vram_bytes = linear_bytes + cube_bytes + depth_bytes;
  rsxAddressToOffset(linear_vram, &cr->linear_offset);
  rsxAddressToOffset(cube_vram, &cr->cube_offset);
  if (with_depth) {
    rsxAddressToOffset(depth_vram, &cr->depth_offset);
  }
  for (uint32_t i = 0; i < size; i++) {
    cr->mx[i] = morton2d(i, 0u);
    cr->my[i] = morton2d(0u, i);
  }

  /* Expose 6-face Morton-swizzled cubemap as a regular bindable CUBE texture (non-owning alias). */
  TgpuTexture *t = &e->texs[tex_slot];
  memset(t, 0, sizeof *t);
  t->used = true;
  t->owns_vram = false;
  t->is_cube = true;
  t->is_3d = false;
  t->linear = linear;
  t->repeat = false;
  t->vram = cube_vram;
  t->width = size;
  t->height = size;
  t->pitch = 0;
  t->face_bytes = face_bytes;
  t->vram_bytes = 0;

  t->gcm.format = GCM_TEXTURE_FORMAT_A8R8G8B8 | GCM_TEXTURE_FORMAT_SWZ | GCM_TEXTURE_FORMAT_NRM;
  t->gcm.mipmap = 1;
  t->gcm.dimension = GCM_TEXTURE_DIMS_2D;
  t->gcm.cubemap = GCM_TRUE;
  t->gcm.remap = standard_argb_remap();
  t->gcm.width = (u16)size;
  t->gcm.height = (u16)size;
  t->gcm.depth = 1;
  t->gcm.location = GCM_LOCATION_RSX;
  t->gcm.pitch = 0;
  t->gcm.offset = cr->cube_offset;

  cr->tex_id = tex_slot + 1u;
  if (out_tex_id) *out_tex_id = cr->tex_id;

  e->stats.textures++;
  e->stats.vram_bytes += cr->vram_bytes;
  return cr_slot + 1u;
}

void tgpu_rsx_set_render_scale(tgpu_rsx *e, uint32_t scale_mode) {
  if (!e) return;
  if (scale_mode > TGPU_SCALE_360P) scale_mode = TGPU_SCALE_360P;
  e->scale_mode = scale_mode;
}

void tgpu_rsx_begin_frame(tgpu_rsx *e, float clear_r, float clear_g, float clear_b, float clear_a) {
  if (!e) return;
  e->frame_active = true;
  e->frame_ready = false;
  e->clear_argb = pack_argb(clear_r, clear_g, clear_b, clear_a);
  e->cmd_count = 0;
  tgpu_rsx_default_state(&e->cur_state);
  for (uint32_t u = 0; u < TGPU_MAX_TEX_UNITS; u++) {
    e->bound_tex[u] = 0;
    e->bound_tex_linear[u] = -1;
  }
}

void tgpu_rsx_set_state(tgpu_rsx *e, const TgpuPipelineState *state) {
  if (!e || !state) return;
  e->cur_state = *state;
}

void tgpu_rsx_bind_texture(tgpu_rsx *e, uint32_t unit, uint32_t tex_id, int8_t linear_override) {
  if (!e || unit >= TGPU_MAX_TEX_UNITS) return;
  e->bound_tex[unit] = tex_id;
  e->bound_tex_linear[unit] = linear_override;
}

void tgpu_rsx_clear(tgpu_rsx *e, uint32_t argb,
                    bool clear_color, bool clear_depth, bool clear_stencil,
                    uint8_t stencil_val) {
  if (!e || !e->frame_active || e->cmd_count >= TGPU_MAX_CMDS) return;
  TgpuCmd *c = &e->cmds[e->cmd_count++];
  memset(c, 0, sizeof *c);
  c->kind = TGPU_CMD_CLEAR;
  c->clear_argb = argb;
  c->clear_color = clear_color;
  c->clear_depth = clear_depth;
  c->clear_stencil = clear_stencil;
  c->stencil_clear_val = stencil_val;
}

void tgpu_rsx_begin_render_target(tgpu_rsx *e, uint32_t rt_id, uint32_t clear_argb,
                                  bool clear_color, bool clear_depth, bool clear_stencil,
                                  uint8_t stencil_val) {
  if (!e || !e->frame_active || e->cmd_count >= TGPU_MAX_CMDS) return;
  if (rt_id == 0 || rt_id > TGPU_MAX_USER_RTTS || !e->user_rtts[rt_id - 1u].used) return;
  TgpuCmd *c = &e->cmds[e->cmd_count++];
  memset(c, 0, sizeof *c);
  c->kind = TGPU_CMD_BEGIN_RT;
  c->rt_id = rt_id;
  c->clear_argb = clear_argb;
  c->clear_color = clear_color;
  c->clear_depth = clear_depth;
  c->clear_stencil = clear_stencil;
  c->stencil_clear_val = stencil_val;
}

void tgpu_rsx_end_render_target(tgpu_rsx *e) {
  if (!e || !e->frame_active || e->cmd_count >= TGPU_MAX_CMDS) return;
  TgpuCmd *c = &e->cmds[e->cmd_count++];
  memset(c, 0, sizeof *c);
  c->kind = TGPU_CMD_END_RT;
}

void tgpu_rsx_begin_cube_render_target_face(tgpu_rsx *e, uint32_t cube_rt_id, uint32_t face,
                                            uint32_t clear_argb, bool clear_color, bool clear_depth) {
  if (!e || !e->frame_active || e->cmd_count >= TGPU_MAX_CMDS) return;
  if (cube_rt_id == 0 || cube_rt_id > TGPU_MAX_CUBE_RTTS || !e->cube_rtts[cube_rt_id - 1u].used) return;
  if (face >= 6u) return;
  TgpuCmd *c = &e->cmds[e->cmd_count++];
  memset(c, 0, sizeof *c);
  c->kind = TGPU_CMD_BEGIN_CUBE_FACE;
  c->rt_id = cube_rt_id;
  c->cube_face = face;
  c->clear_argb = clear_argb;
  c->clear_color = clear_color;
  c->clear_depth = clear_depth;
}

void tgpu_rsx_end_cube_render_target_face(tgpu_rsx *e, uint32_t cube_rt_id, uint32_t face) {
  if (!e || !e->frame_active || e->cmd_count >= TGPU_MAX_CMDS) return;
  if (cube_rt_id == 0 || cube_rt_id > TGPU_MAX_CUBE_RTTS || !e->cube_rtts[cube_rt_id - 1u].used) return;
  if (face >= 6u) return;
  TgpuCmd *c = &e->cmds[e->cmd_count++];
  memset(c, 0, sizeof *c);
  c->kind = TGPU_CMD_END_CUBE_FACE;
  c->rt_id = cube_rt_id;
  c->cube_face = face;
}

void tgpu_rsx_draw(tgpu_rsx *e,
                   uint32_t pipe_id,
                   uint32_t vertex_count,
                   uint32_t instance_count,
                   uint32_t vert_buf_id,
                   uint32_t inst_buf_id,
                   uint32_t tex0_id,
                   const float *vp_consts, uint32_t vp_const_count,
                   const float *fp_consts, uint32_t fp_const_count) {
  if (!e || !e->frame_active || e->cmd_count >= TGPU_MAX_CMDS) return;
  TgpuCmd *c = &e->cmds[e->cmd_count++];
  memset(c, 0, sizeof *c);
  c->kind = TGPU_CMD_DRAW;
  c->pipe_id = pipe_id;
  c->vertex_count = vertex_count;
  c->instance_count = instance_count == 0 ? 1u : instance_count;
  c->vert_buf_id = vert_buf_id;
  c->inst_buf_id = inst_buf_id;
  for (uint32_t u = 0; u < TGPU_MAX_TEX_UNITS; u++) {
    c->tex_ids[u] = e->bound_tex[u];
    c->tex_linear[u] = e->bound_tex_linear[u];
  }
  if (tex0_id != 0) {
    c->tex_ids[0] = tex0_id;
  }
  if (vp_consts && vp_const_count > 0) {
    if (vp_const_count > TGPU_MAX_CONST_SLOTS) vp_const_count = TGPU_MAX_CONST_SLOTS;
    c->vp_const_count = vp_const_count;
    memcpy(c->vp_consts, vp_consts, vp_const_count * 16u);
  }
  if (fp_consts && fp_const_count > 0) {
    if (fp_const_count > TGPU_MAX_CONST_SLOTS) fp_const_count = TGPU_MAX_CONST_SLOTS;
    c->fp_const_count = fp_const_count;
    memcpy(c->fp_consts, fp_consts, fp_const_count * 16u);
  }
  c->state = e->cur_state;
}

void tgpu_rsx_draw_3d(tgpu_rsx *e,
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
                      const TgpuPipelineState *state_override) {
  if (!e || !e->frame_active || e->cmd_count >= TGPU_MAX_CMDS) return;
  TgpuCmd *c = &e->cmds[e->cmd_count++];
  memset(c, 0, sizeof *c);
  c->kind = TGPU_CMD_DRAW;
  c->pipe_id = pipe_id;
  c->vbuf_id = vbuf_id;
  c->ibuf_id = ibuf_id;
  c->vertex_stride = vertex_stride;
  c->vertex_count = count;
  c->instance_count = 1u;
  c->first_elem = first;
  if (attribs && attrib_count > 0) {
    if (attrib_count > TGPU_MAX_VERTEX_ATTRIBS) attrib_count = TGPU_MAX_VERTEX_ATTRIBS;
    c->attrib_count = attrib_count;
    memcpy(c->attribs, attribs, attrib_count * sizeof(TgpuVertexAttrib));
  }
  for (uint32_t u = 0; u < TGPU_MAX_TEX_UNITS; u++) {
    c->tex_ids[u] = (tex_ids && tex_ids[u] != 0) ? tex_ids[u] : e->bound_tex[u];
    c->tex_linear[u] = tex_linear ? tex_linear[u] : e->bound_tex_linear[u];
  }
  if (vp_consts && vp_const_count > 0) {
    if (vp_const_count > TGPU_MAX_CONST_SLOTS) vp_const_count = TGPU_MAX_CONST_SLOTS;
    c->vp_const_count = vp_const_count;
    memcpy(c->vp_consts, vp_consts, vp_const_count * 16u);
  }
  if (fp_consts && fp_const_count > 0) {
    if (fp_const_count > TGPU_MAX_CONST_SLOTS) fp_const_count = TGPU_MAX_CONST_SLOTS;
    c->fp_const_count = fp_const_count;
    memcpy(c->fp_consts, fp_consts, fp_const_count * 16u);
  }
  c->state = state_override ? *state_override : e->cur_state;
}

void tgpu_rsx_end_frame(tgpu_rsx *e) {
  if (!e || !e->frame_active) return;
  e->frame_active = false;
  e->frame_ready = true;
}

static void bind_surface_and_viewport_loc(gcmContextData *ctx, u8 col_loc, u32 col_off,
                                          u32 col_pitch, u32 dep_off, u32 dep_pitch,
                                          u32 w, u32 h) {
  gcmSurface sf;
  memset(&sf, 0, sizeof sf);
  sf.colorFormat = GCM_SURFACE_A8R8G8B8;
  sf.colorTarget = GCM_SURFACE_TARGET_0;
  sf.colorLocation[0] = col_loc;
  sf.colorOffset[0] = col_off;
  sf.colorPitch[0] = col_pitch;
  sf.colorLocation[1] = GCM_LOCATION_RSX;
  sf.colorLocation[2] = GCM_LOCATION_RSX;
  sf.colorLocation[3] = GCM_LOCATION_RSX;
  sf.colorPitch[1] = 64; sf.colorPitch[2] = 64; sf.colorPitch[3] = 64;
  sf.depthFormat = GCM_SURFACE_ZETA_Z24S8;
  sf.depthLocation = GCM_LOCATION_RSX;
  sf.depthOffset = dep_off;
  sf.depthPitch = dep_pitch;
  sf.type = GCM_SURFACE_TYPE_LINEAR;
  sf.antiAlias = GCM_SURFACE_CENTER_1;
  sf.width = (u16)w;
  sf.height = (u16)h;
  rsxSetSurface(ctx, &sf);
  rsxSetViewportClip(ctx, 0, (u16)w, (u16)h);
  rsxSetScissor(ctx, 0, 0, (u16)w, (u16)h);

  /* WebGPU / TypeGPU NDC: +Y up, z mapped safely into [0, 1] */
  f32 scale[4] = {(f32)w * 0.5f, -(f32)h * 0.5f, 0.5f, 0.0f};
  f32 offset[4] = {(f32)w * 0.5f, (f32)h * 0.5f, 0.5f, 0.0f};
  rsxSetViewport(ctx, 0, 0, (u16)w, (u16)h, 0.0f, 1.0f, scale, offset);
  rsxSetZMinMaxControl(ctx, GCM_TRUE, GCM_FALSE, GCM_FALSE);
}

static void bind_surface_and_viewport(gcmContextData *ctx, u32 col_off, u32 col_pitch,
                                      u32 dep_off, u32 dep_pitch, u32 w, u32 h) {
  bind_surface_and_viewport_loc(ctx, GCM_LOCATION_RSX, col_off, col_pitch,
                                dep_off, dep_pitch, w, h);
}

static void execute_clear(gcmContextData *gcm, u32 argb,
                          bool clear_color, bool clear_depth, bool clear_stencil,
                          uint8_t stencil_val) {
  u32 mask = 0;
  if (clear_color) {
    rsxSetColorMask(gcm, GCM_COLOR_MASK_A | GCM_COLOR_MASK_R | GCM_COLOR_MASK_G | GCM_COLOR_MASK_B);
    rsxSetClearColor(gcm, argb);
    mask |= GCM_CLEAR_R | GCM_CLEAR_G | GCM_CLEAR_B | GCM_CLEAR_A;
  }
  if (clear_depth || clear_stencil) {
    if (clear_depth) {
      rsxSetDepthWriteEnable(gcm, GCM_TRUE);
      mask |= GCM_CLEAR_Z;
    }
    if (clear_stencil) {
      rsxSetStencilMask(gcm, 0xFFu);
      mask |= GCM_CLEAR_S;
    }
    rsxSetClearDepthStencil(gcm, 0xFFFFFF00u | (u32)stencil_val);
  }
  if (mask != 0u) {
    rsxClearSurface(gcm, mask);
  }
}

static void apply_pipeline_state(gcmContextData *gcm, const TgpuPipelineState *s) {
  rsxSetColorMask(gcm, map_color_mask(s->color_write_mask));

  rsxSetDepthTestEnable(gcm, s->depth_test ? GCM_TRUE : GCM_FALSE);
  rsxSetDepthWriteEnable(gcm, s->depth_write ? GCM_TRUE : GCM_FALSE);
  rsxSetDepthFunc(gcm, map_cmp(s->depth_compare));

  if (s->stencil_enable) {
    rsxSetStencilTestEnable(gcm, GCM_TRUE);
    rsxSetStencilFunc(gcm, map_cmp(s->stencil_func), s->stencil_ref, s->stencil_read_mask);
    rsxSetStencilMask(gcm, s->stencil_write_mask);
    rsxSetStencilOp(gcm,
                    map_stencil_op(s->stencil_fail_op),
                    map_stencil_op(s->stencil_zfail_op),
                    map_stencil_op(s->stencil_pass_op));
  } else {
    rsxSetStencilTestEnable(gcm, GCM_FALSE);
    rsxSetStencilMask(gcm, 0xFFu);
  }

  if (s->blend_mode == TGPU_BLEND_ALPHA) {
    rsxSetBlendEnable(gcm, GCM_TRUE);
    rsxSetBlendFunc(gcm, GCM_SRC_ALPHA, GCM_ONE_MINUS_SRC_ALPHA,
                    GCM_SRC_ALPHA, GCM_ONE_MINUS_SRC_ALPHA);
    rsxSetBlendEquation(gcm, GCM_FUNC_ADD, GCM_FUNC_ADD);
  } else if (s->blend_mode == TGPU_BLEND_ADDITIVE) {
    rsxSetBlendEnable(gcm, GCM_TRUE);
    rsxSetBlendFunc(gcm, GCM_SRC_ALPHA, GCM_ONE, GCM_ONE, GCM_ONE);
    rsxSetBlendEquation(gcm, GCM_FUNC_ADD, GCM_FUNC_ADD);
  } else {
    rsxSetBlendEnable(gcm, GCM_FALSE);
  }

  if (s->cull_mode == TGPU_CULL_NONE) {
    rsxSetCullFaceEnable(gcm, GCM_FALSE);
  } else {
    rsxSetCullFaceEnable(gcm, GCM_TRUE);
    rsxSetCullFace(gcm, s->cull_mode == TGPU_CULL_FRONT ? GCM_CULL_FRONT : GCM_CULL_BACK);
    rsxSetFrontFace(gcm, s->front_face == TGPU_FRONT_CW ? GCM_FRONTFACE_CW : GCM_FRONTFACE_CCW);
  }
}

static void reset_sane_2d_state(gcmContextData *gcm) {
  rsxSetColorMask(gcm, GCM_COLOR_MASK_A | GCM_COLOR_MASK_R | GCM_COLOR_MASK_G | GCM_COLOR_MASK_B);
  rsxSetDepthTestEnable(gcm, GCM_FALSE);
  rsxSetDepthWriteEnable(gcm, GCM_FALSE);
  rsxSetDepthFunc(gcm, GCM_LESS);
  rsxSetStencilTestEnable(gcm, GCM_FALSE);
  rsxSetStencilMask(gcm, 0xFFu);
  rsxSetCullFaceEnable(gcm, GCM_FALSE);
  rsxSetBlendEnable(gcm, GCM_FALSE);
  rsxSetAlphaTestEnable(gcm, GCM_FALSE);
  rsxSetShadeModel(gcm, GCM_SHADE_MODEL_SMOOTH);
}

/* Safely drain & rewind the RSX command FIFO mid-frame whenever remaining space
 * drops below min_words so multi-pass / 70+ draw scenes never hit PSL1GHT's FIFO callback. */
static void ensure_fifo_space(gcmContextData *ctx, u32 *ref_counter, size_t min_words) {
  if (!ctx || !ctx->end || !ctx->current || !ctx->begin) return;
  if (ctx->end > ctx->current && (size_t)(ctx->end - ctx->current) >= min_words) return;

  u32 ref = ++(*ref_counter);
  if (ref == 0u) ref = ++(*ref_counter);
  ref |= 0x80000000u; /* Distinct ref namespace from rsx_driver's end-of-frame rsxFinish. */
  rsxFinish(ctx, ref);

  u32 begin_off = 0;
  if (gcmAddressToOffset(ctx->begin, &begin_off) == 0) {
    rsxSetJumpCommand(ctx, begin_off);
    ctx->current = ctx->begin;
    rsxFlushBuffer(ctx);
    gcmControlRegister *ctrl = gcmGetControlRegister();
    for (unsigned i = 0; i < 10000u && ctrl->get != begin_off; i++) {
      usleep(10);
    }
  }
}

bool tgpu_rsx_execute_pass(void *ctx_ptr, gcmContextData *gcm,
                           const pocket_rsx_surface_info *surface) {
  tgpu_rsx *e = (tgpu_rsx *)ctx_ptr;
  if (!e || !gcm || !surface || !e->frame_ready) return false;

  uint64_t t0 = now_us();

  /* RSX is 100% idle at frame start (rsx_driver called rsx_sync on prior frame).
   * Finalize any pending Cube RTT Morton swizzle with 64-bit paired VRAM reads
   * and ZERO mid-frame rsxFinish stalls! */
  for (uint32_t ci_rt = 0; ci_rt < TGPU_MAX_CUBE_RTTS; ci_rt++) {
    TgpuCubeRtt *cr = &e->cube_rtts[ci_rt];
    if (!cr->used || cr->pending_swizzle_faces == 0u) continue;
    const uint32_t sz = cr->size;
    const uint8_t *src_base = (const uint8_t *)cr->linear_vram;
    for (uint32_t f = 0; f < 6u; f++) {
      if ((cr->pending_swizzle_faces & (1u << f)) == 0u) continue;
      const uint8_t *src_face = src_base + f * cr->linear_face_bytes;
      u32 *dst_face = (u32 *)((uint8_t *)cr->cube_vram + f * cr->face_bytes);
      for (uint32_t y = 0; y < sz; y++) {
        const u32 my_v = cr->my[y];
        const uint64_t *row64 = (const uint64_t *)(src_face + y * cr->linear_pitch);
        for (uint32_t x = 0; x < sz; x += 2u) {
          uint64_t pair = row64[x >> 1];
          dst_face[my_v | cr->mx[x]]      = (u32)(pair >> 32);
          dst_face[my_v | cr->mx[x + 1u]] = (u32)(pair & 0xFFFFFFFFu);
        }
      }
    }
    __asm__ volatile("sync" ::: "memory");
    cr->pending_swizzle_faces = 0u;
    rsxInvalidateTextureCache(gcm, GCM_INVALIDATE_TEXTURE);
  }

  const bool use_rtt = (e->scale_mode != TGPU_SCALE_1080P);
  const TgpuRtt *scale_rtt = use_rtt ? &e->rtts[e->scale_mode - 1u] : NULL;
  const u32 main_col_off   = use_rtt ? scale_rtt->color_offset : surface->color_offset;
  const u32 main_col_pitch = use_rtt ? scale_rtt->color_pitch  : surface->color_pitch;
  const u32 main_dep_off   = use_rtt ? scale_rtt->depth_offset : surface->depth_offset;
  const u32 main_dep_pitch = use_rtt ? scale_rtt->depth_pitch  : surface->depth_pitch;
  const u32 ren_w          = use_rtt ? scale_rtt->width        : surface->width;
  const u32 ren_h          = use_rtt ? scale_rtt->height       : surface->height;

  bind_surface_and_viewport(gcm, main_col_off, main_col_pitch,
                            main_dep_off, main_dep_pitch, ren_w, ren_h);
  reset_sane_2d_state(gcm);
  execute_clear(gcm, e->clear_argb, true, true, true, 0u);
  rsxInvalidateVertexCache(gcm);

  bool in_user_rt = false;
  uint32_t draws = 0;
  uint32_t tris = 0;
  uint32_t last_pipe_id = 0;
  uint32_t enabled_attrib_mask = 0xFFFFu; /* disable all on first draw */

  for (uint32_t pi = 0; pi < TGPU_MAX_PIPELINES; pi++) {
    if (e->pipes[pi].used) e->pipes[pi].drawn_this_frame = false;
  }

  for (uint32_t ci = 0; ci < e->cmd_count; ci++) {
    ensure_fifo_space(gcm, &e->mid_finish_ref, 2048u);
    const TgpuCmd *c = &e->cmds[ci];

    if (c->kind == TGPU_CMD_CLEAR) {
      execute_clear(gcm, c->clear_argb, c->clear_color, c->clear_depth,
                    c->clear_stencil, c->stencil_clear_val);
      continue;
    }

    if (c->kind == TGPU_CMD_BEGIN_RT) {
      if (c->rt_id == 0 || c->rt_id > TGPU_MAX_USER_RTTS) continue;
      const TgpuRtt *ur = &e->user_rtts[c->rt_id - 1u];
      if (!ur->used) continue;
      u32 doff = ur->has_depth ? ur->depth_offset : main_dep_off;
      u32 dpitch = ur->has_depth ? ur->depth_pitch : main_dep_pitch;
      bind_surface_and_viewport(gcm, ur->color_offset, ur->color_pitch,
                                doff, dpitch, ur->width, ur->height);
      execute_clear(gcm, c->clear_argb, c->clear_color,
                    ur->has_depth && c->clear_depth,
                    ur->has_depth && c->clear_stencil,
                    c->stencil_clear_val);
      in_user_rt = true;
      continue;
    }

    if (c->kind == TGPU_CMD_END_RT) {
      if (in_user_rt) {
        rsxSetWaitForIdle(gcm);
        rsxInvalidateTextureCache(gcm, GCM_INVALIDATE_TEXTURE);
        bind_surface_and_viewport(gcm, main_col_off, main_col_pitch,
                                  main_dep_off, main_dep_pitch, ren_w, ren_h);
        in_user_rt = false;
      }
      continue;
    }

    if (c->kind == TGPU_CMD_BEGIN_CUBE_FACE) {
      if (c->rt_id == 0 || c->rt_id > TGPU_MAX_CUBE_RTTS || c->cube_face >= 6u) continue;
      TgpuCubeRtt *cr = &e->cube_rtts[c->rt_id - 1u];
      if (!cr->used || !cr->linear_vram) continue;
      /* Render linear face into its own RSX VRAM color + per-face Z24S8 depth slice */
      u32 face_lin_off = cr->linear_offset + (c->cube_face * cr->linear_face_bytes);
      u32 doff = cr->has_depth ? (cr->depth_offset + c->cube_face * cr->linear_face_bytes) : main_dep_off;
      u32 dpitch = cr->has_depth ? cr->linear_pitch : main_dep_pitch;
      bind_surface_and_viewport(gcm, face_lin_off, cr->linear_pitch,
                                doff, dpitch, cr->size, cr->size);
      execute_clear(gcm, c->clear_argb, c->clear_color,
                    cr->has_depth && c->clear_depth, false, 0u);
      cr->dirty_faces |= (1u << c->cube_face);
      in_user_rt = true;
      continue;
    }

    if (c->kind == TGPU_CMD_END_CUBE_FACE) {
      /* Drain ROP between faces so surface/Z transitions are 100% hazard-free on NV40 */
      rsxSetWaitForIdle(gcm);
      bool next_same_cube = (ci + 1u < e->cmd_count &&
                             e->cmds[ci + 1u].kind == TGPU_CMD_BEGIN_CUBE_FACE &&
                             e->cmds[ci + 1u].rt_id == c->rt_id);
      if (in_user_rt && !next_same_cube) {
        if (c->rt_id > 0 && c->rt_id <= TGPU_MAX_CUBE_RTTS) {
          TgpuCubeRtt *cr = &e->cube_rtts[c->rt_id - 1u];
          if (cr->used && cr->linear_vram && cr->dirty_faces != 0u) {
            cr->pending_swizzle_faces = cr->dirty_faces;
            cr->dirty_faces = 0u;
          }
        }
        rsxInvalidateTextureCache(gcm, GCM_INVALIDATE_TEXTURE);
        bind_surface_and_viewport(gcm, main_col_off, main_col_pitch,
                                  main_dep_off, main_dep_pitch, ren_w, ren_h);
        in_user_rt = false;
      }
      continue;
    }

    /* TGPU_CMD_DRAW */
    if (c->pipe_id == 0 || c->pipe_id > TGPU_MAX_PIPELINES) continue;
    TgpuPipeline *p = &e->pipes[c->pipe_id - 1u];
    if (!p->used) continue;

    apply_pipeline_state(gcm, &c->state);

    /* Load Vertex Program only when switching pipelines, then upload VP uniforms */
    bool pipe_changed = (c->pipe_id != last_pipe_id);
    if (pipe_changed) {
      rsxLoadVertexProgram(gcm, p->vp, p->vp_ucode);
      last_pipe_id = c->pipe_id;
    }
    if (c->vp_const_count > 0) {
      rsxLoadVertexProgramParameterBlock(gcm, 0, c->vp_const_count, (f32 *)c->vp_consts);
    }

    /* Upload FP uniforms via ppu-gcc-safe inline transfer ONLY when changed */
    bool fp_changed = false;
    if (c->fp_const_count > 0) {
      bool changed = (!p->fp_consts_valid ||
                      p->last_fp_const_count != c->fp_const_count ||
                      memcmp(p->last_fp_consts, c->fp_consts, c->fp_const_count * 16u) != 0);
      if (changed) {
        /* Wait for prior draws using this FP microcode before rsxInlineTransfer patches VRAM */
        if (p->drawn_this_frame) {
          rsxSetWaitForIdle(gcm);
        }
        for (uint32_t k = 0; k < c->fp_const_count; k++) {
          if (p->fp_u[k]) {
            set_fp_vec4(gcm, p->fp, p->fp_u[k], &c->fp_consts[k * 4u], p->fp_offset);
          }
        }
        p->fp_consts_valid = true;
        p->last_fp_const_count = c->fp_const_count;
        memcpy(p->last_fp_consts, c->fp_consts, c->fp_const_count * 16u);
        fp_changed = true;
      }
    }
    if (pipe_changed || fp_changed) {
      rsxLoadFragmentProgramLocation(gcm, p->fp, p->fp_offset, GCM_LOCATION_RSX);
    }
    p->drawn_this_frame = true;

    /* Multi-texture binding (unit 0..3) */
    bool tex_bound_any = false;
    for (uint32_t u = 0; u < TGPU_MAX_TEX_UNITS; u++) {
      uint32_t tid = c->tex_ids[u];
      if (tid == 0 || tid > TGPU_MAX_TEXTURES || !e->texs[tid - 1u].used) continue;
      if (!tex_bound_any) {
        rsxInvalidateTextureCache(gcm, GCM_INVALIDATE_TEXTURE);
        tex_bound_any = true;
      }
      TgpuTexture *tex = &e->texs[tid - 1u];
      u8 unit = (p->fp_tex[u] && p->fp_tex[u]->index != 0xFFFFFFFFu)
                  ? (u8)p->fp_tex[u]->index
                  : (u8)u;
      bool use_linear = (c->tex_linear[u] >= 0) ? (c->tex_linear[u] != 0) : tex->linear;
      u8 filt = use_linear ? GCM_TEXTURE_LINEAR : GCM_TEXTURE_NEAREST;
      u8 wrap = (!tex->is_cube && tex->repeat) ? GCM_TEXTURE_REPEAT : GCM_TEXTURE_CLAMP_TO_EDGE;
      u8 wrap_r = (tex->is_3d && tex->repeat) ? GCM_TEXTURE_REPEAT : GCM_TEXTURE_CLAMP_TO_EDGE;
      rsxLoadTexture(gcm, unit, &tex->gcm);
      rsxTextureControl(gcm, unit, GCM_TRUE, 0, 0, GCM_TEXTURE_MAX_ANISO_1);
      rsxTextureFilter(gcm, unit, 0, filt, filt, GCM_TEXTURE_CONVOLUTION_QUINCUNX);
      rsxTextureWrapMode(gcm, unit, wrap, wrap, wrap_r,
                         0, GCM_TEXTURE_ZFUNC_LESS, 0);
    }

    /* Compute next vertex attrib mask and only disable previously-active unused attributes */
    uint32_t next_attrib_mask = 0u;
    if (c->vbuf_id != 0 && c->vbuf_id <= TGPU_MAX_VBUFS && e->vbufs[c->vbuf_id - 1u].used) {
      for (uint32_t ai = 0; ai < c->attrib_count; ai++) {
        if (c->attribs[ai].vreg < 16u && c->attribs[ai].comps > 0u && c->attribs[ai].comps <= 4u) {
          next_attrib_mask |= (1u << c->attribs[ai].vreg);
        }
      }
    } else if (c->inst_buf_id != 0) {
      next_attrib_mask = 0x7u;
    } else {
      next_attrib_mask = 0x1u;
    }
    uint32_t to_disable = enabled_attrib_mask & ~next_attrib_mask;
    for (u8 a = 0; a < 16; a++) {
      if (to_disable & (1u << a)) {
        rsxBindVertexArrayAttrib(gcm, a, 0, 0, 0, 0, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
      }
    }
    enabled_attrib_mask = next_attrib_mask;

    u8 prim_type = map_topology(c->state.topology);

    if (c->vbuf_id != 0 && c->vbuf_id <= TGPU_MAX_VBUFS && e->vbufs[c->vbuf_id - 1u].used) {
      /* Persistent RSX VRAM Vertex Buffer + arbitrary Vertex Layout + optional 16/32-bit IBO */
      const TgpuVramBuf *vb = &e->vbufs[c->vbuf_id - 1u];
      for (uint32_t ai = 0; ai < c->attrib_count; ai++) {
        const TgpuVertexAttrib *at = &c->attribs[ai];
        if (at->vreg >= 16u || at->comps == 0u || at->comps > 4u) continue;
        u8 dt = (at->type == 1u) ? GCM_VERTEX_DATA_TYPE_U8 : GCM_VERTEX_DATA_TYPE_F32;
        rsxBindVertexArrayAttrib(gcm, at->vreg, 0, vb->offset + at->offset,
                                 (u8)c->vertex_stride, at->comps, dt, GCM_LOCATION_RSX);
      }

      if (c->ibuf_id != 0 && c->ibuf_id <= TGPU_MAX_IBUFS && e->ibufs[c->ibuf_id - 1u].used) {
        const TgpuIndexBuf *ib = &e->ibufs[c->ibuf_id - 1u];
        u32 elem_bytes = ib->is_32bit ? 4u : 2u;
        u32 idx_off = ib->offset + c->first_elem * elem_bytes;
        u8 idx_type = ib->is_32bit ? GCM_INDEX_TYPE_32B : GCM_INDEX_TYPE_16B;
        rsxDrawIndexArray(gcm, prim_type, idx_off, c->vertex_count, idx_type, GCM_LOCATION_RSX);
      } else {
        rsxDrawVertexArray(gcm, prim_type, c->first_elem, c->vertex_count);
      }
      draws++;
      if (prim_type == GCM_TYPE_TRIANGLES) tris += c->vertex_count / 3u;
    } else if (c->inst_buf_id != 0) {
      /* Legacy instanced draw path (e.g., Boids: 3 local vec2f verts * 1000 instances) */
      uint32_t vcap = 0, icap = 0;
      const float *vptr = (const float *)tgpu_rsx_buffer_ptr(e, c->vert_buf_id, &vcap);
      const float *iptr = (const float *)tgpu_rsx_buffer_ptr(e, c->inst_buf_id, &icap);
      if (!vptr || !iptr) continue;

      uint32_t total_verts = c->vertex_count * c->instance_count;
      if (total_verts > TGPU_MAX_INST_VERTS) total_verts = TGPU_MAX_INST_VERTS;
      uint32_t n_inst = total_verts / c->vertex_count;

      InstVert *dst = e->inst_vb;
      for (uint32_t ins = 0; ins < n_inst; ins++) {
        float cx = iptr[ins * 4u + 0u];
        float cy = iptr[ins * 4u + 1u];
        float vx = iptr[ins * 4u + 2u];
        float vy = iptr[ins * 4u + 3u];
        for (uint32_t v = 0; v < c->vertex_count; v++) {
          dst->vx = vptr[v * 2u + 0u];
          dst->vy = vptr[v * 2u + 1u];
          dst->cx = cx;
          dst->cy = cy;
          dst->velx = vx;
          dst->vely = vy;
          dst++;
        }
      }
      __asm__ volatile("sync" ::: "memory");

      rsxBindVertexArrayAttrib(gcm, 0, 0, e->inst_vb_offset + 0u,  sizeof(InstVert), 2, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
      rsxBindVertexArrayAttrib(gcm, 1, 0, e->inst_vb_offset + 8u,  sizeof(InstVert), 2, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
      rsxBindVertexArrayAttrib(gcm, 2, 0, e->inst_vb_offset + 16u, sizeof(InstVert), 2, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
      rsxDrawVertexArray(gcm, prim_type, 0, n_inst * c->vertex_count);
      draws++;
      if (prim_type == GCM_TYPE_TRIANGLES) tris += (n_inst * c->vertex_count) / 3u;
    } else {
      /* Built-in vertex_index draw (v[0].x = 0, 1, 2, ...) */
      uint32_t vcnt = c->vertex_count > TGPU_MAX_VID_VERTS ? TGPU_MAX_VID_VERTS : c->vertex_count;
      rsxBindVertexArrayAttrib(gcm, 0, 0, e->vid_vb_offset, sizeof(VidVert), 4, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
      rsxDrawVertexArray(gcm, prim_type, 0, vcnt);
      draws++;
      if (prim_type == GCM_TYPE_TRIANGLES) tris += vcnt / 3u;
    }
  }

  /* Restore clean 2D state before upscale blit & PocketJS 2D HUD pass! */
  reset_sane_2d_state(gcm);

  if (use_rtt) {
    /* Hardware bilinear upscale from offscreen scale RTT -> native 1920x1080 backbuffer */
    bind_surface_and_viewport(gcm, surface->color_offset, surface->color_pitch,
                              surface->depth_offset, surface->depth_pitch,
                              surface->width, surface->height);

    rsxInvalidateTextureCache(gcm, GCM_INVALIDATE_TEXTURE);
    rsxLoadVertexProgram(gcm, e->blit_vp, e->blit_vp_ucode);
    rsxLoadFragmentProgramLocation(gcm, e->blit_fp, e->blit_fp_offset, GCM_LOCATION_RSX);

    u8 unit = (e->blit_src_tex && e->blit_src_tex->index != 0xFFFFFFFFu) ? (u8)e->blit_src_tex->index : 0;
    gcmTexture rtt_tex = scale_rtt->tex;
    rsxLoadTexture(gcm, unit, &rtt_tex);
    rsxTextureControl(gcm, unit, GCM_TRUE, 0, 0, GCM_TEXTURE_MAX_ANISO_1);
    rsxTextureFilter(gcm, unit, 0, GCM_TEXTURE_LINEAR, GCM_TEXTURE_LINEAR, GCM_TEXTURE_CONVOLUTION_QUINCUNX);
    rsxTextureWrapMode(gcm, unit, GCM_TEXTURE_CLAMP_TO_EDGE, GCM_TEXTURE_CLAMP_TO_EDGE,
                       GCM_TEXTURE_CLAMP_TO_EDGE, 0, GCM_TEXTURE_ZFUNC_LESS, 0);

    for (u8 a = 0; a < 16; a++) {
      rsxBindVertexArrayAttrib(gcm, a, 0, 0, 0, 0, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
    }
    rsxBindVertexArrayAttrib(gcm, 0, 0, e->blit_vb_offset + 0u,  sizeof(BlitVert), 4, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
    rsxBindVertexArrayAttrib(gcm, 8, 0, e->blit_vb_offset + 16u, sizeof(BlitVert), 2, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
    rsxDrawVertexArray(gcm, GCM_TYPE_TRIANGLES, 0, 6);
  } else if (in_user_rt) {
    /* Safety guard: if JS forgot endRenderTarget(), restore main backbuffer before HUD */
    bind_surface_and_viewport(gcm, surface->color_offset, surface->color_pitch,
                              surface->depth_offset, surface->depth_pitch,
                              surface->width, surface->height);
  }

  /* Cleanly unbind vertex attributes before PocketJS 2D UI pass runs */
  for (u8 a = 0; a < 16; a++) {
    rsxBindVertexArrayAttrib(gcm, a, 0, 0, 0, 0, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
  }

  uint64_t t1 = now_us();
  e->stats.draw_calls = draws;
  e->stats.triangles = tris;
  e->stats.render_w = ren_w;
  e->stats.render_h = ren_h;
  e->stats.tv_w = surface->width;
  e->stats.tv_h = surface->height;
  e->stats.gpu_ms = (float)(t1 - t0) * 0.001f;
  return true;
}

void tgpu_rsx_get_stats(const tgpu_rsx *e, TgpuRsxStats *out) {
  if (!out) return;
  if (!e) { memset(out, 0, sizeof *out); return; }
  *out = e->stats;
}
