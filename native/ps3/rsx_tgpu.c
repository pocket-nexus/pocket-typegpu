/* PlayStation 3 RSX Programmable TypeGPU Execution Engine. */
#include "rsx_tgpu.h"
#include <malloc.h>
#include <math.h>
#include <rsx/gcm_sys.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
  rsxProgramAttrib *fp_tex[4];
} TgpuPipeline;

typedef struct {
  bool used;
  void *data;
  uint32_t size;
} TgpuBuffer;

typedef struct {
  bool used;
  void *vram;
  uint32_t width;
  uint32_t height;
  uint32_t pitch;
  uint32_t vram_bytes;
  gcmTexture gcm;
} TgpuTexture;

typedef struct {
  void *color_vram;
  void *depth_vram;
  u32 color_offset;
  u32 depth_offset;
  u32 color_pitch;
  u32 depth_pitch;
  uint32_t width;
  uint32_t height;
  gcmTexture tex;
  uint32_t vram_bytes;
} TgpuRtt;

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

typedef struct {
  uint32_t pipe_id;
  uint32_t vertex_count;
  uint32_t instance_count;
  uint32_t vert_buf_id;
  uint32_t inst_buf_id;
  uint32_t tex0_id;
  uint32_t vp_const_count;
  uint32_t fp_const_count;
  float vp_consts[TGPU_MAX_CONST_SLOTS * 4];
  float fp_consts[TGPU_MAX_CONST_SLOTS * 4];
} TgpuDrawCmd;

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

  /* Offscreen render targets for 720p / 540p / 360p */
  TgpuRtt rtts[3]; /* 0=720p, 1=540p, 2=360p */

  TgpuPipeline pipes[TGPU_MAX_PIPELINES];
  TgpuBuffer bufs[TGPU_MAX_BUFFERS];
  TgpuTexture texs[TGPU_MAX_TEXTURES];

  /* Frame command list */
  bool frame_active;
  bool frame_ready;
  u32 clear_argb;
  uint32_t scale_mode;
  TgpuDrawCmd cmds[TGPU_MAX_DRAW_CMDS];
  uint32_t cmd_count;

  uint32_t base_vram_bytes;
  TgpuRsxStats stats;
};

static bool init_rtt(TgpuRtt *r, uint32_t w, uint32_t h) {
  memset(r, 0, sizeof *r);
  r->width = w;
  r->height = h;
  r->color_pitch = ((w * 4u) + 63u) & ~63u;
  r->depth_pitch = ((w * 4u) + 63u) & ~63u;
  uint32_t cbytes = r->color_pitch * h;
  uint32_t dbytes = r->depth_pitch * h;
  r->color_vram = rsxMemalign(64, cbytes);
  r->depth_vram = rsxMemalign(64, dbytes);
  if (!r->color_vram || !r->depth_vram) {
    if (r->color_vram) rsxFree(r->color_vram);
    if (r->depth_vram) rsxFree(r->depth_vram);
    memset(r, 0, sizeof *r);
    return false;
  }
  memset(r->color_vram, 0, cbytes);
  rsxAddressToOffset(r->color_vram, &r->color_offset);
  rsxAddressToOffset(r->depth_vram, &r->depth_offset);
  r->vram_bytes = cbytes + dbytes;

  memset(&r->tex, 0, sizeof r->tex);
  r->tex.format = GCM_TEXTURE_FORMAT_A8R8G8B8 | GCM_TEXTURE_FORMAT_LIN;
  r->tex.mipmap = 1;
  r->tex.dimension = GCM_TEXTURE_DIMS_2D;
  r->tex.cubemap = GCM_FALSE;
  r->tex.remap =
    ((GCM_TEXTURE_REMAP_TYPE_REMAP << GCM_TEXTURE_REMAP_TYPE_B_SHIFT) |
     (GCM_TEXTURE_REMAP_TYPE_REMAP << GCM_TEXTURE_REMAP_TYPE_G_SHIFT) |
     (GCM_TEXTURE_REMAP_TYPE_REMAP << GCM_TEXTURE_REMAP_TYPE_R_SHIFT) |
     (GCM_TEXTURE_REMAP_TYPE_REMAP << GCM_TEXTURE_REMAP_TYPE_A_SHIFT) |
     (GCM_TEXTURE_REMAP_COLOR_B << GCM_TEXTURE_REMAP_COLOR_B_SHIFT) |
     (GCM_TEXTURE_REMAP_COLOR_G << GCM_TEXTURE_REMAP_COLOR_G_SHIFT) |
     (GCM_TEXTURE_REMAP_COLOR_R << GCM_TEXTURE_REMAP_COLOR_R_SHIFT) |
     (GCM_TEXTURE_REMAP_COLOR_A << GCM_TEXTURE_REMAP_COLOR_A_SHIFT));
  r->tex.width = (u16)w;
  r->tex.height = (u16)h;
  r->tex.depth = 1;
  r->tex.location = GCM_LOCATION_RSX;
  r->tex.pitch = r->color_pitch;
  r->tex.offset = r->color_offset;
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

  /* Offscreen RTTs: 720p, 540p, 360p */
  static const uint32_t rtt_dims[3][2] = {
    {1280u, 720u},
    { 960u, 540u},
    { 640u, 360u},
  };
  for (int i = 0; i < 3; i++) {
    if (!init_rtt(&e->rtts[i], rtt_dims[i][0], rtt_dims[i][1])) {
      tgpu_rsx_destroy(e);
      return NULL;
    }
    e->base_vram_bytes += e->rtts[i].vram_bytes;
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
  for (uint32_t i = 0; i < TGPU_MAX_TEXTURES; i++) {
    if (!e->texs[i].used) continue;
    if (e->texs[i].vram) rsxFree(e->texs[i].vram);
    memset(&e->texs[i], 0, sizeof e->texs[i]);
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
  for (uint32_t k = 0; k < 4; k++) {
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

uint32_t tgpu_rsx_create_texture(tgpu_rsx *e, uint32_t width, uint32_t height,
                                 bool linear, bool repeat) {
  if (!e || width == 0 || height == 0) return 0;
  uint32_t slot = TGPU_MAX_TEXTURES;
  for (uint32_t i = 0; i < TGPU_MAX_TEXTURES; i++) {
    if (!e->texs[i].used) { slot = i; break; }
  }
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
  t->gcm.format = GCM_TEXTURE_FORMAT_A8R8G8B8 | GCM_TEXTURE_FORMAT_LIN;
  t->gcm.mipmap = 1;
  t->gcm.dimension = GCM_TEXTURE_DIMS_2D;
  t->gcm.cubemap = GCM_FALSE;
  t->gcm.remap =
    ((GCM_TEXTURE_REMAP_TYPE_REMAP << GCM_TEXTURE_REMAP_TYPE_B_SHIFT) |
     (GCM_TEXTURE_REMAP_TYPE_REMAP << GCM_TEXTURE_REMAP_TYPE_G_SHIFT) |
     (GCM_TEXTURE_REMAP_TYPE_REMAP << GCM_TEXTURE_REMAP_TYPE_R_SHIFT) |
     (GCM_TEXTURE_REMAP_TYPE_REMAP << GCM_TEXTURE_REMAP_TYPE_A_SHIFT) |
     (GCM_TEXTURE_REMAP_COLOR_B << GCM_TEXTURE_REMAP_COLOR_B_SHIFT) |
     (GCM_TEXTURE_REMAP_COLOR_G << GCM_TEXTURE_REMAP_COLOR_G_SHIFT) |
     (GCM_TEXTURE_REMAP_COLOR_R << GCM_TEXTURE_REMAP_COLOR_R_SHIFT) |
     (GCM_TEXTURE_REMAP_COLOR_A << GCM_TEXTURE_REMAP_COLOR_A_SHIFT));
  t->gcm.width = (u16)width;
  t->gcm.height = (u16)height;
  t->gcm.depth = 1;
  t->gcm.location = GCM_LOCATION_RSX;
  t->gcm.pitch = t->pitch;
  t->gcm.offset = offset;
  (void)linear;
  (void)repeat;

  t->used = true;
  e->stats.textures++;
  e->stats.vram_bytes += t->vram_bytes;
  return slot + 1u;
}

bool tgpu_rsx_upload_texture_rgba(tgpu_rsx *e, uint32_t tex_id,
                                  const uint8_t *rgba, uint32_t len) {
  if (!e || tex_id == 0 || tex_id > TGPU_MAX_TEXTURES || !rgba) return false;
  TgpuTexture *t = &e->texs[tex_id - 1u];
  if (!t->used || len < t->width * t->height * 4u) return false;
  for (uint32_t y = 0; y < t->height; y++) {
    u32 *dst = (u32 *)((uint8_t *)t->vram + y * t->pitch);
    const uint8_t *src = rgba + y * t->width * 4u;
    for (uint32_t x = 0; x < t->width; x++) {
      dst[x] = ((u32)src[3] << 24) | ((u32)src[0] << 16) | ((u32)src[1] << 8) | (u32)src[2];
      src += 4;
    }
  }
  return true;
}

bool tgpu_rsx_sync_u32_grid_to_texture(tgpu_rsx *e, uint32_t tex_id, uint32_t buf_id,
                                       uint32_t width, uint32_t height) {
  if (!e || tex_id == 0 || tex_id > TGPU_MAX_TEXTURES) return false;
  TgpuTexture *t = &e->texs[tex_id - 1u];
  uint32_t cap = 0;
  const uint32_t *src = (const uint32_t *)tgpu_rsx_buffer_ptr(e, buf_id, &cap);
  if (!t->used || !src || width > t->width || height > t->height || cap < width * height * 4u) {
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
  return true;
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
  if (!e || !e->frame_active || e->cmd_count >= TGPU_MAX_DRAW_CMDS) return;
  TgpuDrawCmd *c = &e->cmds[e->cmd_count++];
  memset(c, 0, sizeof *c);
  c->pipe_id = pipe_id;
  c->vertex_count = vertex_count;
  c->instance_count = instance_count == 0 ? 1u : instance_count;
  c->vert_buf_id = vert_buf_id;
  c->inst_buf_id = inst_buf_id;
  c->tex0_id = tex0_id;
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
}

void tgpu_rsx_end_frame(tgpu_rsx *e) {
  if (!e || !e->frame_active) return;
  e->frame_active = false;
  e->frame_ready = true;
}

static void bind_surface(gcmContextData *ctx, u32 col_off, u32 col_pitch,
                         u32 dep_off, u32 dep_pitch, u32 w, u32 h) {
  gcmSurface sf;
  memset(&sf, 0, sizeof sf);
  sf.colorFormat = GCM_SURFACE_X8R8G8B8;
  sf.colorTarget = GCM_SURFACE_TARGET_0;
  sf.colorLocation[0] = GCM_LOCATION_RSX;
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
}

bool tgpu_rsx_execute_pass(void *ctx_ptr, gcmContextData *gcm,
                           const pocket_rsx_surface_info *surface) {
  tgpu_rsx *e = (tgpu_rsx *)ctx_ptr;
  if (!e || !gcm || !surface || !e->frame_ready) return false;

  uint64_t t0 = now_us();

  const bool use_rtt = (e->scale_mode != TGPU_SCALE_1080P);
  const TgpuRtt *rtt = use_rtt ? &e->rtts[e->scale_mode - 1u] : NULL;
  const u32 ren_w = use_rtt ? rtt->width : surface->width;
  const u32 ren_h = use_rtt ? rtt->height : surface->height;

  if (use_rtt) {
    bind_surface(gcm, rtt->color_offset, rtt->color_pitch,
                 rtt->depth_offset, rtt->depth_pitch, ren_w, ren_h);
  } else {
    bind_surface(gcm, surface->color_offset, surface->color_pitch,
                 surface->depth_offset, surface->depth_pitch, ren_w, ren_h);
  }

  rsxSetScissor(gcm, 0, 0, (u16)ren_w, (u16)ren_h);
  rsxSetColorMask(gcm, GCM_COLOR_MASK_A | GCM_COLOR_MASK_R | GCM_COLOR_MASK_G | GCM_COLOR_MASK_B);
  rsxSetDepthTestEnable(gcm, GCM_FALSE);
  rsxSetDepthWriteEnable(gcm, GCM_FALSE);
  rsxSetCullFaceEnable(gcm, GCM_FALSE);
  rsxSetBlendEnable(gcm, GCM_FALSE);
  rsxSetAlphaTestEnable(gcm, GCM_FALSE);
  rsxSetShadeModel(gcm, GCM_SHADE_MODEL_SMOOTH);
  rsxSetClearColor(gcm, e->clear_argb);
  rsxClearSurface(gcm, GCM_CLEAR_R | GCM_CLEAR_G | GCM_CLEAR_B | GCM_CLEAR_A);

  /* WebGPU / TypeGPU NDC: +Y up, z in [0, 1] */
  f32 scale[4] = {(f32)ren_w * 0.5f, -(f32)ren_h * 0.5f, 0.5f, 0.0f};
  f32 offset[4] = {(f32)ren_w * 0.5f, (f32)ren_h * 0.5f, 0.5f, 0.0f};
  rsxSetViewport(gcm, 0, 0, (u16)ren_w, (u16)ren_h, 0.0f, 1.0f, scale, offset);
  rsxSetZMinMaxControl(gcm, GCM_TRUE, GCM_FALSE, GCM_FALSE);
  rsxInvalidateVertexCache(gcm);

  uint32_t draws = 0;
  uint32_t tris = 0;

  for (uint32_t ci = 0; ci < e->cmd_count; ci++) {
    const TgpuDrawCmd *c = &e->cmds[ci];
    if (c->pipe_id == 0 || c->pipe_id > TGPU_MAX_PIPELINES) continue;
    const TgpuPipeline *p = &e->pipes[c->pipe_id - 1u];
    if (!p->used) continue;

    /* Load Vertex Program & upload VP uniforms (c[0..vp_const_count-1]) */
    rsxLoadVertexProgram(gcm, p->vp, p->vp_ucode);
    if (c->vp_const_count > 0) {
      rsxLoadVertexProgramParameterBlock(gcm, 0, c->vp_const_count, (f32 *)c->vp_consts);
    }

    /* Upload FP uniforms via ppu-gcc-safe inline transfer BEFORE loading FP */
    for (uint32_t k = 0; k < c->fp_const_count; k++) {
      if (p->fp_u[k]) {
        set_fp_vec4(gcm, p->fp, p->fp_u[k], &c->fp_consts[k * 4u], p->fp_offset);
      }
    }
    rsxLoadFragmentProgramLocation(gcm, p->fp, p->fp_offset, GCM_LOCATION_RSX);

    /* Optional Texture 0 binding */
    if (c->tex0_id > 0 && c->tex0_id <= TGPU_MAX_TEXTURES && e->texs[c->tex0_id - 1u].used) {
      TgpuTexture *tex = &e->texs[c->tex0_id - 1u];
      u8 unit = (p->fp_tex[0] && p->fp_tex[0]->index != 0xFFFFFFFFu) ? (u8)p->fp_tex[0]->index : 0;
      rsxInvalidateTextureCache(gcm, GCM_INVALIDATE_TEXTURE);
      rsxLoadTexture(gcm, unit, &tex->gcm);
      rsxTextureControl(gcm, unit, GCM_TRUE, 0 << 8, 12 << 8, GCM_TEXTURE_MAX_ANISO_1);
      rsxTextureFilter(gcm, unit, 0, GCM_TEXTURE_NEAREST, GCM_TEXTURE_NEAREST, GCM_TEXTURE_CONVOLUTION_QUINCUNX);
      rsxTextureWrapMode(gcm, unit, GCM_TEXTURE_CLAMP_TO_EDGE, GCM_TEXTURE_CLAMP_TO_EDGE,
                         GCM_TEXTURE_CLAMP_TO_EDGE, 0, GCM_TEXTURE_ZFUNC_LESS, 0);
    }

    /* Disable all vertex attrib arrays first */
    for (u8 a = 0; a < 16; a++) {
      rsxBindVertexArrayAttrib(gcm, a, 0, 0, 0, 0, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
    }

    if (c->inst_buf_id != 0) {
      /* Instanced draw path (e.g., Boids: 3 local vec2f verts * 1000 instances) */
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

      /* Bind @location(0)=v (v[0]), @location(1)=center (v[1]), @location(2)=velocity (v[2]) */
      rsxBindVertexArrayAttrib(gcm, 0, 0, e->inst_vb_offset + 0u,  sizeof(InstVert), 2, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
      rsxBindVertexArrayAttrib(gcm, 1, 0, e->inst_vb_offset + 8u,  sizeof(InstVert), 2, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
      rsxBindVertexArrayAttrib(gcm, 2, 0, e->inst_vb_offset + 16u, sizeof(InstVert), 2, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
      rsxDrawVertexArray(gcm, GCM_TYPE_TRIANGLES, 0, n_inst * c->vertex_count);
      draws++;
      tris += (n_inst * c->vertex_count) / 3u;
    } else {
      /* Built-in vertex_index draw (v[0].x = 0, 1, 2, ...) */
      uint32_t vcnt = c->vertex_count > TGPU_MAX_VID_VERTS ? TGPU_MAX_VID_VERTS : c->vertex_count;
      rsxBindVertexArrayAttrib(gcm, 0, 0, e->vid_vb_offset, sizeof(VidVert), 4, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
      rsxDrawVertexArray(gcm, GCM_TYPE_TRIANGLES, 0, vcnt);
      draws++;
      tris += vcnt / 3u;
    }
  }

  /* Hardware bilinear upscale from offscreen RTT -> native 1920x1080 backbuffer */
  if (use_rtt) {
    bind_surface(gcm, surface->color_offset, surface->color_pitch,
                 surface->depth_offset, surface->depth_pitch,
                 surface->width, surface->height);
    rsxSetScissor(gcm, 0, 0, (u16)surface->width, (u16)surface->height);
    f32 s1080[4] = {(f32)surface->width * 0.5f, -(f32)surface->height * 0.5f, 0.5f, 0.0f};
    f32 o1080[4] = {(f32)surface->width * 0.5f, (f32)surface->height * 0.5f, 0.5f, 0.0f};
    rsxSetViewport(gcm, 0, 0, (u16)surface->width, (u16)surface->height, 0.0f, 1.0f, s1080, o1080);

    rsxInvalidateTextureCache(gcm, GCM_INVALIDATE_TEXTURE);
    rsxLoadVertexProgram(gcm, e->blit_vp, e->blit_vp_ucode);
    rsxLoadFragmentProgramLocation(gcm, e->blit_fp, e->blit_fp_offset, GCM_LOCATION_RSX);

    u8 unit = (e->blit_src_tex && e->blit_src_tex->index != 0xFFFFFFFFu) ? (u8)e->blit_src_tex->index : 0;
    gcmTexture rtt_tex = rtt->tex;
    rsxLoadTexture(gcm, unit, &rtt_tex);
    rsxTextureControl(gcm, unit, GCM_TRUE, 0 << 8, 12 << 8, GCM_TEXTURE_MAX_ANISO_1);
    rsxTextureFilter(gcm, unit, 0, GCM_TEXTURE_LINEAR, GCM_TEXTURE_LINEAR, GCM_TEXTURE_CONVOLUTION_QUINCUNX);
    rsxTextureWrapMode(gcm, unit, GCM_TEXTURE_CLAMP_TO_EDGE, GCM_TEXTURE_CLAMP_TO_EDGE,
                       GCM_TEXTURE_CLAMP_TO_EDGE, 0, GCM_TEXTURE_ZFUNC_LESS, 0);

    for (u8 a = 0; a < 16; a++) {
      rsxBindVertexArrayAttrib(gcm, a, 0, 0, 0, 0, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
    }
    rsxBindVertexArrayAttrib(gcm, 0, 0, e->blit_vb_offset + 0u,  sizeof(BlitVert), 4, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
    rsxBindVertexArrayAttrib(gcm, 8, 0, e->blit_vb_offset + 16u, sizeof(BlitVert), 2, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
    rsxDrawVertexArray(gcm, GCM_TYPE_TRIANGLES, 0, 6);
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
