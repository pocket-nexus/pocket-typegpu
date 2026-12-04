/* QuickJS zero-copy TypedArray bindings for pocket-typegpu (globalThis.__tgpu). */
#include "tgpu_js.h"
#include <string.h>
#include <sys/systime.h>

static tgpu_rsx *g_rsx = NULL;
static tgpu_spu *g_spu = NULL;

static const uint8_t *get_typed_bytes(JSContext *ctx, JSValueConst val,
                                      size_t *out_bytes, size_t *out_bpe) {
  size_t byte_off = 0, byte_len = 0, bpe = 0;
  JSValue ab = JS_GetTypedArrayBuffer(ctx, val, &byte_off, &byte_len, &bpe);
  if (JS_IsException(ab)) {
    JS_FreeValue(ctx, JS_GetException(ctx));
    return NULL;
  }
  size_t ab_len = 0;
  uint8_t *buf = JS_GetArrayBuffer(ctx, &ab_len, ab);
  JS_FreeValue(ctx, ab);
  if (!buf || byte_off + byte_len > ab_len) return NULL;
  if (out_bytes) *out_bytes = byte_len;
  if (out_bpe) *out_bpe = bpe;
  return buf + byte_off;
}

static uint8_t parse_cmp_str(const char *s, uint8_t def) {
  if (!s) return def;
  if (strcmp(s, "less") == 0) return TGPU_CMP_LESS;
  if (strcmp(s, "lequal") == 0 || strcmp(s, "less-equal") == 0) return TGPU_CMP_LEQUAL;
  if (strcmp(s, "greater") == 0) return TGPU_CMP_GREATER;
  if (strcmp(s, "gequal") == 0 || strcmp(s, "greater-equal") == 0) return TGPU_CMP_GEQUAL;
  if (strcmp(s, "equal") == 0) return TGPU_CMP_EQUAL;
  if (strcmp(s, "not-equal") == 0 || strcmp(s, "notequal") == 0) return TGPU_CMP_NOTEQUAL;
  if (strcmp(s, "always") == 0) return TGPU_CMP_ALWAYS;
  if (strcmp(s, "never") == 0) return TGPU_CMP_NEVER;
  return def;
}

static uint8_t parse_stencil_op_str(const char *s, uint8_t def) {
  if (!s) return def;
  if (strcmp(s, "keep") == 0) return TGPU_STENCIL_KEEP;
  if (strcmp(s, "zero") == 0) return TGPU_STENCIL_ZERO;
  if (strcmp(s, "replace") == 0) return TGPU_STENCIL_REPLACE;
  if (strcmp(s, "incr") == 0 || strcmp(s, "increment-clamp") == 0) return TGPU_STENCIL_INCR;
  if (strcmp(s, "decr") == 0 || strcmp(s, "decrement-clamp") == 0) return TGPU_STENCIL_DECR;
  if (strcmp(s, "invert") == 0) return TGPU_STENCIL_INVERT;
  return def;
}

static uint8_t parse_blend_str(const char *s, uint8_t def) {
  if (!s) return def;
  if (strcmp(s, "none") == 0) return TGPU_BLEND_NONE;
  if (strcmp(s, "alpha") == 0) return TGPU_BLEND_ALPHA;
  if (strcmp(s, "additive") == 0) return TGPU_BLEND_ADDITIVE;
  return def;
}

static uint8_t parse_cull_str(const char *s, uint8_t def) {
  if (!s) return def;
  if (strcmp(s, "none") == 0) return TGPU_CULL_NONE;
  if (strcmp(s, "back") == 0) return TGPU_CULL_BACK;
  if (strcmp(s, "front") == 0) return TGPU_CULL_FRONT;
  return def;
}

static uint8_t parse_front_face_str(const char *s, uint8_t def) {
  if (!s) return def;
  if (strcmp(s, "ccw") == 0) return TGPU_FRONT_CCW;
  if (strcmp(s, "cw") == 0) return TGPU_FRONT_CW;
  return def;
}

static uint8_t parse_topo_str(const char *s, uint8_t def) {
  if (!s) return def;
  if (strcmp(s, "triangle-list") == 0) return TGPU_TOPO_TRIANGLES;
  if (strcmp(s, "line-list") == 0) return TGPU_TOPO_LINES;
  if (strcmp(s, "point-list") == 0) return TGPU_TOPO_POINTS;
  return def;
}

static void parse_pipeline_state(JSContext *ctx, JSValueConst obj, TgpuPipelineState *st) {
  tgpu_rsx_default_state(st);
  if (!JS_IsObject(obj)) return;

  JSValue v;

  v = JS_GetPropertyStr(ctx, obj, "depthTest");
  if (!JS_IsUndefined(v)) st->depth_test = JS_ToBool(ctx, v) != 0;
  JS_FreeValue(ctx, v);

  v = JS_GetPropertyStr(ctx, obj, "depthWrite");
  if (!JS_IsUndefined(v)) st->depth_write = JS_ToBool(ctx, v) != 0;
  JS_FreeValue(ctx, v);

  v = JS_GetPropertyStr(ctx, obj, "depthCompare");
  if (JS_IsString(v)) {
    const char *s = JS_ToCString(ctx, v);
    st->depth_compare = parse_cmp_str(s, st->depth_compare);
    JS_FreeCString(ctx, s);
  }
  JS_FreeValue(ctx, v);

  v = JS_GetPropertyStr(ctx, obj, "colorWrite");
  if (JS_IsBool(v)) {
    st->color_write_mask = JS_ToBool(ctx, v) ? 0x0Fu : 0x00u;
  } else if (JS_IsNumber(v)) {
    uint32_t m = 0x0Fu;
    JS_ToUint32(ctx, &m, v);
    st->color_write_mask = (uint8_t)(m & 0x0Fu);
  }
  JS_FreeValue(ctx, v);

  v = JS_GetPropertyStr(ctx, obj, "blend");
  if (JS_IsString(v)) {
    const char *s = JS_ToCString(ctx, v);
    st->blend_mode = parse_blend_str(s, st->blend_mode);
    JS_FreeCString(ctx, s);
  }
  JS_FreeValue(ctx, v);

  v = JS_GetPropertyStr(ctx, obj, "cullMode");
  if (JS_IsString(v)) {
    const char *s = JS_ToCString(ctx, v);
    st->cull_mode = parse_cull_str(s, st->cull_mode);
    JS_FreeCString(ctx, s);
  }
  JS_FreeValue(ctx, v);

  v = JS_GetPropertyStr(ctx, obj, "frontFace");
  if (JS_IsString(v)) {
    const char *s = JS_ToCString(ctx, v);
    st->front_face = parse_front_face_str(s, st->front_face);
    JS_FreeCString(ctx, s);
  }
  JS_FreeValue(ctx, v);

  v = JS_GetPropertyStr(ctx, obj, "topology");
  if (JS_IsString(v)) {
    const char *s = JS_ToCString(ctx, v);
    st->topology = parse_topo_str(s, st->topology);
    JS_FreeCString(ctx, s);
  }
  JS_FreeValue(ctx, v);

  JSValue stObj = JS_GetPropertyStr(ctx, obj, "stencil");
  if (JS_IsObject(stObj)) {
    v = JS_GetPropertyStr(ctx, stObj, "enable");
    if (!JS_IsUndefined(v)) st->stencil_enable = JS_ToBool(ctx, v) != 0;
    JS_FreeValue(ctx, v);

    v = JS_GetPropertyStr(ctx, stObj, "func");
    if (JS_IsString(v)) {
      const char *s = JS_ToCString(ctx, v);
      st->stencil_func = parse_cmp_str(s, st->stencil_func);
      JS_FreeCString(ctx, s);
    }
    JS_FreeValue(ctx, v);

    v = JS_GetPropertyStr(ctx, stObj, "ref");
    if (JS_IsNumber(v)) {
      uint32_t u = 0;
      JS_ToUint32(ctx, &u, v);
      st->stencil_ref = (uint8_t)(u & 0xFFu);
    }
    JS_FreeValue(ctx, v);

    v = JS_GetPropertyStr(ctx, stObj, "readMask");
    if (JS_IsNumber(v)) {
      uint32_t u = 0xFFu;
      JS_ToUint32(ctx, &u, v);
      st->stencil_read_mask = (uint8_t)(u & 0xFFu);
    }
    JS_FreeValue(ctx, v);

    v = JS_GetPropertyStr(ctx, stObj, "writeMask");
    if (JS_IsNumber(v)) {
      uint32_t u = 0xFFu;
      JS_ToUint32(ctx, &u, v);
      st->stencil_write_mask = (uint8_t)(u & 0xFFu);
    }
    JS_FreeValue(ctx, v);

    v = JS_GetPropertyStr(ctx, stObj, "failOp");
    if (JS_IsString(v)) {
      const char *s = JS_ToCString(ctx, v);
      st->stencil_fail_op = parse_stencil_op_str(s, st->stencil_fail_op);
      JS_FreeCString(ctx, s);
    }
    JS_FreeValue(ctx, v);

    v = JS_GetPropertyStr(ctx, stObj, "zFailOp");
    if (JS_IsString(v)) {
      const char *s = JS_ToCString(ctx, v);
      st->stencil_zfail_op = parse_stencil_op_str(s, st->stencil_zfail_op);
      JS_FreeCString(ctx, s);
    }
    JS_FreeValue(ctx, v);

    v = JS_GetPropertyStr(ctx, stObj, "passOp");
    if (JS_IsString(v)) {
      const char *s = JS_ToCString(ctx, v);
      st->stencil_pass_op = parse_stencil_op_str(s, st->stencil_pass_op);
      JS_FreeCString(ctx, s);
    }
    JS_FreeValue(ctx, v);
  }
  JS_FreeValue(ctx, stObj);
}

/* __tgpu.createPipeline(vpoBytes: Uint8Array, fpoBytes: Uint8Array) -> number */
static JSValue js_create_pipeline(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 2) return JS_NewUint32(ctx, 0);
  size_t vp_len = 0, fp_len = 0;
  const uint8_t *vp = get_typed_bytes(ctx, argv[0], &vp_len, NULL);
  const uint8_t *fp = get_typed_bytes(ctx, argv[1], &fp_len, NULL);
  if (!vp || !fp || vp_len == 0 || fp_len == 0) return JS_NewUint32(ctx, 0);
  return JS_NewUint32(ctx, tgpu_rsx_create_pipeline(g_rsx, vp, vp_len, fp, fp_len));
}

/* __tgpu.createBuffer(byteSize: number) -> number */
static JSValue js_create_buffer(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 1) return JS_NewUint32(ctx, 0);
  uint32_t sz = 0;
  if (JS_ToUint32(ctx, &sz, argv[0]) != 0 || sz == 0) return JS_NewUint32(ctx, 0);
  return JS_NewUint32(ctx, tgpu_rsx_create_buffer(g_rsx, sz));
}

/* __tgpu.writeBuffer(bufId: number, offset: number, typedArray) -> boolean */
static JSValue js_write_buffer(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 3) return JS_FALSE;
  uint32_t id = 0, off = 0;
  if (JS_ToUint32(ctx, &id, argv[0]) != 0) return JS_FALSE;
  if (JS_ToUint32(ctx, &off, argv[1]) != 0) return JS_FALSE;
  size_t len = 0;
  const uint8_t *src = get_typed_bytes(ctx, argv[2], &len, NULL);
  if (!src || len == 0) return JS_FALSE;
  return JS_NewBool(ctx, tgpu_rsx_write_buffer(g_rsx, id, off, src, (uint32_t)len));
}

/* __tgpu.writeComputeBuffer(bufId: number, typedArray, offset?: number) -> boolean */
static JSValue js_write_compute_buffer(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 2) return JS_FALSE;
  uint32_t id = 0, off = 0;
  if (JS_ToUint32(ctx, &id, argv[0]) != 0) return JS_FALSE;
  if (argc >= 3 && !JS_IsUndefined(argv[2])) JS_ToUint32(ctx, &off, argv[2]);
  size_t len = 0;
  const uint8_t *src = get_typed_bytes(ctx, argv[1], &len, NULL);
  if (!src || len == 0) return JS_FALSE;
  return JS_NewBool(ctx, tgpu_rsx_write_buffer(g_rsx, id, off, src, (uint32_t)len));
}

/* __tgpu.readComputeBuffer(bufId: number, byteOffset?: number, byteLength?: number) -> ArrayBuffer | null */
static JSValue js_read_compute_buffer(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 1) return JS_NULL;
  uint32_t id = 0, off = 0, req_len = 0;
  if (JS_ToUint32(ctx, &id, argv[0]) != 0) return JS_NULL;
  if (argc >= 2 && !JS_IsUndefined(argv[1])) JS_ToUint32(ctx, &off, argv[1]);
  if (argc >= 3 && !JS_IsUndefined(argv[2])) JS_ToUint32(ctx, &req_len, argv[2]);
  uint32_t cap = 0;
  __asm__ volatile("sync" ::: "memory");
  const uint8_t *ptr = (const uint8_t *)tgpu_rsx_buffer_ptr(g_rsx, id, &cap);
  if (!ptr || off > cap) return JS_NULL;
  uint32_t len = (req_len > 0u) ? req_len : (cap - off);
  if (off + len > cap) len = cap - off;
  return JS_NewArrayBufferCopy(ctx, ptr + off, len);
}

/* __tgpu.uploadComputeBufferToVertexBuffer(bufId, vbufId, byteOffset?, byteLength?) -> boolean */
static JSValue js_upload_compute_to_vbuf(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 2) return JS_FALSE;
  uint32_t bid = 0, vbid = 0, off = 0, len = 0;
  if (JS_ToUint32(ctx, &bid, argv[0]) != 0) return JS_FALSE;
  if (JS_ToUint32(ctx, &vbid, argv[1]) != 0) return JS_FALSE;
  if (argc >= 3 && !JS_IsUndefined(argv[2])) JS_ToUint32(ctx, &off, argv[2]);
  if (argc >= 4 && !JS_IsUndefined(argv[3])) JS_ToUint32(ctx, &len, argv[3]);
  return JS_NewBool(ctx, tgpu_rsx_upload_buffer_to_vbuf(g_rsx, bid, vbid, off, len));
}

/* __tgpu.uploadComputeBufferToTexture(bufId, texId, w, h, mode) -> boolean */
static JSValue js_upload_compute_to_tex(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 5) return JS_FALSE;
  uint32_t bid = 0, tid = 0, w = 0, h = 0, mode = 0;
  if (JS_ToUint32(ctx, &bid, argv[0]) != 0) return JS_FALSE;
  if (JS_ToUint32(ctx, &tid, argv[1]) != 0) return JS_FALSE;
  if (JS_ToUint32(ctx, &w, argv[2]) != 0) return JS_FALSE;
  if (JS_ToUint32(ctx, &h, argv[3]) != 0) return JS_FALSE;
  if (JS_ToUint32(ctx, &mode, argv[4]) != 0) return JS_FALSE;
  return JS_NewBool(ctx, tgpu_rsx_upload_buffer_to_texture(g_rsx, bid, tid, w, h, mode));
}

/* __tgpu.uploadComputeBufferToTexture3D(bufId, texId, w, h, d, mode) -> boolean */
static JSValue js_upload_compute_to_tex3d(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 6) return JS_FALSE;
  uint32_t bid = 0, tid = 0, w = 0, h = 0, d = 0, mode = 0;
  if (JS_ToUint32(ctx, &bid, argv[0]) != 0) return JS_FALSE;
  if (JS_ToUint32(ctx, &tid, argv[1]) != 0) return JS_FALSE;
  if (JS_ToUint32(ctx, &w, argv[2]) != 0) return JS_FALSE;
  if (JS_ToUint32(ctx, &h, argv[3]) != 0) return JS_FALSE;
  if (JS_ToUint32(ctx, &d, argv[4]) != 0) return JS_FALSE;
  if (JS_ToUint32(ctx, &mode, argv[5]) != 0) return JS_FALSE;
  uint32_t cap = 0u;
  const void *src = tgpu_rsx_buffer_ptr(g_rsx, bid, &cap);
  if (!src || cap == 0u) return JS_FALSE;
  return JS_NewBool(ctx, tgpu_rsx_upload_buffer_to_texture3d(g_rsx, tid, src, cap, w, h, d, mode));
}

/* __tgpu.createVertexBuffer(typedArray) -> number */
static JSValue js_create_vertex_buffer(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 1) return JS_NewUint32(ctx, 0);
  if (JS_IsNumber(argv[0])) {
    uint32_t sz = 0;
    if (JS_ToUint32(ctx, &sz, argv[0]) != 0 || sz == 0) return JS_NewUint32(ctx, 0);
    return JS_NewUint32(ctx, tgpu_rsx_create_vertex_buffer(g_rsx, NULL, sz));
  }
  size_t len = 0;
  const uint8_t *src = get_typed_bytes(ctx, argv[0], &len, NULL);
  if (!src || len == 0) return JS_NewUint32(ctx, 0);
  return JS_NewUint32(ctx, tgpu_rsx_create_vertex_buffer(g_rsx, src, (uint32_t)len));
}

/* __tgpu.updateVertexBuffer(vbufId, offset, typedArray) -> boolean */
static JSValue js_update_vertex_buffer(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 3) return JS_FALSE;
  uint32_t id = 0, off = 0;
  if (JS_ToUint32(ctx, &id, argv[0]) != 0) return JS_FALSE;
  if (JS_ToUint32(ctx, &off, argv[1]) != 0) return JS_FALSE;
  size_t len = 0;
  const uint8_t *src = get_typed_bytes(ctx, argv[2], &len, NULL);
  if (!src || len == 0) return JS_FALSE;
  return JS_NewBool(ctx, tgpu_rsx_update_vertex_buffer(g_rsx, id, off, src, (uint32_t)len));
}

/* __tgpu.createIndexBuffer(typedArray, is32Bit?: boolean) -> number */
static JSValue js_create_index_buffer(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 1) return JS_NewUint32(ctx, 0);
  size_t len = 0, bpe = 0;
  const uint8_t *src = get_typed_bytes(ctx, argv[0], &len, &bpe);
  if (!src || len == 0) return JS_NewUint32(ctx, 0);
  bool is32 = argc >= 2 ? (JS_ToBool(ctx, argv[1]) != 0) : (bpe == 4u);
  return JS_NewUint32(ctx, tgpu_rsx_create_index_buffer(g_rsx, src, (uint32_t)len, is32));
}

/* __tgpu.createTexture(w: number, h: number, linear: boolean, repeat: boolean) -> number */
static JSValue js_create_texture(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 2) return JS_NewUint32(ctx, 0);
  uint32_t w = 0, h = 0;
  if (JS_ToUint32(ctx, &w, argv[0]) != 0 || JS_ToUint32(ctx, &h, argv[1]) != 0) return JS_NewUint32(ctx, 0);
  bool linear = argc >= 3 ? JS_ToBool(ctx, argv[2]) != 0 : false;
  bool repeat = argc >= 4 ? JS_ToBool(ctx, argv[3]) != 0 : false;
  return JS_NewUint32(ctx, tgpu_rsx_create_texture(g_rsx, w, h, linear, repeat));
}

/* __tgpu.uploadTexture(texId: number, rgbaBytes: Uint8Array) -> boolean */
static JSValue js_upload_texture(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 2) return JS_FALSE;
  uint32_t tid = 0;
  if (JS_ToUint32(ctx, &tid, argv[0]) != 0) return JS_FALSE;
  size_t len = 0;
  const uint8_t *src = get_typed_bytes(ctx, argv[1], &len, NULL);
  if (!src || len == 0) return JS_FALSE;
  return JS_NewBool(ctx, tgpu_rsx_upload_texture_rgba(g_rsx, tid, src, (uint32_t)len));
}

/* __tgpu.createCubeTexture(size: number, facesRgba: Uint8Array, linear?: boolean) -> number */
static JSValue js_create_cube_texture(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 2) return JS_NewUint32(ctx, 0);
  uint32_t sz = 0;
  if (JS_ToUint32(ctx, &sz, argv[0]) != 0 || sz == 0) return JS_NewUint32(ctx, 0);
  size_t len = 0;
  const uint8_t *src = get_typed_bytes(ctx, argv[1], &len, NULL);
  bool linear = argc >= 3 ? (JS_ToBool(ctx, argv[2]) != 0) : true;
  return JS_NewUint32(ctx, tgpu_rsx_create_cube_texture(g_rsx, sz, src, (uint32_t)len, linear));
}

/* __tgpu.uploadCubeTexture(texId: number, facesRgba: Uint8Array) -> boolean */
static JSValue js_upload_cube_texture(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 2) return JS_FALSE;
  uint32_t tid = 0;
  if (JS_ToUint32(ctx, &tid, argv[0]) != 0) return JS_FALSE;
  size_t len = 0;
  const uint8_t *src = get_typed_bytes(ctx, argv[1], &len, NULL);
  if (!src || len == 0) return JS_FALSE;
  return JS_NewBool(ctx, tgpu_rsx_upload_cube_texture(g_rsx, tid, src, (uint32_t)len));
}

/* __tgpu.createTexture3D(w, h, d, rgbaBytes, linear?, repeat?) -> number */
static JSValue js_create_texture_3d(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 4) return JS_NewUint32(ctx, 0);
  uint32_t w = 0, h = 0, d = 0;
  if (JS_ToUint32(ctx, &w, argv[0]) != 0 ||
      JS_ToUint32(ctx, &h, argv[1]) != 0 ||
      JS_ToUint32(ctx, &d, argv[2]) != 0) {
    return JS_NewUint32(ctx, 0);
  }
  size_t len = 0;
  const uint8_t *src = get_typed_bytes(ctx, argv[3], &len, NULL);
  bool linear = argc >= 5 ? (JS_ToBool(ctx, argv[4]) != 0) : false;
  bool repeat = argc >= 6 ? (JS_ToBool(ctx, argv[5]) != 0) : false;
  return JS_NewUint32(ctx, tgpu_rsx_create_texture_3d(g_rsx, w, h, d, src, (uint32_t)len, linear, repeat));
}

/* __tgpu.updateTexture3D(texId: number, rgbaBytes: Uint8Array) -> boolean */
static JSValue js_update_texture_3d(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 2) return JS_FALSE;
  uint32_t tid = 0;
  if (JS_ToUint32(ctx, &tid, argv[0]) != 0) return JS_FALSE;
  size_t len = 0;
  const uint8_t *src = get_typed_bytes(ctx, argv[1], &len, NULL);
  if (!src || len == 0) return JS_FALSE;
  return JS_NewBool(ctx, tgpu_rsx_upload_texture_3d(g_rsx, tid, src, (uint32_t)len));
}

/* __tgpu.createRenderTarget(w, h, withDepth?, linear?) -> { rtId, texId } | null */
static JSValue js_create_render_target(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 2) return JS_NULL;
  uint32_t w = 0, h = 0;
  if (JS_ToUint32(ctx, &w, argv[0]) != 0 || JS_ToUint32(ctx, &h, argv[1]) != 0) return JS_NULL;
  bool with_depth = argc >= 3 ? (JS_ToBool(ctx, argv[2]) != 0) : true;
  bool linear = argc >= 4 ? (JS_ToBool(ctx, argv[3]) != 0) : true;
  uint32_t tex_id = 0;
  uint32_t rt_id = tgpu_rsx_create_render_target(g_rsx, w, h, with_depth, linear, &tex_id);
  if (rt_id == 0) return JS_NULL;
  JSValue obj = JS_NewObject(ctx);
  JS_SetPropertyStr(ctx, obj, "rtId", JS_NewUint32(ctx, rt_id));
  JS_SetPropertyStr(ctx, obj, "texId", JS_NewUint32(ctx, tex_id));
  return obj;
}

/* __tgpu.beginRenderTarget(rtId, clearArgb, clearColor, clearDepth, clearStencil, stencilVal?) */
static JSValue js_begin_render_target(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 1) return JS_UNDEFINED;
  uint32_t rt_id = 0, argb = 0xFF000000u, sval = 0;
  JS_ToUint32(ctx, &rt_id, argv[0]);
  if (argc >= 2) JS_ToUint32(ctx, &argb, argv[1]);
  bool cc = argc >= 3 ? (JS_ToBool(ctx, argv[2]) != 0) : true;
  bool cd = argc >= 4 ? (JS_ToBool(ctx, argv[3]) != 0) : true;
  bool cs = argc >= 5 ? (JS_ToBool(ctx, argv[4]) != 0) : true;
  if (argc >= 6) JS_ToUint32(ctx, &sval, argv[5]);
  tgpu_rsx_begin_render_target(g_rsx, rt_id, argb, cc, cd, cs, (uint8_t)(sval & 0xFFu));
  return JS_UNDEFINED;
}

/* __tgpu.endRenderTarget() */
static JSValue js_end_render_target(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)ctx; (void)this_val; (void)argc; (void)argv;
  if (g_rsx) tgpu_rsx_end_render_target(g_rsx);
  return JS_UNDEFINED;
}

/* __tgpu.createCubeRenderTarget(size, withDepth?, linear?) -> { cubeRtId, texId } | null */
static JSValue js_create_cube_render_target(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 1) return JS_NULL;
  uint32_t sz = 0;
  if (JS_ToUint32(ctx, &sz, argv[0]) != 0 || sz == 0) return JS_NULL;
  bool with_depth = argc >= 2 ? (JS_ToBool(ctx, argv[1]) != 0) : true;
  bool linear = argc >= 3 ? (JS_ToBool(ctx, argv[2]) != 0) : false;
  uint32_t tex_id = 0;
  uint32_t cube_rt_id = tgpu_rsx_create_cube_render_target(g_rsx, sz, with_depth, linear, &tex_id);
  if (cube_rt_id == 0) return JS_NULL;
  JSValue obj = JS_NewObject(ctx);
  JS_SetPropertyStr(ctx, obj, "cubeRtId", JS_NewUint32(ctx, cube_rt_id));
  JS_SetPropertyStr(ctx, obj, "texId", JS_NewUint32(ctx, tex_id));
  return obj;
}

/* __tgpu.beginCubeRenderTargetFace(cubeRtId, face, clearArgb, clearColor, clearDepth) */
static JSValue js_begin_cube_render_target_face(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 2) return JS_UNDEFINED;
  uint32_t cube_rt_id = 0, face = 0, argb = 0xFFFFFFFFu;
  JS_ToUint32(ctx, &cube_rt_id, argv[0]);
  JS_ToUint32(ctx, &face, argv[1]);
  if (argc >= 3) JS_ToUint32(ctx, &argb, argv[2]);
  bool cc = argc >= 4 ? (JS_ToBool(ctx, argv[3]) != 0) : true;
  bool cd = argc >= 5 ? (JS_ToBool(ctx, argv[4]) != 0) : true;
  tgpu_rsx_begin_cube_render_target_face(g_rsx, cube_rt_id, face, argb, cc, cd);
  return JS_UNDEFINED;
}

/* __tgpu.endCubeRenderTargetFace(cubeRtId, face) */
static JSValue js_end_cube_render_target_face(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 2) return JS_UNDEFINED;
  uint32_t cube_rt_id = 0, face = 0;
  JS_ToUint32(ctx, &cube_rt_id, argv[0]);
  JS_ToUint32(ctx, &face, argv[1]);
  tgpu_rsx_end_cube_render_target_face(g_rsx, cube_rt_id, face);
  return JS_UNDEFINED;
}

/* __tgpu.clear(argb, clearColor, clearDepth, clearStencil, stencilVal?) */
static JSValue js_clear(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx) return JS_UNDEFINED;
  uint32_t argb = 0xFF000000u, sval = 0;
  if (argc >= 1) JS_ToUint32(ctx, &argb, argv[0]);
  bool cc = argc >= 2 ? (JS_ToBool(ctx, argv[1]) != 0) : true;
  bool cd = argc >= 3 ? (JS_ToBool(ctx, argv[2]) != 0) : true;
  bool cs = argc >= 4 ? (JS_ToBool(ctx, argv[3]) != 0) : true;
  if (argc >= 5) JS_ToUint32(ctx, &sval, argv[4]);
  tgpu_rsx_clear(g_rsx, argb, cc, cd, cs, (uint8_t)(sval & 0xFFu));
  return JS_UNDEFINED;
}

/* __tgpu.bindTexture(unit: 0..3, texId: number, linear?: boolean) */
static JSValue js_bind_texture(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 2) return JS_UNDEFINED;
  uint32_t unit = 0, tid = 0;
  if (JS_ToUint32(ctx, &unit, argv[0]) != 0) return JS_UNDEFINED;
  if (JS_ToUint32(ctx, &tid, argv[1]) != 0) return JS_UNDEFINED;
  int8_t lin = -1;
  if (argc >= 3 && !JS_IsUndefined(argv[2]) && !JS_IsNull(argv[2])) {
    lin = JS_ToBool(ctx, argv[2]) ? 1 : 0;
  }
  tgpu_rsx_bind_texture(g_rsx, unit, tid, lin);
  return JS_UNDEFINED;
}

/* __tgpu.setState(stateObj) */
static JSValue js_set_state(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx) return JS_UNDEFINED;
  TgpuPipelineState st;
  if (argc >= 1 && JS_IsObject(argv[0])) {
    parse_pipeline_state(ctx, argv[0], &st);
  } else {
    tgpu_rsx_default_state(&st);
  }
  tgpu_rsx_set_state(g_rsx, &st);
  return JS_UNDEFINED;
}

/* __tgpu.syncGridToTexture(texId, bufId, w, h) -> boolean */
static JSValue js_sync_grid_to_texture(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 4) return JS_FALSE;
  uint32_t tid = 0, bid = 0, w = 0, h = 0;
  if (JS_ToUint32(ctx, &tid, argv[0]) != 0) return JS_FALSE;
  if (JS_ToUint32(ctx, &bid, argv[1]) != 0) return JS_FALSE;
  if (JS_ToUint32(ctx, &w, argv[2]) != 0) return JS_FALSE;
  if (JS_ToUint32(ctx, &h, argv[3]) != 0) return JS_FALSE;
  return JS_NewBool(ctx, tgpu_rsx_sync_u32_grid_to_texture(g_rsx, tid, bid, w, h));
}

/* __tgpu.dispatchCompute(kernelId, dimX, dimY, uniformBytes, inBufId, outBufId, elemCount, elemBytes) -> boolean */
static JSValue js_dispatch_compute(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || !g_spu || argc < 8) return JS_FALSE;
  uint32_t kernel_id = 0, dim_x = 0, dim_y = 0, in_id = 0, out_id = 0, elem_count = 0, elem_bytes = 0;
  if (JS_ToUint32(ctx, &kernel_id, argv[0]) != 0) return JS_FALSE;
  if (JS_ToUint32(ctx, &dim_x, argv[1]) != 0) return JS_FALSE;
  if (JS_ToUint32(ctx, &dim_y, argv[2]) != 0) return JS_FALSE;
  size_t ulen = 0;
  const uint8_t *ubytes = get_typed_bytes(ctx, argv[3], &ulen, NULL);
  if (JS_ToUint32(ctx, &in_id, argv[4]) != 0) return JS_FALSE;
  if (JS_ToUint32(ctx, &out_id, argv[5]) != 0) return JS_FALSE;
  if (JS_ToUint32(ctx, &elem_count, argv[6]) != 0) return JS_FALSE;
  if (JS_ToUint32(ctx, &elem_bytes, argv[7]) != 0) return JS_FALSE;

  uint32_t in_cap = 0, out_cap = 0;
  void *in_ptr = tgpu_rsx_buffer_ptr(g_rsx, in_id, &in_cap);
  void *out_ptr = tgpu_rsx_buffer_ptr(g_rsx, out_id, &out_cap);
  if (!in_ptr || !out_ptr) return JS_FALSE;

  bool ok = tgpu_spu_dispatch(g_spu, kernel_id, dim_x, dim_y,
                              ubytes, ulen,
                              in_ptr, in_cap,
                              out_ptr, out_cap,
                              elem_count, elem_bytes);
  return JS_NewBool(ctx, ok);
}

/* __tgpu.dispatchComputeGeneric(kernelId, bufIdsArr, bufFlagsArr, paramsF32,
 *   wgX, wgY, wgZ, totalX?, totalY?, totalZ?, wgSizeX?, wgSizeY?, wgSizeZ?, writeElemBytes?) -> boolean */
static JSValue js_dispatch_compute_generic(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || !g_spu || argc < 7) return JS_FALSE;
  TgpuSpuGenericDispatch desc;
  memset(&desc, 0, sizeof desc);
  if (JS_ToUint32(ctx, &desc.kernel_id, argv[0]) != 0) return JS_FALSE;

  if (JS_IsArray(ctx, argv[1])) {
    JSValue lv = JS_GetPropertyStr(ctx, argv[1], "length");
    uint32_t n = 0;
    JS_ToUint32(ctx, &n, lv);
    JS_FreeValue(ctx, lv);
    if (n > TGPU_SPU_MAX_BUFFERS) n = TGPU_SPU_MAX_BUFFERS;
    desc.buf_count = n;
    for (uint32_t i = 0; i < n; i++) {
      JSValue el = JS_GetPropertyUint32(ctx, argv[1], i);
      uint32_t bid = 0;
      JS_ToUint32(ctx, &bid, el);
      JS_FreeValue(ctx, el);
      uint32_t cap = 0;
      void *ptr = tgpu_rsx_buffer_ptr(g_rsx, bid, &cap);
      if (!ptr) return JS_FALSE;
      desc.buf_ptrs[i] = ptr;
      desc.buf_bytes[i] = cap;
    }
  }

  if (JS_IsArray(ctx, argv[2])) {
    for (uint32_t i = 0; i < desc.buf_count; i++) {
      JSValue el = JS_GetPropertyUint32(ctx, argv[2], i);
      uint32_t fl = 0;
      if (JS_IsNumber(el)) JS_ToUint32(ctx, &fl, el);
      JS_FreeValue(ctx, el);
      desc.buf_flags[i] = fl;
    }
  }

  size_t plen = 0;
  const float *pptr = (const float *)get_typed_bytes(ctx, argv[3], &plen, NULL);
  if (pptr && plen >= 4u) {
    desc.params = pptr;
    desc.param_floats = (uint32_t)(plen / 4u);
  }

  JS_ToUint32(ctx, &desc.wg_x, argv[4]);
  JS_ToUint32(ctx, &desc.wg_y, argv[5]);
  JS_ToUint32(ctx, &desc.wg_z, argv[6]);
  if (argc >= 8 && !JS_IsUndefined(argv[7])) JS_ToUint32(ctx, &desc.total_x, argv[7]);
  if (argc >= 9 && !JS_IsUndefined(argv[8])) JS_ToUint32(ctx, &desc.total_y, argv[8]);
  if (argc >= 10 && !JS_IsUndefined(argv[9])) JS_ToUint32(ctx, &desc.total_z, argv[9]);
  if (argc >= 11 && !JS_IsUndefined(argv[10])) JS_ToUint32(ctx, &desc.wg_size_x, argv[10]);
  if (argc >= 12 && !JS_IsUndefined(argv[11])) JS_ToUint32(ctx, &desc.wg_size_y, argv[11]);
  if (argc >= 13 && !JS_IsUndefined(argv[12])) JS_ToUint32(ctx, &desc.wg_size_z, argv[12]);
  if (argc >= 14 && !JS_IsUndefined(argv[13])) JS_ToUint32(ctx, &desc.write_elem_bytes, argv[13]);

  return JS_NewBool(ctx, tgpu_spu_dispatch_generic(g_spu, &desc));
}

/* __tgpu.setRenderScale(mode: 0..3) */
static JSValue js_set_render_scale(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 1) return JS_UNDEFINED;
  uint32_t mode = 0;
  if (JS_ToUint32(ctx, &mode, argv[0]) == 0) {
    tgpu_rsx_set_render_scale(g_rsx, mode);
  }
  return JS_UNDEFINED;
}

/* __tgpu.beginFrame(r, g, b, a) */
static JSValue js_begin_frame(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx) return JS_UNDEFINED;
  double r = 0.0, g = 0.0, b = 0.0, a = 1.0;
  if (argc >= 1) JS_ToFloat64(ctx, &r, argv[0]);
  if (argc >= 2) JS_ToFloat64(ctx, &g, argv[1]);
  if (argc >= 3) JS_ToFloat64(ctx, &b, argv[2]);
  if (argc >= 4) JS_ToFloat64(ctx, &a, argv[3]);
  tgpu_rsx_begin_frame(g_rsx, (float)r, (float)g, (float)b, (float)a);
  return JS_UNDEFINED;
}

/* __tgpu.draw(pipeId, vertCount, instCount, vertBufId, instBufId, tex0Id, vpF32, vpSlots, fpF32, fpSlots) */
static JSValue js_draw(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 10) return JS_UNDEFINED;
  uint32_t pipe_id = 0, vcnt = 0, icnt = 1, vbid = 0, ibid = 0, tid = 0, vp_slots = 0, fp_slots = 0;
  if (JS_ToUint32(ctx, &pipe_id, argv[0]) != 0) return JS_UNDEFINED;
  if (JS_ToUint32(ctx, &vcnt, argv[1]) != 0) return JS_UNDEFINED;
  if (JS_ToUint32(ctx, &icnt, argv[2]) != 0) return JS_UNDEFINED;
  if (JS_ToUint32(ctx, &vbid, argv[3]) != 0) return JS_UNDEFINED;
  if (JS_ToUint32(ctx, &ibid, argv[4]) != 0) return JS_UNDEFINED;
  if (JS_ToUint32(ctx, &tid, argv[5]) != 0) return JS_UNDEFINED;
  size_t vp_bytes = 0, fp_bytes = 0;
  const float *vp_f = (const float *)get_typed_bytes(ctx, argv[6], &vp_bytes, NULL);
  JS_ToUint32(ctx, &vp_slots, argv[7]);
  const float *fp_f = (const float *)get_typed_bytes(ctx, argv[8], &fp_bytes, NULL);
  JS_ToUint32(ctx, &fp_slots, argv[9]);
  if (!vp_f || vp_bytes < vp_slots * 16u) vp_slots = 0;
  if (!fp_f || fp_bytes < fp_slots * 16u) fp_slots = 0;

  tgpu_rsx_draw(g_rsx, pipe_id, vcnt, icnt, vbid, ibid, tid, vp_f, vp_slots, fp_f, fp_slots);
  return JS_UNDEFINED;
}

/* __tgpu.draw3D(pipeId, vbufId, stride, attribsArr, ibufId, count, first,
 *               texIdsArr, vpF32, vpSlots, fpF32, fpSlots, stateObj?) */
static JSValue js_draw_3d(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val;
  if (!g_rsx || argc < 12) return JS_UNDEFINED;
  uint32_t pipe_id = 0, vbuf_id = 0, stride = 0, ibuf_id = 0, count = 0, first = 0;
  uint32_t vp_slots = 0, fp_slots = 0;
  if (JS_ToUint32(ctx, &pipe_id, argv[0]) != 0) return JS_UNDEFINED;
  JS_ToUint32(ctx, &vbuf_id, argv[1]);
  JS_ToUint32(ctx, &stride, argv[2]);

  TgpuVertexAttrib attribs[TGPU_MAX_VERTEX_ATTRIBS];
  uint32_t attrib_count = 0;
  if (JS_IsArray(ctx, argv[3])) {
    JSValue lenVal = JS_GetPropertyStr(ctx, argv[3], "length");
    uint32_t len = 0;
    JS_ToUint32(ctx, &len, lenVal);
    JS_FreeValue(ctx, lenVal);
    if (len > TGPU_MAX_VERTEX_ATTRIBS) len = TGPU_MAX_VERTEX_ATTRIBS;
    for (uint32_t i = 0; i < len; i++) {
      JSValue el = JS_GetPropertyUint32(ctx, argv[3], i);
      if (JS_IsObject(el)) {
        uint32_t vreg = 0, comps = 3, type = 0, off = 0;
        JSValue p;
        p = JS_GetPropertyStr(ctx, el, "vreg"); JS_ToUint32(ctx, &vreg, p); JS_FreeValue(ctx, p);
        p = JS_GetPropertyStr(ctx, el, "comps"); JS_ToUint32(ctx, &comps, p); JS_FreeValue(ctx, p);
        p = JS_GetPropertyStr(ctx, el, "offset"); JS_ToUint32(ctx, &off, p); JS_FreeValue(ctx, p);
        p = JS_GetPropertyStr(ctx, el, "type");
        if (JS_IsString(p)) {
          const char *ts = JS_ToCString(ctx, p);
          type = (ts && strcmp(ts, "u8") == 0) ? 1u : 0u;
          JS_FreeCString(ctx, ts);
        } else if (JS_IsNumber(p)) {
          JS_ToUint32(ctx, &type, p);
        }
        JS_FreeValue(ctx, p);
        memset(&attribs[attrib_count], 0, sizeof attribs[attrib_count]);
        attribs[attrib_count].vreg = (uint8_t)vreg;
        attribs[attrib_count].comps = (uint8_t)comps;
        attribs[attrib_count].type = (uint8_t)type;
        attribs[attrib_count].offset = (uint16_t)off;
        attrib_count++;
      }
      JS_FreeValue(ctx, el);
    }
  }

  JS_ToUint32(ctx, &ibuf_id, argv[4]);
  JS_ToUint32(ctx, &count, argv[5]);
  JS_ToUint32(ctx, &first, argv[6]);

  uint32_t tex_ids[TGPU_MAX_TEX_UNITS] = {0, 0, 0, 0};
  int8_t tex_lin[TGPU_MAX_TEX_UNITS] = {-1, -1, -1, -1};
  if (JS_IsArray(ctx, argv[7])) {
    JSValue lenVal = JS_GetPropertyStr(ctx, argv[7], "length");
    uint32_t len = 0;
    JS_ToUint32(ctx, &len, lenVal);
    JS_FreeValue(ctx, lenVal);
    if (len > TGPU_MAX_TEX_UNITS) len = TGPU_MAX_TEX_UNITS;
    for (uint32_t i = 0; i < len; i++) {
      JSValue el = JS_GetPropertyUint32(ctx, argv[7], i);
      if (JS_IsNumber(el)) {
        JS_ToUint32(ctx, &tex_ids[i], el);
      }
      JS_FreeValue(ctx, el);
    }
  }

  size_t vp_bytes = 0, fp_bytes = 0;
  const float *vp_f = (const float *)get_typed_bytes(ctx, argv[8], &vp_bytes, NULL);
  JS_ToUint32(ctx, &vp_slots, argv[9]);
  const float *fp_f = (const float *)get_typed_bytes(ctx, argv[10], &fp_bytes, NULL);
  JS_ToUint32(ctx, &fp_slots, argv[11]);
  if (!vp_f || vp_bytes < vp_slots * 16u) vp_slots = 0;
  if (!fp_f || fp_bytes < fp_slots * 16u) fp_slots = 0;

  TgpuPipelineState st;
  const TgpuPipelineState *st_ptr = NULL;
  if (argc >= 13 && JS_IsObject(argv[12])) {
    parse_pipeline_state(ctx, argv[12], &st);
    st_ptr = &st;
  }

  tgpu_rsx_draw_3d(g_rsx, pipe_id, vbuf_id, stride, attribs, attrib_count,
                   ibuf_id, count, first, tex_ids, tex_lin,
                   vp_f, vp_slots, fp_f, fp_slots, st_ptr);
  return JS_UNDEFINED;
}

/* __tgpu.endFrame() */
static JSValue js_end_frame(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)ctx; (void)this_val; (void)argc; (void)argv;
  if (g_rsx) tgpu_rsx_end_frame(g_rsx);
  return JS_UNDEFINED;
}

/* __tgpu.nowMs() -> number */
static JSValue js_now_ms(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val; (void)argc; (void)argv;
  u64 sec = 0, nsec = 0;
  sysGetCurrentTime(&sec, &nsec);
  double ms = (double)sec * 1000.0 + (double)nsec * 1e-6;
  return JS_NewFloat64(ctx, ms);
}

/* __tgpu.getStats() -> object */
static JSValue js_get_stats(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
  (void)this_val; (void)argc; (void)argv;
  TgpuRsxStats rs;
  TgpuSpuStats ss;
  tgpu_rsx_get_stats(g_rsx, &rs);
  tgpu_spu_get_stats(g_spu, &ss);
  JSValue obj = JS_NewObject(ctx);
  JS_SetPropertyStr(ctx, obj, "drawCalls", JS_NewUint32(ctx, rs.draw_calls));
  JS_SetPropertyStr(ctx, obj, "triangles", JS_NewUint32(ctx, rs.triangles));
  JS_SetPropertyStr(ctx, obj, "renderW", JS_NewUint32(ctx, rs.render_w));
  JS_SetPropertyStr(ctx, obj, "renderH", JS_NewUint32(ctx, rs.render_h));
  JS_SetPropertyStr(ctx, obj, "tvW", JS_NewUint32(ctx, rs.tv_w));
  JS_SetPropertyStr(ctx, obj, "tvH", JS_NewUint32(ctx, rs.tv_h));
  JS_SetPropertyStr(ctx, obj, "vramBytes", JS_NewUint32(ctx, rs.vram_bytes));
  JS_SetPropertyStr(ctx, obj, "gpuMs", JS_NewFloat64(ctx, rs.gpu_ms));
  JS_SetPropertyStr(ctx, obj, "pipelines", JS_NewUint32(ctx, rs.pipelines));
  JS_SetPropertyStr(ctx, obj, "activeSpus", JS_NewUint32(ctx, ss.active_spus));
  JS_SetPropertyStr(ctx, obj, "spuMs", JS_NewFloat64(ctx, ss.last_ms));
  JS_SetPropertyStr(ctx, obj, "spuDispatches", JS_NewUint32(ctx, ss.total_dispatches));
  return obj;
}

bool tgpu_js_install(JSContext *ctx, tgpu_rsx *rsx, tgpu_spu *spu) {
  if (!ctx || !rsx) return false;
  g_rsx = rsx;
  g_spu = spu;

  JSValue global = JS_GetGlobalObject(ctx);
  JSValue mod = JS_NewObject(ctx);
  JS_SetPropertyStr(ctx, mod, "createPipeline", JS_NewCFunction(ctx, js_create_pipeline, "createPipeline", 2));
  JS_SetPropertyStr(ctx, mod, "createBuffer", JS_NewCFunction(ctx, js_create_buffer, "createBuffer", 1));
  JS_SetPropertyStr(ctx, mod, "writeBuffer", JS_NewCFunction(ctx, js_write_buffer, "writeBuffer", 3));
  JS_SetPropertyStr(ctx, mod, "readBuffer", JS_NewCFunction(ctx, js_read_compute_buffer, "readBuffer", 3));
  JS_SetPropertyStr(ctx, mod, "createComputeBuffer", JS_NewCFunction(ctx, js_create_buffer, "createComputeBuffer", 1));
  JS_SetPropertyStr(ctx, mod, "writeComputeBuffer", JS_NewCFunction(ctx, js_write_compute_buffer, "writeComputeBuffer", 3));
  JS_SetPropertyStr(ctx, mod, "readComputeBuffer", JS_NewCFunction(ctx, js_read_compute_buffer, "readComputeBuffer", 3));
  JS_SetPropertyStr(ctx, mod, "uploadComputeBufferToVertexBuffer", JS_NewCFunction(ctx, js_upload_compute_to_vbuf, "uploadComputeBufferToVertexBuffer", 4));
  JS_SetPropertyStr(ctx, mod, "uploadComputeBufferToTexture", JS_NewCFunction(ctx, js_upload_compute_to_tex, "uploadComputeBufferToTexture", 5));
  JS_SetPropertyStr(ctx, mod, "uploadComputeBufferToTexture3D", JS_NewCFunction(ctx, js_upload_compute_to_tex3d, "uploadComputeBufferToTexture3D", 6));
  JS_SetPropertyStr(ctx, mod, "createVertexBuffer", JS_NewCFunction(ctx, js_create_vertex_buffer, "createVertexBuffer", 1));
  JS_SetPropertyStr(ctx, mod, "updateVertexBuffer", JS_NewCFunction(ctx, js_update_vertex_buffer, "updateVertexBuffer", 3));
  JS_SetPropertyStr(ctx, mod, "createIndexBuffer", JS_NewCFunction(ctx, js_create_index_buffer, "createIndexBuffer", 2));
  JS_SetPropertyStr(ctx, mod, "createTexture", JS_NewCFunction(ctx, js_create_texture, "createTexture", 4));
  JS_SetPropertyStr(ctx, mod, "uploadTexture", JS_NewCFunction(ctx, js_upload_texture, "uploadTexture", 2));
  JS_SetPropertyStr(ctx, mod, "createCubeTexture", JS_NewCFunction(ctx, js_create_cube_texture, "createCubeTexture", 3));
  JS_SetPropertyStr(ctx, mod, "uploadCubeTexture", JS_NewCFunction(ctx, js_upload_cube_texture, "uploadCubeTexture", 2));
  JS_SetPropertyStr(ctx, mod, "createTexture3D", JS_NewCFunction(ctx, js_create_texture_3d, "createTexture3D", 6));
  JS_SetPropertyStr(ctx, mod, "updateTexture3D", JS_NewCFunction(ctx, js_update_texture_3d, "updateTexture3D", 2));
  JS_SetPropertyStr(ctx, mod, "createRenderTarget", JS_NewCFunction(ctx, js_create_render_target, "createRenderTarget", 4));
  JS_SetPropertyStr(ctx, mod, "beginRenderTarget", JS_NewCFunction(ctx, js_begin_render_target, "beginRenderTarget", 6));
  JS_SetPropertyStr(ctx, mod, "endRenderTarget", JS_NewCFunction(ctx, js_end_render_target, "endRenderTarget", 0));
  JS_SetPropertyStr(ctx, mod, "createCubeRenderTarget", JS_NewCFunction(ctx, js_create_cube_render_target, "createCubeRenderTarget", 3));
  JS_SetPropertyStr(ctx, mod, "beginCubeRenderTargetFace", JS_NewCFunction(ctx, js_begin_cube_render_target_face, "beginCubeRenderTargetFace", 5));
  JS_SetPropertyStr(ctx, mod, "endCubeRenderTargetFace", JS_NewCFunction(ctx, js_end_cube_render_target_face, "endCubeRenderTargetFace", 2));
  JS_SetPropertyStr(ctx, mod, "clear", JS_NewCFunction(ctx, js_clear, "clear", 5));
  JS_SetPropertyStr(ctx, mod, "bindTexture", JS_NewCFunction(ctx, js_bind_texture, "bindTexture", 3));
  JS_SetPropertyStr(ctx, mod, "setState", JS_NewCFunction(ctx, js_set_state, "setState", 1));
  JS_SetPropertyStr(ctx, mod, "syncGridToTexture", JS_NewCFunction(ctx, js_sync_grid_to_texture, "syncGridToTexture", 4));
  JS_SetPropertyStr(ctx, mod, "dispatchCompute", JS_NewCFunction(ctx, js_dispatch_compute, "dispatchCompute", 8));
  JS_SetPropertyStr(ctx, mod, "dispatchComputeGeneric", JS_NewCFunction(ctx, js_dispatch_compute_generic, "dispatchComputeGeneric", 14));
  JS_SetPropertyStr(ctx, mod, "setRenderScale", JS_NewCFunction(ctx, js_set_render_scale, "setRenderScale", 1));
  JS_SetPropertyStr(ctx, mod, "beginFrame", JS_NewCFunction(ctx, js_begin_frame, "beginFrame", 4));
  JS_SetPropertyStr(ctx, mod, "draw", JS_NewCFunction(ctx, js_draw, "draw", 10));
  JS_SetPropertyStr(ctx, mod, "draw3D", JS_NewCFunction(ctx, js_draw_3d, "draw3D", 13));
  JS_SetPropertyStr(ctx, mod, "endFrame", JS_NewCFunction(ctx, js_end_frame, "endFrame", 0));
  JS_SetPropertyStr(ctx, mod, "nowMs", JS_NewCFunction(ctx, js_now_ms, "nowMs", 0));
  JS_SetPropertyStr(ctx, mod, "getStats", JS_NewCFunction(ctx, js_get_stats, "getStats", 0));
  JS_SetPropertyStr(ctx, global, "__tgpu", mod);
  JS_FreeValue(ctx, global);
  return true;
}
