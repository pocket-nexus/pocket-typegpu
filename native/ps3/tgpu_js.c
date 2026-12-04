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
  JS_SetPropertyStr(ctx, mod, "createTexture", JS_NewCFunction(ctx, js_create_texture, "createTexture", 4));
  JS_SetPropertyStr(ctx, mod, "syncGridToTexture", JS_NewCFunction(ctx, js_sync_grid_to_texture, "syncGridToTexture", 4));
  JS_SetPropertyStr(ctx, mod, "dispatchCompute", JS_NewCFunction(ctx, js_dispatch_compute, "dispatchCompute", 8));
  JS_SetPropertyStr(ctx, mod, "setRenderScale", JS_NewCFunction(ctx, js_set_render_scale, "setRenderScale", 1));
  JS_SetPropertyStr(ctx, mod, "beginFrame", JS_NewCFunction(ctx, js_begin_frame, "beginFrame", 4));
  JS_SetPropertyStr(ctx, mod, "draw", JS_NewCFunction(ctx, js_draw, "draw", 10));
  JS_SetPropertyStr(ctx, mod, "endFrame", JS_NewCFunction(ctx, js_end_frame, "endFrame", 0));
  JS_SetPropertyStr(ctx, mod, "nowMs", JS_NewCFunction(ctx, js_now_ms, "nowMs", 0));
  JS_SetPropertyStr(ctx, mod, "getStats", JS_NewCFunction(ctx, js_get_stats, "getStats", 0));
  JS_SetPropertyStr(ctx, global, "__tgpu", mod);
  JS_FreeValue(ctx, global);
  return true;
}
