/* QuickJS bindings for pocket-typegpu PS3 native engine (globalThis.__tgpu). */
#pragma once
#include "rsx_tgpu.h"
#include "tgpu_spu.h"
#include <quickjs.h>
#include <stdbool.h>

bool tgpu_js_install(JSContext *ctx, tgpu_rsx *rsx, tgpu_spu *spu);
