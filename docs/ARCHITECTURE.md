# pocket-typegpu Architecture & Multi-Target Vision

`pocket-typegpu` brings [TypeGPU](https://docs.swmansion.com/TypeGPU/) (`'use gpu'` type-safe GPU programming & compute in TypeScript) to consoles and handhelds **without a browser and without WebGPU / wgpu** — fully realized on **PlayStation 3 (Cell 6×SPU + RSX NV40)** across **36 live-verified official TypeGPU examples**, and architected for **PS Vita**, **Nintendo 3DS**, and **PSP**.

---

## 1. End-to-End Compilation Pipeline

```
TypeScript ('use gpu' / d.* / std.* / tgpu.slot / tgpu.unroll / tgpu.accessor)
   OR unmodified upstream TypeGPU `tgpu.resolve()` WGSL
                 │
                 ▼  tgsl-transpiler.ts + typegpu-bridge.ts
           Standard WGSL  [generated/wgsl/*.wgsl]
                 │
                 ▼  wgsl-parser.ts (Typed AST + Alias/Bitcast + Structs)
     ┌───────────┴──────────────────────────────────────┬────────────────────┬────────────────────┐
     ▼                                                  ▼                    ▼                    ▼
┌─────────────────────────────────────────┐     ┌────────────┐      ┌─────────────┐      ┌─────────────┐
│ PS3 RSX NV40 + Cell 6×SPU               │     │ PS Vita    │      │ 3DS PICA200 │      │ PSP GU+VFPU │
│ [Phase 1 + 2 + 2.5 LIVE: 36 Examples]   │     │ SGX543MP4+ │      │ + ARM11     │      │ + MediaEng  │
└──────────┬──────────────────┬───────────┘     └─────┬──────┘      └──────┬──────┘      └──────┬──────┘
           │                  │                       │                    │                    │
    nv40-codegen.ts     spu-codegen.ts           Cg / GLSL           .pica (picasso)      VFPU SIMD ASM
  + 9-Pass Peephole    + Auto Multi-Buf DMA     + NEON C99          + TEV Synthesizer     + GE TFX/CLUT
  (DSE/CSE/MAD/LICM)   + workgroupBarrier()           │                    │                    │
           │           + MFC LL/SC Atomics       psp2cgc            picasso + gcc         psp-gcc -mvfpu
    ┌──────┴──────┐           │                  arm-vita-gcc
    ▼             ▼           ▼                       │                    │                    │
cgcomp -a   nv40-fp-    spu-gcc -O3              .gxp + .elf        .shbin + TEV LUT     VFPU / SoftTile
(<= 900i)   assembler   (210 KiB / 256 KiB LS)
            (up to 4096i!)
    │             │           │
    └──────┬──────┘           ▼
           ▼          tgpu_spu_worker.elf
     .vpo / .fpo      (19 Auto-Dispatched Kernels)
```

---

## 2. PlayStation 3 (`ps3-rsx-spu`) Production Architecture

### 2.1 Compiler Frontends & Unified Bridge
- **`tgsl-transpiler.ts`**: Parses `'use gpu'` TypeScript shader & compute functions supporting `d.struct`, `d.vec*`, `d.mat*`, `d.arrayOf`, `d.atomic`, `std.*`, `tgpu.slot` compile-time specialization, `tgpu.unroll(N, fn)`, `tgpu.accessor`, `tgpu.workgroupVar`, closure constant folding, relative cross-file helper imports, and automatic transitive injection for `@typegpu/color` and `@typegpu/sdf`.
- **`typegpu-bridge.ts`**: Accepts unmodified WGSL directly from real upstream `TypeGPU` (`tgpu.resolve()`) and routes vertex, fragment, and compute stages cleanly to `nv40-codegen.ts` and `spu-codegen.ts` (continuously verified in `tests/upstream-resolve.test.ts`).

### 2.2 RSX NV40 Shader Backend (`nv40-codegen.ts` + `nv40-peephole.ts` + `nv40-fp-assembler.ts`)
| Feature | NV40 Hardware Lowering | Notes |
|---|---|---|
| Control Flow | `LOOP`/`ENDLOOP`/`IF`/`ELSE`/`ENDIF`/`BRK`, `while`, `switch`, `continue`, structured early-`return` | Uses `ADDC RC.x, a, -b` everywhere to avoid PSL1GHT `cgcomp`'s silent `SUBC` drop |
| Uniforms & Matrices | Float4 constant packing (`c[0..39]`), VP2.0 & FP2.0 `mat3x3f`/`mat4x4f` + `array<mat4x4f, N>` bone palettes | Strict-aliasing-safe `rsxInlineTransfer` patching in `rsx_tgpu.c` (`ppu-gcc` 13 safe) |
| Derivatives & Sampling | `DDX`, `DDY`, `fwidth` (`|DDX|+|DDY|`), `TEX` & `TXL` across `2D`, `CUBE`, and `3D` targets | Hardware bilinear filtering + Fragment Data Texture storage packing |
| 9-Pass Optimizer (`nv40-peephole.ts`) | 4-channel CFG liveness DSE, self-MOV removal, forward copy-prop, scalar broadcast elision, CSE, backward copy-rename, non-adjacent `MUL+ADD→MAD`, LICM | Cuts total FP instruction count **28–39%** across heavy shaders |
| **Native 128-Bit FP2.0 Assembler (`nv40-fp-assembler.ts`)** | Direct TypeScript emitter producing valid PSL1GHT `rsxFragmentProgram` `.fpo` binaries up to RSX NV40's true **4,096-instruction** hardware ceiling | Verified **bit-for-bit identical** against `cgcomp -a -f` across all existing shaders; breaks `cgcomp`'s hardcoded ~1024-instruction segfault wall (`jelly-switch` **2,184i** @ 30 FPS & `global-illumination` **1,584i** @ 20 FPS live on PS3) |

### 2.3 Native RSX 3D & Multi-Pass Runtime (`native/ps3/rsx_tgpu.{h,c}`)
- **Full 3D Pipeline State**: Hardware `Z24S8` depth test/write/compare & stencil ops (`replace`/`equal`/`not-equal`), `blend` (`none`/`alpha`/`additive`), `cullMode`, `colorWrite` mask, `triangle-list`/`line-list`/`point-list`, persistent RSX VRAM VBOs + 16/32-bit IBOs (`rsxDrawIndexArray`), arbitrary `vertexLayout` attribute binding.
- **Textures & Offscreen RTTs**: Up to 4 simultaneous texture units, `16` user-created Offscreen RTTs (`GCM_SURFACE_A8R8G8B8` + `Z24S8`), Morton-2D swizzled `CUBE` textures, **6-Face Omnidirectional Cube Render Targets** (`6×128` linear+Z24S8 → pipelined zero-stall Morton swizzle), Morton-3D swizzled `GCM_TEXTURE_DIMS_3D` volume textures, and multi-resolution scaling (`360p`/`540p`/`720p`/`1080p` → 1080p hardware bilinear blit).
- **Multi-Pass Stability**: Mid-frame FIFO space guard (`ensure_fifo_space`), `rsxSetWaitForIdle` ROP drains between RTT passes, and redundant VP/FP/attribute bind caching (supporting 70+ draw multi-pass frames and 8-pass JFA ping-pong smoothly).

### 2.4 Universal Cell 6×SPU Compute Engine (`spu-codegen.ts` + `tgpu_spu_worker.c`)
- **Zero Manual Per-Kernel C Glue**: `spu-codegen.ts` automatically generates `enum TgpuSpuKernelId`, per-kernel `tg_dispatch_<name>` DMA wrappers (1–8 storage buffers, 16 KiB chunked MFC DMA streaming over a shared 96 KiB Local Store arena + 16 KiB direct-mapped out-of-core cache), and `tgpu_spu_dispatch_generated()` into `generated/spu/tgpu_generated_kernels.h`.
- **`workgroupVar` + `workgroupBarrier()`**: Lowered into multi-phase SPU Local Store execution splitting statements across barriers and hoisting cross-barrier per-invocation locals into `[WG_TOTAL]` LS arrays.
- **Hardened Cell MFC LL/SC Hardware Atomics**: `atomicAdd`/`Sub`/`Max`/`Min`/`CAS`/`Load`/`Store` compiled to 128-byte-aligned `mfc_getllar`/`mfc_putllc` lock-line reservations with `volatile` accesses, `spu_dsync()`, no-op `putllc` elision, and **per-SPU staggered exponential backoff** (eliminating 6-SPU hot-line livelock on real hardware).
- **Zero-Copy Compute ↔ RSX & JS Readback**: Direct C bridges (`uploadComputeBufferToVertexBuffer`, `uploadComputeBufferToTexture`, `uploadComputeBufferToTexture3D`) plus live `buffer.read()` JS readback verification (used by `matrix-multiplication` `ERR 0.0000` and `sort` `SORTED OK (512)`).
- **Tight Local Store Footprint**: `tgpu_spu_worker.elf` packs **19 auto-generated SPU compute kernels** into **210.1 KiB / 256 KiB LS** (~45.9 KiB stack headroom) under `spu-gcc -O3 -Wall -Wextra -Werror`.

---

## 3. Multi-Target Phase 3 Readiness (Handheld Backends)

### 3.1 PlayStation Vita (`vita-gxm`) — Planned
- **Vertex & Fragment**: WGSL AST → Cg (`sceGxm` profile) → `psp2cgc` → `.gxp` native PowerVR SGX543MP4+ binaries (dynamic branching, 32-bit floats, MRT, instancing).
- **Compute**: WGSL Compute AST → ARMv7 NEON C99 (`arm-vita-eabi-gcc -mfpu=neon`) scheduled across 3 user Cortex-A9 cores via `sceKernelCreateThread`.

### 3.2 Nintendo 3DS (`3ds-pica200`) — Planned
- **Vertex**: WGSL Vertex AST → `picasso` `.pica` assembly (16 input regs, 96 float4 uniforms, full branching & loops).
- **Fragment (No Programmable Fragment Shader)**:
  - **Tier A — TEV Combiner Graph Synthesis**: Pattern-match fragment DAG into PICA200's 6-stage Texture Environment (TEV) combiner units (`MODULATE`, `ADD`, `INTERPOLATE`, `DOT3`) + hardware lighting LUTs (`D0/D1/SP/FR/RR/RG/RB`).
  - **Tier B — Vertex-Lifted Shading**: Lift smooth per-pixel gradients/lighting exceeding 6 TEV stages to tessellated vertex shaders.
  - **Tier C — Baked LUT / Procedural Texture**: Pre-bake math expressions (`pow`, `smoothstep`, `perlin`) into 128×128 / 256×256 textures sampled by TEV.
- **Compute**: WGSL Compute AST → ARM11 MPCore C99 on Core 0 + Core 1 (with `APT_SetAppCpuTimeLimit`).

### 3.3 PlayStation Portable (`psp-gu-vfpu`) — Extreme Compilation Research
PSP's Graphics Engine (GE) is strictly fixed-function, **but** PSP has a 128-bit **VFPU** (`vsin/vcos/vexp2/vlog2/vrsq/vdot`) plus a secondary 333 MHz **Media Engine (ME)** CPU:
1. **Vertex Shader → VFPU Streaming Transform**: Transform vertices in 16 KB scratchpad SRAM straight into GE `GU_TRANSFORM_2D` display lists (60 FPS for `triangle`, `boids`, `confetti`, `mesh-skinning`).
2. **Compute Shader → VFPU + Media Engine Kernel**: 4-wide VFPU SIMD C99 kernels writing directly to GE VRAM vertex/texture buffers (`boids`, `game-of-life`, `gravity`, `slime-mold`).
3. **Simple Fragment → GE Fixed-Function + Dynamic CLUT Trick**: Store 1D/2D procedural color phases in an 8-bit `GU_PSM_T8` texture and rewrite the 256-entry CLUT every frame for zero-overdraw 60 FPS animated shading.
4. **Complex Procedural / Raymarching Fragment → Tile-Downsampled VFPU Soft-Shader + GE Hardware Upscale**: 4-pixel-at-a-time VFPU software shader targeting a swizzled `120×68` / `160×90` buffer (+ optional 2×2 checkerboard reprojection) stretched to `480×272` via GE `GU_LINEAR` hardware bilinear upscale.

---

## 4. Verified PlayStation 3 Showcase Summary (36 Official Examples)

- **15 Procedural / Raymarching / Material Rendering Examples** (including **2,184i** `jelly-switch` and **1,584i** `global-illumination` running natively past `cgcomp`'s 1024-instruction wall)
- **8 Full-3D RSX & Multi-Pass RTT Examples** (`stencil`, `two-boxes`, `cubemap-reflection`, `simple-shadow`, `triplanar-mapping`, `blur`, `point-light-shadow`, `radiance-cascades`, `jump-flood-voronoi`, `liquid-glass`, `mesh-skinning`)
- **10 Cell 6×SPU Compute Examples** (`boids`, `game-of-life`, `slime-mold`, `matrix-multiplication`, `gravity`, `confetti`, `fluid-double-buffering`, `fluid-with-atomics`, `sort`, `slime-mold-3d`) — spanning `workgroupVar`/`Barrier`, LL/SC hardware atomics, `buffer.read()` live verification, and 6×SPU → RSX `3D` volume streaming.
