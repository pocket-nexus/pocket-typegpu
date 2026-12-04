# pocket-typegpu Roadmap

This roadmap tracks the phased closure of all TypeGPU compatibility gaps across **Phase 2 (PS3 full-stack parity)** and **Phase 3 (PS Vita / 3DS / PSP multi-target hardware bring-up once device infra is ready)**.

Every Phase 2 milestone requires:
1. Compiler / runtime implementation with zero warnings (`-Wall -Wextra -Werror` on `ppu-gcc` and `spu-gcc`)
2. Automated compiler & codegen unit tests (`bun test` green)
3. Newly ported official TypeGPU examples compiled end-to-end and **verified live on real PlayStation 3 hardware (`1920×1080` HDMI captures)**
4. Updated `ROADMAP.md` progress ledger, `README.md` gallery/benchmarks, and clean commits pushed to `pocket-nexus/pocket-typegpu`

---

## Live Progress Ledger

| Milestone | Scope | Status | Verified Examples |
|---|---|---|---|
| **Phase 1 (Baseline)** | `'use gpu'` TS→WGSL→NV40/6×SPU compiler, standalone PS3 homebrew `TGPU00001`, 11 ported examples live @ 1080p | **DONE** (`c494270`) | 11 official examples (`triangle`, `caustics`, `centrifuge`, `ray-marching`, `vaporrave`, `boids`, `game-of-life`, `jelly-slider`, `clouds`, `slime-mold`, `phong-reflection`) |
| **M2.1 — Compiler & Frontend Leap** | Official `typegpu` `tgpu.resolve()` bridge + `tgpu.unroll`/`tgpu.accessor`/cross-file imports/`@typegpu/color`/`@typegpu/sdf` + `while`/`switch`/`continue`/early-`return` + `dpdx`/`dpdy`/`fwidth` (`DDX`/`DDY`) + `textureSampleLevel` (`TXL`) + `mat3x3f`/`mat4x4f` uniform packing + Peephole optimizer (**-28.4% FP instr**, 6324→4527) | **DONE** | **15 total** (+4 live PS3 verified: `perlin-noise` 30 FPS @ 720p, `gradient-tiles` 60 FPS @ 1080p, `oklab` 17 FPS @ 1080p, `disco` 30 FPS @ 720p; plus `jelly` 30→33 FPS & `ray-marching` 13→15 FPS) |
| **M2.2 — Full 3D RSX Pipeline, BindGroups, RTT & CubeMaps** | Generic `bindGroupLayout`/`createBindGroup`, Z24S8 `depthStencil`, `blend`, `cullMode`, arbitrary `vertexLayout` + 16/32-bit IndexBuffer, user Offscreen RTT / Ping-Pong, swizzled RSX hardware `CUBE` textures, VP+FP `mat4x4f`/`mat3x3f` | **DONE** | **19 total** (+4 live PS3 verified @ 1080p: `stencil` 30 FPS, `two-boxes` 44 FPS, `cubemap-reflection` **60 FPS**, `simple-shadow` 2-pass RTT 30 FPS) |
| **M2.3 — NV40 Code-Density Optimizer, 3D/Data Textures & Multi-Pass** | Empirical `cgcomp` probe (confirmed `CAL`/`RET` unimplemented in PSL1GHT `cgcomp` → built 9-pass 4-ch DSE/CSE/non-adj MAD/copy-rename/LICM optimizer, cutting heavy shaders 30–39% below raw), Morton-3D swizzled RSX `3D` textures (`GCM_TEXTURE_DIMS_3D`, `TEX/TXL 3D`) + Fragment Data Texture Packer, 3-Pass RTT post-processing | **DONE** | **22 total** (+3 live PS3 verified: `box-raytracing` 30 FPS @ 720p via 8×8×8 HW 3D tex, `triplanar-mapping` **60 FPS @ 1080p**, `blur` 3-pass separable RTT 30 FPS @ 1080p) |
| **M2.4 — Universal Cell 6×SPU Compute Engine** | Auto-generated multi-buffer 16 KiB chunked DMA dispatcher (1–8 buffers, zero manual per-kernel C glue), `buffer.read()` JS readback, `workgroupVar` + `workgroupBarrier()` multi-phase LS lowering, Cell SPU LL/SC hardware `atomic` ops (`mfc_getllar`/`mfc_putllc`), `tgpu_spu_worker.elf` 211.5 KiB / 256 KiB LS | **DONE** | **26 total** (+4 live PS3 verified @ 1080p: `matrix-multiplication` 6×SPU `0.81 ms` `ERR 0.0000` `VERIFIED OK`, `gravity` **60 FPS** `1.38 ms`, `confetti` **60 FPS** `0.12 ms`, `fluid-double-buffering` 5-pass **60 FPS** `1.41 ms`) |
| **Phase 3 — Vita / 3DS / PSP Backends** | `vita-gxm` (`psp2cgc` + NEON), `3ds-pica200` (`picasso` + 6-stage TEV synthesizer + ARM11), `psp-gu-vfpu` (VFPU streaming vertex + ME/VFPU compute + dynamic CLUT + soft-tile) | **DEFERRED** (awaiting unified handheld device infra) | Multi-console parity suite |

---

## Detailed Phase 2 Milestone Specifications

### M2.1 — Compiler & Frontend Leap
- **Official TypeGPU Bridge (`packages/pocket-typegpu/src/compiler/typegpu-bridge.ts`)**:
  - Support compiling shaders authored with `@typegpu/sdf`, `@typegpu/noise`, `@typegpu/color`, `tgpu.unroll`, `tgpu.accessor`, and cross-file helper imports (either via `tgpu.resolve()` integration or expanded TGSL module resolver with constant folding & `unroll` expansion).
- **Control Flow Completeness (`nv40-codegen.ts` + `wgsl-parser.ts`)**:
  - Structured early-`return` lowering inside `if`/`else`/`for` (eliminating trailing return overwrite bugs permanently).
  - `while (cond)` -> NV40 `LOOP` + inverted `ADDC`/`BRK`.
  - `switch (expr) { case ... }` -> `if / else if / else` lowering.
  - `continue` lowering inside loops.
- **NV40 Hardware Intrinsics & Optimizer (`nv40-codegen.ts`)**:
  - Hardware screen-space derivatives: `dpdx` (`DDX`), `dpdy` (`DDY`), `fwidth` (`|DDX| + |DDY|`).
  - Explicit-LOD texture sampling: `textureSampleLevel` (`TXL`).
  - `mat3x3f` / `mat4x4f` uniform packing & reflection (`packUniforms` support in JS runtime).
  - Peephole pass: redundant `MOV` copy-propagation & dead-move elimination (targeting 20–40% instruction reduction across existing shaders).
- **New Official Examples (PS3 Live Verified)**:
  - `rendering/perlin-noise` (procedural Perlin terrain/pattern + live grid/octaves)
  - `simple/gradient-tiles` (interactive tiled procedural color gradients)
  - `simple/oklab` (perceptually uniform Oklab vs sRGB gradient comparison via `@typegpu/color` math)
  - `rendering/disco` (vibrant animated procedural disco lighting / `fwidth` anti-aliased grid)

### M2.2 — Full 3D RSX Pipeline, BindGroups, RTT & CubeMaps
- **Native RSX Engine (`native/ps3/rsx_tgpu.{h,c}`, `tgpu_js.c`)**:
  - Generic multi-texture (`uTex0..uTex3`) & multi-uniform bind groups (`root.createBindGroup`).
  - Full RSX 3D pipeline state object: `depthTest`, `depthWrite`, `depthCompare`, `stencil` (`func`, `failOp`, `passOp`, `ref`, `mask`), `blend` (`alpha`, `additive`, `none`), `cullMode` (`back`, `front`, `none`), `topology` (`triangle-list`, `line-list`, `point-list`).
  - Arbitrary `vertexLayout` descriptor + persistent RSX VRAM vertex buffers + 16-bit/32-bit Index Buffers (`drawIndexed`).
  - User-created Offscreen Render Targets (arbitrary width/height color + Z24S8 depth RTTs) usable as input textures in subsequent passes (enabling Shadow Mapping and Multi-Pass rendering).
  - Native RSX hardware `GCM_TEXTURE_DIMS_CUBE` (`cubemap = GCM_TRUE`) texture upload & `textureSample` with `CUBE` target in `nv40-codegen.ts`.
- **New Official Examples (PS3 Live Verified)**:
  - `simple/stencil` (hardware Z24S8 stencil buffer masking)
  - `rendering/two-boxes` (3D perspective meshes with Z-buffer depth testing & `mat4x4f` MVP)
  - `rendering/cubemap-reflection` (3D reflective mesh sampling hardware RSX CubeMap)
  - `rendering/simple-shadow` (2-pass offscreen Shadow Map RTT + 3D shadowed scene)

### M2.3 — NV40 Subroutines (`CAL`/`RET`), 3D/Data Textures & Multi-Pass Post-Processing
- **Compiler (`nv40-codegen.ts`)**:
  - Verify and emit NV40 FP2.0 `CAL`/`RET` subroutines for multi-call helper functions so complex shaders stay well below `cgcomp`'s 1024-instruction ceiling.
  - Support RSX `3D` textures (`GCM_TEXTURE_DIMS_3D`, `TEX ..., 3D`) and automatic **Data Texture packing** for fragment-accessible `readonly storage` arrays (e.g. `box-raytracing` voxel grids).
- **New Official Examples (PS3 Live Verified)**:
  - `rendering/box-raytracing` (7×7×7 colored translucent voxel grid raytracing via Data Texture storage emulation)
  - `rendering/triplanar-mapping` (3D mesh triplanar procedural/texture blending using world normals)
  - `image-processing/blur` (2-pass separable offscreen RTT Gaussian blur)

### M2.4 — Universal Cell 6×SPU Compute Engine
- **SPU Compiler & Runtime (`spu-codegen.ts`, `tgpu_spu_worker.c`, `tgpu_spu.c`, `tgpu_js.c`)**:
  - Auto-generate complete SPU worker entrypoints per `@compute` kernel supporting arbitrary 1–8 storage buffers, chunked 16 KiB DMA streaming for buffers > 64 KB, and 1D/2D/3D workgroup dispatch — zero manual per-kernel C glue.
  - Expose `buffer.read()` async/sync readback from PS3 main RAM into QuickJS `Uint8Array`/`Float32Array` for GPU compute verification.
  - Compile `workgroupVar` + `workgroupBarrier()` into SPU 256 KB Local Store multi-phase workgroup execution.
  - Compile `atomicAdd`/`atomicMax`/`atomicMin`/`atomicCompareExchangeWeak` to Cell SPU lock-line DMA atomics (`mfc_getllar`/`mfc_putllc`).
- **New Official Examples (PS3 Live Verified)**:
  - `algorithms/matrix-multiplication` (6×SPU tiled matmul with `buffer.read()` numerical verification displayed on PS3 HUD)
  - `simulation/gravity` (6×SPU N-body orbital gravity simulation + RSX 3D rendering)
  - `simulation/confetti` (6×SPU 3D physics particles + RSX instanced ribbons)
  - `simulation/fluid-double-buffering` (6×SPU 2D Navier-Stokes velocity/pressure/advection ping-pong + RSX dye visualization)
