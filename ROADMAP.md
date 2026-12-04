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
| **M2.4 — Universal Cell 6×SPU Compute Engine** | Auto-generated multi-buffer 16 KiB chunked DMA dispatcher (1–8 buffers, zero manual per-kernel C glue), `buffer.read()` JS readback, `workgroupVar` + `workgroupBarrier()` multi-phase LS lowering, Cell SPU LL/SC hardware `atomic` ops (`mfc_getllar`/`mfc_putllc`), `tgpu_spu_worker.elf` 211.5 KiB / 256 KiB LS | **DONE** (`d790656`) | **26 total** (+4 live PS3 verified @ 1080p: `matrix-multiplication` 6×SPU `0.81 ms` `ERR 0.0000` `VERIFIED OK`, `gravity` **60 FPS** `1.38 ms`, `confetti` **60 FPS** `0.12 ms`, `fluid-double-buffering` 5-pass **60 FPS** `1.41 ms`) |
| **M2.5 — Upstream `tgpu.resolve()` E2E, Live 6×SPU LL/SC Atomics & 3D Volume Compute** | Real upstream `TypeGPU` `tgpu.resolve()` E2E suite (5 tests), 6×SPU→RSX `3D` volume streaming (`uploadComputeBufferToTexture3D`), hardened Cell MFC LL/SC atomics w/ staggered exponential backoff (`tgpu_spu_worker.elf` 210.1 KiB / 256 KiB across 19 SPU kernels), VP2.0 `array<mat4x4f, 4>` bone skinning, `#06 boids` HUD fix | **DONE** | **30 total** (+4 live PS3 verified: `fluid-with-atomics` 6×SPU `0.37 ms` LL/SC 1536, `sort` 6×SPU `0.06 ms` `SORTED OK (512)`, `slime-mold-3d` 6×SPU `2.14 ms`→`32³` 3D tex 30 FPS, `mesh-skinning` 43 FPS @ 1080p) |
| **M2.6 — Multi-Pass 3D/GI: Cube Shadow Maps, Radiance Cascades, JFA & Liquid Glass** | Native RSX 6-face Cube Render Target (`6×128` linear+Z24S8→pipelined Morton `CUBE`), mid-frame FIFO guard (`ensure_fifo_space`) & VP/FP/attrib state caching, `TGPU_MAX_CMDS=256`/`USER_RTTS=16`, 4-pass 2D GI cascades, 8-pass GPU JFA ping-pong, 2-pass chromatic Liquid Glass | **DONE** | **34 total** (+4 live PS3 verified: `point-light-shadow` 6-face 360° 12 FPS @ 720p, `radiance-cascades` **30 FPS @ 1080p**, `jump-flood-voronoi` 8-pass **26 FPS @ 1080p**, `liquid-glass` **30 FPS @ 1080p**) |
| **M2.7 — Breaking the `cgcomp` 1024-Instr Wall (Native NV40 FP2.0 Assembler) & Flagships** | Native TypeScript NV40 FP2.0 128-bit `.fpo` assembler (`nv40-fp-assembler.ts`, verified **bit-for-bit identical** to `cgcomp -a -f` across all existing shaders & unlocking RSX's true **4,096-instr** hardware limit), full `docs/ARCHITECTURE.md` refresh | **DONE** | **36 total** (+2 >1024i native-assembled live PS3 flagships: `jelly-switch` **FP 2,184i/29r NAT4K @ 30 FPS**, `global-illumination` **FP 1,584i/31r NAT4K @ 20 FPS**) |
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

---

## Phase 2.5 — PS3 Ultimate Parity & 4096-Instruction Breakthrough

### M2.5 — Upstream `tgpu.resolve()` E2E, Live 6×SPU LL/SC Atomics & 3D Volume Compute
- **Real Upstream `typegpu` E2E Test Suite (`tests/upstream-resolve.test.ts`)**:
  - Import & run real upstream `TypeGPU/packages/typegpu` `tgpu.resolve()` directly inside automated tests, compiling unmodified upstream WGSL through `wgsl-parser.ts` → `nv40-codegen.ts` / `spu-codegen.ts` + real Docker `cgcomp -a` / `spu-gcc` verification.
- **6×SPU → RSX Hardware 3D Volume Texture Pipeline**:
  - Add `tgpu_rsx_upload_buffer_to_texture3d` in `native/ps3/rsx_tgpu.{h,c}` + `tgpu_js.c` + `runtime/index.ts` for real-time 3D Morton-swizzled upload from Cell 6×SPU compute buffers straight to `GCM_TEXTURE_DIMS_3D`.
- **Live PS3 Hardware Verification of Cell SPU MFC LL/SC Atomics + 4 New Official Examples (`26 → 30`)**:
  - `simulation/fluid-with-atomics` (live 6×SPU `atomicAdd`/`atomicMax` particle-to-grid FLIP/PIC fluid)
  - `algorithms/sort` (live 6×SPU parallel atomic histogram/radix sort with `buffer.read()` verification on HUD + RSX visualization)
  - `simulation/slime-mold-3d` (live 6×SPU 3D Physarum volume simulation → `32×32×32` RSX 3D Texture raymarched volume)
  - `simple/mesh-skinning` (VP2.0 `mat4x4f` bone palette + per-vertex bone weights/indices 3D skeletal animation)
- **Polish**: Fix `#06 boids` HUD right-edge text clipping.

### M2.6 — Multi-Pass 3D/GI: Cube Shadow Maps, Radiance Cascades, JFA & Liquid Glass
- **Omnidirectional 6-Face Cube Shadow Map RTT (`native/ps3/rsx_tgpu.{h,c}`)**:
  - Add 6-face CubeMap shadow target rendering (`createCubeRenderTarget` / `beginCubeRenderTargetFace`) for true 360° point-light shadows.
- **4 Flagship Multi-Pass Official Examples (`30 → 34`)**:
  - `rendering/point-light-shadow` (6-face omnidirectional cube shadow map in a 3D lit room)
  - `rendering/radiance-cascades` (multi-cascade 2D global illumination via RTT ping-pong + colored penumbras)
  - `algorithms/jump-flood-voronoi` (`log2(N)` RTT ping-pong Jump Flood Algorithm Voronoi & distance field)
  - `simple/liquid-glass` (2-pass RTT refractive chromatic dispersion & Fresnel liquid glass lens)

### M2.7 — Breaking the `cgcomp` 1024-Instr Wall (Native NV40 FP2.0 Assembler) & Flagships
- **Native NV40 FP2.0 128-Bit Microcode Assembler (`packages/pocket-typegpu/src/compiler/nv40-fp-assembler.ts`)**:
  - Bypass PSL1GHT `cgcomp -a -f`'s hardcoded ~1024-instruction segfault ceiling by emitting valid RSX `.fpo` binaries directly in TypeScript up to NV40's true **4096-instruction** hardware limit, cross-verified against `cgcomp -a -f` across all existing shaders and verified live on real PS3 RSX hardware (>1200-instr single-pass shader).
- **2 Ultra-Heavy Single-Pass Official Flagships (`34 → 36`)**:
  - `rendering/jelly-switch` (interactive 3D translucent spring-physics toggle switch with refraction & soft shadows)
  - `rendering/global-illumination` (real-time multi-bounce Cornell Box global illumination & color bleeding)
- **Documentation Refresh**: Update `docs/ARCHITECTURE.md` with the complete Phase 2 + Phase 2.5 compiler, RSX 3D/RTT/4096i assembler, and universal 6×SPU compute architecture, plus rebuilt `pocket-typegpu-ps3.pkg`.
