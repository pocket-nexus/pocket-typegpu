# pocket-typegpu Architecture & Multi-Target Vision

`pocket-typegpu` brings [TypeGPU](https://docs.swmansion.com/TypeGPU/) (type-safe GPU programming in TypeScript) to console and handheld platforms **without a browser and without WebGPU / wgpu** — starting with **PlayStation 3 (Cell 6×SPU + RSX NV40)** in Phase 1, and architected for **PS Vita**, **Nintendo 3DS**, and **PSP**.

---

## 1. End-to-End Compilation Pipeline

```
TypeGPU Source (TS / 'use gpu' / d.* / std.* / WGSL)
                 │
                 ▼
    ┌─────────────────────────┐
    │  TypeGPU / WGSL Parser  │  AST + Type Checker + Function Inliner
    │  & Typed TGPU-IR        │  + Struct Flattener + Uniform Reflection
    └────────────┬────────────┘
                 │
     ┌───────────┴───────────┬───────────────────────┬──────────────────────┐
     ▼                       ▼                       ▼                      ▼
┌──────────┐          ┌────────────┐          ┌─────────────┐        ┌─────────────┐
│ PS3 RSX  │          │ PS Vita    │          │ 3DS PICA200 │        │ PSP GU+VFPU │
│ + 6×SPU  │          │ SGX543MP4+ │          │ + ARM11     │        │ + MediaEng  │
│ [Phase 1]│          │ [Planned]  │          │ [Planned]   │        │ [Research]  │
└────┬─────┘          └─────┬──────┘          └──────┬──────┘        └──────┬──────┘
     │                      │                        │                      │
  VP2.0 / FP2.0          Cg / GLSL             .pica (picasso)        VFPU SIMD ASM
  + SPU C99              + NEON C99            + TEV Synthesizer      + GE TFX/CLUT
     │                      │                        │                      │
  cgcomp -a              psp2cgc               picasso + gcc          psp-gcc -mvfpu
  spu-gcc -O3            arm-vita-gcc
     │                      │                        │                      │
  .vpo/.fpo + .spu       .gxp + .elf           .shbin + TEV LUT       VFPU / SoftTile
```

---

## 2. Target Hardware Matrix & Compilation Strategies

### 2.1 PlayStation 3 (`ps3-rsx-spu`) — **Phase 1 Production Target**
| TypeGPU Feature | PS3 Hardware Mapping | Toolchain |
|---|---|---|
| `@vertex` shader | RSX NV40 Vertex Program (`!!VP2.0`, 16 attribs, 468 const vec4s) | `WGSL IR → NV40 VP2.0 → cgcomp -a → .vpo` |
| `@fragment` shader | RSX NV40 Fragment Program (`!!FP2.0`, 32 regs, hardware `LOOP`/`IF`/`BRK`/`TEX`/`SIN`/`COS`/`EX2`/`LG2`/`POW`/`LRP`) | `WGSL IR → NV40 FP2.0 → cgcomp -a → .fpo` |
| `@compute` shader | **Cell Broadband Engine 6×SPU** (6 × 3.2 GHz 128-bit SIMD cores, 256 KB Local Store + asynchronous MFC DMA) | `WGSL Compute IR → C99/SPU Kernel → spu-gcc -O3 → SPU ELF` |
| `storage` buffer | 128-byte aligned RSX-mapped Main RAM (`rsxAddressToOffset`), zero-copy between 6×SPU DMA and RSX vertex/texture fetch | Native `spu_tgpu` + `rsx_tgpu` |
| `uniform` buffer | Packed `float4` constant table (`uC0..uC31`) via compiler reflection JSON | Auto-packed in QuickJS runtime shim |
| `texture` / RTT | RSX 2D RGBA8 / Linear textures + offscreen RTT (360p/540p/720p/1080p) + RSX hardware bilinear upscale | Native `rsx_tgpu` |
| UI & Controls | PocketJS 3× Retina 1080p RSX HUD + DualShock 3 input + TCP DevShell | PocketJS PS3 runtime foundation |

### 2.2 PlayStation Vita (`vita-gxm`) — **Phase 2 Planned**
- **Vertex & Fragment**: WGSL IR → Cg (`sceGxm` profile) → `psp2cgc` → `.gxp` native PowerVR SGX543MP4+ binaries. Highest compatibility among handhelds (supports dynamic branching, 32-bit floats, MRT, instancing).
- **Compute**: WGSL Compute IR → ARMv7 NEON C99 (`arm-vita-eabi-gcc -mfpu=neon`) scheduled across 3 user Cortex-A9 cores via `sceKernelCreateThread`.

### 2.3 Nintendo 3DS (`3ds-pica200`) — **Phase 3 Planned**
- **Vertex**: WGSL Vertex IR → `picasso` `.pica` assembly (16 input regs, 96 float4 uniforms, full branching & loops).
- **Fragment (No Programmable Fragment Shader)**:
  - **Tier A — TEV Combiner Graph Synthesis**: Pattern-match fragment DAG into PICA200's 6-stage Texture Environment (TEV) combiner units (`MODULATE`, `ADD`, `INTERPOLATE`, `DOT3`) + hardware lighting LUTs (`D0/D1/SP/FR/RR/RG/RB`).
  - **Tier B — Vertex-Lifted Shading**: For smooth gradients/lighting exceeding 6 TEV stages, lift per-pixel expressions to high-density tessellated vertex shaders.
  - **Tier C — Baked LUT / Procedural Texture**: Pre-bake 1D/2D math expressions (e.g. `pow`, `smoothstep`, `perlin`) into 128×128 / 256×256 textures sampled by TEV.
- **Compute**: WGSL Compute IR → ARM11 MPCore C99 on Core 0 + Core 1 (with `APT_SetAppCpuTimeLimit`).

### 2.4 PlayStation Portable (`psp-gu-vfpu`) — **Extreme Compilation Research**
PSP's Graphics Engine (GE) is strictly fixed-function (no vertex shader, no fragment shader), **but** PSP has a 128-bit **VFPU** (4×4 matrix/vec4 SIMD coprocessor with hardware `vsin/vcos/vexp2/vlog2/vrsq/vdot`) plus a secondary 333 MHz **Media Engine (ME)** CPU.

Four automatic compilation tiers allow surprising TypeGPU coverage on PSP:
1. **Vertex Shader → VFPU Streaming Transform**: Compile WGSL `@vertex` into a tight VFPU assembly/C loop transforming vertices in scratchpad RAM (16 KB zero-wait SRAM) directly into GE `GU_TRANSFORM_2D` display lists. Works at 60 FPS for `triangle`, `boids`, `confetti`, and skinned meshes.
2. **Compute Shader → VFPU + Media Engine Kernel**: Compile WGSL `@compute` into 4-wide VFPU SIMD C99 kernels (running on main CPU or ME), writing directly to uncached GE VRAM vertex/texture buffers. Works natively for `boids`, `game-of-life`, `gravity`, `slime-mold`.
3. **Simple Fragment → GE Fixed-Function + Dynamic CLUT Synthesis**:
   - Map `mix` / tint / texture blending to `sceGuTexFunc` + `sceGuBlendFunc`.
   - **Dynamic CLUT (Palette) Trick**: For 1D/2D procedural color fields (gradients, caustics, plasma, Game of Life palettes), store index/phase in an 8-bit `GU_PSM_T8` texture and rewrite the 256-entry CLUT every frame on CPU/VFPU for zero-overdraw 60 FPS animated shading.
4. **Complex Procedural / Raymarching Fragment → Tile-Downsampled VFPU Soft-Shader + GE Hardware Upscale**:
   - Compile WGSL `@fragment` into a 4-pixel-at-a-time VFPU SIMD software pixel shader targeting a swizzled `120×68` or `160×90` buffer in VRAM, optionally with 2×2 checkerboard temporal reprojection (only 2,720–7,200 pixels/frame), then stretch to `480×272` using GE hardware bilinear filtering (`GU_LINEAR`).

---

## 3. Phase 1 Benchmark Examples on PS3

| # | Official TypeGPU Example | Core TypeGPU Features Exercised | PS3 Execution Pipeline |
|---|---|---|---|
| 1 | `simple/triangle` | `tgpu.const`, `$vertexIndex`, `std.mix`, `'use gpu'` helper inlining | RSX NV40 VP2.0 + FP2.0 (`1080p` 60 FPS) |
| 2 | `rendering/caustics` | `@typegpu/noise` (`perlin3d`), `mat2x2f`, `fract`, `pow`, `saturate`, live uniforms | RSX NV40 VP2.0 + FP2.0 (`720p→1080p`) |
| 3 | `rendering/xor-dev-centrifuge-2` | Dynamic raymarching loop, `atan2`, nested `cos`, `safeTanh`, interactive tunnel params | RSX NV40 FP2.0 Hardware `LOOP` (`540p/720p→1080p`) |
| 4 | `rendering/ray-marching` | `@typegpu/sdf` (`sdSphere`, `sdBoxFrame3d`, `sdPlane`), `d.struct`, `smoothShapeUnion`, `mat4x4f` rotation, soft shadows, normal gradient | RSX NV40 FP2.0 Hardware `LOOP` + `BRK` (`540p/720p→1080p`) |
| 5 | `simple/vaporrave` | SDF raymarching, volumetric `exp(-d)` glow accumulation, `tgpu.slot` (Circles / Grid shader variants), sky fog | RSX NV40 FP2.0 Multi-Variant Slot Dispatch |
| 6 | `simulation/boids` | `root.createGuardedComputePipeline`, ping-pong `storage` buffers, 1000-boid $O(N^2)$ flocking, instanced draw, 5 presets + 4 palettes | **Cell 6×SPU Compute ELF** + RSX NV40 Render (`1080p` 60 FPS) |
| 7 | `simulation/game-of-life` | 2D compute dispatch, ping-pong 2D storage grid, interactive brush drawing, zoom/pan fragment shader | **Cell 6×SPU 2D Compute ELF** + RSX Texture Sample (`1080p` 60 FPS) |
