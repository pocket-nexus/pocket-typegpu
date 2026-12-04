# pocket-typegpu

> **Bring [TypeGPU](https://docs.swmansion.com/TypeGPU/) (`'use gpu'` TypeScript shaders & compute) to consoles and handhelds with no browser and no WebGPU/wgpu — starting on real PlayStation 3 hardware (RSX NV40 + Cell 6×SPU).**

Built on top of the [PocketJS](https://github.com/pocket-nexus/pocketjs) native console runtime foundation, `pocket-typegpu` provides an end-to-end multi-target compilation toolchain (`'use gpu'` TypeScript → WGSL → hardware microcode & heterogeneous compute kernels) and a standalone PlayStation 3 homebrew (`TGPU00001: Pocket TypeGPU`) running **11 ported official TypeGPU examples live at 1080p HDMI output**.

---

## Live PlayStation 3 Hardware Gallery (`1920×1080` HDMI Captures)

All screenshots below are **real, unedited framebuffer captures** from a PlayStation 3 Slim (CECH-2512B, 4.81 CEX, RSX NV40 + 6× Cell SPU), compiled directly from [`examples/shaders/*.tgpu.ts`](examples/shaders/) with zero hand-written WGSL or assembly:

| `rendering/jelly-slider` (**30 FPS**, Beer-Lambert + Fresnel) | `rendering/ray-marching` (**13 FPS**, SDF + Soft Shadows) |
|---|---|
| ![Jelly Slider on PS3](docs/images/08-jelly-slider.jpg) | ![Ray Marching on PS3](docs/images/04-raymarching.jpg) |

| `rendering/xor-dev-centrifuge-2` (**15 FPS**, NV40 HW `LOOP`) | `simple/vaporrave` (**19 FPS**, `tgpu.slot` Grid / Circles) |
|---|---|
| ![XorDev Centrifuge 2 on PS3](docs/images/03-centrifuge.jpg) | ![Vaporrave Grid on PS3](docs/images/05b-vaporrave-grid.jpg) |

| `simulation/boids` (**60 FPS @ 1080p**, **6×SPU 8.44 ms**, 1000 Boids) | `simulation/game-of-life` (**60 FPS @ 1080p**, **6×SPU 0.47 ms**) |
|---|---|
| ![Boids 1000 on PS3](docs/images/06-boids.jpg) | ![Game of Life on PS3](docs/images/07-gameoflife.jpg) |

| `simulation/slime-mold` (**30 FPS @ 1080p**, **6×SPU 0.28 ms**, 2048 Agents) | `rendering/caustics` (**54 FPS @ 720p**, 3D Perlin + God Rays) |
|---|---|
| ![Physarum Slime Mold on PS3](docs/images/10-slime-mold.jpg) | ![Underwater Caustics on PS3](docs/images/02-caustics.jpg) |

| `rendering/phong-reflection` (**16 FPS @ 540p**, Blinn-Phong 3D) | `rendering/clouds` (**15 FPS @ 360p**, Volumetric FBM Sun Scattering) |
|---|---|
| ![Phong Reflection on PS3](docs/images/11-phong-reflection.jpg) | ![Volumetric Clouds on PS3](docs/images/09-clouds.jpg) |

| `simple/triangle` (**60 FPS @ 1080p**, `$vertexIndex` + `std.mix`) | `simple/vaporrave` (`tgpu.slot` Circles Variant, **18 FPS**) |
|---|---|
| ![Hello Triangle on PS3](docs/images/01-triangle.jpg) | ![Vaporrave Circles on PS3](docs/images/05-vaporrave-circles.jpg) |

---

## Compilation Pipeline

```
TypeScript ('use gpu' / d.* / std.* / tgpu.slot)   [examples/shaders/*.tgpu.ts]
                        │
                        ▼  tgsl-transpiler.ts (TypeScript AST Frontend)
                  Standard WGSL                     [generated/wgsl/*.wgsl]
                        │
                        ▼  wgsl-parser.ts (Typed AST + Inlining + Liveness)
         ┌──────────────┴──────────────────┬────────────────────┬────────────────────┐
         ▼                                 ▼                    ▼                    ▼
  PS3 RSX NV40 + 6×SPU              PS Vita GXM          3DS PICA200          PSP GU + VFPU
      [Phase 1: LIVE]                 [Planned]           [Planned]            [Research]
  ├─ nv40-codegen.ts                ├─ Cg -> psp2cgc     ├─ picasso .pica     ├─ VFPU vertex stream
  │   → !!VP2.0 / !!FP2.0           │   (.gxp shaders)   ├─ 6-stage TEV       ├─ ME/VFPU compute
  │   → cgcomp -a → .vpo/.fpo       └─ 3×Cortex-A9       │   synthesizer      ├─ Dynamic CLUT tricks
  └─ spu-codegen.ts                     NEON compute     └─ Dual ARM11        └─ 120×68 VFPU soft-tile
      → Cell SPU C99 → spu-gcc -O3                                               + GE bilinear upscale
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full multi-target hardware matrix and PSP no-shader extreme compilation strategies.

---

## Ported Official TypeGPU Examples — Real PS3 Benchmarks

| # | Official Example | Shader / Compute Compilation | Render Scale | Measured PS3 Hardware Perf |
|---|---|---|---|---|
| 1 | [`simple/triangle`](examples/shaders/triangle.tgpu.ts) | VP `45i/7r` · FP `9i/4r` | `1080p` | **60 FPS** (`16.7 ms`) |
| 2 | [`rendering/caustics`](examples/shaders/caustics.tgpu.ts) | VP `29i/6r` · FP `910i/17r` | `720p→1080p` | **54 FPS** (`18.5 ms`) / **60 FPS** @ 540p |
| 3 | [`rendering/xor-dev-centrifuge-2`](examples/shaders/centrifuge.tgpu.ts) | VP `24i/5r` · FP `131i/14r` (HW `LOOP`) | `360p→1080p` | **15 FPS** (`66.7 ms`, 42 steps) |
| 4 | [`rendering/ray-marching`](examples/shaders/raymarching.tgpu.ts) | VP `24i/5r` · FP `963i/26r` (HW `LOOP` + `BRK`) | `360p→1080p` | **13 FPS** (`76.6 ms`, 64+24 steps + bounding sphere) |
| 5 | [`simple/vaporrave`](examples/shaders/vaporrave.tgpu.ts) | 2× `tgpu.slot` FP (`242i` Circles / `230i` Grid) | `540p→1080p` | **18–19 FPS** (`52.6–55.1 ms`) |
| 6 | [`simulation/boids`](examples/shaders/boids.tgpu.ts) | **Cell 6×SPU `boids_sim` ELF** + RSX Instanced (`72i/8r`) | `1080p` | **60 FPS** (`16.7 ms`), **6×SPU `8.44 ms`** (1000 boids $O(N^2)$) |
| 7 | [`simulation/game-of-life`](examples/shaders/gameoflife.tgpu.ts) | **Cell 6×SPU `gol_step` 2D ELF** + RSX Tex (`94i/11r`) | `1080p` | **60 FPS** (`16.7 ms`), **6×SPU `0.47 ms`** (`128×128`) |
| 8 | [`rendering/jelly-slider`](examples/shaders/jelly-slider.tgpu.ts) | VP `24i/5r` · FP `986i/29r` (Refract SDF + Spring Physics) | `360p→1080p` | **30 FPS** (`33.3 ms`) |
| 9 | [`rendering/clouds`](examples/shaders/clouds.tgpu.ts) | VP `24i/5r` · FP `337i/19r` (26-step Volumetric FBM) | `360p→1080p` | **15 FPS** (`66.6 ms`) |
| 10 | [`simulation/slime-mold`](examples/shaders/slime-mold.tgpu.ts) | **Cell 6×SPU Physarum** (2048 agents + `128×128` diffusion) + RSX (`123i/12r`) | `1080p` | **30 FPS** (`33.4 ms`), **6×SPU `0.28 ms`** |
| 11 | [`rendering/phong-reflection`](examples/shaders/phong.tgpu.ts) | VP `24i/5r` · FP `520i/28r` (Blinn-Phong 3D SDF) | `540p→1080p` | **16 FPS** (`61.6 ms`) |

---

## Key Technical Highlights

1. **Real `'use gpu'` TypeScript Frontend (`tgsl-transpiler.ts`)**: Parses standard TypeScript shader functions containing `'use gpu'`, `d.struct`, `d.vec*`, `std.*`, `u.$` uniform dereferences, `tgpu.vertexFn`/`fragmentFn`/`computeFn`, and compile-time `tgpu.slot` specialization (used to emit separate RSX `.fpo` variants for Vaporrave's `Circles` and `Grid` floors).
2. **RSX NV40 Shader Compiler (`nv40-codegen.ts`)**: Performs full function inlining, struct flattening, per-statement liveness dead-register reclamation, zero-instruction lazy swizzles, float4 constant packing, uniform reflection metadata emission, and native NV40 hardware control flow (`LOOP` / `IF` / `ELSE` / `ADDC` / `BRK` — avoiding PSL1GHT `cgcomp`'s silent `SUBC` drop).
3. **Heterogeneous Cell 6×SPU Compute Backend (`spu-codegen.ts` + `tgpu_spu_worker.c`)**: Compiles WGSL `@compute` shaders into zero-warning `-O3` Cell SPU C99 kernels dispatched across all **6 hardware 3.2 GHz SPUs** via 16 KiB MFC DMA into Local Store SRAM, syncing straight into RSX VRAM vertex/texture buffers.
4. **Standalone PS3 Homebrew (`TGPU00001`)**: Builds an independent `EBOOT.BIN` + installable `pocket-typegpu-ps3.pkg` with dynamic `.vpo`/`.fpo` loading, `ppu-gcc` 13 strict-aliasing-safe FP uniform patching (`rsxInlineTransfer`), multi-resolution offscreen RTT upscaling (`360p`/`540p`/`720p`/`1080p`), crisp 3× Retina SolidJS telemetry HUD, and TCP DevShell live hot-reload.

---

## Repository Layout

```text
pocket-typegpu/
├── packages/pocket-typegpu/
│   └── src/
│       ├── compiler/
│       │   ├── tgsl-transpiler.ts   # 'use gpu' TypeScript -> WGSL frontend
│       │   ├── wgsl-ast.ts          # Typed WGSL AST
│       │   ├── wgsl-parser.ts       # Recursive-descent WGSL parser
│       │   ├── nv40-codegen.ts      # WGSL -> PS3 RSX NV40 (!!VP2.0 / !!FP2.0)
│       │   └── spu-codegen.ts       # WGSL @compute -> Cell 6xSPU C99 kernel
│       ├── backends/targets.ts      # PS3 / Vita / 3DS / PSP capability & audit layer
│       ├── runtime/                 # TypeGPU-compatible JS runtime shim (QuickJS)
│       └── cli.ts                   # End-to-end shader compiler & target auditor
├── examples/
│   ├── shaders/*.tgpu.ts            # 11 official TypeGPU examples in 'use gpu' TS
│   ├── catalog.ts                   # Example pipeline & feature manifest
│   └── runners.ts                   # Interactive DualShock 3 runners for all 11 demos
├── native/ps3/                      # Standalone PS3 Homebrew (TGPU00001)
│   ├── rsx_tgpu.{h,c}               # Dynamic RSX NV40 pipeline + multi-res RTT engine
│   ├── tgpu_spu.{h,c}               # Cell 6xSPU compute pool host controller
│   ├── tgpu_spu_worker.c            # 6xSPU worker executing compiled WGSL kernels
│   ├── tgpu_js.{h,c}                # QuickJS zero-copy TypedArray bridge
│   ├── main.c & Makefile            # EBOOT.BIN + pocket-typegpu-ps3.pkg builder
├── app/                             # PocketJS 3x Retina SolidJS PS3 showcase UI
├── tools/                           # Build & webMAN PS3 deployment scripts
├── tests/compiler.test.ts           # End-to-end TGSL -> WGSL -> NV40/SPU tests
└── docs/
    ├── ARCHITECTURE.md              # Multi-target architecture & PSP extreme tricks
    └── images/                      # Real 1080p PS3 hardware captures
```

---

## Quick Start

Requires [Bun](https://bun.sh), Docker (`hldtux/ps3dev:latest` for `cgcomp`/`ppu-gcc`/`spu-gcc`), and a sibling checkout of [`pocket-nexus/pocketjs`](https://github.com/pocket-nexus/pocketjs).

```bash
# 1. Run compiler & multi-target unit tests
bun test

# 2. Transpile all 11 'use gpu' TS examples -> WGSL -> NV40 (.vpo/.fpo) & Cell 6xSPU C99
bun run compile:shaders

# 3. Inspect PS3 / Vita / 3DS / PSP compatibility matrix
bun run audit:targets

# 4. Build PocketJS app bundle (.pkb) and standalone PS3 Homebrew (EBOOT.BIN + .pkg)
bun run build:app
bun run build:ps3

# 5. Deploy & launch standalone TGPU00001 homebrew on a CFW/HEN PS3 over LAN
PS3_IP=192.168.8.143 bun run deploy:ps3
```

### DualShock 3 Controls
- **`L1 / R1`**: Switch between all 11 official TypeGPU examples
- **`○` (Circle)**: Cycle live render scale (`1080p` / `720p` / `540p` / `360p` → 1080p RSX upscale)
- **`SELECT`**: Toggle 3× Retina telemetry HUD
- **`× / □ / △ / D-Pad / Sticks`**: Per-example live controls (drag Jelly Slider spring physics, swap Vaporrave `tgpu.slot` Circles/Grid, cycle Boids presets & palettes, paint live cells in Game of Life, orbit Ray Marching / Phong / Clouds, switch Physarum Slime Mold colonies)

---

## License

MIT
