/**
 * Live interactive runners for all 7 ported Official TypeGPU Examples on PS3.
 */

import {
  d,
  type CompiledPipelineInfo,
  type PocketTgpuRoot,
  type RenderScaleName,
} from '../packages/pocket-typegpu/src/runtime/index.ts';

export interface ExampleInput {
  dt: number;
  lx: number;
  ly: number;
  rx: number;
  ry: number;
  pressed: {
    cross: boolean;
    circle: boolean;
    square: boolean;
    triangle: boolean;
    up: boolean;
    down: boolean;
    left: boolean;
    right: boolean;
  };
  held: {
    cross: boolean;
    up: boolean;
    down: boolean;
    left: boolean;
    right: boolean;
  };
}

export interface RunningExample {
  readonly id: string;
  readonly shortName: string;
  readonly title: string;
  readonly officialPath: string;
  readonly pipelineBadge: string;
  readonly description: string;
  readonly defaultScale: RenderScaleName;
  readonly usesSpu: boolean;
  getPipelineInfo(): CompiledPipelineInfo;
  getStatusLine(): string;
  readonly getControlsHint: string;
  stepAndRender(input: ExampleInput): void;
}

const ASPECT = 16 / 9;

export function createPortedExamples(root: PocketTgpuRoot): RunningExample[] {
  // -------------------------------------------------------------------------
  // 1. simple/triangle — Official TypeGPU Hello Triangle
  // -------------------------------------------------------------------------
  const triPipe = root.createRenderPipeline('triangle');
  const triUniform = root.createUniform({ aspect: ASPECT, time: 0, spin: 0.0, scale: 1.0 });
  let triSpinOn = false;
  let triTime = 0;

  const triangleExample: RunningExample = {
    id: 'triangle',
    shortName: '1 Triangle',
    title: 'Hello Triangle (simple/triangle)',
    officialPath: 'simple/triangle',
    pipelineBadge: 'RSX NV40 VP2.0+FP2.0',
    description: 'tgpu.const array[vertexIndex] + std.mix(purple, blue) helper inlining',
    defaultScale: '1080p',
    usesSpu: false,
    getPipelineInfo: () => triPipe.info,
    getStatusLine: () => `SPIN ${triSpinOn ? 'ON' : 'OFF'} | SCALE ${triUniform.values.scale.toFixed(2)}`,
    getControlsHint: '[X] Spin  [Sticks] Scale',
    stepAndRender(inp) {
      if (inp.pressed.cross) triSpinOn = !triSpinOn;
      triTime += inp.dt;
      const nextScale = Math.max(0.5, Math.min(1.5, triUniform.values.scale - inp.ly * inp.dt * 0.8));
      triUniform.patch({
        aspect: ASPECT,
        time: triTime,
        spin: triSpinOn ? 0.9 : 0.0,
        scale: nextScale,
      });
      root.beginFrame([0.04, 0.05, 0.09, 1.0]);
      triPipe.withUniforms({ vp: triUniform }).draw(3);
      root.endFrame();
    },
  };

  // -------------------------------------------------------------------------
  // 2. rendering/caustics — Official Underwater Caustics + 3D Perlin + God Rays
  // -------------------------------------------------------------------------
  const causticsPipe = root.createRenderPipeline('caustics');
  const causticsVp = root.createUniform({ aspect: ASPECT, pad0: 0, pad1: 0, pad2: 0 });
  const causticsFp = root.createUniform({ time: 0, tileDensity: 10.0, godRayStrength: 1.0, fullScreen: 0 });
  let causticsTime = 0;

  const causticsExample: RunningExample = {
    id: 'caustics',
    shortName: '2 Caustics',
    title: 'Underwater Caustics (rendering/caustics)',
    officialPath: 'rendering/caustics',
    pipelineBadge: 'RSX NV40 3D PERLIN',
    description: 'Skewed pool tiles, 2-layer 3D noise caustics, depth fog & god rays',
    defaultScale: '720p',
    usesSpu: false,
    getPipelineInfo: () => causticsPipe.info,
    getStatusLine: () =>
      `TILES ${causticsFp.values.tileDensity.toFixed(0)} | GOD RAYS ${(causticsFp.values.godRayStrength * 100).toFixed(0)}%`,
    getControlsHint: '[D-Pad L/R] Tile Density  [X] God Rays',
    stepAndRender(inp) {
      causticsTime = (causticsTime + inp.dt) % 1000;
      if (inp.pressed.left) causticsFp.values.tileDensity = Math.max(5, causticsFp.values.tileDensity - 1);
      if (inp.pressed.right) causticsFp.values.tileDensity = Math.min(20, causticsFp.values.tileDensity + 1);
      if (inp.pressed.cross) causticsFp.values.godRayStrength = causticsFp.values.godRayStrength > 0.1 ? 0.0 : 1.0;
      causticsFp.patch({ time: causticsTime });

      root.beginFrame([0.02, 0.05, 0.12, 1.0]);
      causticsPipe.withUniforms({ vp: causticsVp, fp: causticsFp }).draw(3);
      root.endFrame();
    },
  };

  // -------------------------------------------------------------------------
  // 3. rendering/xor-dev-centrifuge-2 — Official XorDev Centrifuge 2
  // -------------------------------------------------------------------------
  const centPipe = root.createRenderPipeline('centrifuge');
  const centPalettes = [
    { name: 'CYBER', col: d.vec3f(0.2, 0.0, 0.33) },
    { name: 'PLASMA', col: d.vec3f(0.35, 0.12, 0.25) },
    { name: 'EMERALD', col: d.vec3f(0.05, 0.28, 0.22) },
    { name: 'SOLAR', col: d.vec3f(0.38, 0.18, 0.03) },
  ];
  let centPalIdx = 0;
  let centTime = 0;
  let centCamX = 0;
  let centCamY = -7;
  const centFp = root.createUniform({
    time: 0,
    aspectRatio: ASPECT,
    cameraPos: d.vec2f(0, -7),
    tunnelDepth: 42,
    bigStrips: 10,
    smallStrips: 5,
    dollyZoom: 0.2,
    color: centPalettes[0]!.col,
  });

  const centrifugeExample: RunningExample = {
    id: 'centrifuge',
    shortName: '3 Centrifuge',
    title: 'XorDev Centrifuge 2 (xor-dev-centrifuge-2)',
    officialPath: 'rendering/xor-dev-centrifuge-2',
    pipelineBadge: 'RSX NV40 HW LOOP',
    description: 'Raymarched centrifugal tunnel: atan2, nested cos & safeTanh on NV40 LOOP',
    defaultScale: '360p',
    usesSpu: false,
    getPipelineInfo: () => centPipe.info,
    getStatusLine: () =>
      `DEPTH ${centFp.values.tunnelDepth} | STRIPS ${centFp.values.bigStrips.toFixed(0)} | ${centPalettes[centPalIdx]!.name}`,
    getControlsHint: '[Stick] Cam  [D-Pad] Depth/Strips  [X] Palette',
    stepAndRender(inp) {
      centTime = (centTime + inp.dt) % 1000;
      centCamX = Math.max(-8, Math.min(8, centCamX + inp.lx * inp.dt * 6));
      centCamY = Math.max(-9, Math.min(9, centCamY - inp.ly * inp.dt * 6));
      if (inp.pressed.up) centFp.values.tunnelDepth = Math.min(64, centFp.values.tunnelDepth + 4);
      if (inp.pressed.down) centFp.values.tunnelDepth = Math.max(16, centFp.values.tunnelDepth - 4);
      if (inp.pressed.right) centFp.values.bigStrips = Math.min(24, centFp.values.bigStrips + 2);
      if (inp.pressed.left) centFp.values.bigStrips = Math.max(4, centFp.values.bigStrips - 2);
      if (inp.pressed.cross) {
        centPalIdx = (centPalIdx + 1) % centPalettes.length;
      }
      centFp.patch({
        time: centTime,
        aspectRatio: ASPECT,
        cameraPos: d.vec2f(centCamX, centCamY),
        color: centPalettes[centPalIdx]!.col,
      });

      root.beginFrame([0.0, 0.0, 0.0, 1.0]);
      centPipe.withUniforms({ fp: centFp }).draw(3);
      root.endFrame();
    },
  };

  // -------------------------------------------------------------------------
  // 4. rendering/ray-marching — Official SDF Ray Marching + Soft Shadows
  // -------------------------------------------------------------------------
  const rmPipe = root.createRenderPipeline('raymarching');
  let rmTime = 0.8;
  let rmYaw = 0;
  let rmPitch = -0.06;
  let rmPaused = false;
  const rmFp = root.createUniform({
    time: rmTime,
    aspect: ASPECT,
    camYaw: rmYaw,
    camPitch: rmPitch,
    s1Off: d.vec4f(0, 0, 0, 0),
    s2Off: d.vec4f(0, 0, 0, 0),
    rotTrig: d.vec4f(1, 0, 1, 0),
  });

  const raymarchingExample: RunningExample = {
    id: 'raymarching',
    shortName: '4 RayMarch',
    title: 'SDF Ray Marching (rendering/ray-marching)',
    officialPath: 'rendering/ray-marching',
    pipelineBadge: 'RSX NV40 SDF+SHADOW',
    description: 'sdBoxFrame3d + smoothUnion spheres, checker floor & soft shadows',
    defaultScale: '360p',
    usesSpu: false,
    getPipelineInfo: () => rmPipe.info,
    getStatusLine: () => `T=${rmTime.toFixed(1)}s | ${rmPaused ? 'PAUSED' : 'ORBITING'} | 64+24 STEPS`,
    getControlsHint: '[Stick] Look  [X] Pause  [SQR] Reset Cam',
    stepAndRender(inp) {
      if (inp.pressed.cross) rmPaused = !rmPaused;
      if (inp.pressed.square) { rmYaw = 0; rmPitch = -0.06; }
      if (!rmPaused) rmTime = (rmTime + inp.dt) % 1000;
      rmYaw = Math.max(-0.8, Math.min(0.8, rmYaw + inp.lx * inp.dt * 1.1));
      rmPitch = Math.max(-0.45, Math.min(0.45, rmPitch + inp.ly * inp.dt * 0.8));

      const t = rmTime;
      rmFp.patch({
        time: t,
        aspect: ASPECT,
        camYaw: rmYaw,
        camPitch: rmPitch,
        s1Off: d.vec4f(Math.cos(t * 2) * 0.8, Math.sin(t * 3) * 0.3, Math.sin(t * 2) * 0.8, 0),
        s2Off: d.vec4f(
          Math.cos(t * 2 + 3.14159) * 0.8,
          Math.sin(t * 3 + 1.5708) * 0.3,
          Math.sin(t * 2 + 3.14159) * 0.8,
          0,
        ),
        rotTrig: d.vec4f(Math.cos(-t * 0.6), Math.sin(-t * 0.6), Math.cos(-t), Math.sin(-t)),
      });

      root.beginFrame([0.7, 0.8, 0.9, 1.0]);
      rmPipe.withUniforms({ fp: rmFp }).draw(3);
      root.endFrame();
    },
  };

  // -------------------------------------------------------------------------
  // 5. simple/vaporrave — Official Vaporrave (Circles & Grid tgpu.slot variants)
  // -------------------------------------------------------------------------
  const vaporCirclesPipe = root.createRenderPipeline('vaporrave_circles');
  const vaporGridPipe = root.createRenderPipeline('vaporrave_grid');
  const vaporColors = [
    { name: 'COBALT', col: d.vec4f(0.0, 0.25, 1.0, 1.0) },
    { name: 'CYAN', col: d.vec4f(0.0, 0.85, 1.0, 1.0) },
    { name: 'HOT PINK', col: d.vec4f(1.0, 0.12, 0.65, 1.0) },
    { name: 'SOLAR', col: d.vec4f(1.0, 0.55, 0.08, 1.0) },
  ];
  let vaporMode: 'circles' | 'grid' = 'circles';
  let vaporColorIdx = 0;
  let vaporFloorAngle = 0;
  let vaporSphereAngle = 0;
  let vaporGlow = 0.26;
  const vaporFp = root.createUniform({
    floorAngle: 0,
    sphereAngle: 0,
    glowIntensity: vaporGlow,
    aspect: ASPECT,
    sphereColor: vaporColors[0]!.col,
  });

  const vaporraveExample: RunningExample = {
    id: 'vaporrave',
    shortName: '5 Vaporrave',
    title: 'Vaporrave Neon (simple/vaporrave)',
    officialPath: 'simple/vaporrave',
    pipelineBadge: 'RSX NV40 TGPU.SLOT',
    description: 'Displaced breathing SDF sphere + exp(-d) glow + hot-swappable floor slot',
    defaultScale: '540p',
    usesSpu: false,
    getPipelineInfo: () => (vaporMode === 'circles' ? vaporCirclesPipe.info : vaporGridPipe.info),
    getStatusLine: () =>
      `SLOT: ${vaporMode.toUpperCase()} | GLOW ${(vaporGlow * 100).toFixed(0)}% | ${vaporColors[vaporColorIdx]!.name}`,
    getControlsHint: '[X] Slot Circles/Grid  [SQR] Color  [D-Pad U/D] Glow',
    stepAndRender(inp) {
      if (inp.pressed.cross) vaporMode = vaporMode === 'circles' ? 'grid' : 'circles';
      if (inp.pressed.square) vaporColorIdx = (vaporColorIdx + 1) % vaporColors.length;
      if (inp.pressed.up) vaporGlow = Math.min(0.65, vaporGlow + 0.04);
      if (inp.pressed.down) vaporGlow = Math.max(0.05, vaporGlow - 0.04);

      vaporFloorAngle = (vaporFloorAngle + inp.dt * 0.45) % 628.318;
      vaporSphereAngle = (vaporSphereAngle + inp.dt * 1.1) % 628.318;
      vaporFp.patch({
        floorAngle: vaporFloorAngle,
        sphereAngle: vaporSphereAngle,
        glowIntensity: vaporGlow,
        aspect: ASPECT,
        sphereColor: vaporColors[vaporColorIdx]!.col,
      });

      root.beginFrame([0.1, 0.0, 0.2, 1.0]);
      const activePipe = vaporMode === 'circles' ? vaporCirclesPipe : vaporGridPipe;
      activePipe.withUniforms({ fp: vaporFp }).draw(3);
      root.endFrame();
    },
  };

  // -------------------------------------------------------------------------
  // 6. simulation/boids — Official 1000-Boid Flocking (Cell 6xSPU + RSX)
  // -------------------------------------------------------------------------
  const BOID_COUNT = 1000;
  const BOID_SIZE = 0.032;
  const boidsRenderPipe = root.createRenderPipeline('boids');
  const boidsComputePipe = root.createGuardedComputePipeline('boids_sim');

  const boidVertBuf = root.createBuffer(
    3 * 2 * 4,
    new Float32Array([
      0.0, BOID_SIZE,
      -BOID_SIZE * 0.52, -BOID_SIZE * 0.52,
      BOID_SIZE * 0.52, -BOID_SIZE * 0.52,
    ]),
  );
  const boidBufs = [
    root.createBuffer(BOID_COUNT * 16),
    root.createBuffer(BOID_COUNT * 16),
  ];

  const boidPresets = [
    { name: 'BIRDS',      sepD: 0.05,  sepS: 0.001, aliD: 0.3,   aliS: 0.01,  cohD: 0.3,   cohS: 0.001 },
    { name: 'MOSQUITOES', sepD: 0.02,  sepS: 0.01,  aliD: 0.0,   aliS: 0.0,   cohD: 0.177, cohS: 0.011 },
    { name: 'BLOBS',      sepD: 0.033, sepS: 0.051, aliD: 0.047, aliS: 0.1,   cohD: 0.3,   cohS: 0.013 },
    { name: 'PARTICLES',  sepD: 0.035, sepS: 1.0,   aliD: 0.0,   aliS: 0.0,   cohD: 0.0,   cohS: 0.0   },
    { name: 'NANITES',    sepD: 0.067, sepS: 0.01,  aliD: 0.066, aliS: 0.021, cohD: 0.086, cohS: 0.094 },
  ];
  const boidPalettes = [
    { name: 'PLUM TREE', col: d.vec4f(1.0, 2.0, 1.0, 1.0), bg: [0.96, 0.96, 0.98, 1.0] as [number, number, number, number] },
    { name: 'JEANS',     col: d.vec4f(2.0, 1.5, 1.0, 1.0), bg: [0.06, 0.08, 0.14, 1.0] as [number, number, number, number] },
    { name: 'HOT/COLD',  col: d.vec4f(0.0, 3.14, 3.14, 1.0), bg: [0.04, 0.05, 0.09, 1.0] as [number, number, number, number] },
    { name: 'MONO',      col: d.vec4f(0.0, 0.0, 0.0, 1.0), bg: [0.08, 0.09, 0.12, 1.0] as [number, number, number, number] },
  ];
  let boidPresetIdx = 0;
  let boidPalIdx = 0;
  let boidEven = 0;
  const boidUniformF32 = new Float32Array(8);
  const boidRenderVp = root.createUniform({
    colorPalette: boidPalettes[0]!.col,
    aspect: ASPECT,
    pad0: 0,
    pad1: 0,
    pad2: 0,
  });

  const randomizeBoids = () => {
    const init = new Float32Array(BOID_COUNT * 4);
    let seed = (root.nowMs() * 1000) | 1;
    const rng = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    for (let i = 0; i < BOID_COUNT; i++) {
      init[i * 4 + 0] = (rng() * 2 - 1) * 1.45;
      init[i * 4 + 1] = rng() * 2 - 1;
      init[i * 4 + 2] = (rng() - 0.5) * 0.018;
      init[i * 4 + 3] = (rng() - 0.5) * 0.018;
    }
    boidBufs[0]!.write(init);
    boidBufs[1]!.write(init);
  };
  randomizeBoids();

  const boidsExample: RunningExample = {
    id: 'boids',
    shortName: '6 Boids',
    title: 'Boids 1000 Flocking (simulation/boids)',
    officialPath: 'simulation/boids',
    pipelineBadge: 'CELL 6xSPU + RSX',
    description: '1000-boid O(N^2) WGSL @compute compiled to 6xSPU ELF + RSX instanced draw',
    defaultScale: '1080p',
    usesSpu: true,
    getPipelineInfo: () => boidsRenderPipe.info,
    getStatusLine: () =>
      `PRESET: ${boidPresets[boidPresetIdx]!.name} | PALETTE: ${boidPalettes[boidPalIdx]!.name} | 1000 BOIDS`,
    getControlsHint: '[X] Preset  [SQR] Palette  [TRI] Randomize',
    stepAndRender(inp) {
      if (inp.pressed.cross) boidPresetIdx = (boidPresetIdx + 1) % boidPresets.length;
      if (inp.pressed.square) boidPalIdx = (boidPalIdx + 1) % boidPalettes.length;
      if (inp.pressed.triangle) randomizeBoids();

      const pr = boidPresets[boidPresetIdx]!;
      boidUniformF32[0] = pr.sepD;
      boidUniformF32[1] = pr.sepS;
      boidUniformF32[2] = pr.aliD;
      boidUniformF32[3] = pr.aliS;
      boidUniformF32[4] = pr.cohD;
      boidUniformF32[5] = pr.cohS;
      boidUniformF32[6] = BOID_SIZE;
      boidUniformF32[7] = BOID_COUNT;

      const srcBuf = boidBufs[boidEven]!;
      const dstBuf = boidBufs[1 - boidEven]!;
      boidEven = 1 - boidEven;

      boidsComputePipe.dispatchThreads({
        dimX: BOID_COUNT,
        uniforms: boidUniformF32,
        input: srcBuf,
        output: dstBuf,
        elemCount: BOID_COUNT,
        elemBytes: 16,
      });

      const pal = boidPalettes[boidPalIdx]!;
      boidRenderVp.patch({ colorPalette: pal.col, aspect: ASPECT });
      root.beginFrame(pal.bg);
      boidsRenderPipe
        .withUniforms({ vp: boidRenderVp })
        .withVertexBuffer(boidVertBuf)
        .withInstanceBuffer(dstBuf)
        .draw(3, BOID_COUNT);
      root.endFrame();
    },
  };

  // -------------------------------------------------------------------------
  // 7. simulation/game-of-life — Official Conway's Game of Life (Cell 6xSPU 2D + RSX)
  // -------------------------------------------------------------------------
  const GOL_SIZE = 128;
  const golRenderPipe = root.createRenderPipeline('gameoflife');
  const golComputePipe = root.createGuardedComputePipeline('gol_step');
  const golBufs = [
    root.createBuffer(GOL_SIZE * GOL_SIZE * 4),
    root.createBuffer(GOL_SIZE * GOL_SIZE * 4),
  ];
  const golTex = root.createTexture({ size: [GOL_SIZE, GOL_SIZE], linear: false, repeat: false });
  const golUniformRaw = new ArrayBuffer(32);
  const golU32 = new Uint32Array(golUniformRaw);
  const golF32 = new Float32Array(golUniformRaw);

  let golEven = 0;
  let golPaused = false;
  let golZoom = 1.0;
  let golBrushX = 0.5;
  let golBrushY = 0.5;
  let golSeed = 1337;
  let golStepAccum = 0;
  let golNeedsInit = true;

  const golFp = root.createUniform({
    aspect: ASPECT,
    zoom: golZoom,
    centerX: 0.5,
    centerY: 0.5,
    brushX: golBrushX,
    brushY: golBrushY,
    brushRadius: 0.055,
    gridSize: GOL_SIZE,
  });

  const dispatchGol = (initRandom: boolean, brushActive: boolean, paused: boolean) => {
    golSeed = (golSeed + 7919) >>> 0;
    golU32[0] = GOL_SIZE;
    golF32[1] = golBrushX;
    golF32[2] = golBrushY;
    golU32[3] = brushActive ? 1 : 0;
    golF32[4] = 0.055;
    golU32[5] = paused ? 1 : 0;
    golU32[6] = golSeed;
    golU32[7] = initRandom ? 1 : 0;

    const src = golBufs[golEven]!;
    const dst = golBufs[1 - golEven]!;
    golEven = 1 - golEven;

    golComputePipe.dispatchThreads({
      dimX: GOL_SIZE,
      dimY: GOL_SIZE,
      uniforms: golU32,
      input: src,
      output: dst,
      elemCount: GOL_SIZE * GOL_SIZE,
      elemBytes: 4,
    });
    golTex.syncFromU32Buffer(dst);
  };

  const golExample: RunningExample = {
    id: 'gameoflife',
    shortName: '7 Life',
    title: "Conway's Game of Life (simulation/game-of-life)",
    officialPath: 'simulation/game-of-life',
    pipelineBadge: 'CELL 6xSPU 2D + TEX',
    description: '128x128 toroidal cellular automata on Cell 6xSPU + phosphor trails on RSX',
    defaultScale: '1080p',
    usesSpu: true,
    getPipelineInfo: () => golRenderPipe.info,
    getStatusLine: () =>
      `128x128 GRID | ${golPaused ? 'PAUSED' : 'RUNNING'} | ZOOM ${golZoom.toFixed(1)}x`,
    getControlsHint: '[Stick] Brush  [Hold X] Draw  [SQR] Seed  [TRI] Pause/Zoom',
    stepAndRender(inp) {
      if (golNeedsInit) {
        golNeedsInit = false;
        dispatchGol(true, false, false);
      }
      if (inp.pressed.square) dispatchGol(true, false, false);
      if (inp.pressed.triangle) golPaused = !golPaused;
      if (inp.pressed.up) golZoom = Math.min(3.0, golZoom + 0.25);
      if (inp.pressed.down) golZoom = Math.max(1.0, golZoom - 0.25);

      golBrushX = Math.max(0.02, Math.min(0.98, golBrushX + inp.lx * inp.dt * 0.55));
      golBrushY = Math.max(0.02, Math.min(0.98, golBrushY - inp.ly * inp.dt * 0.55));

      golStepAccum += inp.dt;
      const shouldTick = golStepAccum >= 0.045 || inp.held.cross;
      if (shouldTick) {
        if (golStepAccum >= 0.045) golStepAccum = 0;
        dispatchGol(false, inp.held.cross, golPaused);
      }

      golFp.patch({
        aspect: ASPECT,
        zoom: golZoom,
        centerX: 0.5,
        centerY: 0.5,
        brushX: golBrushX,
        brushY: golBrushY,
        brushRadius: 0.055,
        gridSize: GOL_SIZE,
      });

      root.beginFrame([0.02, 0.03, 0.06, 1.0]);
      golRenderPipe.withUniforms({ fp: golFp }).withTexture(golTex).draw(3);
      root.endFrame();
    },
  };

  // -------------------------------------------------------------------------
  // 8. rendering/jelly-slider — Official Soft-Body Translucent Jelly Slider
  // -------------------------------------------------------------------------
  const jellyPipe = root.createRenderPipeline('jelly');
  const jellyFlavors = [
    { name: 'RASPBERRY', col: d.vec4f(0.96, 0.22, 0.48, 1.0) },
    { name: 'LIME',      col: d.vec4f(0.24, 0.88, 0.36, 1.0) },
    { name: 'BLUEBERRY', col: d.vec4f(0.22, 0.48, 0.98, 1.0) },
    { name: 'MANGO',     col: d.vec4f(1.0, 0.56, 0.12, 1.0) },
  ];
  let jellyFlavorIdx = 0;
  let jellyTarget = 0.28;
  let jellyPos = 0.28;
  let jellyVel = 0;
  let jellyTilt = 0;
  let jellyTiltVel = 0;
  let jellySquash = 0;
  let jellySquashVel = 0;
  let jellyTime = 0;
  let jellyAutoSlide = true;
  let jellyCamYaw = 0.22;
  let jellyCamPitch = 0.0;
  const jellyFp = root.createUniform({
    aspect: ASPECT,
    sliderX: jellyPos,
    tilt: 0,
    squash: 0,
    jellyColor: jellyFlavors[0]!.col,
    time: 0,
    camYaw: jellyCamYaw,
    camPitch: jellyCamPitch,
    pad0: 0,
  });

  const jellyExample: RunningExample = {
    id: 'jelly',
    shortName: '8 Jelly',
    title: 'Jelly Slider SDF (rendering/jelly-slider)',
    officialPath: 'rendering/jelly-slider',
    pipelineBadge: 'RSX NV40 REFRACT SDF',
    description: 'Spring-physics translucent jelly bar: Beer-Lambert absorption & Fresnel',
    defaultScale: '360p',
    usesSpu: false,
    getPipelineInfo: () => jellyPipe.info,
    getStatusLine: () => {
      const pct = Math.round(((jellyPos + 0.85) / 1.85) * 100);
      return `${jellyFlavors[jellyFlavorIdx]!.name} | ${pct}% | ${jellyAutoSlide ? 'AUTO' : 'MANUAL'}`;
    },
    getControlsHint: '[L-Stick] Drag Jelly  [X] Flavor  [SQR] Auto/Manual',
    stepAndRender(inp) {
      jellyTime += inp.dt;
      if (inp.pressed.cross) jellyFlavorIdx = (jellyFlavorIdx + 1) % jellyFlavors.length;
      if (inp.pressed.square) jellyAutoSlide = !jellyAutoSlide;
      if (Math.abs(inp.lx) > 0.16) {
        jellyAutoSlide = false;
        jellyTarget = Math.max(-0.78, Math.min(0.95, jellyTarget + inp.lx * inp.dt * 1.9));
      } else if (jellyAutoSlide) {
        jellyTarget = 0.15 + Math.sin(jellyTime * 1.55) * 0.68;
      }
      jellyCamYaw = Math.max(-0.7, Math.min(0.7, jellyCamYaw + inp.rx * inp.dt * 1.1));
      jellyCamPitch = Math.max(-0.4, Math.min(0.5, jellyCamPitch - inp.ry * inp.dt * 0.8));

      // Damped harmonic spring physics for position, shear tilt & vertical squash
      const dt = Math.min(inp.dt, 0.04);
      const force = (jellyTarget - jellyPos) * 48.0 - jellyVel * 7.5;
      jellyVel += force * dt;
      jellyPos += jellyVel * dt;

      const tiltForce = (jellyVel * 0.42 - jellyTilt) * 65.0 - jellyTiltVel * 5.2;
      jellyTiltVel += tiltForce * dt;
      jellyTilt += jellyTiltVel * dt;

      const squashTarget = Math.min(0.65, Math.abs(jellyVel) * 0.28);
      const sqForce = (squashTarget - jellySquash) * 58.0 - jellySquashVel * 5.8;
      jellySquashVel += sqForce * dt;
      jellySquash += jellySquashVel * dt;

      jellyFp.patch({
        aspect: ASPECT,
        sliderX: jellyPos,
        tilt: Math.max(-0.9, Math.min(0.9, jellyTilt)),
        squash: Math.max(-0.4, Math.min(0.6, jellySquash)),
        jellyColor: jellyFlavors[jellyFlavorIdx]!.col,
        time: jellyTime,
        camYaw: jellyCamYaw,
        camPitch: jellyCamPitch,
      });

      root.beginFrame([0.9, 0.92, 0.96, 1.0]);
      jellyPipe.withUniforms({ fp: jellyFp }).draw(3);
      root.endFrame();
    },
  };

  // -------------------------------------------------------------------------
  // 9. rendering/clouds — Official Volumetric Clouds Raymarching
  // -------------------------------------------------------------------------
  const cloudsPipe = root.createRenderPipeline('clouds');
  let cloudsTime = 0;
  let cloudsSunElev = 0.24;
  let cloudsDensity = 1.25;
  let cloudsYaw = 0;
  let cloudsPitch = 0.05;
  const cloudsFp = root.createUniform({
    time: 0,
    aspect: ASPECT,
    sunElev: cloudsSunElev,
    densityScale: cloudsDensity,
    camYaw: cloudsYaw,
    camPitch: cloudsPitch,
    pad0: 0,
    pad1: 0,
  });

  const cloudsExample: RunningExample = {
    id: 'clouds',
    shortName: '9 Clouds',
    title: 'Volumetric Clouds (rendering/clouds)',
    officialPath: 'rendering/clouds',
    pipelineBadge: 'RSX NV40 VOLUMETRIC',
    description: '3D FBM volumetric cloud sea raymarching + golden-hour sun scattering',
    defaultScale: '360p',
    usesSpu: false,
    getPipelineInfo: () => cloudsPipe.info,
    getStatusLine: () =>
      `SUN ${(cloudsSunElev * 90).toFixed(0)}deg | DENSITY ${cloudsDensity.toFixed(2)} | 26 STEPS`,
    getControlsHint: '[Stick] Look  [D-Pad U/D] Sun  [D-Pad L/R] Density',
    stepAndRender(inp) {
      cloudsTime = (cloudsTime + inp.dt) % 1000;
      cloudsYaw = Math.max(-0.9, Math.min(0.9, cloudsYaw + inp.lx * inp.dt * 0.9));
      cloudsPitch = Math.max(-0.35, Math.min(0.45, cloudsPitch - inp.ly * inp.dt * 0.7));
      if (inp.pressed.up) cloudsSunElev = Math.min(0.65, cloudsSunElev + 0.06);
      if (inp.pressed.down) cloudsSunElev = Math.max(0.05, cloudsSunElev - 0.06);
      if (inp.pressed.right) cloudsDensity = Math.min(2.2, cloudsDensity + 0.15);
      if (inp.pressed.left) cloudsDensity = Math.max(0.5, cloudsDensity - 0.15);

      cloudsFp.patch({
        time: cloudsTime,
        aspect: ASPECT,
        sunElev: cloudsSunElev,
        densityScale: cloudsDensity,
        camYaw: cloudsYaw,
        camPitch: cloudsPitch,
      });

      root.beginFrame([0.2, 0.35, 0.65, 1.0]);
      cloudsPipe.withUniforms({ fp: cloudsFp }).draw(3);
      root.endFrame();
    },
  };

  // -------------------------------------------------------------------------
  // 10. simulation/slime-mold — Official Physarum Slime Mold (Cell 6xSPU + RSX)
  // -------------------------------------------------------------------------
  const SLIME_SIZE = 128;
  const SLIME_AGENTS = 2048;
  const slimeRenderPipe = root.createRenderPipeline('slime');
  const slimeDiffusePipe = root.createGuardedComputePipeline('slime_diffuse');
  const slimeAgentsPipe = root.createSpuKernel('slime_agents', 3);

  const slimeTrailBufs = [
    root.createBuffer(SLIME_SIZE * SLIME_SIZE * 4),
    root.createBuffer(SLIME_SIZE * SLIME_SIZE * 4),
  ];
  const slimeAgentBuf = root.createBuffer(SLIME_AGENTS * 16);
  const slimeTex = root.createTexture({ size: [SLIME_SIZE, SLIME_SIZE], linear: true, repeat: false });

  const slimePresets = [
    { name: 'VEINS',    speed: 1.45, sAngle: 0.48, sDist: 8.5, turn: 0.42, evap: 0.89 },
    { name: 'CORAL',    speed: 1.15, sAngle: 0.76, sDist: 6.0, turn: 0.58, evap: 0.87 },
    { name: 'HIGHWAYS', speed: 1.75, sAngle: 0.32, sDist: 11.0, turn: 0.30, evap: 0.92 },
  ];
  const slimePalNames = ['BIOLUM', 'VIOLET', 'EMERALD'];
  let slimePresetIdx = 0;
  let slimePalIdx = 0;
  let slimeEven = 0;
  let slimeSeed = 4242;
  const slimeUniformRaw = new ArrayBuffer(32);
  const slimeU32 = new Uint32Array(slimeUniformRaw);
  const slimeF32 = new Float32Array(slimeUniformRaw);
  const slimeFp = root.createUniform({
    aspect: ASPECT,
    paletteMode: 0,
    glowBoost: 1.15,
    pad0: 0,
  });

  const resetSlime = () => {
    const agents = new Float32Array(SLIME_AGENTS * 4);
    let s = ((root.nowMs() * 1000) | 1) >>> 0;
    const rng = () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
    const cx = SLIME_SIZE * 0.5;
    const cy = SLIME_SIZE * 0.5;
    for (let i = 0; i < SLIME_AGENTS; i++) {
      const a = rng() * Math.PI * 2;
      const r = Math.sqrt(rng()) * (SLIME_SIZE * 0.42);
      const x = cx + Math.cos(a) * r;
      const y = cy + Math.sin(a) * r;
      agents[i * 4 + 0] = x;
      agents[i * 4 + 1] = y;
      agents[i * 4 + 2] = Math.atan2(cy - y, cx - x);
      agents[i * 4 + 3] = 0;
    }
    slimeAgentBuf.write(agents);
    const zeroGrid = new Uint32Array(SLIME_SIZE * SLIME_SIZE);
    slimeTrailBufs[0]!.write(zeroGrid);
    slimeTrailBufs[1]!.write(zeroGrid);
  };
  resetSlime();

  const slimeExample: RunningExample = {
    id: 'slime',
    shortName: '10 Slime',
    title: 'Physarum Slime Mold (simulation/slime-mold)',
    officialPath: 'simulation/slime-mold',
    pipelineBadge: 'CELL 6xSPU PHYSARUM',
    description: '2048 sensing agents + 128x128 3x3 diffusion on 6xSPU + bioluminescent RSX',
    defaultScale: '1080p',
    usesSpu: true,
    getPipelineInfo: () => slimeRenderPipe.info,
    getStatusLine: () =>
      `2048 AGENTS | ${slimePresets[slimePresetIdx]!.name} | ${slimePalNames[slimePalIdx]!}`,
    getControlsHint: '[X] Preset  [SQR] Palette  [TRI] Reset Colony',
    stepAndRender(inp) {
      if (inp.pressed.cross) slimePresetIdx = (slimePresetIdx + 1) % slimePresets.length;
      if (inp.pressed.square) slimePalIdx = (slimePalIdx + 1) % slimePalNames.length;
      if (inp.pressed.triangle) resetSlime();

      const pr = slimePresets[slimePresetIdx]!;
      slimeSeed = (slimeSeed + 104729) >>> 0;
      slimeU32[0] = SLIME_SIZE;
      slimeU32[1] = SLIME_AGENTS;
      slimeF32[2] = pr.speed;
      slimeF32[3] = pr.sAngle;
      slimeF32[4] = pr.sDist;
      slimeF32[5] = pr.turn;
      slimeF32[6] = pr.evap;
      slimeU32[7] = slimeSeed;

      const curTrail = slimeTrailBufs[slimeEven]!;
      const nextTrail = slimeTrailBufs[1 - slimeEven]!;
      slimeEven = 1 - slimeEven;

      // Pass 1: 6xSPU 2048 agents sense curTrail, steer, move & deposit into curTrail
      slimeAgentsPipe.dispatchThreads({
        dimX: SLIME_SIZE,
        dimY: 1,
        uniforms: slimeU32,
        input: curTrail,
        output: slimeAgentBuf,
        elemCount: SLIME_AGENTS,
        elemBytes: 16,
      });

      // Pass 2: 6xSPU compiled WGSL 3x3 blur diffusion + evaporation curTrail -> nextTrail
      slimeDiffusePipe.dispatchThreads({
        dimX: SLIME_SIZE,
        dimY: SLIME_SIZE,
        uniforms: slimeU32,
        input: curTrail,
        output: nextTrail,
        elemCount: SLIME_SIZE * SLIME_SIZE,
        elemBytes: 4,
      });

      slimeTex.syncFromU32Buffer(nextTrail);
      slimeFp.patch({ aspect: ASPECT, paletteMode: slimePalIdx, glowBoost: 1.15 });
      root.beginFrame([0.01, 0.015, 0.03, 1.0]);
      slimeRenderPipe.withUniforms({ fp: slimeFp }).withTexture(slimeTex).draw(3);
      root.endFrame();
    },
  };

  // -------------------------------------------------------------------------
  // 11. rendering/phong-reflection — Official Phong Reflection Model Lab
  // -------------------------------------------------------------------------
  const phongPipe = root.createRenderPipeline('phong');
  let phongTime = 0;
  let phongAmb = 0.18;
  let phongDiff = 0.85;
  let phongSpec = 0.95;
  let phongShin = 32.0;
  let phongYaw = 0.35;
  let phongPitch = 0.12;
  const phongFp = root.createUniform({
    time: 0,
    aspect: ASPECT,
    ambient: phongAmb,
    diffuse: phongDiff,
    specular: phongSpec,
    shininess: phongShin,
    camYaw: phongYaw,
    camPitch: phongPitch,
    rotTrig: d.vec4f(1, 0, 1, 0),
  });

  const phongExample: RunningExample = {
    id: 'phong',
    shortName: '11 Phong',
    title: 'Phong Reflection (rendering/phong-reflection)',
    officialPath: 'rendering/phong-reflection',
    pipelineBadge: 'RSX NV40 PHONG SDF',
    description: 'Blinn-Phong 3D torus + orbiting specular sphere with live material controls',
    defaultScale: '540p',
    usesSpu: false,
    getPipelineInfo: () => phongPipe.info,
    getStatusLine: () =>
      `SHIN ${phongShin.toFixed(0)} | SPEC ${(phongSpec * 100).toFixed(0)}% | DIFF ${(phongDiff * 100).toFixed(0)}%`,
    getControlsHint: '[Stick] Orbit  [D-Pad U/D] Shininess  [X] Spec Toggle',
    stepAndRender(inp) {
      phongTime = (phongTime + inp.dt) % 1000;
      phongYaw = (phongYaw + inp.lx * inp.dt * 1.4) % 628.3;
      phongPitch = Math.max(-0.5, Math.min(0.65, phongPitch - inp.ly * inp.dt * 0.9));
      if (inp.pressed.up) phongShin = Math.min(128, phongShin * 1.5);
      if (inp.pressed.down) phongShin = Math.max(4, phongShin / 1.5);
      if (inp.pressed.cross) phongSpec = phongSpec > 0.1 ? 0.0 : 0.95;
      if (inp.pressed.square) phongDiff = phongDiff > 0.2 ? 0.15 : 0.85;

      const ax = phongTime * 0.7;
      const ay = phongTime * 0.5;
      phongFp.patch({
        time: phongTime,
        aspect: ASPECT,
        ambient: phongAmb,
        diffuse: phongDiff,
        specular: phongSpec,
        shininess: phongShin,
        camYaw: phongYaw,
        camPitch: phongPitch,
        rotTrig: d.vec4f(Math.cos(ax), Math.sin(ax), Math.cos(ay), Math.sin(ay)),
      });

      root.beginFrame([0.05, 0.07, 0.12, 1.0]);
      phongPipe.withUniforms({ fp: phongFp }).draw(3);
      root.endFrame();
    },
  };

  // -------------------------------------------------------------------------
  // 12. rendering/perlin-noise — Animated Multi-Octave Perlin Noise Field
  // -------------------------------------------------------------------------
  const perlinPipe = root.createRenderPipeline('perlin');
  const perlinPalNames = ['NEON ROSE', 'BIOLUM', 'SOLAR'];
  let perlinTime = 0;
  let perlinGrid = 5.0;
  let perlinSharp = 0.45;
  let perlinSpeed = 1.0;
  let perlinMode = 0; // 0 = exponential, 1 = tanh
  let perlinPal = 0;
  const perlinFp = root.createUniform({
    time: 0,
    aspect: ASPECT,
    gridSize: perlinGrid,
    sharpness: perlinSharp,
    sharpenMode: 0,
    paletteMode: 0,
    pad0: 0,
    pad1: 0,
  });

  const perlinExample: RunningExample = {
    id: 'perlin',
    shortName: '12 Perlin',
    title: 'Perlin Noise (rendering/perlin-noise)',
    officialPath: 'rendering/perlin-noise',
    pipelineBadge: 'RSX NV40 UNROLL FBM',
    description: 'tgpu.unroll 3-octave Perlin FBM + exp/tanh sharpen & fwidth contours',
    defaultScale: '720p',
    usesSpu: false,
    getPipelineInfo: () => perlinPipe.info,
    getStatusLine: () =>
      `GRID ${perlinGrid.toFixed(0)}x | ${perlinMode === 0 ? 'EXP' : 'TANH'} ${(perlinSharp * 100).toFixed(0)}% | ${perlinPalNames[perlinPal]!}`,
    getControlsHint: '[D-Pad L/R] Grid  [U/D] Sharp  [X] Exp/Tanh  [SQR] Palette',
    stepAndRender(inp) {
      if (inp.pressed.right) perlinGrid = Math.min(20, perlinGrid + 1);
      if (inp.pressed.left) perlinGrid = Math.max(2, perlinGrid - 1);
      if (inp.pressed.up) perlinSharp = Math.min(0.95, perlinSharp + 0.08);
      if (inp.pressed.down) perlinSharp = Math.max(0.0, perlinSharp - 0.08);
      if (inp.pressed.cross) perlinMode = 1 - perlinMode;
      if (inp.pressed.square) perlinPal = (perlinPal + 1) % perlinPalNames.length;
      perlinSpeed = Math.max(0.2, Math.min(3.0, perlinSpeed + inp.lx * inp.dt * 1.4));
      perlinTime = (perlinTime + inp.dt * perlinSpeed) % 1000;

      perlinFp.patch({
        time: perlinTime,
        aspect: ASPECT,
        gridSize: perlinGrid,
        sharpness: perlinSharp,
        sharpenMode: perlinMode,
        paletteMode: perlinPal,
      });

      root.beginFrame([0.02, 0.04, 0.12, 1.0]);
      perlinPipe.withUniforms({ fp: perlinFp }).draw(3);
      root.endFrame();
    },
  };

  // -------------------------------------------------------------------------
  // 13. simple/gradient-tiles — Interactive Quantized Procedural Gradient Tiles
  // -------------------------------------------------------------------------
  const gradTilesPipe = root.createRenderPipeline('gradient_tiles');
  const gradPalNames = ['CLASSIC RGB', 'SUNSET', 'CYBER'];
  let gtSpanX = 12;
  let gtSpanY = 8;
  let gtPal = 0;
  let gtGrout = 1;
  let gtTime = 0;
  const gtFp = root.createUniform({
    span: d.vec2f(gtSpanX, gtSpanY),
    aspect: ASPECT,
    time: 0,
    paletteMode: gtPal,
    showGrout: gtGrout,
    pad0: 0,
    pad1: 0,
  });

  const gradientTilesExample: RunningExample = {
    id: 'gradient-tiles',
    shortName: '13 Tiles',
    title: 'Gradient Tiles (simple/gradient-tiles)',
    officialPath: 'simple/gradient-tiles',
    pipelineBadge: 'RSX NV40 SWITCH+AA',
    description: 'Quantized std.floor(uv * span) / span + switch palettes & fwidth tile borders',
    defaultScale: '1080p',
    usesSpu: false,
    getPipelineInfo: () => gradTilesPipe.info,
    getStatusLine: () =>
      `SPAN ${gtSpanX}x${gtSpanY} | ${gradPalNames[gtPal]!} | GROUT ${gtGrout ? 'ON' : 'OFF'}`,
    getControlsHint: '[D-Pad] X/Y Span  [X] Palette  [SQR] Grout AA',
    stepAndRender(inp) {
      gtTime = (gtTime + inp.dt) % 1000;
      if (inp.pressed.right) gtSpanX = Math.min(32, gtSpanX + 2);
      if (inp.pressed.left) gtSpanX = Math.max(2, gtSpanX - 2);
      if (inp.pressed.up) gtSpanY = Math.min(24, gtSpanY + 2);
      if (inp.pressed.down) gtSpanY = Math.max(2, gtSpanY - 2);
      if (inp.pressed.cross) gtPal = (gtPal + 1) % gradPalNames.length;
      if (inp.pressed.square) gtGrout = 1 - gtGrout;

      gtFp.patch({
        span: d.vec2f(gtSpanX, gtSpanY),
        aspect: ASPECT,
        time: gtTime,
        paletteMode: gtPal,
        showGrout: gtGrout,
      });

      root.beginFrame([0.04, 0.04, 0.08, 1.0]);
      gradTilesPipe.withUniforms({ fp: gtFp }).draw(3);
      root.endFrame();
    },
  };

  // -------------------------------------------------------------------------
  // 14. simple/oklab — Perceptually Uniform Oklab vs sRGB Gradient + Hue Slice
  // -------------------------------------------------------------------------
  const oklabPipe = root.createRenderPipeline('oklab');
  const oklabPairs = [
    { name: 'BLU-YEL', a: d.vec4f(0.06, 0.22, 0.98, 1.0), b: d.vec4f(1.0, 0.92, 0.08, 1.0) },
    { name: 'CYN-MAG', a: d.vec4f(0.02, 0.92, 0.96, 1.0), b: d.vec4f(0.98, 0.08, 0.62, 1.0) },
    { name: 'GRN-RED', a: d.vec4f(0.05, 0.88, 0.42, 1.0), b: d.vec4f(0.96, 0.12, 0.22, 1.0) },
    { name: 'IND-GLD', a: d.vec4f(0.24, 0.08, 0.92, 1.0), b: d.vec4f(1.0, 0.72, 0.05, 1.0) },
  ];
  const oklabPatNames = ['CHECKER', 'HATCH AA', 'SOLID'];
  let oklabPairIdx = 0;
  let oklabPatIdx = 0;
  let oklabHue = 0.7;
  let oklabTime = 0;
  let oklabAutoHue = true;
  const oklabFp = root.createUniform({
    hue: oklabHue,
    aspect: ASPECT,
    patternMode: oklabPatIdx,
    time: 0,
    colA: oklabPairs[0]!.a,
    colB: oklabPairs[0]!.b,
  });

  const oklabExample: RunningExample = {
    id: 'oklab',
    shortName: '14 Oklab',
    title: 'Oklab vs sRGB (simple/oklab)',
    officialPath: 'simple/oklab',
    pipelineBadge: 'RSX NV40 @TYPEGPU/COLOR',
    description: 'Top: Oklab perceptual mix | Bottom: sRGB mix | Right: Oklab (L,C) Hue Slice',
    defaultScale: '1080p',
    usesSpu: false,
    getPipelineInfo: () => oklabPipe.info,
    getStatusLine: () =>
      `${oklabPairs[oklabPairIdx]!.name} | HUE ${(oklabHue * 57.3).toFixed(0)}deg | ${oklabPatNames[oklabPatIdx]!}`,
    getControlsHint: '[X] Color Pair  [SQR] Gamut Pattern  [Stick] Hue',
    stepAndRender(inp) {
      oklabTime = (oklabTime + inp.dt) % 1000;
      if (inp.pressed.cross) oklabPairIdx = (oklabPairIdx + 1) % oklabPairs.length;
      if (inp.pressed.square) oklabPatIdx = (oklabPatIdx + 1) % oklabPatNames.length;
      if (Math.abs(inp.lx) > 0.16) {
        oklabAutoHue = false;
        oklabHue = (oklabHue + inp.lx * inp.dt * 2.2 + Math.PI * 2) % (Math.PI * 2);
      } else if (oklabAutoHue) {
        oklabHue = (oklabHue + inp.dt * 0.35) % (Math.PI * 2);
      }
      const pair = oklabPairs[oklabPairIdx]!;
      oklabFp.patch({
        hue: oklabHue,
        aspect: ASPECT,
        patternMode: oklabPatIdx,
        time: oklabTime,
        colA: pair.a,
        colB: pair.b,
      });

      root.beginFrame([0.04, 0.04, 0.06, 1.0]);
      oklabPipe.withUniforms({ fp: oklabFp }).draw(3);
      root.endFrame();
    },
  };

  // -------------------------------------------------------------------------
  // 15. rendering/disco — Neon Kaleidoscope Blooms + fwidth Anti-Aliased Tiles
  // -------------------------------------------------------------------------
  const discoPipe = root.createRenderPipeline('disco');
  const discoPatNames = ['NEON BLOOMS', 'MIRROR KALEIDO', 'VORTEX SWIRL'];
  let discoTime = 0;
  let discoPat = 0;
  let discoTiles = 1;
  let discoScale = 5.0;
  const discoFp = root.createUniform({
    time: 0,
    aspect: ASPECT,
    pattern: discoPat,
    tileOverlay: discoTiles,
    tileScale: discoScale,
    pad0: 0,
    pad1: 0,
    pad2: 0,
  });

  const discoExample: RunningExample = {
    id: 'disco',
    shortName: '15 Disco',
    title: 'Disco Kaleidoscope (rendering/disco)',
    officialPath: 'rendering/disco',
    pipelineBadge: 'RSX NV40 DDX/DDY AA',
    description: 'Unrolled neon fractal blooms + switch patterns & hardware fwidth disco floor',
    defaultScale: '720p',
    usesSpu: false,
    getPipelineInfo: () => discoPipe.info,
    getStatusLine: () =>
      `${discoPatNames[discoPat]!} | TILES ${discoTiles ? `${discoScale.toFixed(0)}x AA` : 'OFF'}`,
    getControlsHint: '[X] Pattern  [SQR] Tile Grid  [D-Pad U/D] Tile Scale',
    stepAndRender(inp) {
      discoTime = (discoTime + inp.dt) % 1000;
      if (inp.pressed.cross) discoPat = (discoPat + 1) % discoPatNames.length;
      if (inp.pressed.square) discoTiles = 1 - discoTiles;
      if (inp.pressed.up) discoScale = Math.min(12, discoScale + 1);
      if (inp.pressed.down) discoScale = Math.max(2, discoScale - 1);

      discoFp.patch({
        time: discoTime,
        aspect: ASPECT,
        pattern: discoPat,
        tileOverlay: discoTiles,
        tileScale: discoScale,
      });

      root.beginFrame([0.02, 0.01, 0.05, 1.0]);
      discoPipe.withUniforms({ fp: discoFp }).draw(3);
      root.endFrame();
    },
  };

  return [
    triangleExample,
    causticsExample,
    centrifugeExample,
    raymarchingExample,
    vaporraveExample,
    boidsExample,
    golExample,
    jellyExample,
    cloudsExample,
    slimeExample,
    phongExample,
    perlinExample,
    gradientTilesExample,
    oklabExample,
    discoExample,
  ];
}
