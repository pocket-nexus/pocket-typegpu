/**
 * Live interactive runners for all 26 ported Official TypeGPU Examples on PS3 (M2.4).
 */

import {
  d,
  TGPU_BUF_FLAG_READ,
  TGPU_BUF_FLAG_SLICE,
  TGPU_BUF_FLAG_WRITE,
  type CompiledPipelineInfo,
  type PocketTgpuCubeTexture,
  type PocketTgpuRoot,
  type PocketTgpuTexture,
  type RenderScaleName,
  type VertexLayoutDescriptor,
} from '../packages/pocket-typegpu/src/runtime/index.ts';
import {
  buildBoxMesh,
  buildColoredCubeMesh,
  buildColoredPlaneMesh,
  buildPlaneMesh,
  buildProceduralCubemap,
  buildSkyboxMesh,
  buildSphereMesh,
  buildStencilShape,
  buildTorusMesh,
  generateTriplanarMaterial,
  generateVoxelSculpture,
  mat3NormalMatrix,
  mat3UpperLeft,
  mat4Identity,
  mat4LookAt,
  mat4Mul,
  mat4Ortho,
  mat4Perspective,
  mat4RotateX,
  mat4RotateY,
  mat4RotateZ,
  mat4Scale,
  mat4Translate,
} from './mesh3d.ts';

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

  // -------------------------------------------------------------------------
  // 16. simple/stencil — Hardware RSX Z24S8 Stencil Buffer Masking
  // -------------------------------------------------------------------------
  const stencilPipe = root.createRenderPipeline('stencil');
  const stencilLayout: VertexLayoutDescriptor = {
    stride: 16,
    attribs: [
      { vreg: 0, comps: 2, offset: 0 }, // pos: vec2f
      { vreg: 1, comps: 2, offset: 8 }, // uv: vec2f
    ],
  };
  const fsQuadVerts = new Float32Array([
    -1.0, -1.0, 0.0, 0.0,
     1.0, -1.0, 1.0, 0.0,
     1.0,  1.0, 1.0, 1.0,
    -1.0, -1.0, 0.0, 0.0,
     1.0,  1.0, 1.0, 1.0,
    -1.0,  1.0, 0.0, 1.0,
  ]);
  const fsQuadVb = root.createVertexBuffer(fsQuadVerts);

  const stencilShapeDefs = (['star', 'triangle', 'diamond'] as const).map((kind) => {
    const sh = buildStencilShape(kind);
    return {
      name: kind.toUpperCase(),
      triVb: root.createVertexBuffer(sh.triVerts),
      triCount: sh.triCount,
      lineVb: root.createVertexBuffer(sh.lineVerts),
      lineCount: sh.lineCount,
    };
  });

  let stencilTime = 0;
  let stencilAngle = 0.25;
  let stencilSpeed = 0.65;
  let stencilShapeIdx = 0;
  let stencilInvert = false;

  const stencilVp = root.createUniform({
    rotMat: d.mat2x2f(1, 0, 0, 1),
    scaleAspect: d.vec2f(1 / ASPECT, 1.0),
    offset: d.vec2f(0.0, 0.0),
  });
  const stencilFp = root.createUniform({
    time: 0,
    aspect: ASPECT,
    passMode: 0,
    invert: 0,
  });

  const stencilExample: RunningExample = {
    id: 'stencil',
    shortName: '16 Stencil',
    title: 'Hardware Stencil Mask (simple/stencil)',
    officialPath: 'simple/stencil',
    pipelineBadge: 'RSX Z24S8 STENCIL',
    description: 'Hardware Z24S8 stencil replace/equal cutout + line-list outline',
    defaultScale: '1080p',
    usesSpu: false,
    getPipelineInfo: () => stencilPipe.info,
    getStatusLine: () =>
      `MASK ${stencilShapeDefs[stencilShapeIdx]!.name} | ${stencilInvert ? 'INVERTED (!=1)' : 'INSIDE (==1)'}`,
    getControlsHint: '[X] Invert Mask  [SQR] Switch Shape  [Stick] Spin',
    stepAndRender(inp) {
      stencilTime = (stencilTime + inp.dt) % 1000;
      if (Math.abs(inp.lx) > 0.16) {
        stencilSpeed = Math.max(-2.5, Math.min(2.5, stencilSpeed + inp.lx * inp.dt * 2.0));
      }
      stencilAngle = (stencilAngle + inp.dt * stencilSpeed) % (Math.PI * 2);
      if (inp.pressed.cross) stencilInvert = !stencilInvert;
      if (inp.pressed.square) stencilShapeIdx = (stencilShapeIdx + 1) % stencilShapeDefs.length;

      const shape = stencilShapeDefs[stencilShapeIdx]!;
      const c = Math.cos(stencilAngle);
      const s = Math.sin(stencilAngle);
      const rot2 = d.mat2x2f(c, s, -s, c);
      const ident2 = d.mat2x2f(1, 0, 0, 1);

      root.beginFrame([0.03, 0.05, 0.10, 1.0]);

      // Pass 1: Write rotating mask shape into Z24S8 stencil buffer (colorWrite: false, ref=1, passOp='replace')
      stencilVp.patch({ rotMat: rot2, scaleAspect: d.vec2f(0.86 / ASPECT, 0.86), offset: d.vec2f(0, -0.06) });
      stencilFp.patch({ time: stencilTime, aspect: ASPECT, passMode: 0, invert: stencilInvert ? 1 : 0 });
      stencilPipe
        .withUniforms({ vp: stencilVp, fp: stencilFp })
        .withVertexLayout(stencilLayout, shape.triVb)
        .withState({
          colorWrite: false,
          depthTest: false,
          depthWrite: false,
          stencil: {
            enable: true,
            func: 'always',
            ref: 1,
            readMask: 0xff,
            writeMask: 0xff,
            failOp: 'keep',
            zFailOp: 'keep',
            passOp: 'replace',
          },
        })
        .drawVertices(shape.triCount);

      // Pass 2: Draw vibrant plasma rings where stencil passes (equal or not-equal when inverted)
      stencilVp.patch({ rotMat: ident2, scaleAspect: d.vec2f(1.0, 1.0), offset: d.vec2f(0, 0) });
      stencilFp.patch({ time: stencilTime, aspect: ASPECT, passMode: 0, invert: stencilInvert ? 1 : 0 });
      stencilPipe
        .withUniforms({ vp: stencilVp, fp: stencilFp })
        .withVertexLayout(stencilLayout, fsQuadVb)
        .withState({
          colorWrite: true,
          stencil: {
            enable: true,
            func: stencilInvert ? 'not-equal' : 'equal',
            ref: 1,
            readMask: 0xff,
            writeMask: 0x00,
            failOp: 'keep',
            zFailOp: 'keep',
            passOp: 'keep',
          },
        })
        .drawVertices(6);

      // Pass 3: Draw dark architectural grid outside mask
      stencilFp.patch({ time: stencilTime, aspect: ASPECT, passMode: 1, invert: stencilInvert ? 1 : 0 });
      stencilPipe
        .withUniforms({ vp: stencilVp, fp: stencilFp })
        .withVertexLayout(stencilLayout, fsQuadVb)
        .withState({
          colorWrite: true,
          stencil: {
            enable: true,
            func: stencilInvert ? 'equal' : 'not-equal',
            ref: 1,
            readMask: 0xff,
            writeMask: 0x00,
            failOp: 'keep',
            zFailOp: 'keep',
            passOp: 'keep',
          },
        })
        .drawVertices(6);

      // Pass 4: Crisp mask outline using hardware RSX line-list topology
      stencilVp.patch({ rotMat: rot2, scaleAspect: d.vec2f(0.86 / ASPECT, 0.86), offset: d.vec2f(0, -0.06) });
      stencilFp.patch({ time: stencilTime, aspect: ASPECT, passMode: 2, invert: stencilInvert ? 1 : 0 });
      stencilPipe
        .withUniforms({ vp: stencilVp, fp: stencilFp })
        .withVertexLayout(stencilLayout, shape.lineVb)
        .withState({
          colorWrite: true,
          topology: 'line-list',
          stencil: { enable: false },
        })
        .drawVertices(shape.lineCount);

      root.endFrame();
    },
  };

  // -------------------------------------------------------------------------
  // 17. rendering/two-boxes — 3D Indexed Cubes + mat4x4f MVP + Z24S8 Depth
  // -------------------------------------------------------------------------
  const twoBoxesPipe = root.createRenderPipeline('two_boxes');
  const twoBoxesLayout: VertexLayoutDescriptor = {
    stride: 44,
    attribs: [
      { vreg: 0, comps: 3, offset: 0 },  // pos: vec3f
      { vreg: 1, comps: 3, offset: 12 }, // normal: vec3f
      { vreg: 2, comps: 2, offset: 24 }, // uv: vec2f
      { vreg: 3, comps: 3, offset: 32 }, // color: vec3f
    ],
  };
  const cube1Mesh = buildColoredCubeMesh([
    [0.95, 0.28, 0.38],
    [0.22, 0.72, 0.96],
    [0.98, 0.76, 0.18],
    [0.32, 0.88, 0.56],
    [0.72, 0.42, 0.98],
    [0.98, 0.48, 0.22],
  ]);
  const cube2Mesh = buildColoredCubeMesh([
    [0.18, 0.86, 0.82],
    [0.96, 0.36, 0.72],
    [0.45, 0.62, 0.98],
    [0.98, 0.68, 0.24],
    [0.34, 0.92, 0.46],
    [0.88, 0.26, 0.42],
  ]);
  const boxesFloorMesh = buildColoredPlaneMesh(9.0, [0.22, 0.26, 0.36]);

  const cube1Vb = root.createVertexBuffer(cube1Mesh.vertices);
  const cube1Ib = root.createIndexBuffer(cube1Mesh.indices);
  const cube2Vb = root.createVertexBuffer(cube2Mesh.vertices);
  const cube2Ib = root.createIndexBuffer(cube2Mesh.indices);
  const bFloorVb = root.createVertexBuffer(boxesFloorMesh.vertices);
  const bFloorIb = root.createIndexBuffer(boxesFloorMesh.indices);

  const twoBoxesBgLayout = root.createBindGroupLayout({
    vp: { uniform: 'TwoBoxesVpUniforms', stage: 'vertex' },
    fp: { uniform: 'TwoBoxesFpUniforms', stage: 'fragment' },
  });
  const tbVpU = root.createUniform({
    mvp: mat4Identity(),
    model: mat4Identity(),
    normalMat: new Float32Array(9),
  });
  const tbFpU = root.createUniform({
    camPos: d.vec3f(0, 3, 8),
    isFloor: 0,
    lightDir: d.vec3f(0.6, 0.85, 0.55),
    time: 0,
  });
  const twoBoxesBg = root.createBindGroup(twoBoxesBgLayout, { vp: tbVpU, fp: tbFpU });

  let tbTime = 0;
  let tbYaw = 0.58;
  let tbPitch = 0.34;
  let tbAutoSpin = true;
  let tbDepthOn = true;
  const tbProj = mat4Perspective(Math.PI / 4, ASPECT, 0.1, 100.0);

  const twoBoxesExample: RunningExample = {
    id: 'two-boxes',
    shortName: '17 3DBoxes',
    title: '3D Two Boxes (rendering/two-boxes)',
    officialPath: 'rendering/two-boxes',
    pipelineBadge: 'RSX 3D IBO+Z24S8',
    description: '3D indexed cubes, mat4x4f MVP, Z24S8 depth, culling & fwidth AA',
    defaultScale: '1080p',
    usesSpu: false,
    getPipelineInfo: () => twoBoxesPipe.info,
    getStatusLine: () =>
      `Z-BUF ${tbDepthOn ? 'ON (Z24S8)' : 'OFF'} | SPIN ${tbAutoSpin ? 'ON' : 'PAUSED'} | IBO 16b`,
    getControlsHint: '[L-Stick] Orbit  [X] Spin  [SQR] Depth Test ON/OFF',
    stepAndRender(inp) {
      if (inp.pressed.cross) tbAutoSpin = !tbAutoSpin;
      if (inp.pressed.square) tbDepthOn = !tbDepthOn;
      tbYaw = (tbYaw + inp.lx * inp.dt * 1.6) % (Math.PI * 2);
      tbPitch = Math.max(0.08, Math.min(1.15, tbPitch - inp.ly * inp.dt * 1.1));
      if (tbAutoSpin) tbTime = (tbTime + inp.dt) % 1000;

      const dist = 8.4;
      const cx = dist * Math.sin(tbYaw) * Math.cos(tbPitch);
      const cy = dist * Math.sin(tbPitch) + 0.55;
      const cz = dist * Math.cos(tbYaw) * Math.cos(tbPitch);
      const view = mat4LookAt([cx, cy, cz], [0, 0.45, 0], [0, 1, 0]);
      const viewProj = mat4Mul(tbProj, view);

      const state3d = {
        depthTest: tbDepthOn,
        depthWrite: tbDepthOn,
        depthCompare: 'less' as const,
        cullMode: 'back' as const,
        frontFace: 'ccw' as const,
      };

      root.beginFrame([0.05, 0.08, 0.14, 1.0]);

      // Floor plane (drawn first so toggling depth OFF dramatically shows Z-order inversion!)
      const floorModel = mat4Translate(0, -1.6, 0);
      tbVpU.patch({
        mvp: mat4Mul(viewProj, floorModel),
        model: floorModel,
        normalMat: mat3UpperLeft(floorModel),
      });
      tbFpU.patch({
        camPos: d.vec3f(cx, cy, cz),
        isFloor: 1.0,
        lightDir: d.vec3f(0.55, 0.85, 0.45),
        time: tbTime,
      });
      twoBoxesPipe
        .withBindGroup(twoBoxesBg)
        .withVertexLayout(twoBoxesLayout, bFloorVb)
        .withIndexBuffer(bFloorIb)
        .withState({ ...state3d, cullMode: 'none' })
        .drawIndexed(boxesFloorMesh.indices.length);

      // Cube 1 (left, orbiting & tumbling)
      const m1 = mat4Mul(
        mat4Translate(-1.45 + Math.sin(tbTime * 0.9) * 0.45, 0.25 + Math.sin(tbTime * 1.4) * 0.25, Math.cos(tbTime * 0.9) * 0.55),
        mat4Mul(mat4RotateY(tbTime * 0.85), mat4RotateX(tbTime * 0.55)),
      );
      tbVpU.patch({ mvp: mat4Mul(viewProj, m1), model: m1, normalMat: mat3UpperLeft(m1) });
      tbFpU.patch({ isFloor: 0.0 });
      twoBoxesPipe
        .withBindGroup(twoBoxesBg)
        .withVertexLayout(twoBoxesLayout, cube1Vb)
        .withIndexBuffer(cube1Ib)
        .withState(state3d)
        .drawIndexed(cube1Mesh.indices.length);

      // Cube 2 (right, intersecting orbital path to show crisp Z24S8 depth sorting!)
      const m2 = mat4Mul(
        mat4Translate(1.45 - Math.sin(tbTime * 0.9) * 0.45, 0.35 + Math.cos(tbTime * 1.2) * 0.25, -Math.cos(tbTime * 0.9) * 0.55),
        mat4Mul(mat4RotateZ(tbTime * 0.7), mat4RotateY(-tbTime * 1.05)),
      );
      tbVpU.patch({ mvp: mat4Mul(viewProj, m2), model: m2, normalMat: mat3UpperLeft(m2) });
      twoBoxesPipe
        .withBindGroup(twoBoxesBg)
        .withVertexLayout(twoBoxesLayout, cube2Vb)
        .withIndexBuffer(cube2Ib)
        .withState(state3d)
        .drawIndexed(cube2Mesh.indices.length);

      root.endFrame();
    },
  };

  // -------------------------------------------------------------------------
  // 18. rendering/cubemap-reflection — Real RSX Hardware Swizzled CubeMap
  // -------------------------------------------------------------------------
  const skyboxPipe = root.createRenderPipeline('cubemap_skybox');
  const cubeMeshPipe = root.createRenderPipeline('cubemap_mesh');

  const skyLayout: VertexLayoutDescriptor = {
    stride: 12,
    attribs: [{ vreg: 0, comps: 3, offset: 0 }],
  };
  const mesh3dLayout: VertexLayoutDescriptor = {
    stride: 32,
    attribs: [
      { vreg: 0, comps: 3, offset: 0 },  // pos: vec3f
      { vreg: 1, comps: 3, offset: 12 }, // normal: vec3f
      { vreg: 2, comps: 2, offset: 24 }, // uv: vec2f
    ],
  };

  const skyMesh = buildSkyboxMesh(18.0);
  const skyVb = root.createVertexBuffer(skyMesh.vertices);
  const skyIb = root.createIndexBuffer(skyMesh.indices);

  const cmTorus = buildTorusMesh(1.12, 0.42, 36, 20);
  const cmSphere = buildSphereMesh(1.32, 22, 32);
  const cmBox = buildBoxMesh(1.05, 1.05, 1.05);
  const cmMeshes = [
    { name: 'TORUS', vb: root.createVertexBuffer(cmTorus.vertices), ib: root.createIndexBuffer(cmTorus.indices), count: cmTorus.indices.length },
    { name: 'SPHERE', vb: root.createVertexBuffer(cmSphere.vertices), ib: root.createIndexBuffer(cmSphere.indices), count: cmSphere.indices.length },
    { name: 'CUBE', vb: root.createVertexBuffer(cmBox.vertices), ib: root.createIndexBuffer(cmBox.indices), count: cmBox.indices.length },
  ];

  // Lazily generate 128x128x6 swizzled RSX hardware CubeMaps on first use so boot stays instant!
  const envThemes = [
    { name: 'SKY STUDIO', tint: d.vec3f(0.88, 0.94, 1.0), light: d.vec3f(0.55, 0.62, 0.56) },
    { name: 'CYBER NEON', tint: d.vec3f(0.82, 0.92, 1.0), light: d.vec3f(-0.3, 0.75, 0.6) },
    { name: 'SUNSET CANYON', tint: d.vec3f(1.0, 0.88, 0.74), light: d.vec3f(-0.70, 0.24, 0.67) },
  ];
  const cubeTexCache: (PocketTgpuCubeTexture | null)[] = [null, null, null];
  const getCubeTex = (idx: number): PocketTgpuCubeTexture => {
    let tex = cubeTexCache[idx];
    if (!tex) {
      const faces = buildProceduralCubemap(128, idx as 0 | 1 | 2);
      tex = root.createCubeTexture(128, faces, true);
      cubeTexCache[idx] = tex;
    }
    return tex;
  };

  const cmVpU = root.createUniform({
    mvp: mat4Identity(),
    model: mat4Identity(),
    normalMat: new Float32Array(9),
  });
  const cmFpU = root.createUniform({
    camPos: d.vec3f(0, 0.6, 4.4),
    reflectivity: 0.88,
    lightDir: d.vec3f(0.55, 0.62, 0.56),
    tintMix: 0.25,
    baseTint: d.vec3f(0.88, 0.94, 1.0),
    shininess: 48.0,
  });

  let cmTime = 0;
  let cmYaw = 0.45;
  let cmPitch = 0.18;
  let cmEnvIdx = 0;
  let cmMeshIdx = 0;
  const cmProj = mat4Perspective(Math.PI / 4, ASPECT, 0.1, 100.0);

  const cubemapExample: RunningExample = {
    id: 'cubemap-reflection',
    shortName: '18 CubeMap',
    title: 'CubeMap (rendering/cubemap-reflection)',
    officialPath: 'rendering/cubemap-reflection',
    pipelineBadge: 'RSX HW CUBEMAP',
    description: '3D indexed mesh + skybox sampling RSX swizzled CUBE texture',
    defaultScale: '1080p',
    usesSpu: false,
    getPipelineInfo: () => cubeMeshPipe.info,
    getStatusLine: () =>
      `${envThemes[cmEnvIdx]!.name} | ${cmMeshes[cmMeshIdx]!.name} | 128x6`,
    getControlsHint: '[L-Stick] Orbit  [X] Environment  [SQR] Torus/Sphere/Cube',
    stepAndRender(inp) {
      cmTime = (cmTime + inp.dt) % 1000;
      cmYaw = (cmYaw + inp.lx * inp.dt * 1.5 + (Math.abs(inp.lx) < 0.15 ? inp.dt * 0.22 : 0)) % (Math.PI * 2);
      cmPitch = Math.max(-0.85, Math.min(0.85, cmPitch - inp.ly * inp.dt * 1.1));
      if (inp.pressed.cross) cmEnvIdx = (cmEnvIdx + 1) % envThemes.length;
      if (inp.pressed.square) cmMeshIdx = (cmMeshIdx + 1) % cmMeshes.length;

      const envTex = getCubeTex(cmEnvIdx);
      const theme = envThemes[cmEnvIdx]!;
      const mesh = cmMeshes[cmMeshIdx]!;

      const dist = 4.35;
      const cx = dist * Math.sin(cmYaw) * Math.cos(cmPitch);
      const cy = dist * Math.sin(cmPitch);
      const cz = dist * Math.cos(cmYaw) * Math.cos(cmPitch);
      const view = mat4LookAt([cx, cy, cz], [0, 0, 0], [0, 1, 0]);
      // Skybox view strips camera translation so environment is infinitely far
      const skyView = new Float32Array(view);
      skyView[12] = 0; skyView[13] = 0; skyView[14] = 0;
      const skyMvp = mat4Mul(cmProj, skyView);

      root.beginFrame([0.04, 0.06, 0.10, 1.0]);

      // Pass 1: Skybox sampling real RSX hardware CubeMap
      cmVpU.patch({ mvp: skyMvp, model: skyView, normalMat: mat3UpperLeft(skyView) });
      skyboxPipe
        .withUniforms({ vp: cmVpU, fp: cmFpU })
        .withTexture(envTex, 0)
        .withVertexLayout(skyLayout, skyVb)
        .withIndexBuffer(skyIb)
        .withState({
          depthTest: true,
          depthWrite: false,
          depthCompare: 'lequal',
          cullMode: 'none',
        })
        .drawIndexed(skyMesh.indices.length);

      // Pass 2: Reflective 3D mesh with Schlick Fresnel + RSX CubeMap mirror reflection
      const model = mat4Mul(mat4RotateY(cmTime * 0.55), mat4RotateX(cmTime * 0.35 + 0.35));
      const mvp = mat4Mul(mat4Mul(cmProj, view), model);
      cmVpU.patch({ mvp, model, normalMat: mat3UpperLeft(model) });
      cmFpU.patch({
        camPos: d.vec3f(cx, cy, cz),
        reflectivity: 0.90,
        lightDir: theme.light,
        tintMix: 0.18,
        baseTint: theme.tint,
        shininess: 56.0,
      });
      cubeMeshPipe
        .withUniforms({ vp: cmVpU, fp: cmFpU })
        .withTexture(envTex, 0)
        .withVertexLayout(mesh3dLayout, mesh.vb)
        .withIndexBuffer(mesh.ib)
        .withState({
          depthTest: true,
          depthWrite: true,
          depthCompare: 'less',
          cullMode: 'back',
          frontFace: 'ccw',
        })
        .drawIndexed(mesh.count);

      root.endFrame();
    },
  };

  // -------------------------------------------------------------------------
  // 19. rendering/simple-shadow — 2-Pass 512x512 Offscreen Shadow Map RTT
  // -------------------------------------------------------------------------
  const shadowDepthPipe = root.createRenderPipeline('shadow_depth');
  const shadowMainPipe = root.createRenderPipeline('shadow_main');
  const shadowRt = root.createRenderTarget(512, 512, { withDepth: true, linear: false });

  const shSlabMesh = buildBoxMesh(0.85, 0.85, 0.24);
  const shPillarMesh = buildBoxMesh(0.32, 0.95, 0.32);
  const shCubeMesh = buildBoxMesh(0.45, 0.45, 0.45);
  const shFloorMesh = buildPlaneMesh(8.0);

  const shSlabVb = root.createVertexBuffer(shSlabMesh.vertices);
  const shSlabIb = root.createIndexBuffer(shSlabMesh.indices);
  const shPillarVb = root.createVertexBuffer(shPillarMesh.vertices);
  const shPillarIb = root.createIndexBuffer(shPillarMesh.indices);
  const shCubeVb = root.createVertexBuffer(shCubeMesh.vertices);
  const shCubeIb = root.createIndexBuffer(shCubeMesh.indices);
  const shFloorVb = root.createVertexBuffer(shFloorMesh.vertices);
  const shFloorIb = root.createIndexBuffer(shFloorMesh.indices);

  const shVpU = root.createUniform({
    mvp: mat4Identity(),
    model: mat4Identity(),
    normalMat: new Float32Array(9),
  });
  const shFpU = root.createUniform({
    lightViewProj: mat4Identity(),
    camPos: d.vec3f(0, 3.6, 6.2),
    isFloor: 0,
    lightDir: d.vec3f(0.55, 0.82, 0.55),
    visMode: 0,
    albedo: d.vec3f(0.85, 0.72, 0.68),
    texelSize: 1.0 / 512.0,
  });

  const shadowBindLayout = root.createBindGroupLayout({
    shadowMap: { texture: '2d', unit: 0 },
  });
  const shadowBindGroup = root.createBindGroup(shadowBindLayout, {
    shadowMap: shadowRt.texture,
  });

  let shTime = 0;
  let shCamYaw = 0.45;
  let shCamPitch = 0.54;
  let shLightAngle = 2.08;
  let shPaused = false;
  let shVisMode = 0; // 0 = LIT+PCF, 1 = SHADOW MASK
  const shProj = mat4Perspective(Math.PI / 4, ASPECT, 0.1, 80.0);
  const shLightProj = mat4Ortho(-4.6, 4.6, -4.6, 4.6, 1.0, 24.0);

  const simpleShadowExample: RunningExample = {
    id: 'simple-shadow',
    shortName: '19 Shadow',
    title: '2-Pass Shadow Map (rendering/simple-shadow)',
    officialPath: 'rendering/simple-shadow',
    pipelineBadge: 'RSX 2-PASS SHADOW',
    description: '512x512 offscreen RTT depth pass + 2x2 PCF real-time shadows',
    defaultScale: '1080p',
    usesSpu: false,
    getPipelineInfo: () => shadowMainPipe.info,
    getStatusLine: () =>
      `RTT 512x512 2x2 PCF | ${shVisMode === 0 ? 'LIT' : 'SHADOW MASK'} | ${shPaused ? 'PAUSED' : 'LIVE'}`,
    getControlsHint: '[Stick] Orbit  [D-Pad L/R] Light  [X] Pause  [SQR] Mask',
    stepAndRender(inp) {
      if (inp.pressed.cross) shPaused = !shPaused;
      if (inp.pressed.square) shVisMode = 1 - shVisMode;
      if (inp.held.left) shLightAngle -= inp.dt * 1.3;
      if (inp.held.right) shLightAngle += inp.dt * 1.3;
      shCamYaw = (shCamYaw + inp.lx * inp.dt * 1.5) % (Math.PI * 2);
      shCamPitch = Math.max(0.16, Math.min(1.18, shCamPitch - inp.ly * inp.dt * 1.0));
      if (!shPaused) {
        shTime = (shTime + inp.dt) % 1000;
        if (!inp.held.left && !inp.held.right) {
          shLightAngle = (shLightAngle + inp.dt * 0.25) % (Math.PI * 2);
        }
      }

      // Directional sun orbiting overhead
      const lDist = 11.0;
      const lx = Math.cos(shLightAngle) * 6.4;
      const ly = 8.4;
      const lz = Math.sin(shLightAngle) * 6.4;
      const lLen = Math.hypot(lx, ly, lz);
      const lightDir = d.vec3f(lx / lLen, ly / lLen, lz / lLen);
      const lightView = mat4LookAt([lx, ly, lz], [0, 0.4, 0], [0, 1, 0]);
      const lightViewProj = mat4Mul(shLightProj, lightView);
      void lDist;

      // Camera view
      const cDist = 8.0;
      const cx = cDist * Math.sin(shCamYaw) * Math.cos(shCamPitch);
      const cy = cDist * Math.sin(shCamPitch) + 0.55;
      const cz = cDist * Math.cos(shCamYaw) * Math.cos(shCamPitch);
      const camView = mat4LookAt([cx, cy, cz], [0, 0.65, 0], [0, 1, 0]);
      const camViewProj = mat4Mul(shProj, camView);

      // Scene objects (dynamic shadow casters + static floor)
      const slabModel = mat4Mul(
        mat4Translate(0, 1.25 + Math.sin(shTime * 1.5) * 0.22, 0),
        mat4Mul(mat4RotateY(shTime * 0.75), mat4RotateX(Math.sin(shTime * 0.6) * 0.25)),
      );
      const pillarModel = mat4Translate(-1.85, 0.95, -0.75);
      const orbitCubeModel = mat4Mul(
        mat4Translate(Math.cos(shTime * 1.1) * 1.9, 0.85 + Math.cos(shTime * 2.0) * 0.25, Math.sin(shTime * 1.1) * 1.6),
        mat4Mul(mat4RotateY(-shTime * 1.2), mat4RotateZ(shTime * 0.8)),
      );
      const floorModel = mat4Translate(0, 0, 0);

      const casters = [
        { vb: shSlabVb, ib: shSlabIb, count: shSlabMesh.indices.length, model: slabModel, albedo: d.vec3f(0.92, 0.42, 0.36) },
        { vb: shPillarVb, ib: shPillarIb, count: shPillarMesh.indices.length, model: pillarModel, albedo: d.vec3f(0.32, 0.72, 0.96) },
        { vb: shCubeVb, ib: shCubeIb, count: shCubeMesh.indices.length, model: orbitCubeModel, albedo: d.vec3f(0.98, 0.78, 0.22) },
      ];

      const state3d = {
        depthTest: true,
        depthWrite: true,
        depthCompare: 'less' as const,
        cullMode: 'back' as const,
        frontFace: 'ccw' as const,
      };

      root.beginFrame([0.05, 0.07, 0.12, 1.0]);

      // PASS 1: Render shadow casters into 512x512 Offscreen Shadow Map RTT (RGBA8 packed 24-bit depth)
      root.beginRenderTarget(shadowRt, {
        clearColor: [1.0, 1.0, 1.0, 1.0],
        clearDepth: true,
        clearStencil: false,
      });
      for (let i = 0; i < casters.length; i++) {
        const obj = casters[i]!;
        shVpU.patch({
          mvp: mat4Mul(lightViewProj, obj.model),
          model: obj.model,
          normalMat: mat3NormalMatrix(obj.model),
        });
        shadowDepthPipe
          .withUniforms({ vp: shVpU })
          .withVertexLayout(mesh3dLayout, obj.vb)
          .withIndexBuffer(obj.ib)
          .withState(state3d)
          .drawIndexed(obj.count);
      }
      root.endRenderTarget();

      // PASS 2: Render full 3D scene from camera POV sampling 512x512 Shadow Map RTT with 2x2 PCF
      shFpU.patch({
        lightViewProj,
        camPos: d.vec3f(cx, cy, cz),
        lightDir,
        visMode: shVisMode,
        texelSize: 1.0 / 512.0,
      });

      // Draw floor receiving crisp real-time cast shadows
      shVpU.patch({
        mvp: mat4Mul(camViewProj, floorModel),
        model: floorModel,
        normalMat: mat3UpperLeft(floorModel),
      });
      shFpU.patch({ isFloor: 1.0, albedo: d.vec3f(0.68, 0.66, 0.84) });
      shadowMainPipe
        .withUniforms({ vp: shVpU, fp: shFpU })
        .withBindGroup(shadowBindGroup)
        .withVertexLayout(mesh3dLayout, shFloorVb)
        .withIndexBuffer(shFloorIb)
        .withState({ ...state3d, cullMode: 'none' })
        .drawIndexed(shFloorMesh.indices.length);

      // Draw lit + self-shadowed 3D objects
      shFpU.patch({ isFloor: 0.0 });
      for (let i = 0; i < casters.length; i++) {
        const obj = casters[i]!;
        shVpU.patch({
          mvp: mat4Mul(camViewProj, obj.model),
          model: obj.model,
          normalMat: mat3NormalMatrix(obj.model),
        });
        shFpU.patch({ albedo: obj.albedo });
        shadowMainPipe
          .withUniforms({ vp: shVpU, fp: shFpU })
          .withBindGroup(shadowBindGroup)
          .withVertexLayout(mesh3dLayout, obj.vb)
          .withIndexBuffer(obj.ib)
          .withState(state3d)
          .drawIndexed(obj.count);
      }

      root.endFrame();
    },
  };

  // -------------------------------------------------------------------------
  // 20. rendering/box-raytracing — 7x7x7 Translucent Voxel Grid via RSX 3D Texture
  // -------------------------------------------------------------------------
  const boxRayPipe = root.createRenderPipeline('box_raytracing');
  const voxelNames = ['RAINBOW PRISM', 'HOLLOW LATTICE', 'CORE CRYSTAL'] as const;
  const packVoxelData = (preset: 0 | 1 | 2): Uint8Array => {
    const items = generateVoxelSculpture(preset);
    const out = new Uint8Array(8 * 8 * 8 * 4);
    let idx = 0;
    for (let z = 0; z < 7; z++) {
      for (let y = 0; y < 7; y++) {
        for (let x = 0; x < 7; x++) {
          const item = items[idx++]!;
          const off = ((z * 8 + y) * 8 + x) * 4;
          out[off] = Math.round(item.r * 255);
          out[off + 1] = Math.round(item.g * 255);
          out[off + 2] = Math.round(item.b * 255);
          out[off + 3] = item.isActive ? 255 : 0;
        }
      }
    }
    return out;
  };
  const voxelDataTex = root.createStorageDataTexture({
    size: [7, 7, 7],
    items: generateVoxelSculpture(0),
    packRgba: (item, out, off) => {
      out[off] = Math.round(item.r * 255);
      out[off + 1] = Math.round(item.g * 255);
      out[off + 2] = Math.round(item.b * 255);
      out[off + 3] = item.isActive ? 255 : 0;
    },
    linear: false,
    repeat: false,
  });
  const voxelBindLayout = root.createBindGroupLayout({
    voxelTex: { texture: '3d', unit: 0 },
  });
  const voxelBindGroup = root.createBindGroup(voxelBindLayout, {
    voxelTex: voxelDataTex.texture,
  });
  const boxRayU = root.createUniform({
    camPos: d.vec3f(12, 8, 12),
    aspect: ASPECT,
    camRight: d.vec3f(1, 0, 0),
    density: 0.72,
    camUp: d.vec3f(0, 1, 0),
    solidMode: 0.0,
    camFwd: d.vec3f(0, 0, -1),
    time: 0.0,
  });

  let brTime = 0;
  let brYaw = 0.68;
  let brPitch = 0.34;
  let brSculpture = 0;
  let brSolidMode = 0;

  const boxRaytracingExample: RunningExample = {
    id: 'box-raytracing',
    shortName: '20 Voxel',
    title: 'Box Raytracing (rendering/box-raytracing)',
    officialPath: 'rendering/box-raytracing',
    pipelineBadge: 'RSX HW 3D TEX',
    description: '7x7x7 translucent voxel grid via RSX 3D texture & 3D DDA loop',
    defaultScale: '720p',
    usesSpu: false,
    getPipelineInfo: () => boxRayPipe.info,
    getStatusLine: () =>
      `${voxelNames[brSculpture]!} | ${brSolidMode ? 'SOLID' : 'GLASS'} | 8x8x8 3D`,
    getControlsHint: '[L-Stick] Orbit  [X] Sculpture  [SQR] Glass / Solid',
    stepAndRender(inp) {
      brTime = (brTime + inp.dt) % 1000;
      brYaw = (brYaw + inp.lx * inp.dt * 1.5 + (Math.abs(inp.lx) < 0.15 ? inp.dt * 0.38 : 0)) % (Math.PI * 2);
      brPitch = Math.max(-0.95, Math.min(0.95, brPitch - inp.ly * inp.dt * 1.2));
      if (inp.pressed.cross) {
        brSculpture = (brSculpture + 1) % 3;
        voxelDataTex.update(packVoxelData(brSculpture as 0 | 1 | 2));
      }
      if (inp.pressed.square) {
        brSolidMode = 1 - brSolidMode;
      }

      const dist = 14.2;
      const targetX = 3.5;
      const targetY = 4.0;
      const targetZ = 3.5;
      const cx = targetX + dist * Math.sin(brYaw) * Math.cos(brPitch);
      const cy = targetY + dist * Math.sin(brPitch);
      const cz = targetZ + dist * Math.cos(brYaw) * Math.cos(brPitch);

      // Camera basis vectors looking at [3.5, 3.5, 3.5]
      let fx = targetX - cx;
      let fy = targetY - cy;
      let fz = targetZ - cz;
      const flen = Math.hypot(fx, fy, fz) || 1;
      fx /= flen; fy /= flen; fz /= flen;

      let rx = -fz;
      let ry = 0;
      let rz = fx;
      const rlen = Math.hypot(rx, ry, rz) || 1;
      rx /= rlen; rz /= rlen;

      const ux = ry * fz - rz * fy;
      const uy = rz * fx - rx * fz;
      const uz = rx * fy - ry * fx;

      boxRayU.patch({
        camPos: d.vec3f(cx, cy, cz),
        aspect: ASPECT,
        camRight: d.vec3f(rx, ry, rz),
        density: 0.72,
        camUp: d.vec3f(ux, uy, uz),
        solidMode: brSolidMode,
        camFwd: d.vec3f(fx, fy, fz),
        time: brTime,
      });

      root.beginFrame([0.03, 0.04, 0.08, 1.0]);
      boxRayPipe
        .withUniforms({ fp: boxRayU })
        .withBindGroup(voxelBindGroup)
        .draw(3);
      root.endFrame();
    },
  };

  // -------------------------------------------------------------------------
  // 21. rendering/triplanar-mapping — Seam-Free 3D Mesh Triplanar Texture Blending
  // -------------------------------------------------------------------------
  const tripPipe = root.createRenderPipeline('triplanar_mapping');
  const triMatNames = ['STONE', 'TECH PCB', 'MARBLE'] as const;
  const triScales = [1.18, 1.15, 0.92] as const;
  const triBumps = [0.68, 0.62, 0.36] as const;

  const triInitMat = generateTriplanarMaterial(0, 128);
  const triAlbedoTex: PocketTgpuTexture = root.createTexture({
    size: [128, 128],
    linear: true,
    repeat: true,
    rgba: triInitMat.albedoRgba,
  });
  const triNormalTex: PocketTgpuTexture = root.createTexture({
    size: [128, 128],
    linear: true,
    repeat: true,
    rgba: triInitMat.normalRoughRgba,
  });
  const triMatCache: (ReturnType<typeof generateTriplanarMaterial> | null)[] = [triInitMat, null, null];
  const triBindLayout = root.createBindGroupLayout({
    albedoTex: { texture: '2d', unit: 0 },
    normalTex: { texture: '2d', unit: 1 },
  });
  const triBindGroup = root.createBindGroup(triBindLayout, {
    albedoTex: triAlbedoTex,
    normalTex: triNormalTex,
  });

  const triVpU = root.createUniform({
    mvp: mat4Identity(),
    model: mat4Identity(),
    normalMat: new Float32Array(9),
  });
  const triFpU = root.createUniform({
    camPos: d.vec3f(0, 0.7, 4.2),
    sharpness: 4.5,
    lightDir: d.vec3f(0.58, 0.74, 0.52),
    texScale: 0.68,
    bumpStrength: 0.62,
    showWeights: 0.0,
    rimTint: d.vec2f(0.4, 0.8),
  });

  let tripTime = 0;
  let triYaw = 0.52;
  let triPitch = 0.24;
  let triSharpness = 4.5;
  let triMatIdx = 0;
  let triMeshIdx = 0;
  const triProj = mat4Perspective(Math.PI / 4, ASPECT, 0.1, 80.0);

  const triplanarExample: RunningExample = {
    id: 'triplanar-mapping',
    shortName: '21 Tripln',
    title: 'Triplanar (rendering/triplanar-mapping)',
    officialPath: 'rendering/triplanar-mapping',
    pipelineBadge: 'RSX 3D TRIPLANAR',
    description: 'Seam-free X/Y/Z triplanar albedo & bump blending on 3D meshes',
    defaultScale: '1080p',
    usesSpu: false,
    getPipelineInfo: () => tripPipe.info,
    getStatusLine: () =>
      `${triMatNames[triMatIdx]!} | ${cmMeshes[triMeshIdx]!.name} | SHARP ${triSharpness.toFixed(1)}`,
    getControlsHint: '[L-Stick] Orbit  [D-Pad U/D] Sharpness  [X] Mat  [SQR] Mesh',
    stepAndRender(inp) {
      tripTime = (tripTime + inp.dt) % 1000;
      triYaw = (triYaw + inp.lx * inp.dt * 1.5 + (Math.abs(inp.lx) < 0.15 ? inp.dt * 0.28 : 0)) % (Math.PI * 2);
      triPitch = Math.max(-0.9, Math.min(0.9, triPitch - inp.ly * inp.dt * 1.2));
      if (inp.held.up || inp.pressed.up) triSharpness = Math.min(12.0, triSharpness + inp.dt * 4.0);
      if (inp.held.down || inp.pressed.down) triSharpness = Math.max(1.0, triSharpness - inp.dt * 4.0);
      if (inp.pressed.cross) {
        triMatIdx = (triMatIdx + 1) % 3;
        let mat = triMatCache[triMatIdx];
        if (!mat) {
          mat = generateTriplanarMaterial(triMatIdx as 0 | 1 | 2, 128);
          triMatCache[triMatIdx] = mat;
        }
        triAlbedoTex.uploadRgba?.(mat.albedoRgba);
        triNormalTex.uploadRgba?.(mat.normalRoughRgba);
      }
      if (inp.pressed.square) {
        triMeshIdx = (triMeshIdx + 1) % cmMeshes.length;
      }

      const mesh = cmMeshes[triMeshIdx]!;
      const dist = 4.65;
      const cx = dist * Math.sin(triYaw) * Math.cos(triPitch);
      const cy = dist * Math.sin(triPitch);
      const cz = dist * Math.cos(triYaw) * Math.cos(triPitch);
      const view = mat4LookAt([cx, cy, cz], [0, 0.25, 0], [0, 1, 0]);
      const model = mat4Mul(mat4RotateY(tripTime * 0.42), mat4RotateX(tripTime * 0.24 + 0.25));
      const mvp = mat4Mul(mat4Mul(triProj, view), model);

      triVpU.patch({ mvp, model, normalMat: mat3UpperLeft(model) });
      triFpU.patch({
        camPos: d.vec3f(cx, cy, cz),
        sharpness: triSharpness,
        lightDir: d.vec3f(0.58, 0.74, 0.52),
        texScale: triScales[triMatIdx]!,
        bumpStrength: triBumps[triMatIdx]!,
        showWeights: 0.0,
      });

      root.beginFrame([0.05, 0.07, 0.12, 1.0]);
      tripPipe
        .withUniforms({ vp: triVpU, fp: triFpU })
        .withBindGroup(triBindGroup)
        .withVertexLayout(mesh3dLayout, mesh.vb)
        .withIndexBuffer(mesh.ib)
        .withState({
          depthTest: true,
          depthWrite: true,
          depthCompare: 'less',
          cullMode: 'back',
          frontFace: 'ccw',
        })
        .drawIndexed(mesh.count);
      root.endFrame();
    },
  };

  // -------------------------------------------------------------------------
  // 22. image-processing/blur — 3-Pass Separable Offscreen RTT Gaussian Blur
  // -------------------------------------------------------------------------
  const blurScenePipe = root.createRenderPipeline('blur_scene');
  const blurHorizPipe = root.createRenderPipeline('blur_horiz');
  const blurCompPipe = root.createRenderPipeline('blur_composite');

  const BLUR_W = 960;
  const BLUR_H = 540;
  const blurRttA = root.createRenderTarget(BLUR_W, BLUR_H, { withDepth: false, linear: true });
  const blurRttB = root.createRenderTarget(BLUR_W, BLUR_H, { withDepth: false, linear: true });

  const blurSceneU = root.createUniform({
    time: 0.0,
    aspect: ASPECT,
    sceneMode: 0.0,
    pad: 0.0,
  });
  const blurHorizU = root.createUniform({
    texelStep: d.vec2f(4.0 / BLUR_W, 0.0),
    splitX: 0.5,
    radius: 4.0,
  });
  const blurVertU = root.createUniform({
    texelStep: d.vec2f(0.0, 4.0 / BLUR_H),
    splitX: 0.5,
    radius: 4.0,
  });

  const blurHorizLayout = root.createBindGroupLayout({
    srcTex0: { texture: '2d', unit: 0 },
  });
  const blurHorizBg = root.createBindGroup(blurHorizLayout, {
    srcTex0: blurRttA.texture,
  });
  const blurCompLayout = root.createBindGroupLayout({
    srcTex0: { texture: '2d', unit: 0 },
    srcTex1: { texture: '2d', unit: 1 },
  });
  const blurCompBg = root.createBindGroup(blurCompLayout, {
    srcTex0: blurRttA.texture,
    srcTex1: blurRttB.texture,
  });

  const blurSceneNames = ['NEON', 'CHECKER', 'COLOR BARS'] as const;
  let blTime = 0;
  let blRadius = 4.5;
  let blSplitX = 0.5;
  let blSceneMode = 0;

  const blurExample: RunningExample = {
    id: 'blur',
    shortName: '22 Blur',
    title: 'Gaussian Blur (image-processing/blur)',
    officialPath: 'image-processing/blur',
    pipelineBadge: 'RSX 3-PASS RTT',
    description: '3-pass offscreen RTT separable Gaussian blur split comparison',
    defaultScale: '1080p',
    usesSpu: false,
    getPipelineInfo: () => blurCompPipe.info,
    getStatusLine: () =>
      `${blurSceneNames[blSceneMode]!} | RAD ${blRadius.toFixed(1)} | ORIG|BLUR`,
    getControlsHint: '[D-Pad L/R] Blur Radius  [L-Stick] Split  [X] Scene',
    stepAndRender(inp) {
      blTime = (blTime + inp.dt) % 1000;
      if (inp.held.right || inp.pressed.right) blRadius = Math.min(10.0, blRadius + inp.dt * 4.5);
      if (inp.held.left || inp.pressed.left) blRadius = Math.max(0.0, blRadius - inp.dt * 4.5);
      blSplitX = Math.max(0.08, Math.min(0.92, blSplitX + inp.lx * inp.dt * 0.65));
      if (inp.pressed.cross) blSceneMode = (blSceneMode + 1) % 3;

      blurSceneU.patch({ time: blTime, aspect: ASPECT, sceneMode: blSceneMode });
      blurHorizU.patch({
        texelStep: d.vec2f(blRadius / BLUR_W, 0.0),
        splitX: blSplitX,
        radius: blRadius,
      });
      blurVertU.patch({
        texelStep: d.vec2f(0.0, blRadius / BLUR_H),
        splitX: blSplitX,
        radius: blRadius,
      });

      root.beginFrame([0.03, 0.04, 0.08, 1.0]);

      // Pass 1: Render crisp high-contrast procedural scene -> RTT_A (960x540)
      root.beginRenderTarget(blurRttA, {
        clearColor: [0.04, 0.05, 0.10, 1.0],
        clearDepth: false,
        clearStencil: false,
      });
      blurScenePipe
        .withUniforms({ fp: blurSceneU })
        .draw(3);
      root.endRenderTarget();

      // Pass 2: 9-tap horizontal separable Gaussian blur RTT_A -> RTT_B (960x540)
      root.beginRenderTarget(blurRttB, {
        clearColor: [0.0, 0.0, 0.0, 1.0],
        clearDepth: false,
        clearStencil: false,
      });
      blurHorizPipe
        .withUniforms({ fp: blurHorizU })
        .withBindGroup(blurHorizBg)
        .draw(3);
      root.endRenderTarget();

      // Pass 3: Native 1080p split-screen: Original (RTT_A) | 9-tap vertical blur of RTT_B
      blurCompPipe
        .withUniforms({ fp: blurVertU })
        .withBindGroup(blurCompBg)
        .draw(3);

      root.endFrame();
    },
  };

  // -------------------------------------------------------------------------
  // 23. algorithms/matrix-multiplication — 6xSPU 8x8 Tiled MatMul + buffer.read() Verify
  // -------------------------------------------------------------------------
  const matmulRenderPipe = root.createRenderPipeline('matmul');
  const matmulComputePipe = root.createGuardedComputePipeline('matmul_tiled');

  const matA32 = root.createBuffer(32 * 32 * 4, undefined, 'f32');
  const matB32 = root.createBuffer(32 * 32 * 4, undefined, 'f32');
  const matC32 = root.createBuffer(32 * 32 * 4, undefined, 'f32');
  const matA64 = root.createBuffer(64 * 64 * 4, undefined, 'f32');
  const matB64 = root.createBuffer(64 * 64 * 4, undefined, 'f32');
  const matC64 = root.createBuffer(64 * 64 * 4, undefined, 'f32');

  const texA32 = root.createTexture({ size: [32, 32], linear: false, repeat: false });
  const texB32 = root.createTexture({ size: [32, 32], linear: false, repeat: false });
  const texC32 = root.createTexture({ size: [32, 32], linear: false, repeat: false });
  const texA64 = root.createTexture({ size: [64, 64], linear: false, repeat: false });
  const texB64 = root.createTexture({ size: [64, 64], linear: false, repeat: false });
  const texC64 = root.createTexture({ size: [64, 64], linear: false, repeat: false });

  const matmulParamsU32 = new Uint32Array(4);
  const matmulFpU = root.createUniform({ aspect: ASPECT, matSize: 64, time: 0, verifiedOk: 1.0 });

  let mmUse64 = true;
  let mmSeed = 1337;
  let mmMaxErr = 0.0;
  let mmVerified = true;
  let mmTime = 0;

  const mmRand = () => {
    mmSeed = (mmSeed * 1664525 + 1013904223) >>> 0;
    return (mmSeed / 0xffffffff) * 2.0 - 1.0;
  };

  const runMatMulAndVerify = () => {
    const n = mmUse64 ? 64 : 32;
    const total = n * n;
    const hostA = new Float32Array(total);
    const hostB = new Float32Array(total);
    const freq = (Math.PI * 4.0) / n;
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        // Structured harmonic pattern + random perturbation for visually crisp heatmaps + nontrivial math
        const waveA = Math.sin(r * freq + mmSeed * 0.001) * Math.cos(c * freq * 0.5);
        const waveB = Math.cos((r - c) * freq * 0.75);
        hostA[r * n + c] = waveA * 0.65 + mmRand() * 0.35;
        hostB[r * n + c] = waveB * 0.65 + mmRand() * 0.35;
      }
    }

    const bufA = mmUse64 ? matA64 : matA32;
    const bufB = mmUse64 ? matB64 : matB32;
    const bufC = mmUse64 ? matC64 : matC32;
    const tA = mmUse64 ? texA64 : texA32;
    const tB = mmUse64 ? texB64 : texB32;
    const tC = mmUse64 ? texC64 : texC32;

    bufA.write(hostA);
    bufB.write(hostB);
    matmulParamsU32[0] = n;
    matmulParamsU32[1] = 0;
    matmulParamsU32[2] = 0;
    matmulParamsU32[3] = 0;

    // Execute 8x8 workgroupVar + workgroupBarrier tiled MatMul across all 6 Cell SPUs
    matmulComputePipe.dispatchWorkgroups(n / 8, n / 8, 1, {
      buffers: [bufA, bufB, bufC],
      params: matmulParamsU32,
      totalX: n,
      totalY: n,
    });

    // Read back GPU result buffer via buffer.read() and verify EVERY element against CPU reference!
    const gpuC = bufC.read('f32') as Float32Array;
    let maxErr = 0.0;
    for (let r = 0; r < n; r++) {
      const rowOff = r * n;
      for (let c = 0; c < n; c++) {
        let sum = 0.0;
        for (let k = 0; k < n; k++) {
          sum += hostA[rowOff + k]! * hostB[k * n + c]!;
        }
        const err = Math.abs((gpuC[rowOff + c] ?? 0) - sum);
        if (err > maxErr) maxErr = err;
      }
    }
    mmMaxErr = maxErr;
    mmVerified = maxErr < 1e-3;

    bufA.uploadToTexture(tA, 'f32-heatmap', n, n);
    bufB.uploadToTexture(tB, 'f32-heatmap', n, n);
    bufC.uploadToTexture(tC, 'f32-heatmap', n, n);
  };

  runMatMulAndVerify();

  const matmulExample: RunningExample = {
    id: 'matrix-multiplication',
    shortName: '23 MatMul',
    title: 'Tiled MatMul (algorithms/matrix-multiplication)',
    officialPath: 'algorithms/matrix-multiplication',
    pipelineBadge: '6xSPU WG-TILED',
    description: '6xSPU 8x8 workgroupVar tiled C=A*B + buffer.read() CPU verify',
    defaultScale: '1080p',
    usesSpu: true,
    getPipelineInfo: () => matmulRenderPipe.info,
    getStatusLine: () =>
      `${mmUse64 ? '64x64' : '32x32'} | ERR ${mmMaxErr.toFixed(4)} | ${mmVerified ? 'VERIFIED OK' : 'MISMATCH'}`,
    getControlsHint: '[X] Randomize & Verify  [SQR] 32x32 / 64x64',
    stepAndRender(inp) {
      mmTime = (mmTime + inp.dt) % 1000;
      if (inp.pressed.cross) {
        mmSeed = (mmSeed + 7919) >>> 0;
        runMatMulAndVerify();
      }
      if (inp.pressed.square) {
        mmUse64 = !mmUse64;
        runMatMulAndVerify();
      }

      // Keep live 6xSPU telemetry active every frame
      const n = mmUse64 ? 64 : 32;
      matmulParamsU32[0] = n;
      matmulComputePipe.dispatchWorkgroups(n / 8, n / 8, 1, {
        buffers: mmUse64 ? [matA64, matB64, matC64] : [matA32, matB32, matC32],
        params: matmulParamsU32,
        totalX: n,
        totalY: n,
      });

      matmulFpU.patch({
        aspect: ASPECT,
        matSize: n,
        time: mmTime,
        verifiedOk: mmVerified ? 1.0 : 0.0,
      });

      root.beginFrame([0.025, 0.04, 0.085, 1.0]);
      matmulRenderPipe
        .withUniforms({ fp: matmulFpU })
        .withTexture(mmUse64 ? texA64 : texA32, 0)
        .withTexture(mmUse64 ? texB64 : texB32, 1)
        .withTexture(mmUse64 ? texC64 : texC32, 2)
        .draw(3);
      root.endFrame();
    },
  };

  // -------------------------------------------------------------------------
  // 24. simulation/gravity — 6xSPU 320-Body 3D N-Body Orbital Gravity + RSX Glow
  // -------------------------------------------------------------------------
  const GRAV_COUNT = 320;
  const gravRenderPipe = root.createRenderPipeline('gravity', {
    depthTest: false,
    depthWrite: false,
    blend: 'additive',
    cullMode: 'none',
  });
  const gravComputePipe = root.createGuardedComputePipeline('gravity_step');

  const gravBodiesA = root.createBuffer(GRAV_COUNT * 32, undefined, 'f32');
  const gravBodiesB = root.createBuffer(GRAV_COUNT * 32, undefined, 'f32');
  const gravVertsCpu = root.createBuffer(GRAV_COUNT * 4 * 32, undefined, 'f32');
  const gravVramVb = root.createVertexBuffer(new Float32Array(GRAV_COUNT * 4 * 8));

  const gravIndices = new Uint16Array(GRAV_COUNT * 6);
  for (let i = 0; i < GRAV_COUNT; i++) {
    const v0 = i * 4;
    const o = i * 6;
    gravIndices[o + 0] = v0 + 0;
    gravIndices[o + 1] = v0 + 1;
    gravIndices[o + 2] = v0 + 2;
    gravIndices[o + 3] = v0 + 0;
    gravIndices[o + 4] = v0 + 2;
    gravIndices[o + 5] = v0 + 3;
  }
  const gravIbuf = root.createIndexBuffer(gravIndices);
  const quad32Layout: VertexLayoutDescriptor = {
    stride: 32,
    attribs: [
      { vreg: 0, comps: 4, type: 'f32', offset: 0 },
      { vreg: 1, comps: 4, type: 'f32', offset: 16 },
    ],
  };

  const gravVpU = root.createUniform({ mvp: mat4Identity() });
  const gravParamBuf = new ArrayBuffer(16 * 4);
  const gravParamU32 = new Uint32Array(gravParamBuf);
  const gravParamF32 = new Float32Array(gravParamBuf);
  const gravPresetNames = ['SOLAR RING', 'BINARY STARS', 'GALAXY MERGE'] as const;

  let gravPreset = 0;
  let gravPaused = false;
  let gravPing = false;
  let gravYaw = 0.45;
  let gravPitch = 0.48;

  const initGravityPreset = (preset: number) => {
    const data = new Float32Array(GRAV_COUNT * 8);
    let seed = 4242 + preset * 997;
    const rnd = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 0xffffffff;
    };
    const setBody = (
      i: number,
      px: number, py: number, pz: number, mass: number,
      vx: number, vy: number, vz: number, hue: number,
    ) => {
      const o = i * 8;
      data[o + 0] = px; data[o + 1] = py; data[o + 2] = pz; data[o + 3] = mass;
      data[o + 4] = vx; data[o + 5] = vy; data[o + 6] = vz; data[o + 7] = hue;
    };
    const G = 0.35;

    if (preset === 0) {
      // Solar Ring: massive glowing central star + Keplerian 3D ring
      const starMass = 58.0;
      setBody(0, 0, 0, 0, starMass, 0, 0, 0, 0.12);
      for (let i = 1; i < GRAV_COUNT; i++) {
        const ang = rnd() * Math.PI * 2.0;
        const r = 1.6 + Math.pow(rnd(), 0.72) * 5.2;
        const y = (rnd() - 0.5) * 0.42 * (1.0 + r * 0.12);
        const speed = Math.sqrt((G * starMass) / r) * (0.96 + rnd() * 0.08);
        const m = 0.15 + Math.pow(rnd(), 3.0) * 1.6;
        const hue = 0.08 + (r / 7.0) * 0.62;
        setBody(
          i,
          Math.cos(ang) * r, y, Math.sin(ang) * r, m,
          -Math.sin(ang) * speed, (rnd() - 0.5) * 0.08, Math.cos(ang) * speed, hue,
        );
      }
    } else if (preset === 1) {
      // Binary Stars orbiting each other + circumbinary planets
      const mStar = 36.0;
      const sep = 1.35;
      const vBin = Math.sqrt((G * mStar) / (4.0 * sep));
      setBody(0, -sep, 0, 0, mStar, 0, 0, -vBin, 0.08);
      setBody(1, sep, 0, 0, mStar, 0, 0, vBin, 0.58);
      for (let i = 2; i < GRAV_COUNT; i++) {
        const ang = rnd() * Math.PI * 2.0;
        const r = 2.8 + rnd() * 4.4;
        const y = (rnd() - 0.5) * 0.55;
        const speed = Math.sqrt((G * mStar * 2.0) / r) * (0.95 + rnd() * 0.1);
        const m = 0.15 + rnd() * 0.7;
        setBody(
          i,
          Math.cos(ang) * r, y, Math.sin(ang) * r, m,
          -Math.sin(ang) * speed, (rnd() - 0.5) * 0.12, Math.cos(ang) * speed, 0.48 + rnd() * 0.45,
        );
      }
    } else {
      // Galaxy Merge: two tilted orbiting star clusters approaching each other
      const coreMass = 32.0;
      setBody(0, -2.5, 0.35, -0.8, coreMass, 0.55, -0.05, 0.42, 0.10);
      setBody(1, 2.5, -0.35, 0.8, coreMass, -0.55, 0.05, -0.42, 0.60);
      for (let i = 2; i < GRAV_COUNT; i++) {
        const gIdx = i & 1;
        const cx = gIdx === 0 ? -2.5 : 2.5;
        const cy = gIdx === 0 ? 0.35 : -0.35;
        const cz = gIdx === 0 ? -0.8 : 0.8;
        const cvx = gIdx === 0 ? 0.55 : -0.55;
        const cvz = gIdx === 0 ? 0.42 : -0.42;
        const ang = rnd() * Math.PI * 2.0;
        const r = 0.65 + Math.pow(rnd(), 0.75) * 2.6;
        const spd = Math.sqrt((G * coreMass) / r);
        const tilt = gIdx === 0 ? 0.35 : -0.38;
        const lx = Math.cos(ang) * r;
        const lz = Math.sin(ang) * r;
        const ly = lz * Math.sin(tilt) + (rnd() - 0.5) * 0.25;
        const lvx = -Math.sin(ang) * spd;
        const lvz = Math.cos(ang) * spd;
        const lvy = lvz * Math.sin(tilt);
        setBody(
          i,
          cx + lx, cy + ly, cz + lz * Math.cos(tilt), 0.18 + rnd() * 0.4,
          cvx + lvx, lvy, cvz + lvz * Math.cos(tilt), gIdx === 0 ? 0.06 + rnd() * 0.16 : 0.54 + rnd() * 0.22,
        );
      }
    }
    gravBodiesA.write(data);
    gravBodiesB.write(data);
    gravPing = false;
  };
  initGravityPreset(0);

  const gravProj = mat4Perspective((48 * Math.PI) / 180, ASPECT, 0.2, 60.0);

  const gravityExample: RunningExample = {
    id: 'gravity',
    shortName: '24 Gravity',
    title: 'N-Body 3D Gravity (simulation/gravity)',
    officialPath: 'simulation/gravity',
    pipelineBadge: '6xSPU N-BODY 3D',
    description: '6xSPU 320-body 3D N-body orbital gravity + RSX additive glow',
    defaultScale: '1080p',
    usesSpu: true,
    getPipelineInfo: () => gravRenderPipe.info,
    getStatusLine: () =>
      `${gravPresetNames[gravPreset]!} | ${GRAV_COUNT} BODIES${gravPaused ? ' [PAUSED]' : ''}`,
    getControlsHint: '[L-Stick] Orbit 3D  [X] Preset  [SQR] Pause',
    stepAndRender(inp) {
      if (inp.pressed.cross) {
        gravPreset = (gravPreset + 1) % 3;
        initGravityPreset(gravPreset);
      }
      if (inp.pressed.square) gravPaused = !gravPaused;

      gravYaw += (inp.lx !== 0 ? inp.lx * 1.9 : 0.18) * inp.dt;
      gravPitch = Math.max(-1.15, Math.min(1.25, gravPitch - inp.ly * 1.5 * inp.dt));

      const camDist = 11.5;
      const ex = Math.cos(gravPitch) * Math.sin(gravYaw) * camDist;
      const ey = Math.sin(gravPitch) * camDist;
      const ez = Math.cos(gravPitch) * Math.cos(gravYaw) * camDist;
      const view = mat4LookAt([ex, ey, ez], [0, 0, 0], [0, 1, 0]);
      const mvp = mat4Mul(gravProj, view);

      // Extract camera right & up basis vectors from view matrix rows 0 & 1 (column-major)
      const camRightX = view[0]!, camRightY = view[4]!, camRightZ = view[8]!;
      const camUpX = view[1]!, camUpY = view[5]!, camUpZ = view[9]!;

      gravParamU32[0] = GRAV_COUNT;
      gravParamU32[1] = gravPaused ? 1 : 0;
      gravParamF32[2] = Math.min(inp.dt, 0.022);
      gravParamF32[3] = 0.28;
      gravParamF32[4] = camRightX;
      gravParamF32[5] = camRightY;
      gravParamF32[6] = camRightZ;
      gravParamF32[7] = 0.35;
      gravParamF32[8] = camUpX;
      gravParamF32[9] = camUpY;
      gravParamF32[10] = camUpZ;
      gravParamF32[11] = 1.0;

      const srcBuf = gravPing ? gravBodiesB : gravBodiesA;
      const dstBuf = gravPing ? gravBodiesA : gravBodiesB;
      gravComputePipe.dispatchWorkgroups(GRAV_COUNT / 64, 1, 1, {
        buffers: [srcBuf, dstBuf, gravVertsCpu],
        params: gravParamF32,
        totalX: GRAV_COUNT,
      });
      if (!gravPaused) gravPing = !gravPing;

      gravVertsCpu.uploadToVertexBuffer(gravVramVb);
      gravVpU.patch({ mvp });

      root.beginFrame([0.01, 0.015, 0.038, 1.0]);
      gravRenderPipe
        .withUniforms({ vp: gravVpU })
        .withVertexLayout(quad32Layout, gravVramVb)
        .withIndexBuffer(gravIbuf)
        .drawIndexed(GRAV_COUNT * 6);
      root.endFrame();
    },
  };

  // -------------------------------------------------------------------------
  // 25. simulation/confetti — 6xSPU 512 Tumbling 3D Confetti Ribbons + RSX Shimmer
  // -------------------------------------------------------------------------
  const CONF_COUNT = 512;
  const confRenderPipe = root.createRenderPipeline('confetti', {
    depthTest: true,
    depthWrite: true,
    cullMode: 'none',
    blend: 'none',
  });
  const confComputePipe = root.createGuardedComputePipeline('confetti_step');

  const confParticlesBuf = root.createBuffer(CONF_COUNT * 64, undefined, 'f32');
  const confVertsCpu = root.createBuffer(CONF_COUNT * 4 * 32, undefined, 'f32');
  const confVramVb = root.createVertexBuffer(new Float32Array(CONF_COUNT * 4 * 8));

  const confIndices = new Uint16Array(CONF_COUNT * 6);
  for (let i = 0; i < CONF_COUNT; i++) {
    const v0 = i * 4;
    const o = i * 6;
    confIndices[o + 0] = v0 + 0;
    confIndices[o + 1] = v0 + 1;
    confIndices[o + 2] = v0 + 2;
    confIndices[o + 3] = v0 + 0;
    confIndices[o + 4] = v0 + 2;
    confIndices[o + 5] = v0 + 3;
  }
  const confIbuf = root.createIndexBuffer(confIndices);

  // Seed initial vibrant 3D confetti cloud filling the 1080p viewport immediately on entry
  {
    const initP = new Float32Array(CONF_COUNT * 16);
    let s = 9001;
    const rnd = () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 0xffffffff;
    };
    for (let i = 0; i < CONF_COUNT; i++) {
      const o = i * 16;
      initP[o + 0] = (rnd() - 0.5) * 6.0;
      initP[o + 1] = (rnd() - 0.5) * 4.4;
      initP[o + 2] = (rnd() - 0.5) * 2.4;
      initP[o + 3] = rnd() * Math.PI * 2;
      initP[o + 4] = (rnd() - 0.5) * 1.4;
      initP[o + 5] = -0.35 - rnd() * 0.9;
      initP[o + 6] = (rnd() - 0.5) * 0.8;
      initP[o + 7] = 2.8 + rnd() * 4.6;
      initP[o + 8] = rnd() * 6.28;
      initP[o + 9] = rnd() * 6.28;
      initP[o + 10] = rnd() * 6.28;
      initP[o + 11] = 0.075 + rnd() * 0.055;
      initP[o + 12] = 1.0; initP[o + 13] = 0.8; initP[o + 14] = 0.2;
      initP[o + 15] = rnd();
    }
    confParticlesBuf.write(initP);
  }

  const confProj = mat4Perspective((46 * Math.PI) / 180, ASPECT, 0.2, 30.0);
  const confView = mat4LookAt([0, 0.15, 5.4], [0, 0, 0], [0, 1, 0]);
  const confMvp = mat4Mul(confProj, confView);
  const confVpU = root.createUniform({ mvp: confMvp });

  const confParamBuf = new ArrayBuffer(8 * 4);
  const confParamU32 = new Uint32Array(confParamBuf);
  const confParamF32 = new Float32Array(confParamBuf);
  const confThemeNames = ['PARTY', 'GOLD', 'NEON'] as const;

  let confTheme = 0;
  let confWindX = 0.25;
  let confTime = 0;
  let confFrame = 1;
  let confBurst = 0;

  const confettiExample: RunningExample = {
    id: 'confetti',
    shortName: '25 Confetti',
    title: '3D Confetti Physics (simulation/confetti)',
    officialPath: 'simulation/confetti',
    pipelineBadge: '6xSPU 3D PARTICLES',
    description: '6xSPU 512 tumbling 3D confetti ribbons + RSX metallic shimmer',
    defaultScale: '1080p',
    usesSpu: true,
    getPipelineInfo: () => confRenderPipe.info,
    getStatusLine: () =>
      `${CONF_COUNT} RIBBONS | ${confThemeNames[confTheme]!} | WIND ${confWindX >= 0 ? '+' : ''}${confWindX.toFixed(1)}`,
    getControlsHint: '[X] Burst Cannon  [D-Pad L/R] Wind  [SQR] Theme',
    stepAndRender(inp) {
      confTime = (confTime + inp.dt) % 1000;
      confFrame++;
      if (inp.pressed.cross) confBurst = 1;
      if (inp.pressed.square) confTheme = (confTheme + 1) % 3;
      if (inp.held.left || inp.pressed.left) confWindX = Math.max(-3.5, confWindX - inp.dt * 2.6);
      if (inp.held.right || inp.pressed.right) confWindX = Math.min(3.5, confWindX + inp.dt * 2.6);

      confParamU32[0] = CONF_COUNT;
      confParamU32[1] = confBurst;
      confParamU32[2] = confTheme;
      confParamU32[3] = confFrame;
      confParamF32[4] = Math.min(inp.dt, 0.03);
      confParamF32[5] = confTime;
      confParamF32[6] = confWindX;
      confParamF32[7] = 1.65;
      confBurst = 0;

      // particles = in-place read+write slice (flags=7); vertsOut = write-only slice (flags=6)
      confComputePipe.dispatchWorkgroups(CONF_COUNT / 64, 1, 1, {
        buffers: [confParticlesBuf, confVertsCpu],
        flags: [
          TGPU_BUF_FLAG_READ | TGPU_BUF_FLAG_WRITE | TGPU_BUF_FLAG_SLICE,
          TGPU_BUF_FLAG_WRITE | TGPU_BUF_FLAG_SLICE,
        ],
        params: confParamF32,
        totalX: CONF_COUNT,
      });

      confVertsCpu.uploadToVertexBuffer(confVramVb);
      confVpU.patch({ mvp: confMvp });

      root.beginFrame([0.045, 0.055, 0.11, 1.0]);
      confRenderPipe
        .withUniforms({ vp: confVpU })
        .withVertexLayout(quad32Layout, confVramVb)
        .withIndexBuffer(confIbuf)
        .drawIndexed(CONF_COUNT * 6);
      root.endFrame();
    },
  };

  // -------------------------------------------------------------------------
  // 26. simulation/fluid-double-buffering — 6xSPU 64x64 5-Pass Navier-Stokes Fluid
  // -------------------------------------------------------------------------
  const FLUID_N = 64;
  const FLUID_WGS = FLUID_N / 8;
  const fluidRenderPipe = root.createRenderPipeline('fluid');
  const fluidAdvectVelPipe = root.createGuardedComputePipeline('fluid_advect_vel');
  const fluidDivPipe = root.createGuardedComputePipeline('fluid_divergence');
  const fluidPresPipe = root.createGuardedComputePipeline('fluid_pressure');
  const fluidProjPipe = root.createGuardedComputePipeline('fluid_project');
  const fluidAdvectDyePipe = root.createGuardedComputePipeline('fluid_advect_dye');

  const flVelA = root.createBuffer(FLUID_N * FLUID_N * 8, undefined, 'f32');
  const flVelB = root.createBuffer(FLUID_N * FLUID_N * 8, undefined, 'f32');
  const flDiv = root.createBuffer(FLUID_N * FLUID_N * 4, undefined, 'f32');
  const flPresA = root.createBuffer(FLUID_N * FLUID_N * 4, undefined, 'f32');
  const flPresB = root.createBuffer(FLUID_N * FLUID_N * 4, undefined, 'f32');
  const flDyeA = root.createBuffer(FLUID_N * FLUID_N * 16, undefined, 'f32');
  const flDyeB = root.createBuffer(FLUID_N * FLUID_N * 16, undefined, 'f32');
  const flTex = root.createTexture({ size: [FLUID_N, FLUID_N], linear: true, repeat: false });

  const flParamBuf = new ArrayBuffer(12 * 4);
  const flParamU32 = new Uint32Array(flParamBuf);
  const flParamF32 = new Float32Array(flParamBuf);
  const flFpU = root.createUniform({ aspect: ASPECT, palette: 0, stirX: 0.5, stirY: 0.5 });
  const flPaletteNames = ['NEBULA', 'MAGMA', 'OCEAN'] as const;

  let flPalette = 0;
  let flTime = 0;
  let flStirX = 0.5;
  let flStirY = 0.5;
  let flBurst = 0;
  let flDyePing = false;
  let flPrewarmed = false;

  const stepFluidOnce = (dt: number, stirActive: number, stirVx: number, stirVy: number, burst: number) => {
    flParamU32[0] = FLUID_N;
    flParamU32[1] = flPalette;
    flParamU32[2] = burst;
    flParamU32[3] = stirActive;
    flParamF32[4] = dt;
    flParamF32[5] = flTime;
    flParamF32[6] = flStirX;
    flParamF32[7] = flStirY;
    flParamF32[8] = stirVx;
    flParamF32[9] = stirVy;
    flParamF32[10] = 0.982;
    flParamF32[11] = 0.0;

    // 1. Advect velocity + forces: flVelA -> flVelB
    fluidAdvectVelPipe.dispatchWorkgroups(FLUID_WGS, FLUID_WGS, 1, {
      buffers: [flVelA, flVelB],
      params: flParamF32,
      totalX: FLUID_N,
      totalY: FLUID_N,
    });
    // 2. Divergence: flVelB -> flDiv
    fluidDivPipe.dispatchWorkgroups(FLUID_WGS, FLUID_WGS, 1, {
      buffers: [flVelB, flDiv],
      params: flParamF32,
      totalX: FLUID_N,
      totalY: FLUID_N,
    });
    // 3. Jacobi Poisson pressure solver (6 ping-pong double-buffered iterations)
    for (let it = 0; it < 3; it++) {
      fluidPresPipe.dispatchWorkgroups(FLUID_WGS, FLUID_WGS, 1, {
        buffers: [flDiv, flPresA, flPresB],
        params: flParamF32,
        totalX: FLUID_N,
        totalY: FLUID_N,
      });
      fluidPresPipe.dispatchWorkgroups(FLUID_WGS, FLUID_WGS, 1, {
        buffers: [flDiv, flPresB, flPresA],
        params: flParamF32,
        totalX: FLUID_N,
        totalY: FLUID_N,
      });
    }
    // 4. Project pressure gradient: velIn=flVelB, velOut=flVelA, presIn=flPresA
    fluidProjPipe.dispatchWorkgroups(FLUID_WGS, FLUID_WGS, 1, {
      buffers: [flVelB, flVelA, flPresA],
      params: flParamF32,
      totalX: FLUID_N,
      totalY: FLUID_N,
    });
    // 5. Advect 64 KiB RGBA dye field: dyeSrc -> dyeDst
    const dyeSrc = flDyePing ? flDyeB : flDyeA;
    const dyeDst = flDyePing ? flDyeA : flDyeB;
    fluidAdvectDyePipe.dispatchWorkgroups(FLUID_WGS, FLUID_WGS, 1, {
      buffers: [flVelA, dyeSrc, dyeDst],
      params: flParamF32,
      totalX: FLUID_N,
      totalY: FLUID_N,
    });
    flDyePing = !flDyePing;
  };

  const fluidExample: RunningExample = {
    id: 'fluid-double-buffering',
    shortName: '26 Fluid',
    title: 'Navier-Stokes Fluid (fluid-double-buffering)',
    officialPath: 'simulation/fluid-double-buffering',
    pipelineBadge: '6xSPU 5-PASS FLUID',
    description: '6xSPU 64x64 Navier-Stokes double-buffered fluid + bilinear RSX',
    defaultScale: '1080p',
    usesSpu: true,
    getPipelineInfo: () => fluidRenderPipe.info,
    getStatusLine: () =>
      `64x64 2-BUF | ${flPaletteNames[flPalette]!} | 6 JACOBI`,
    getControlsHint: '[L-Stick] Stir & Dye  [X] Palette  [SQR] Vortex Burst',
    stepAndRender(inp) {
      if (!flPrewarmed) {
        flPrewarmed = true;
        for (let k = 0; k < 24; k++) {
          flTime += 0.032;
          stepFluidOnce(0.032, 0, 0, 0, k === 12 ? 1 : 0);
        }
      }

      const dt = Math.min(inp.dt, 0.033);
      flTime = (flTime + dt) % 1000;
      if (inp.pressed.cross) flPalette = (flPalette + 1) % 3;
      if (inp.pressed.square) flBurst = 1;

      const stirActive = inp.lx !== 0 || inp.ly !== 0 ? 1 : 0;
      const vx = inp.lx * 1.4;
      const vy = -inp.ly * 1.4;
      if (stirActive) {
        flStirX = Math.max(0.06, Math.min(0.94, flStirX + inp.lx * dt * 0.65));
        flStirY = Math.max(0.06, Math.min(0.94, flStirY - inp.ly * dt * 0.65));
      }

      stepFluidOnce(dt, stirActive, vx, vy, flBurst);
      flBurst = 0;

      const activeDye = flDyePing ? flDyeB : flDyeA;
      activeDye.uploadToTexture(flTex, 'vec4f-rgba', FLUID_N, FLUID_N);
      flFpU.patch({ aspect: ASPECT, palette: flPalette, stirX: flStirX, stirY: flStirY });

      root.beginFrame([0.015, 0.025, 0.055, 1.0]);
      fluidRenderPipe
        .withUniforms({ fp: flFpU })
        .withTexture(flTex, 0)
        .draw(3);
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
    stencilExample,
    twoBoxesExample,
    cubemapExample,
    simpleShadowExample,
    boxRaytracingExample,
    triplanarExample,
    blurExample,
    matmulExample,
    gravityExample,
    confettiExample,
    fluidExample,
  ];
}
