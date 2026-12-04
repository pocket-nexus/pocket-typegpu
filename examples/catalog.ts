/**
 * Catalog of 26 Official TypeGPU Examples Ported to pocket-typegpu (M2.4 Universal 6xSPU).
 *
 * Every example points to a real `'use gpu'` TypeScript shader module (`examples/shaders/*.tgpu.ts`)
 * transpiled at build time: TS ('use gpu') -> WGSL -> RSX NV40 (.vpo/.fpo) & Cell 6xSPU C99 ELF.
 */

import type { ShaderFeatureUsage } from '../packages/pocket-typegpu/src/backends/targets.ts';

export interface RenderPipelineRef {
  id: string;
  shaderFile: string;
  slots?: Record<string, string>;
  maxLoopSteps?: number;
  vertexEntry?: string;
  fragmentEntry?: string;
}

export interface ComputeKernelRef {
  id: string;
  shaderFile: string;
  computeEntry?: string;
}

export interface ExampleCatalogEntry {
  id: string;
  title: string;
  officialPath: string;
  category: 'simple' | 'rendering' | 'simulation' | 'image-processing' | 'algorithms';
  description: string;
  pipelineLabel: string;
  defaultScale: '1080p' | '720p' | '540p' | '360p';
  renderPipelines: RenderPipelineRef[];
  computeKernels: ComputeKernelRef[];
  features: ShaderFeatureUsage;
}

export const EXAMPLE_CATALOG: ExampleCatalogEntry[] = [
  {
    id: 'triangle',
    title: 'Hello Triangle',
    officialPath: 'simple/triangle',
    category: 'simple',
    description: 'tgpu.const arrays, $vertexIndex, std.mix gradient & helper inlining',
    pipelineLabel: 'RSX NV40 VP2.0+FP2.0',
    defaultScale: '1080p',
    renderPipelines: [{ id: 'triangle', shaderFile: 'examples/shaders/triangle.tgpu.ts' }],
    computeKernels: [],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: false,
      hasLoopsInFragment: false, hasBranchingInFragment: false, hasTranscendentalsInFragment: false,
      estimatedFragmentOps: 4, usesStorageBuffers: false, usesTextures: false,
    },
  },
  {
    id: 'caustics',
    title: 'Underwater Caustics',
    officialPath: 'rendering/caustics',
    category: 'rendering',
    description: '3D Perlin noise, skewed pool tiles, chromatic caustics & god rays',
    pipelineLabel: 'RSX NV40 3D PERLIN',
    defaultScale: '720p',
    renderPipelines: [{ id: 'caustics', shaderFile: 'examples/shaders/caustics.tgpu.ts' }],
    computeKernels: [],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: false,
      hasLoopsInFragment: false, hasBranchingInFragment: false, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 260, usesStorageBuffers: false, usesTextures: false,
    },
  },
  {
    id: 'centrifuge',
    title: 'XorDev Centrifuge 2',
    officialPath: 'rendering/xor-dev-centrifuge-2',
    category: 'rendering',
    description: 'Raymarched centrifugal tunnel: atan2, nested cos & safeTanh on NV40 LOOP',
    pipelineLabel: 'RSX NV40 HW LOOP',
    defaultScale: '360p',
    renderPipelines: [
      { id: 'centrifuge', shaderFile: 'examples/shaders/centrifuge.tgpu.ts', maxLoopSteps: 64 },
    ],
    computeKernels: [],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: false,
      hasLoopsInFragment: true, hasBranchingInFragment: true, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 1800, usesStorageBuffers: false, usesTextures: false,
    },
  },
  {
    id: 'raymarching',
    title: 'SDF Ray Marching',
    officialPath: 'rendering/ray-marching',
    category: 'rendering',
    description: 'sdBoxFrame3d + smoothShapeUnion spheres, checker floor & soft shadows',
    pipelineLabel: 'RSX NV40 SDF+SHADOW',
    defaultScale: '360p',
    renderPipelines: [
      { id: 'raymarching', shaderFile: 'examples/shaders/raymarching.tgpu.ts', maxLoopSteps: 64 },
    ],
    computeKernels: [],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: false,
      hasLoopsInFragment: true, hasBranchingInFragment: true, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 2200, usesStorageBuffers: false, usesTextures: false,
    },
  },
  {
    id: 'vaporrave',
    title: 'Vaporrave Neon SDF',
    officialPath: 'simple/vaporrave',
    category: 'simple',
    description: 'Displaced breathing SDF sphere + exp(-d) glow + tgpu.slot Circles/Grid',
    pipelineLabel: 'RSX NV40 TGPU.SLOT',
    defaultScale: '540p',
    renderPipelines: [
      {
        id: 'vaporrave_circles',
        shaderFile: 'examples/shaders/vaporrave.tgpu.ts',
        slots: { floorPatternSlot: 'floorCircles' },
        maxLoopSteps: 52,
      },
      {
        id: 'vaporrave_grid',
        shaderFile: 'examples/shaders/vaporrave.tgpu.ts',
        slots: { floorPatternSlot: 'floorGrid' },
        maxLoopSteps: 52,
      },
    ],
    computeKernels: [],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: false,
      hasLoopsInFragment: true, hasBranchingInFragment: true, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 1500, usesStorageBuffers: false, usesTextures: false,
    },
  },
  {
    id: 'boids',
    title: 'Boids 1000 Flocking',
    officialPath: 'simulation/boids',
    category: 'simulation',
    description: '1000-boid O(N^2) flocking on Cell 6xSPU + instanced RSX rotation & palettes',
    pipelineLabel: 'CELL 6xSPU + RSX',
    defaultScale: '1080p',
    renderPipelines: [{ id: 'boids', shaderFile: 'examples/shaders/boids.tgpu.ts' }],
    computeKernels: [{ id: 'boids_sim', shaderFile: 'examples/shaders/boids.tgpu.ts' }],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: true,
      hasLoopsInFragment: false, hasBranchingInFragment: false, hasTranscendentalsInFragment: false,
      estimatedFragmentOps: 2, usesStorageBuffers: true, usesTextures: false,
    },
  },
  {
    id: 'gameoflife',
    title: "Conway's Game of Life",
    officialPath: 'simulation/game-of-life',
    category: 'simulation',
    description: '128x128 toroidal cellular automata on Cell 6xSPU + live brush & zoom',
    pipelineLabel: 'CELL 6xSPU 2D + TEX',
    defaultScale: '1080p',
    renderPipelines: [{ id: 'gameoflife', shaderFile: 'examples/shaders/gameoflife.tgpu.ts' }],
    computeKernels: [{ id: 'gol_step', shaderFile: 'examples/shaders/gameoflife.tgpu.ts' }],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: true,
      hasLoopsInFragment: false, hasBranchingInFragment: false, hasTranscendentalsInFragment: false,
      estimatedFragmentOps: 32, usesStorageBuffers: true, usesTextures: true,
    },
  },
  {
    id: 'jelly',
    title: 'Jelly Slider SDF',
    officialPath: 'rendering/jelly-slider',
    category: 'rendering',
    description: 'Spring-physics translucent jelly bar: Beer-Lambert absorption & Fresnel',
    pipelineLabel: 'RSX NV40 REFRACT SDF',
    defaultScale: '360p',
    renderPipelines: [
      { id: 'jelly', shaderFile: 'examples/shaders/jelly-slider.tgpu.ts', maxLoopSteps: 36 },
    ],
    computeKernels: [],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: false,
      hasLoopsInFragment: true, hasBranchingInFragment: true, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 1400, usesStorageBuffers: false, usesTextures: false,
    },
  },
  {
    id: 'clouds',
    title: 'Volumetric Clouds',
    officialPath: 'rendering/clouds',
    category: 'rendering',
    description: '3D FBM volumetric cloud sea raymarching + golden-hour sun scattering',
    pipelineLabel: 'RSX NV40 VOLUMETRIC',
    defaultScale: '360p',
    renderPipelines: [
      { id: 'clouds', shaderFile: 'examples/shaders/clouds.tgpu.ts', maxLoopSteps: 28 },
    ],
    computeKernels: [],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: false,
      hasLoopsInFragment: true, hasBranchingInFragment: true, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 1500, usesStorageBuffers: false, usesTextures: false,
    },
  },
  {
    id: 'slime',
    title: 'Physarum Slime Mold',
    officialPath: 'simulation/slime-mold',
    category: 'simulation',
    description: '2048 sensing slime agents + 128x128 diffusion on Cell 6xSPU + RSX glow',
    pipelineLabel: 'CELL 6xSPU PHYSARUM',
    defaultScale: '1080p',
    renderPipelines: [{ id: 'slime', shaderFile: 'examples/shaders/slime-mold.tgpu.ts' }],
    computeKernels: [{ id: 'slime_diffuse', shaderFile: 'examples/shaders/slime-mold.tgpu.ts' }],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: true,
      hasLoopsInFragment: false, hasBranchingInFragment: false, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 48, usesStorageBuffers: true, usesTextures: true,
    },
  },
  {
    id: 'phong',
    title: 'Phong Reflection Lab',
    officialPath: 'rendering/phong-reflection',
    category: 'rendering',
    description: 'Interactive Blinn-Phong 3D torus & specular sphere with live material sliders',
    pipelineLabel: 'RSX NV40 PHONG SDF',
    defaultScale: '540p',
    renderPipelines: [
      { id: 'phong', shaderFile: 'examples/shaders/phong.tgpu.ts', maxLoopSteps: 40 },
    ],
    computeKernels: [],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: false,
      hasLoopsInFragment: true, hasBranchingInFragment: true, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 900, usesStorageBuffers: false, usesTextures: false,
    },
  },
  {
    id: 'perlin',
    title: 'Perlin Noise Field',
    officialPath: 'rendering/perlin-noise',
    category: 'rendering',
    description: 'tgpu.unroll 3-octave animated Perlin FBM + exponential/tanh sharpening & contours',
    pipelineLabel: 'RSX NV40 UNROLL FBM',
    defaultScale: '720p',
    renderPipelines: [{ id: 'perlin', shaderFile: 'examples/shaders/perlin-noise.tgpu.ts' }],
    computeKernels: [],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: false,
      hasLoopsInFragment: false, hasBranchingInFragment: true, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 240, usesStorageBuffers: false, usesTextures: false,
    },
  },
  {
    id: 'gradient-tiles',
    title: 'Gradient Tiles',
    officialPath: 'simple/gradient-tiles',
    category: 'simple',
    description: 'Quantized std.floor tiling, switch palettes & hardware fwidth anti-aliased grout',
    pipelineLabel: 'RSX NV40 SWITCH+AA',
    defaultScale: '1080p',
    renderPipelines: [{ id: 'gradient_tiles', shaderFile: 'examples/shaders/gradient-tiles.tgpu.ts' }],
    computeKernels: [],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: false,
      hasLoopsInFragment: false, hasBranchingInFragment: true, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 48, usesStorageBuffers: false, usesTextures: false,
    },
  },
  {
    id: 'oklab',
    title: 'Oklab vs sRGB Color',
    officialPath: 'simple/oklab',
    category: 'simple',
    description: '@typegpu/color Oklab vs sRGB split-screen gradient + live (L,C) hue gamut slice',
    pipelineLabel: 'RSX NV40 @TYPEGPU/COLOR',
    defaultScale: '1080p',
    renderPipelines: [{ id: 'oklab', shaderFile: 'examples/shaders/oklab.tgpu.ts' }],
    computeKernels: [],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: false,
      hasLoopsInFragment: false, hasBranchingInFragment: true, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 180, usesStorageBuffers: false, usesTextures: false,
    },
  },
  {
    id: 'disco',
    title: 'Disco Kaleidoscope',
    officialPath: 'rendering/disco',
    category: 'rendering',
    description: 'Multi-pattern neon fractal blooms, switch HW LOOP & hardware DDX/DDY fwidth tiles',
    pipelineLabel: 'RSX NV40 DDX/DDY AA',
    defaultScale: '720p',
    renderPipelines: [{ id: 'disco', shaderFile: 'examples/shaders/disco.tgpu.ts' }],
    computeKernels: [],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: false,
      hasLoopsInFragment: true, hasBranchingInFragment: true, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 320, usesStorageBuffers: false, usesTextures: false,
    },
  },
  {
    id: 'stencil',
    title: 'Hardware Stencil Mask',
    officialPath: 'simple/stencil',
    category: 'simple',
    description: 'Hardware Z24S8 stencil replace/equal cutout + line-list border',
    pipelineLabel: 'RSX Z24S8 STENCIL',
    defaultScale: '1080p',
    renderPipelines: [{ id: 'stencil', shaderFile: 'examples/shaders/stencil.tgpu.ts' }],
    computeKernels: [],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: false,
      hasLoopsInFragment: false, hasBranchingInFragment: true, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 64, usesStorageBuffers: false, usesTextures: false,
    },
  },
  {
    id: 'two-boxes',
    title: '3D Two Boxes Z-Buffer',
    officialPath: 'rendering/two-boxes',
    category: 'rendering',
    description: '3D indexed cubes, mat4x4f MVP, Z24S8 depth, culling & fwidth AA',
    pipelineLabel: 'RSX 3D IBO+Z24S8',
    defaultScale: '1080p',
    renderPipelines: [{ id: 'two_boxes', shaderFile: 'examples/shaders/two-boxes.tgpu.ts' }],
    computeKernels: [],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: false,
      hasLoopsInFragment: false, hasBranchingInFragment: true, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 96, usesStorageBuffers: false, usesTextures: false,
    },
  },
  {
    id: 'cubemap-reflection',
    title: 'CubeMap Reflection',
    officialPath: 'rendering/cubemap-reflection',
    category: 'rendering',
    description: '3D indexed mesh + skybox sampling RSX swizzled CUBE texture',
    pipelineLabel: 'RSX HW CUBEMAP',
    defaultScale: '1080p',
    renderPipelines: [
      {
        id: 'cubemap_skybox',
        shaderFile: 'examples/shaders/cubemap-reflection.tgpu.ts',
        vertexEntry: 'skyboxVertex',
        fragmentEntry: 'skyboxFragment',
      },
      {
        id: 'cubemap_mesh',
        shaderFile: 'examples/shaders/cubemap-reflection.tgpu.ts',
        vertexEntry: 'meshVertex',
        fragmentEntry: 'meshFragment',
      },
    ],
    computeKernels: [],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: false,
      hasLoopsInFragment: false, hasBranchingInFragment: false, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 72, usesStorageBuffers: false, usesTextures: true,
    },
  },
  {
    id: 'simple-shadow',
    title: '2-Pass Shadow Map RTT',
    officialPath: 'rendering/simple-shadow',
    category: 'rendering',
    description: '512x512 offscreen RTT depth pass + 2x2 PCF real-time shadows',
    pipelineLabel: 'RSX 2-PASS SHADOW',
    defaultScale: '1080p',
    renderPipelines: [
      {
        id: 'shadow_depth',
        shaderFile: 'examples/shaders/simple-shadow.tgpu.ts',
        vertexEntry: 'shadowVert',
        fragmentEntry: 'shadowFrag',
      },
      {
        id: 'shadow_main',
        shaderFile: 'examples/shaders/simple-shadow.tgpu.ts',
        vertexEntry: 'mainVert',
        fragmentEntry: 'mainFrag',
      },
    ],
    computeKernels: [],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: false,
      hasLoopsInFragment: false, hasBranchingInFragment: true, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 120, usesStorageBuffers: false, usesTextures: true,
    },
  },
  {
    id: 'box-raytracing',
    title: '3D Voxel Box Raytracing',
    officialPath: 'rendering/box-raytracing',
    category: 'rendering',
    description: '7x7x7 translucent voxel grid via RSX 3D texture & 3D DDA loop',
    pipelineLabel: 'RSX HW 3D TEX',
    defaultScale: '720p',
    renderPipelines: [{ id: 'box_raytracing', shaderFile: 'examples/shaders/box-raytracing.tgpu.ts' }],
    computeKernels: [],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: false,
      hasLoopsInFragment: true, hasBranchingInFragment: true, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 220, usesStorageBuffers: false, usesTextures: true,
    },
  },
  {
    id: 'triplanar-mapping',
    title: '3D Triplanar Mapping',
    officialPath: 'rendering/triplanar-mapping',
    category: 'rendering',
    description: 'Seam-free X/Y/Z triplanar albedo & bump blending on 3D meshes',
    pipelineLabel: 'RSX 3D TRIPLANAR',
    defaultScale: '1080p',
    renderPipelines: [{ id: 'triplanar_mapping', shaderFile: 'examples/shaders/triplanar-mapping.tgpu.ts' }],
    computeKernels: [],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: false,
      hasLoopsInFragment: false, hasBranchingInFragment: false, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 110, usesStorageBuffers: false, usesTextures: true,
    },
  },
  {
    id: 'blur',
    title: '2-Pass Gaussian Blur RTT',
    officialPath: 'image-processing/blur',
    category: 'image-processing',
    description: '3-pass offscreen RTT separable Gaussian blur split comparison',
    pipelineLabel: 'RSX 3-PASS RTT',
    defaultScale: '1080p',
    renderPipelines: [
      {
        id: 'blur_scene',
        shaderFile: 'examples/shaders/blur.tgpu.ts',
        vertexEntry: 'fullscreenVert',
        fragmentEntry: 'sceneFrag',
      },
      {
        id: 'blur_horiz',
        shaderFile: 'examples/shaders/blur.tgpu.ts',
        vertexEntry: 'fullscreenVert',
        fragmentEntry: 'blurHorizFrag',
      },
      {
        id: 'blur_composite',
        shaderFile: 'examples/shaders/blur.tgpu.ts',
        vertexEntry: 'fullscreenVert',
        fragmentEntry: 'blurCompositeFrag',
      },
    ],
    computeKernels: [],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: false,
      hasLoopsInFragment: false, hasBranchingInFragment: true, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 95, usesStorageBuffers: false, usesTextures: true,
    },
  },
  {
    id: 'matrix-multiplication',
    title: 'Tiled Matrix Multiply',
    officialPath: 'algorithms/matrix-multiplication',
    category: 'algorithms',
    description: '6xSPU 8x8 workgroupVar tiled C=A*B + buffer.read() CPU verify',
    pipelineLabel: '6xSPU WG-TILED',
    defaultScale: '1080p',
    renderPipelines: [{ id: 'matmul', shaderFile: 'examples/shaders/matrix-multiplication.tgpu.ts' }],
    computeKernels: [
      { id: 'matmul_tiled', shaderFile: 'examples/shaders/matrix-multiplication.tgpu.ts' },
    ],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: true,
      hasLoopsInFragment: false, hasBranchingInFragment: true, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 85, usesStorageBuffers: true, usesTextures: true,
    },
  },
  {
    id: 'gravity',
    title: 'N-Body 3D Gravity',
    officialPath: 'simulation/gravity',
    category: 'simulation',
    description: '6xSPU 320-body 3D N-body orbital gravity + RSX additive glow',
    pipelineLabel: '6xSPU N-BODY 3D',
    defaultScale: '1080p',
    renderPipelines: [{ id: 'gravity', shaderFile: 'examples/shaders/gravity.tgpu.ts' }],
    computeKernels: [
      { id: 'gravity_step', shaderFile: 'examples/shaders/gravity.tgpu.ts' },
    ],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: true,
      hasLoopsInFragment: false, hasBranchingInFragment: false, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 24, usesStorageBuffers: true, usesTextures: false,
    },
  },
  {
    id: 'confetti',
    title: '3D Confetti Physics',
    officialPath: 'simulation/confetti',
    category: 'simulation',
    description: '6xSPU 512 tumbling 3D confetti ribbons + RSX metallic shimmer',
    pipelineLabel: '6xSPU 3D PARTICLES',
    defaultScale: '1080p',
    renderPipelines: [{ id: 'confetti', shaderFile: 'examples/shaders/confetti.tgpu.ts' }],
    computeKernels: [
      { id: 'confetti_step', shaderFile: 'examples/shaders/confetti.tgpu.ts' },
    ],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: true,
      hasLoopsInFragment: false, hasBranchingInFragment: false, hasTranscendentalsInFragment: false,
      estimatedFragmentOps: 16, usesStorageBuffers: true, usesTextures: false,
    },
  },
  {
    id: 'fluid-double-buffering',
    title: 'Navier-Stokes Fluid',
    officialPath: 'simulation/fluid-double-buffering',
    category: 'simulation',
    description: '6xSPU 64x64 Navier-Stokes double-buffered fluid + bilinear RSX',
    pipelineLabel: '6xSPU 5-PASS FLUID',
    defaultScale: '1080p',
    renderPipelines: [{ id: 'fluid', shaderFile: 'examples/shaders/fluid-double-buffering.tgpu.ts' }],
    computeKernels: [
      { id: 'fluid_advect_vel', shaderFile: 'examples/shaders/fluid-double-buffering.tgpu.ts', computeEntry: 'fluidAdvectVel' },
      { id: 'fluid_divergence', shaderFile: 'examples/shaders/fluid-double-buffering.tgpu.ts', computeEntry: 'fluidDivergence' },
      { id: 'fluid_pressure', shaderFile: 'examples/shaders/fluid-double-buffering.tgpu.ts', computeEntry: 'fluidPressure' },
      { id: 'fluid_project', shaderFile: 'examples/shaders/fluid-double-buffering.tgpu.ts', computeEntry: 'fluidProject' },
      { id: 'fluid_advect_dye', shaderFile: 'examples/shaders/fluid-double-buffering.tgpu.ts', computeEntry: 'fluidAdvectDye' },
    ],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: true,
      hasLoopsInFragment: false, hasBranchingInFragment: false, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 44, usesStorageBuffers: true, usesTextures: true,
    },
  },
  {
    id: 'fluid-with-atomics',
    title: 'Atomic FLIP Fluid',
    officialPath: 'simulation/fluid-with-atomics',
    category: 'simulation',
    description: '6xSPU LL/SC atomicAdd/Max 1536-particle FLIP fluid + RSX glow',
    pipelineLabel: '6xSPU LL/SC ATOMIC',
    defaultScale: '1080p',
    renderPipelines: [{ id: 'fluid_atomics', shaderFile: 'examples/shaders/fluid-with-atomics.tgpu.ts' }],
    computeKernels: [
      { id: 'fluid_atom_splat', shaderFile: 'examples/shaders/fluid-with-atomics.tgpu.ts', computeEntry: 'fluidAtomSplat' },
      { id: 'fluid_atom_resolve', shaderFile: 'examples/shaders/fluid-with-atomics.tgpu.ts', computeEntry: 'fluidAtomResolve' },
      { id: 'fluid_atom_advect', shaderFile: 'examples/shaders/fluid-with-atomics.tgpu.ts', computeEntry: 'fluidAtomAdvect' },
    ],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: true,
      hasLoopsInFragment: false, hasBranchingInFragment: true, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 68, usesStorageBuffers: true, usesTextures: true,
    },
  },
  {
    id: 'sort',
    title: 'Atomic Parallel Sort',
    officialPath: 'algorithms/sort',
    category: 'algorithms',
    description: '6xSPU LL/SC atomic histogram + LS scan + buffer.read() verify',
    pipelineLabel: '6xSPU ATOMIC SORT',
    defaultScale: '1080p',
    renderPipelines: [{ id: 'sort', shaderFile: 'examples/shaders/sort.tgpu.ts' }],
    computeKernels: [
      { id: 'sort_histogram', shaderFile: 'examples/shaders/sort.tgpu.ts', computeEntry: 'sortHistogram' },
      { id: 'sort_prefix', shaderFile: 'examples/shaders/sort.tgpu.ts', computeEntry: 'sortPrefix' },
      { id: 'sort_scatter', shaderFile: 'examples/shaders/sort.tgpu.ts', computeEntry: 'sortScatter' },
    ],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: true,
      hasLoopsInFragment: false, hasBranchingInFragment: true, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 78, usesStorageBuffers: true, usesTextures: true,
    },
  },
  {
    id: 'slime-mold-3d',
    title: '3D Physarum Slime Mold',
    officialPath: 'simulation/slime-mold-3d',
    category: 'simulation',
    description: '6xSPU 3D agents -> Morton-3D RSX 32^3 volume raymarching',
    pipelineLabel: '6xSPU -> RSX 3D VOL',
    defaultScale: '720p',
    renderPipelines: [{ id: 'slime_3d', shaderFile: 'examples/shaders/slime-mold-3d.tgpu.ts', maxLoopSteps: 32 }],
    computeKernels: [
      { id: 'slime3d_agents', shaderFile: 'examples/shaders/slime-mold-3d.tgpu.ts', computeEntry: 'slime3dAgents' },
      { id: 'slime3d_diffuse', shaderFile: 'examples/shaders/slime-mold-3d.tgpu.ts', computeEntry: 'slime3dDiffuse' },
    ],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: true,
      hasLoopsInFragment: true, hasBranchingInFragment: true, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 140, usesStorageBuffers: true, usesTextures: true,
    },
  },
  {
    id: 'mesh-skinning',
    title: '3D Mesh Skinning',
    officialPath: 'simple/mesh-skinning',
    category: 'simple',
    description: '4-bone mat4x4f LBS skeletal animation directly on RSX VP2.0',
    pipelineLabel: 'RSX VP2.0 SKINNING',
    defaultScale: '1080p',
    renderPipelines: [{ id: 'mesh_skinning', shaderFile: 'examples/shaders/mesh-skinning.tgpu.ts' }],
    computeKernels: [],
    features: {
      hasVertex: true, hasFragment: true, hasCompute: false,
      hasLoopsInFragment: false, hasBranchingInFragment: true, hasTranscendentalsInFragment: true,
      estimatedFragmentOps: 92, usesStorageBuffers: false, usesTextures: false,
    },
  },
];
