/**
 * Catalog of 15 Official TypeGPU Examples Ported to pocket-typegpu (M2.1 PS3 Showcase).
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
}

export interface ComputeKernelRef {
  id: string;
  shaderFile: string;
}

export interface ExampleCatalogEntry {
  id: string;
  title: string;
  officialPath: string;
  category: 'simple' | 'rendering' | 'simulation';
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
];
