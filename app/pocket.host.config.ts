import { defineHostConfig } from "../../pocketjs/framework/src/host-config.ts";

// Standalone PlayStation 3 Homebrew Showcase for pocket-typegpu (APPID: TGPU00001).
export default defineHostConfig({
  hosts: ["ps3-runtime"],
  app: {
    id: "dev.pocket-nexus.pocket-typegpu",
    title: "Pocket TypeGPU (PS3)",
    version: "0.1.0",
    entry: "main.tsx",
    output: "pocket-typegpu",
    framework: "solid",
    viewport: {
      fixed: { logical: [[640, 360]], presentation: "native" },
    },
    features: [
      "text.glyphs.baked",
      "input.buttons",
      "input.analog.left",
      "input.analog.right",
    ],
  },
});
