// PlayStation 3 Standalone Homebrew: Pocket TypeGPU (TGPU00001)
// 36 Official TypeGPU Examples compiled to RSX NV40 (.vpo/.fpo, up to 4096i) + Cell 6xSPU ELF + 3x Retina HUD.
import "./dist/pocket-typegpu.styles.ts";
import { createSignal, For, Show } from "solid-js";
import { mount } from "@pocketjs/framework";
import { Text, View } from "@pocketjs/framework/components";
import { BTN } from "@pocketjs/framework/input";
import {
  analogX,
  analogY,
  onFrame,
  rightAnalogX,
  rightAnalogY,
} from "@pocketjs/framework/lifecycle";
import { get as pakGet } from "@pocketjs/framework/pak";
import { tgpu, type RenderScaleName } from "../packages/pocket-typegpu/src/runtime/index.ts";
import { createPortedExamples } from "../examples/runners.ts";

const SCALES: RenderScaleName[] = ["1080p", "720p", "540p", "360p"];

function App() {
  const root = tgpu.init((key) => pakGet(key));
  const examples = createPortedExamples(root);

  const [exIndex, setExIndex] = createSignal(0);
  const [scaleIdx, setScaleIdx] = createSignal(SCALES.indexOf(examples[0]!.defaultScale));
  const [hudVisible, setHudVisible] = createSignal(true);

  const [fps, setFps] = createSignal(60);
  const [frameMs, setFrameMs] = createSignal("16.7");
  const [spuMs, setSpuMs] = createSignal("0.00");
  const [activeSpus, setActiveSpus] = createSignal(6);
  const [renderRes, setRenderRes] = createSignal("1920x1080");
  const [statusLine, setStatusLine] = createSignal(examples[0]!.getStatusLine());
  const [shaderStats, setShaderStats] = createSignal("");

  let activeIdx = 0;
  let activeScale = SCALES.indexOf(examples[0]!.defaultScale);
  root.setRenderScale(SCALES[activeScale]!);

  let prevButtons = 0;
  let lastMs = root.nowMs();
  let fpsFrames = 0;
  let fpsTimerMs = lastMs;

  const updateShaderStats = () => {
    const info = examples[activeIdx]!.getPipelineInfo();
    if (info.fpAssembler === "native-nv40") {
      setShaderStats(`FP ${info.fpInstr}i/${info.fpRegs}r NAT4K`);
    } else {
      setShaderStats(
        `VP ${info.vpInstr}i/${info.vpRegs}r  FP ${info.fpInstr}i/${info.fpRegs}r${info.fpHasLoops ? " LOOP" : ""}`,
      );
    }
  };
  updateShaderStats();

  const selectExample = (next: number) => {
    activeIdx = ((next % examples.length) + examples.length) % examples.length;
    setExIndex(activeIdx);
    const ex = examples[activeIdx]!;
    activeScale = SCALES.indexOf(ex.defaultScale);
    setScaleIdx(activeScale);
    root.setRenderScale(ex.defaultScale);
    setStatusLine(ex.getStatusLine());
    updateShaderStats();
  };

  onFrame((buttons: number) => {
    const now = root.nowMs();
    const rawDtMs = now - lastMs;
    lastMs = now;
    const dt = rawDtMs > 0 && rawDtMs < 200 ? rawDtMs / 1000 : 1 / 60;

    const pressed = buttons & ~prevButtons;
    prevButtons = buttons;

    if (pressed & BTN.LTRIGGER) selectExample(activeIdx - 1);
    if (pressed & BTN.RTRIGGER) selectExample(activeIdx + 1);
    if (pressed & BTN.SELECT) setHudVisible((v: boolean) => !v);
    if (pressed & BTN.CIRCLE) {
      // Circle cycles render scale (1080p / 720p / 540p / 360p)
      activeScale = (activeScale + 1) % SCALES.length;
      setScaleIdx(activeScale);
      root.setRenderScale(SCALES[activeScale]!);
    }

    const ax = analogX() / 128;
    const ay = analogY() / 128;
    const rx = rightAnalogX() / 128;
    const ry = rightAnalogY() / 128;
    const dead = (v: number) => (Math.abs(v) > 0.14 ? v : 0);

    const ex = examples[activeIdx]!;
    ex.stepAndRender({
      dt,
      lx: dead(ax),
      ly: dead(ay),
      rx: dead(rx),
      ry: dead(ry),
      pressed: {
        cross: !!(pressed & BTN.CROSS),
        circle: !!(pressed & BTN.CIRCLE),
        square: !!(pressed & BTN.SQUARE),
        triangle: !!(pressed & BTN.TRIANGLE),
        up: !!(pressed & BTN.UP),
        down: !!(pressed & BTN.DOWN),
        left: !!(pressed & BTN.LEFT),
        right: !!(pressed & BTN.RIGHT),
      },
      held: {
        cross: !!(buttons & BTN.CROSS),
        up: !!(buttons & BTN.UP),
        down: !!(buttons & BTN.DOWN),
        left: !!(buttons & BTN.LEFT),
        right: !!(buttons & BTN.RIGHT),
      },
    });

    fpsFrames++;
    if (now - fpsTimerMs >= 350) {
      const elapsed = now - fpsTimerMs;
      const curFps = Math.round((fpsFrames * 1000) / Math.max(1, elapsed));
      setFps(curFps);
      setFrameMs((elapsed / Math.max(1, fpsFrames)).toFixed(1));
      const st = root.getStats();
      setRenderRes(`${st.renderW}x${st.renderH}`);
      setActiveSpus(st.activeSpus);
      setSpuMs(st.spuMs.toFixed(2));
      setStatusLine(ex.getStatusLine());
      updateShaderStats();
      fpsFrames = 0;
      fpsTimerMs = now;
    }
  });

  const activeEx = () => examples[exIndex()]!;

  // Compact sliding 6-tab window around the active example so 15+ examples never overflow the HUD
  const visibleTabs = () => {
    const total = examples.length;
    const cur = exIndex();
    const winSize = 6;
    let start = Math.max(0, cur - 2);
    if (start + winSize > total) start = Math.max(0, total - winSize);
    const end = Math.min(total, start + winSize);
    const items: { idx: number; label: string }[] = [];
    for (let i = start; i < end; i++) {
      items.push({ idx: i, label: examples[i]!.shortName });
    }
    return { items, hasPrev: start > 0, hasNext: end < total };
  };

  return (
    <View class="w-[640px] h-[360px] flex flex-col justify-between p-[10px]">
      <Show when={hudVisible()}>
        <View class="flex flex-row justify-between items-start">
          {/* Top-Left Title & Example Switcher */}
          <View class="w-[396px] flex flex-col gap-[3px] px-[8px] py-[6px] rounded-[7px] bg-[#09111FCC] border border-[#38BDF866]">
            <View class="flex flex-row items-center gap-[4px]">
              <View class="px-[5px] py-[1px] rounded-[3px] bg-[#7C3AED]">
                <Text class="text-[10px] font-bold text-[#F8FAFC]">POCKET-TYPEGPU</Text>
              </View>
              <View class="px-[5px] py-[1px] rounded-[3px] bg-[#0284C7]">
                <Text class="text-[10px] font-bold text-[#F8FAFC]">
                  {activeEx().pipelineBadge}
                </Text>
              </View>
              <Text class="text-[10px] font-bold text-[#94A3B8]">
                {SCALES[scaleIdx()]!} ({renderRes()})
              </Text>
            </View>

            <View class="flex flex-row justify-between items-center">
              <Text class="text-[14px] font-bold text-[#F8FAFC]">
                {activeEx().title}
              </Text>
              <Text class="text-[10px] font-bold text-[#38BDF8]">
                {exIndex() + 1}/{examples.length}
              </Text>
            </View>
            <Text class="text-[10px] text-[#94A3B8]">
              {activeEx().description}
            </Text>

            <View class="flex flex-row items-center gap-[2px] mt-[2px]">
              <Show when={visibleTabs().hasPrev}>
                <View class="px-[3px] py-[1px] rounded-[3px] bg-[#0F172A]">
                  <Text class="text-[10px] font-bold text-[#38BDF8]">{"<"}</Text>
                </View>
              </Show>
              <For each={visibleTabs().items}>
                {(tab) => (
                  <View
                    class={
                      tab.idx === exIndex()
                        ? "px-[4px] py-[1px] rounded-[3px] bg-[#38BDF8]"
                        : "px-[4px] py-[1px] rounded-[3px] bg-[#1E293B]"
                    }
                  >
                    <Text
                      class={
                        tab.idx === exIndex()
                          ? "text-[10px] font-bold text-[#0F172A]"
                          : "text-[10px] text-[#94A3B8]"
                      }
                    >
                      {tab.label}
                    </Text>
                  </View>
                )}
              </For>
              <Show when={visibleTabs().hasNext}>
                <View class="px-[3px] py-[1px] rounded-[3px] bg-[#0F172A]">
                  <Text class="text-[10px] font-bold text-[#38BDF8]">{">"}</Text>
                </View>
              </Show>
            </View>
          </View>

          {/* Top-Right Telemetry Card */}
          <View class="w-[214px] flex flex-col gap-[2px] px-[8px] py-[6px] rounded-[7px] bg-[#09111FCC] border border-[#22C55E66]">
            <View class="flex flex-row justify-between items-center">
              <View class="flex flex-col items-start">
                <Text
                  class={
                    fps() >= 45
                      ? "text-[16px] font-bold text-[#4ADE80]"
                      : fps() >= 24
                        ? "text-[16px] font-bold text-[#FACC15]"
                        : "text-[16px] font-bold text-[#FB7185]"
                  }
                >
                  {fps()} FPS
                </Text>
                <Text class="text-[10px] text-[#94A3B8]">{frameMs()} ms/f</Text>
              </View>
              <View class="flex flex-col items-end">
                <Text class="text-[10px] font-bold text-[#38BDF8]">
                  {activeEx().usesSpu ? `${activeSpus()}xSPU ${spuMs()}ms` : "RSX NV40"}
                </Text>
                <Text class="text-[10px] text-[#CBD5E1]">{shaderStats()}</Text>
              </View>
            </View>
            <Text class="text-[10px] text-[#A7F3D0] mt-[2px]">{statusLine()}</Text>
          </View>
        </View>

        {/* Bottom Controls Bar */}
        <View class="flex flex-row justify-between items-center px-[9px] py-[5px] rounded-[6px] bg-[#09111FCC] border border-[#334155AA]">
          <View class="flex flex-row items-center gap-[8px]">
            <Text class="text-[10px] font-bold text-[#38BDF8]">L1/R1</Text>
            <Text class="text-[10px] text-[#CBD5E1]">Example</Text>
            <Text class="text-[10px] font-bold text-[#F59E0B]">[CIR]</Text>
            <Text class="text-[10px] text-[#CBD5E1]">Res {SCALES[scaleIdx()]!}</Text>
            <Text class="text-[10px] font-bold text-[#A78BFA]">SEL</Text>
            <Text class="text-[10px] text-[#CBD5E1]">HUD</Text>
          </View>
          <Text class="text-[10px] font-bold text-[#E2E8F0]">
            {activeEx().getControlsHint}
          </Text>
        </View>
      </Show>
    </View>
  );
}

mount(() => <App />);
